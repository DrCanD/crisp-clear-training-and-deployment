"""D47: matched derivative schedules on PyTorch CPU (tested with 2.7.1)."""
import os
import sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
import csv
import gc
from pathlib import Path
import weakref
import torch as tr
from torch.utils._python_dispatch import TorchDispatchMode
from torch._higher_order_ops.associative_scan import generic_associative_scan

tr.set_num_threads(1)
tr.set_num_interop_threads(1)
tr.set_default_dtype(tr.float64)
H,K=64,4
LENGTHS=(100,400,1600)
SEEDS=(4701,4702,4703)
CLOCKS={'unit':(1.,),'irregular':(.25,.50,1.,1.75)}
CYCLE=(2,0,3,2,1,1,3,0,2,3,1,2,0)

def stores(tensors):
    return {id(t.untyped_storage()):t.untyped_storage().nbytes() for t in tensors}

class StorageMeter(TorchDispatchMode):
    """Count the bytes of live non-input storages at each returned operator."""
    def __init__(self,externals):
        super().__init__()
        self.excluded=stores(externals)
        self.live={}
        self.current=0
        self.peak=0
        self.biggest=0
        self.phase='setup'
        self.peak_phase=''
    def observe(self,v):
        if isinstance(v,tr.Tensor):
            assert v.device.type=='cpu'
            st=v.untyped_storage()
            ident=id(st)
            size=st.nbytes()
            if ident in self.excluded:
                assert self.excluded[ident]==size
                return
            if ident in self.live:
                ref,n=self.live[ident]
                assert ref() is st and n==size
                return
            def release(unused):
                _,n=self.live.pop(ident)
                self.current-=n
            self.live[ident]=(weakref.ref(st,release),size)
            self.current+=size
            self.biggest=max(self.biggest,size)
            if self.current>self.peak:
                self.peak=self.current
                self.peak_phase=self.phase
        elif isinstance(v,(list,tuple)):
            for child in v:
                self.observe(child)
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        value=func(*args,**(kwargs or {}))
        self.observe(value)
        return value

def meter_test():
    x=tr.zeros(100)
    meter=StorageMeter([x])
    with meter:
        o=x[12:40]
        assert meter.current==0
        v=o.clone()
        w=v[2:]
        assert meter.current==224
        del v
        assert meter.current==224
        u=tr.ones(50)
        assert meter.current==624
        del w
        assert meter.current==400
        z=tr.empty(10)
        assert meter.current==480
        del z,u
    assert not meter.live and meter.peak==624 and meter.current==0

def generate(t,seed,clock):
    rng=tr.Generator(device='cpu').manual_seed(seed*10000+t)
    std=lambda *size:tr.randn(size,generator=rng)
    r=tr.tensor([1/64,1/16,1/4,1]).log()+.09*std(H,K)
    m=.17*std(H,K)
    m[::7,0]=0.
    h0=.27*std(H,K)
    q=.21*std(H,K)
    x=.35*std(t,H)
    g=.35*std(t,H)
    dt=tr.tensor(CLOCKS[clock])
    idx=tr.tensor([CYCLE[i%len(CYCLE)] if len(dt)>1 else 0 for i in range(t)],dtype=tr.long)
    lam=r.exp()
    u=dt[:,None,None]*lam
    a=(-u).exp()
    d=-(-u).expm1()/lam
    table=tr.stack((a,d,-u*a,dt[:,None,None]*a-d))
    assert (h0!=0.).all() and (q!=0.).all() and (m==0.).sum()==10
    return (x,g,m,h0,q,idx,table),r,dt

def oracle(inputs,r,dt):
    # Independent unrolled computation. Autograd sees raw log rates, not a
    # hand-derived transition derivative or either implementation's scan.
    x,g,m,h0,q,idx,_=inputs
    x,r,m,h0=(u.detach().requires_grad_(True) for u in (x,r,m,h0))
    lam=r.exp()
    a=(-dt[:,None,None]*lam).exp()
    d=-(-dt[:,None,None]*lam).expm1()/lam
    h=h0
    ys=[]
    for i,k in enumerate(idx.tolist()):
        h=a[k]*h+d[k]*x[i,:,None]
        ys.append((h*m).sum(1))
    phi=(g*tr.stack(ys)).sum()+(h*q).sum()
    return tr.autograd.grad(phi,(x,r,m,h0))

def serial(inputs,meter,stats):
    x,g,m,h0,q,idx,table=inputs
    meter.phase='local_reverse'
    dx=tr.empty_like(x)
    gr,gm,U,V=(tr.zeros_like(q) for _ in range(4))
    Q=q.clone()
    tmp=tr.empty_like(q)
    tmp2=tr.empty_like(q)
    for t in range(len(x)-1,-1,-1):
        a,d,ar,dr=table[:,int(idx[t])]
        Q.addcmul_(m,g[t,:,None])                   # now z_t
        V.add_(g[t,:,None])                         # now V_t + g_t
        tr.mul(d,Q,out=tmp)
        tr.sum(tmp,dim=1,out=dx[t])
        tr.mul(dr,Q,out=tmp)
        tmp.addcmul_(d,U)
        gr.addcmul_(x[t,:,None],tmp)
        tr.mul(d,V,out=tmp2)
        gm.addcmul_(x[t,:,None],tmp2)
        U.mul_(a).addcmul_(ar,Q)
        V.mul_(a)
        Q.mul_(a)
    gr.addcmul_(h0,U)
    gm.addcmul_(h0,V)
    return dx,gr,gm,Q

def affine(a,b,c,d):
    # First (a,b), then (c,d): y -> c * (a*y+b) + d.
    return [c*a,tr.addcmul(d,c,b)]

def augmented(a,b,ar,br,c,d,cr,dr):
    # Compose two affine maps and their derivatives with respect to log rate.
    # The shift of the underlying Q map is m*b. The mixture may be zero.
    return [c*a,tr.addcmul(d,c,b),tr.addcmul(cr*a,c,ar),
            tr.addcmul(tr.addcmul(dr,cr,b),c,br)]

def test_grouping():
    rng=tr.Generator(device='cpu').manual_seed(4700)
    abc=[list(tr.randn(4,4,H,K,generator=rng)) for _ in range(3)]
    for fn,n in ((affine,2),(augmented,4)):
        a,b,c=(z[:n] for z in abc)
        left=fn(*fn(*a,*b),*c)
        right=fn(*a,*fn(*b,*c))
        for first,second in zip(left,right):
            tr.testing.assert_close(first,second,rtol=1.e-13,atol=1.e-13)

def tree(operator,leaves,stats):
    counts=[]
    def track(*args):
        rows=args[0].shape[0]
        if rows:
            counts.append(rows)
        return operator(*args)
    out=generic_associative_scan(track,leaves)
    stats.append(counts)
    return out

def column(table,part,idx):
    # A unit-clock lookup expands with stride zero, without a full copy.
    z=table[part]
    return z.expand(len(idx),-1,-1) if len(z)==1 else z.index_select(0,idx)

def standard(inputs,meter,stats):
    x,g,m,h0,q,idx,table=inputs
    meter.phase='forward_affine'
    a=column(table,0,idx)
    b=column(table,1,idx)*x[:,:,None]
    b[0].addcmul_(a[0],h0)
    h=tree(affine,[a,b],stats)[1]
    del a,b
    meter.phase='reverse_affine'
    # Reverse recurrence z_T=m*g_T+q, z_t=m*g_t+a_{t+1}*z_{t+1}.
    # The first multiplier is unused since its incoming value is zero.
    ridx=idx.flip(0).roll(1)
    a=column(table,0,ridx)
    b=m*g.flip(0)[:,:,None]
    b[0].add_(q)
    zrev=tree(affine,[a,b],stats)[1]
    del a,b,ridx
    z=zrev.flip(0)
    del zrev
    meter.phase='direct_gradients'
    gh=z[0]*table[0,int(idx[0])]
    gm=(h*g[:,:,None]).sum(0)
    v=column(table,3,idx)*x[:,:,None]
    ar=column(table,2,idx)
    v[0].addcmul_(ar[0],h0)
    v[1:].addcmul_(ar[1:],h[:-1])
    del ar,h
    gr=v.mul_(z).sum(0)
    del v
    dx=z.mul_(column(table,1,idx)).sum(2)
    return dx,gr,gm,gh

def reverse_tree(inputs,meter,stats):
    x,g,m,h0,q,idx,table=inputs
    meter.phase='reverse_augmented'
    ri=idx.flip(0)
    a=column(table,0,ri)
    ar=column(table,2,ri)
    rg=g.flip(0)[:,:,None]
    A,b,Ar,br=tree(augmented,[a,a*rg,ar,ar*rg],stats)
    del a,ar
    meter.phase='prefix_gradients'
    A.mul_(q).addcmul_(m,b)                         # Q_{t-1}
    Ar.mul_(q).addcmul_(m,br)                       # U_{t-1}
    del br
    gh=A[-1].clone()
    gr=Ar[-1]*h0
    gm=b[-1]*h0
    z=rg*m
    z[0].add_(q)
    z[1:].add_(A[:-1])
    del A
    rx=x.flip(0)[:,:,None]
    d=column(table,1,ri)
    v=column(table,3,ri)*z
    v[1:].addcmul_(Ar[:-1],d[1:])
    gr.add_(v.mul_(rx).sum(0))
    del Ar,v
    # Use b before adding the current g. A shifted prefix starts at zero.
    b[:-1].add_(rg[1:])
    gm.addcmul_(d[0]*rx[0],rg[0])
    gm.add_(b[:-1].mul_(d[1:]).mul_(rx[1:]).sum(0))
    del b
    dx=z.mul_(d).sum(2).flip(0)
    return dx,gr,gm,gh

METHODS={'serial':serial,'two_affine':standard,'reverse_tree':reverse_tree}

def execute(inputs,ref,name):
    meter=StorageMeter(inputs)
    stats=[]
    with tr.no_grad(),meter:
        out=METHODS[name](inputs,meter,stats)
    output_bytes=sum(stores(out).values())
    assert output_bytes==meter.current,(name,output_bytes,meter.current)
    assert len(stores(out))==4
    assert not set(stores(out)).intersection(meter.excluded)
    assert all(y.shape==r.shape for y,r in zip(out,ref))
    diff=[(y-r).reshape(-1) for y,r in zip(out,ref)]
    rel=(tr.linalg.vector_norm(tr.cat(diff))/
         tr.linalg.vector_norm(tr.cat([r.reshape(-1) for r in ref]))).item()
    assert rel<1.e-10
    assert not stats or all(level==stats[0] for level in stats)
    levels=stats[0] if stats else []
    record=dict(schedule=name,inputs=sum(meter.excluded.values()),outputs=output_bytes,
            peak=meter.peak,peak_phase=meter.peak_phase,largest_new_storage=meter.biggest,
            serial_steps=len(inputs[0]) if not stats else 0,
            scans=len(stats),levels_per_scan=len(levels),maps_per_scan=sum(levels),
            level_widths=' '.join(map(str,levels)),joint_relative=rel)
    record.update({'max_abs_'+k:e.abs().max().item() for k,e in zip(('x','r','m','entry'),diff)})
    del out
    assert not meter.live and meter.current==0
    return record

def main():
    print('PyTorch',tr.__version__,'threads',tr.get_num_threads(),'CPU')
    meter_test()
    test_grouping()
    rows=[]
    for length in LENGTHS:
        for seed in SEEDS:
            for clock in CLOCKS:
                inputs,r,dt=generate(length,seed,clock)
                ref=oracle(inputs,r,dt)
                for name in METHODS:
                    row=dict(T=length,clock=clock,seed=seed)
                    row.update(execute(inputs,ref,name))
                    rows.append(row)
                    print(length,clock,seed,name,row['peak'],row['joint_relative'],flush=True)
                del ref,inputs
                gc.collect()
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('rerun.csv')
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
