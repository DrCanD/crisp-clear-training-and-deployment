"""Reverse delivery test. No accelerator, external inputs or network required."""
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np

H=64
K=4
CLOCKS={'unit':(1.,),'irregular':(.25,.5,1.,1.75)}
CYCLE=(2,0,3,2,1,1,3,0,2,3,1,2,0)
def slot(dt,t):
    return 0 if len(dt)==1 else CYCLE[t%13]
LENGTHS=(100,1600,25600)
METHODS=('one_reverse','two_buffer','two_traces','two_block100','two_block256','two_block512')
M=np.multiply
A=np.add

def generate(T,parameters_only=False):
    rng=np.random.default_rng(4500+T)
    sample=lambda:rng.standard_normal((H,K))
    params=[]
    for _ in range(2):
        r=np.log(np.array([1/64,1/16,1/4,1]))+.09*sample()
        m=.17*sample()
        h0=.27*sample()
        q=.21*sample()
        assert min(np.min(abs(z)) for z in (h0,q,m))>0
        params.append((r,m,h0,q))
    if parameters_only:
        return params
    x=.35*rng.standard_normal((T,H))
    return params,x

def source(T):
    """One reusable external row. A fresh row requires a response to its predecessor."""
    rng=np.random.default_rng(45800+T)
    g=np.empty(H)
    for t in range(T-1,-1,-1):
        rng.random(out=g)
        np.subtract(g,.5,out=g)
        ack=yield t,g
        assert ack==t
        g.fill(np.nan)

def reference(params,x,dt):
    """Separate test harness. Use stored-state BPTT and retain every oracle result."""
    T=len(x)
    g=np.empty_like(x)
    src=source(T)
    for t in range(T-1,-1,-1):
        k,gt=next(src) if t==T-1 else src.send(t+1)
        assert k==t
        g[t]=gt
    histories=[]
    xn=x
    for r,m,h0,q in params:
        lam=np.exp(r)
        hist=np.empty((T+1,H,K))
        hist[0]=h0
        for t,u in enumerate(xn):
            delta=dt[slot(dt,t)]
            a=np.exp(-lam*delta)
            d=-np.expm1(-lam*delta)/lam
            hist[t+1]=a*hist[t]+d*u[:,None]
        histories.append(hist)
        if len(histories)==1:
            y=np.sum(hist[1:]*m,axis=2)
            xn=np.tanh(y)
    tapes=[x,xn]
    grads=[None,None]
    in_g=g
    for j in (1,0):
        r,m,h0,q=params[j]
        lam=np.exp(r)
        hist=histories[j]
        dr=np.zeros_like(r)
        dm=np.zeros_like(m)
        Q=q.copy()
        dx=np.empty_like(x)
        for t in range(T-1,-1,-1):
            delta=dt[slot(dt,t)]
            a=np.exp(-lam*delta)
            d=-np.expm1(-lam*delta)/lam
            z=Q+m*in_g[t,:,None]
            dr+=z*((-lam*delta*a)*hist[t]+(delta*a-d)*tapes[j][t,:,None])
            dm+=in_g[t,:,None]*hist[t+1]
            dx[t]=(z*d).sum(axis=1)
            Q=a*z
        grads[j]=(dr,dm,Q)
        if j==1:
            in_g=dx*(1.-xn**2)
    return tapes,grads,dx,g

def complex_direction(params,tapes,grads,dx,g,dt):
    """A joint perturbation of every log rate, mixture, entering state and input."""
    x=tapes[0]
    rng=np.random.default_rng(912+len(x))
    v=rng.standard_normal(x.shape)
    directional=np.sum(dx*v)
    eps=1.e-25
    u=x+1j*eps*v
    terminal=0j
    for j,(r,m,h0,q) in enumerate(params):
        dirs=rng.standard_normal((3,H,K))
        directional+=sum(np.sum(d*grad) for d,grad in zip(dirs,grads[j]))
        lam=np.exp(r+1j*eps*dirs[0])
        m=m+1j*eps*dirs[1]
        h=h0+1j*eps*dirs[2]
        for t in range(len(u)):
            delta=dt[slot(dt,t)]
            a=np.exp(-lam*delta)
            d=-np.expm1(-lam*delta)/lam
            h=a*h+d*u[t,:,None]
            u[t]=(m*h).sum(axis=1)
        terminal+=np.sum(h*q)
        if j==0:
            u=np.tanh(u)
    direct=np.imag(terminal+np.sum(u*g))/eps
    err=abs(direct-directional)/max(abs(direct),abs(directional),1.e-30)
    assert err<1.e-10
    return err

class Bank:
    """No per-step numerical arrays are allocated by this code. Slices are views."""
    def __init__(self,params,x,kind,dt):
        self.kind=kind
        self.x=x                         # common, external read-only input
        r,m,h0,q=params
        self.dt=dt
        self.table=np.empty((len(dt),4,H,K))
        lam=np.exp(r)
        for i,delta in enumerate(dt):
            a,d,ar,dr=self.table[i]
            a[:]=np.exp(-lam*delta)
            d[:]=-np.expm1(-lam*delta)/lam
            ar[:]=-delta*lam*a
            dr[:]=delta*a-d
        self.choose(0)
        self.m=m.copy()
        self.h0=h0.copy()
        self.Q=q.copy()                 # becomes dh0
        self.gr=np.zeros((H,K))
        self.gm=np.zeros((H,K))
        self.dx=np.empty(H)
        self.temp=np.empty((H,K))
        self.term=np.empty((H,K))
        self.inputs=0
        self.rebuilds=0
        self.reads=0
        self.max_g=0
        self.max_delay=0
        self.live_g=0
        self.C=len(x)
        if kind=='one_reverse':
            self.U=np.zeros((H,K))
            self.V=np.zeros((H,K))
            self.b=np.empty((H,K))
        else:
            self.h=self.h0.copy()
            self.e=np.zeros((H,K))
            if kind=='two_traces':
                self.hs=np.empty((len(x),H,K))
                self.es=np.empty_like(self.hs)
                for t in range(len(x)):
                    self.choose(t)
                    self.advance(x[t])
                    self.hs[t]=self.h
                    self.es[t]=self.e
                M(self.Q,self.e,out=self.gr)
            elif kind=='two_buffer' or kind.startswith('two_block'):
                self.endQ=self.Q.copy()
                if kind.startswith('two_block'):
                    self.C=min(len(x),int(kind[9:]))
                    B=self.C
                    # The initial state is already available, so skip that checkpoint.
                    self.checkpoints=np.empty(((len(x)-1)//B,H,K))
                    for t in range(((len(x)-1)//B)*B):
                        self.choose(t)
                        M(self.a,self.h,out=self.h)
                        M(self.d,x[t,:,None],out=self.temp)
                        A(self.h,self.temp,out=self.h)
                        if (t+1)%B==0:
                            self.checkpoints[(t+1)//B-1]=self.h
                self.gbuf=np.empty((self.C,H))
            else:
                raise ValueError(kind)

    def choose(self,t):
        self.a,self.d,self.ar,self.dr=self.table[slot(self.dt,t)]

    def advance(self,x):
        M(self.a,self.e,out=self.e)
        M(self.ar,self.h,out=self.temp)
        A(self.e,self.temp,out=self.e)
        M(self.dr,x[:,None],out=self.temp)
        A(self.e,self.temp,out=self.e)
        M(self.a,self.h,out=self.h)
        M(self.d,x[:,None],out=self.temp)
        A(self.h,self.temp,out=self.h)

    def contract(self,h,e,g):
        M(self.m,e,out=self.temp)
        M(self.temp,g[:,None],out=self.temp)
        A(self.gr,self.temp,out=self.gr)
        M(h,g[:,None],out=self.temp)
        A(self.gm,self.temp,out=self.gm)

    def step(self,t,g):
        self.inputs+=1
        self.choose(t)
        if hasattr(self,'gbuf'):
            if t%self.C==self.C-1 or t==len(self.x)-1:
                self.endQ[:]=self.Q
            self.gbuf[t%self.C]=g
            self.live_g+=1
            self.max_g=max(self.max_g,self.live_g)
        M(self.m,g[:,None],out=self.temp)
        A(self.Q,self.temp,out=self.Q)  # Q now holds z
        M(self.d,self.Q,out=self.term)
        np.sum(self.term,axis=1,out=self.dx)
        if self.kind=='one_reverse':
            self.reads+=1
            x=self.x[t,:,None]
            M(self.dr,self.Q,out=self.temp)
            M(self.d,self.U,out=self.term)
            A(self.temp,self.term,out=self.temp)
            M(self.temp,x,out=self.temp)
            A(self.gr,self.temp,out=self.gr)
            A(self.V,g[:,None],out=self.b)
            M(self.d,self.b,out=self.temp)
            M(self.temp,x,out=self.temp)
            A(self.gm,self.temp,out=self.gm)
            M(self.a,self.U,out=self.U)
            M(self.ar,self.Q,out=self.temp)
            A(self.U,self.temp,out=self.U)
            M(self.a,self.b,out=self.V)
        elif self.kind=='two_traces':
            self.contract(self.hs[t],self.es[t],g)
        M(self.Q,self.a,out=self.Q)
        return self.dx

    def finish_step(self,t):
        # Emit dx before the caller asks for replay at a boundary.
        if hasattr(self,'gbuf') and t%self.C==0:
            self.h[:]=self.h0 if not t else self.checkpoints[t//self.C-1]
            self.e.fill(0.)
            for offset in range(min(self.C,len(self.x)-t)):
                self.choose(t+offset)
                self.advance(self.x[t+offset])
                self.contract(self.h,self.e,self.gbuf[offset])
                self.reads+=1
                self.rebuilds+=1
                self.max_delay=max(self.max_delay,offset)
                self.live_g-=1
            assert self.live_g==0
            M(self.endQ,self.e,out=self.temp)
            A(self.gr,self.temp,out=self.gr)
        if self.kind=='one_reverse' and t==0:
            M(self.h0,self.U,out=self.temp)
            A(self.gr,self.temp,out=self.gr)
            M(self.h0,self.V,out=self.temp)
            A(self.gm,self.temp,out=self.gm)

    def inventory(self):
        # Count all explicitly allocated float buffers, not process RSS.
        result={}
        for key,v in vars(self).items():
            if isinstance(v,np.ndarray) and key!='x':
                if key in ('a','d','ar','dr'):
                    assert np.shares_memory(v,self.table)
                    continue
                assert v.flags.owndata and v.dtype==np.float64
                result[key]=v.nbytes
        return result

def run(params,tapes,grads,dx,kind,dt):
    T=len(tapes[0])
    banks=[Bank(pa,x,kind,dt) for pa,x in zip(params,tapes)]
    stream_hash=hashlib.sha256()
    low,up=banks
    scratch=np.empty(H)
    src=source(T)
    t,g=next(src)
    source_bytes=g.nbytes
    worst=0.
    sumsq=0.
    n=0
    while True:
        assert t==T-n-1
        gx=up.step(t,g)
        M(tapes[1][t],tapes[1][t],out=scratch)
        np.subtract(1.,scratch,out=scratch)
        M(gx,scratch,out=gx)
        out=low.step(t,gx)
        # Test sink. No past response can be read by either bank.
        stream_hash.update(out)
        if dx is not None:
            diff=out-dx[t]
            worst=max(worst,np.max(np.abs(diff)))
            sumsq+=np.sum(diff**2)
        n+=1
        up.finish_step(t)
        low.finish_step(t)
        try:
            t,g=src.send(t)
        except StopIteration:
            break
    assert n==T and all(b.inputs==T for b in banks)
    for bank in banks:
        for arr in (bank.gr,bank.gm,bank.Q):
            stream_hash.update(arr)
    if dx is None:
        assert all(tape.reads==T for tape in tapes)
        return stream_hash.hexdigest(),2*sum(low.inventory().values())+scratch.nbytes
    sqref=np.sum(dx**2)
    maximum={'x':worst,'rate':0.,'mix':0.,'entry':0.}
    for bank,oracle in zip(banks,grads):
        for key,v,w in zip(('rate','mix','entry'),(bank.gr,bank.gm,bank.Q),oracle):
            diff=v-w
            maximum[key]=max(maximum[key],np.max(abs(diff)))
            sqref+=np.sum(w**2)
            sumsq+=np.sum(diff**2)
    rel=(sumsq/sqref)**.5
    assert rel<1.e-10 and max(maximum.values())<1.e-8
    inv=up.inventory()
    assert inv==low.inventory()
    scratch_bytes=2*sum(inv.get(k,0) for k in ('temp','term','b'))+scratch.nbytes
    history_bytes=2*sum(inv.get(k,0) for k in ('hs','es','gbuf'))
    checkpoint_bytes=2*inv.get('checkpoints',0)
    total=2*sum(inv.values())+scratch.nbytes
    fixed=total-history_bytes-checkpoint_bytes
    arrays=2*sum(1 for k in ('hs','es','gbuf') if k in inv and getattr(up,k).shape[0]==T)
    assert up.max_g==low.max_g and up.live_g==low.live_g==0
    return dict(T=T,schedule=kind,coeff_bytes=2*inv['table'],digest=stream_hash.hexdigest(),in_rows=n,out_rows=n,dx_lag=0,
                full_history_arrays=arrays,g_rows_per_bank=up.max_g,g_max_lag=up.max_delay,
                state_rebuilds_per_bank=up.rebuilds,x_reads_per_bank=up.reads,
                fixed_incl_scratch=fixed,scratch=scratch_bytes,history=history_bytes,
                checkpoints=checkpoint_bytes,workspace=total,source=source_bytes,
                external_tapes=sum(x.nbytes for x in tapes),
                joint_rel=rel,**{'max_abs_'+k:v for k,v in maximum.items()})

def main():
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    result=[]
    for clock,dt in CLOCKS.items():
        for T in LENGTHS:
            params,x=generate(T)
            tapes,grads,dx,g=reference(params,x,dt)
            direction=complex_direction(params,tapes,grads,dx,g,dt)
            with (folder/f'{clock}_{T}.bin').open('wb') as f:
                for a in tapes:
                    a.flags.writeable=False
                    a.tofile(f)
            del g
            for method in METHODS:
                row=run(params,tapes,grads,dx,method,dt)
                row['clock']=clock
                row['complex_rel']=direction
                result.append(row)
                print(clock,T,method,row['workspace'],row['joint_rel'],direction,flush=True)
            del tapes,grads,dx
    with (folder/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)

if __name__=='__main__':
    main()
