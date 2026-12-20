"""Filter-count ablation on SHD with a fixed one-scan update and paired arms."""
import os, time, json, gc, math, hashlib
import torch, numpy as np
import core, train
from shared import make_model, OUT, DATA
from core import write, csvout, sync, rel
from train import event, balanced, digest

KS=(1,2,4,8)
GRID=KS+(16,)
B,H,C,T,L,E=128,256,25,100,4,24
SEEDS=(51001,51002,51003,51004,51005)

def new_arm(k,seed,x,y,beta,lr,mm):
    original=train.model
    try:
        train.model=lambda ds,s,m:make_model(ds,s,k)
        return train.Arm('shd',seed,'one',x,y,beta,lr,mm,C)
    finally:
        train.model=original

def verify():
    checks=[]
    for k in GRID:
        torch.manual_seed(26120+k)
        tensors=[torch.randn(4,103,12,device='cuda'),torch.linspace(-3.,0.95,k,device='cuda').repeat(12,1),torch.randn(12,k,device='cuda'),torch.randn(4,12,k,device='cuda')]
        tensors[2][0,0]=0.
        g=torch.randn_like(tensors[0]);q=torch.randn_like(tensors[3])
        for method in ['ref','one']:
            x,r,m,h=[t.detach().requires_grad_() for t in tensors]
            z,last=core.op(x,r,m,method,C,h)
            loss=(z*g).sum()+(q*last).sum()
            grad=torch.autograd.grad(loss,(x,r,m,h))
            if method=='ref':
                z0=z.detach();g0=grad
            else:
                err=dict(output=rel(z,z0),gradient=rel(grad,g0),
                         **dict(zip(['dx','dr','dm','dh0'],[rel(a,b) for a,b in zip(grad,g0)])))
                checks.append(dict(K=k,**err))
                csvout(OUT/'d36_checks.csv',checks)
                assert all(np.isfinite(v) and v<1e-4 for v in err.values()),(k,err)
    print('D36',len(checks),'linked-block checks passed',flush=True)

def bench(z):
    """Short balanced SHD sweep, 1..16. These runs supply no accuracy endpoint."""
    x=z['train_x'][:B].float();y=z['train_y'][:B].clone()
    seed=SEEDS[0]
    mm=[x.new_empty(B,T,H) for _ in range(L)]
    core.masks_(mm,torch.Generator(device='cuda').manual_seed(seed+340))
    beta=x.new_tensor(1.);lr=x.new_tensor(.0015)
    models=[new_arm(k,seed,x,y,beta,lr,mm) for k in GRID]
    times=[]; ev=[event() for _ in range(6)]
    for e in ev:e.record()
    sync()
    for i in range(20):
        order=balanced(i,len(GRID))
        if (i//len(GRID))%2:order=order[::-1]
        ev[0].record()
        for j,index in enumerate(order):
            for _ in range(3):models[index].graph.replay()
            ev[j+1].record()
        sync()
        for j,index in enumerate(order):
            a=models[index]
            assert math.isfinite(float(a.l)+float(a.g))
            times.append(dict(K=GRID[index],group=i+1,slot=j+1,phase='warmup' if i<10 else 'evaluation',
                              update_ms=ev[j].elapsed_time(ev[j+1])/3,extra_MiB=a.extra,parameters=a.len))
    csvout(OUT/'d36_sweep.csv',times)
    assert all(sum(row['K']==k and row['slot']==i and row['phase']=='evaluation' for row in times)==2 for k in GRID for i in range(1,6))
    print('D36 balanced fixed-batch cost sweep',GRID,'done',flush=True)

def fit(z,seed):
    tx,ty,v,t=[z[k] for k in ['train_x','train_y','valid_x','valid_y']]
    n=len(tx);steps=math.ceil(n/B)
    ordergen=torch.Generator().manual_seed(seed+182)
    gen=torch.Generator(device='cuda').manual_seed(seed+340)
    ci=torch.randperm(n,generator=torch.Generator().manual_seed(seed+7))[:512]
    cal=tx[ci].float()
    x=tx[:B].float().clone();y=ty[:B].clone()
    masks=[x.new_empty(B,T,H) for _ in range(L)]
    core.masks_(masks,gen)
    beta=x.new_tensor(1.);lr=x.new_tensor(.0015)
    arms=[new_arm(k,seed,x,y,beta,lr,masks) for k in KS]
    assert digest(arms[-1].n)==digest(core.model('shd',seed,'one'))
    shared=[{q:p for q,p in a.n.state_dict().items() if '.dend.' not in q} for a in arms]
    assert all(all(torch.equal(sd[q],p) for q,p in shared[0].items()) for sd in shared[1:])
    events=[[event() for _ in range(len(KS)+1)] for _ in range(steps)]
    for row in events:
        for e in row:e.record()
    sync()
    history=[];timings=[];predictions={}
    start=time.perf_counter()
    for ep in range(E):
        order=torch.randperm(n,generator=ordergen)
        order=torch.cat([order,order[:steps*B-n]]).reshape(steps,B).cuda()
        bt=1.+4.*min(ep/7.,1.)
        beta.fill_(bt)
        seq=[]
        for j,idx in enumerate(order):
            lr.fill_(.0015*(.05+.95*.5*(1+math.cos(math.pi*(ep*steps+j)/(E*steps)))))
            x.copy_(tx[idx]);y.copy_(ty[idx]);core.masks_(masks,gen)
            row=events[j]
            slots=balanced(seed+ep*steps+j,len(KS))
            seq.append(slots)
            row[0].record()
            for slot,i in enumerate(slots):
                arms[i].graph.replay();row[slot+1].record()
        sync()
        tm=np.zeros(len(KS))
        for j,(slots,row) in enumerate(zip(seq,events)):
            for slot,i in enumerate(slots):
                ms=row[slot].elapsed_time(row[slot+1]);tm[i]+=ms
                timings.append(dict(seed=seed,epoch=ep+1,step=j+1,slot=slot+1,K=KS[i],ms=ms))
        accs={}
        for i in balanced(seed+ep,len(KS)):
            a=arms[i]
            assert math.isfinite(float(a.l)+float(a.g))
            correct,pred=a.evaluate(cal,v,t,bt)
            acc=100*int(correct)/len(t)
            accs[KS[i]]=round(acc,2)
            predictions[f'valid_k{KS[i]}_e{ep+1}']=pred.byte().cpu().numpy()
            a.train_s+=tm[i]*.001
            a.streak=a.streak+1 if acc>=85 else 0
            if a.first is None and a.streak>=3:
                a.first=ep+1;a.when=a.train_s
            history.append(dict(seed=seed,K=KS[i],epoch=ep+1,beta=bt,valid_pct=acc,valid_n=len(t),
                last_loss=float(a.l),last_gradient_norm=float(a.g),epoch_ms=tm[i],update_ms=tm[i]/steps,
                cumulative_update_s=a.train_s,epoch85=a.first))
        if ep==0 or (ep+1)%4==0:
            csvout(OUT/f'd36_epochs_{seed}.csv',history)
            print('D36',seed,'epoch',ep+1,'/',E,'val',dict(sorted(accs.items())),round(time.perf_counter()-start,1),'s',flush=True)
    csvout(OUT/f'd36_timings_{seed}.csv',timings)
    assert all(sum(r['K']==k and r['slot']==s for r in timings)==steps*E//4 for k in KS for s in range(1,5))
    # Persist all pre-specified final epochs before inspecting any test outcome.
    for k,a in zip(KS,arms):
        assert all(bool(p.isfinite().all()) for p in a.n.parameters())
        torch.save({n:w.detach().cpu() for n,w in a.n.state_dict().items()},OUT/f'd36_K{k}_{seed}.pt')
    with np.load(DATA/'shd.npz') as npz:
        test_x=torch.from_numpy(npz['test_x']);test_y=torch.from_numpy(npz['test_y']).long().cuda()
        strict=torch.from_numpy(npz['strict']).bool().cuda()
    assert int(strict.sum())==1840 and len(test_y)==2264
    rows=[]
    for k,a in zip(KS,arms):
        right,pred=a.evaluate(cal,test_x,test_y,5.)
        st=int((pred[strict]==test_y[strict]).sum())
        predictions[f'test_k{k}']=pred.byte().cpu().numpy()
        rows.append(dict(seed=seed,K=k,parameters=a.len,extra_MiB=a.extra,total_update_s=a.train_s,
            update_ms=1000*a.train_s/(steps*E),epoch85=a.first,seconds85=getattr(a,'when',None),
            valid_pct=accs[k],test_n=len(test_y),correct=int(right),test_pct=100*int(right)/len(test_y),
            strict_n=int(strict.sum()),strict_correct=st,strict_pct=100*st/int(strict.sum()),
            initial_digest=a.ini,final_digest=digest(a.n),model_sha256=core.shaf(OUT/f'd36_K{k}_{seed}.pt')))
    np.savez_compressed(OUT/f'd36_preds_{seed}.npz',**predictions)
    csvout(OUT/f'd36_seed_{seed}.csv',rows)
    write(OUT/f'd36_seed_{seed}.json',rows)
    print('D36 seed complete',seed,[(r['K'],round(r['test_pct'],2),round(r['strict_pct'],2)) for r in rows],flush=True)
    return rows

def main():
    assert torch.cuda.is_available()
    print('D36 start',torch.cuda.get_device_name(),flush=True)
    meta=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
              seeds=SEEDS,K=KS,extra_timing_only=[16],epochs=E,B=B,T=T,H=H,C=C,L=L)
    write(OUT/'d36_setup.json',meta)
    verify()
    with np.load(DATA/'shd.npz') as a:
        z={key:torch.from_numpy(a[key]).cuda() for key in ['train_x','train_y','valid_x','valid_y']}
        for key in ('train_y','valid_y'):z[key]=z[key].long()
    assert len(z['train_y'])==7340 and len(z['valid_y'])==816
    bench(z);gc.collect();torch.cuda.empty_cache()
    rows=[]
    for seed in SEEDS:
        f=OUT/f'd36_seed_{seed}.json'
        if f.exists(): part=json.loads(f.read_text())
        else:part=fit(z,seed)
        rows.extend(part)
        csvout(OUT/'d36_runs.csv',rows)
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==20 and len({(r['seed'],r['K']) for r in rows})==20
    summary=[]
    for k in KS:
        a=[r for r in rows if r['K']==k]
        r=dict(K=k,n=len(a),parameters=a[0]['parameters'])
        for field in ('test_pct','strict_pct','update_ms','extra_MiB'):
            vals=[q[field] for q in a]
            r[field+'_mean']=np.mean(vals).item();r[field+'_sd']=np.std(vals,ddof=1).item();r[field+'_median']=np.median(vals).item()
        summary.append(r)
    csvout(OUT/'d36_summary.csv',summary)
    write(OUT/'d36_done.json',dict(meta,complete=True,runs=20,summary=summary))
    print('D36 complete, K, test, strict, median ms',[(r['K'],round(r['test_pct_mean'],2),round(r['strict_pct_mean'],2),round(r['update_ms_median'],3)) for r in summary],flush=True)
if __name__=='__main__':main()
