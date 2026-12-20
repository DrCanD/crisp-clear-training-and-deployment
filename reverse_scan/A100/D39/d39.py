"""D39. Matched eager and CUDA graph execution of one full FP32 update."""
import csv,gc,hashlib,json,math,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SEED,K,WARM,GROUPS=51001,8,3,36
LR,WD,TOL=.0015,.0001,1e-4
SPEC={'shd':(100,128,256,4),'activity':(1600,8,64,2)}
PATHS=[(m,a) for m in ('one','two','fft') for a in ('eager','graph')]

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def now():return datetime.now(timezone.utc).isoformat()

def save(name,data):
    path=OUT/('d39_'+name+('.csv' if isinstance(data,list) else '.json'))
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf8',newline='') as f:
        if isinstance(data,list):
            w=csv.DictWriter(f,list(data[0]))
            w.writeheader()
            w.writerows(data)
        else:json.dump(data,f,indent=2,allow_nan=False)
    tmp.replace(path)

def design(T):
    # Within each six-group Williams square every position and every
    # directed pair of adjacent arms occurs once. Randomize labels and rows.
    rng=np.random.default_rng(SEED+T+K)
    result=[]
    for _ in range(GROUPS//6):
        arms=rng.permutation(6)
        for shift in rng.permutation(6):
            result.append([int(arms[(j+shift)%6]) for j in (0,1,5,2,4,3)])
    positions=Counter((j,a) for row in result for j,a in enumerate(row))
    pairs=Counter((a,b) for row in result for a,b in zip(row,row[1:]))
    require(len(result)==GROUPS and len(positions)==36 and len(pairs)==30 and
            set(positions.values())==set(pairs.values())=={GROUPS//6},'Order imbalance')
    return result

def initialize():
    global torch,core,d35,shared
    import torch,core,d35,shared,kernels
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.is_available(),'CUDA required')
    device=torch.cuda.current_device()
    torch.cuda.set_device(device)
    gpu=torch.cuda.get_device_name(device)
    require('A100' in gpu,'Expected A100')
    probe=torch.ones(1,dtype=torch.float32,device=torch.device('cuda',device))
    probe.mul_(2.)
    torch.cuda.synchronize(device)
    require(probe.item()==2.,'No active CUDA context')
    keys=kernels._init(device)[2]
    require(all(f'{p}{k}' in keys for p in 'fbsth' for k in (1,K)),'Missing CUDA kernels')
    files=sorted(ROOT.glob('*.py'))+[ROOT/'data'/n for n in ('shd.npz','activity1600.npz')]
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    save('setup',dict(started=now(),gpu=gpu,cuda=torch.version.cuda,torch=str(torch.__version__),
         numpy=np.__version__,python=sys.version.split()[0],precision='FP32, TF32 off',
         seed=SEED,mask_seed=SEED+340,K=K,groups=GROUPS,warm=WARM,lr=LR,weight_decay=WD,
         tolerance=TOL,sha256=hashes,spec=SPEC,arms=PATHS,optimizer='fused capturable AdamW',
         reference='core.loss remat C=T, same mask, clipping and optimizer',
         gradient='gradient_rel uses actual clipped gradients. raw_gradient_rel separately checks the uncaptured rule before clipping.',
         check='Independent initial checks and per-update comparisons. delta_rel is diagnostic.',
         clock='One synchronized CUDA event pair per update. Excludes restore, warmup, capture and checks.'))
    print('D39',gpu,'FP32, paired full updates',flush=True)

class Arm:
    def __init__(self,ds,batch,method,mode,ident):
        self.method,self.mode=method,mode
        self.batch=batch
        self.T=SPEC[ds][0]
        self.net=shared.make_model(ds,SEED,K)
        self.par=list(self.net.parameters())
        require(d35.digest(self.par)==ident,'Initial weights differ')
        self.base=[(v,v.detach().clone()) for v in self.net.state_dict().values()]
        self.lr=batch[0].new_tensor(LR)
        self.opt=torch.optim.AdamW(self.par,lr=self.lr,weight_decay=WD,capturable=True,fused=True)
        # Materialize every step counter and moment outside the measurement.
        for p in self.par:p.grad=torch.zeros_like(p)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.moments=[v for state in self.opt.state.values() for v in state.values() if torch.is_tensor(v)]
        self.graph=None
        self.restore()

    def restore(self):
        for dst,src in self.base:dst.copy_(src)
        for v in self.moments:v.zero_()

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        x,y,masks,beta=self.batch
        if self.method=='original':
            loss,z=core.loss(self.net,x,y,'remat',beta,self.T,masks)
        else:
            loss,z=d35.objective(self.net,x,y,masks,beta,self.method,self.T)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.par,1.)
        self.opt.step()
        return loss.detach(),z.detach(),norm.detach()

    def prepare(self):
        # Warm the same function on a non-default stream before capture.
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(WARM):
                self.restore()
                self.update()
            self.opt.zero_grad(set_to_none=True)
            self.restore()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        if self.mode=='graph':
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.stream):
                self.output=self.update()
            torch.cuda.synchronize()

    def run(self):
        if self.graph is None:self.output=self.update()
        else:self.graph.replay()

    def snapshot(self):
        loss,z,norm=self.output
        return (loss.clone(),z.clone(),torch.cat([p.grad.detach().flatten() for p in self.par]),
                torch.cat([p.detach().flatten() for p in self.par]),norm.clone())

def compare(result,ref,initial):
    loss,z,g,p,n=result
    l0,z0,g0,p0,n0=ref
    def rel(a,b):
        return (a.double()-b.double()).norm()/b.double().norm().clamp_min(1.e-30)
    metrics=torch.stack([(loss-l0).abs(),rel(z,z0),rel(g,g0),rel(p,p0),
                         rel(p-initial,p0-initial),loss,n,n0]).tolist()
    require(all(math.isfinite(v) for v in metrics) and max(metrics[:4])<TOL,
            ('Update mismatch or non-finite value',metrics))
    return dict(zip(('loss_abs','logit_rel','gradient_rel','parameter_rel','delta_rel'),metrics[:5]))

def task(ds,times,checks):
    T,B,H,L=SPEC[ds]
    x,y,masks=shared.getbatch(ds,SEED,T)
    require(x.shape[:2]==(B,T) and len(masks)==L and all(m.shape==(B,T,H) for m in masks),
            'Unexpected shape')
    batch=x,y,masks,x.new_tensor(1.)
    net=shared.make_model(ds,SEED,K)
    ident=d35.digest(net.parameters())
    initial=torch.cat([p.detach().flatten() for p in net.parameters()])
    tags=dict(task=ds,T=T,B=B,K=K,H=H,depth=L,C=T,seed=SEED,
              weights_sha=ident,batch_sha=d35.digest([x,y,*masks]))
    _,raw0,_=d35.gradients(net,batch,'original',T)
    raw={}
    for m in ('one','two','fft'):
        _,g,_=d35.gradients(net,batch,m,T)
        raw[m]=d35.rel(g,raw0)
        require(raw[m]<TOL,('Unclipped gradient mismatch',m,raw[m]))
    del net
    reference=Arm(ds,batch,'original','eager',ident)
    reference.run()
    ref=reference.snapshot()
    del reference
    arms=[]
    eager={}
    for method,mode in PATHS:
        arm=Arm(ds,batch,method,mode,ident)
        arm.prepare()
        arm.restore()
        arm.run()
        observed=arm.snapshot()
        if mode=='eager':eager[method]=observed
        diff=compare(observed,ref,initial)
        pair=compare(observed,eager[method],initial)
        checks.append(dict(**tags,method=method,mode=mode,loss=float(observed[0]),
                           grad_norm=float(observed[4]),raw_gradient_rel=raw[method],**diff,
                           **{'mode_'+k:v for k,v in pair.items()}))
        arms.append(arm)
    save('checks',checks)
    print('D39',ds,'six initial equivalence checks passed',flush=True)
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    end.record()
    end.synchronize()
    # Each measured path runs only after three extra prepared-path warmups.
    for _ in range(WARM):
        for arm in arms:
            arm.restore()
            arm.run()
    torch.cuda.synchronize()
    for group,order in enumerate(design(T)):
        for slot,index in enumerate(order):
            arm=arms[index]
            arm.restore()
            torch.cuda.synchronize()
            begin.record()
            arm.run()
            end.record()
            end.synchronize()
            ms=float(begin.elapsed_time(end))
            require(ms>0 and math.isfinite(ms),'Invalid timing')
            observed=arm.snapshot()
            diff=compare(observed,ref,initial)
            pair=compare(observed,eager[arm.method],initial)
            times.append(dict(**tags,method=arm.method,mode=arm.mode,group=group,slot=slot,
                              ms=ms,loss=float(observed[0]),grad_norm=float(observed[4]),**diff,
                              **{'mode_'+k:v for k,v in pair.items()}))
        if (group+1)%6==0:
            save('times',times)
            print('D39',ds,group+1,'/',GROUPS,'groups',flush=True)
    require(tags['batch_sha']==d35.digest([x,y,*masks]),'Inputs changed')

def main():
    OUT.mkdir(exist_ok=True)
    start=time.monotonic()
    times,checks=[],[]
    result=dict(status='partial')
    try:
        initialize()
        for ds in SPEC:
            task(ds,times,checks)
            gc.collect()
            torch.cuda.empty_cache()
        require(len(times)==432 and len(checks)==12,'Wrong row count')
        result['status']='complete'
    except Exception:
        result['error']=traceback.format_exc()
        raise
    finally:
        if times:save('times',times)
        if checks:save('checks',checks)
        result.update(finished=now(),elapsed_s=round(time.monotonic()-start,3),
                      timing_rows=len(times),check_rows=len(checks))
        save('done',result)
        print('D39 FINAL',json.dumps(result),flush=True)

if __name__=='__main__':main()
