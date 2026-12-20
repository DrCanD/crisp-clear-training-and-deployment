from pathlib import Path
import os, platform, sys, numpy as np, time, json, hashlib, shutil, zipfile
import jax, optax
if jax.default_backend()!='tpu':
    raise RuntimeError('TPU required. Stop here and select a real TPU accelerator. No fallback is allowed.')
if jax.process_count()!=1:
    raise RuntimeError('This protocol requires one host. Please use the single-host runtime.')
device=jax.local_devices(backend='tpu')[0]
jax.config.update('jax_default_device',device)
jax.config.update('jax_default_matmul_precision','highest')
probe=jax.jit(lambda x:x+1)(jax.numpy.array([1.0],dtype=jax.numpy.float32))
probe.block_until_ready()
if probe.devices()!={device} or float(probe[0])!=2.0:
    raise RuntimeError('Unexpected probe placement or arithmetic')
KAGGLE=Path('/kaggle/working').exists() and Path('/kaggle/input').exists()
ROOT=Path('/kaggle/working') if KAGGLE else Path(os.environ.get('CRISP_WORK','.')).resolve()
DATA=Path('/kaggle/input') if KAGGLE else Path(os.environ.get('CRISP_NPZ','tpu_data')).resolve()
OUT=ROOT/'paper2_tpu'
OUT.mkdir(exist_ok=True,parents=True)
info=dict(python=platform.python_version(),jax=jax.__version__,optax=optax.__version__,backend=jax.default_backend(),
          devices=[str(d) for d in jax.devices()],device_kind=device.device_kind,selected_device=str(device),
          probe_devices=[str(q)for q in probe.devices()],single_device=True,platform='Kaggle'if KAGGLE else 'TPU VM')
dest=OUT/'environment.json'
if dest.exists()and json.loads(dest.read_text())!=info:
    raise RuntimeError('This directory contains results from another environment. Start with a fresh working directory.')
dest.write_text(json.dumps(info,indent=2));print('VERIFIED TPU',info,flush=True)

# CRISP, unit time step. Inputs x[T,B,H], h0[B,H,K], log rates and mixing [H,K].
# JAX 0.11.x target, no external data needed for the operator check.
import time, json
import numpy as np
import jax
import jax.numpy as j
from jax import lax
jax.config.update("jax_enable_x64",False)
jax.config.update("jax_default_matmul_precision","highest")

def coeff(r):
    w = j.exp(r)
    a, d = j.exp(-w), -j.expm1(-w)/w
    return a, d, -w*a, a-d

def native(h0, x, r, m):
    a, d, _, _ = coeff(r)
    def f(h, u):
        h = a*h + d*u[...,None]
        return h, (h*m).sum(-1)
    return lax.scan(f, h0, x)

def forward(h0,x,r,m):
    return native(h0,x,r,m), (h0,x,r,m)

# Archived CLEAR algebra extended to nonzero starting and final cotangents.
def two_bwd(cache, cot):
    h0,x,r,m = cache
    q,g = cot
    a,d,ar,dr = coeff(r)
    def f(state, pair):
        h,e,gr,gm = state
        xt,gt = pair
        xt,gt = xt[...,None],gt[...,None]
        e = a*e + ar*h + dr*xt
        h = a*h + d*xt
        return (h,e,gr+(e*m*gt).sum(0),gm+(h*gt).sum(0)), None
    p = j.zeros_like(r)
    (_,e,gr,gm),_ = lax.scan(f,(h0,j.zeros_like(h0),p,p),(x,g))
    gr = gr+(e*q).sum(0)
    def rev(adj,gt):
        z = adj + m*gt[...,None]
        return a*z,(d*z).sum(-1)
    gh0,gx = lax.scan(rev,q,g,reverse=True)
    return gh0,gx,gr,gm

def one_bwd(cache, cot):
    h0,x,r,m = cache
    q,g = cot
    a,d,ar,dr = coeff(r)
    def rev(state,pair):
        adj,u,v,gr,gm = state
        xt,gt = pair
        xt,gt = xt[...,None],gt[...,None]
        z,b = adj+m*gt, v+gt
        gr = gr+(xt*(dr*z+d*u)).sum(0)
        gm = gm+(xt*d*b).sum(0)
        return (a*z,a*u+ar*z,a*b,gr,gm),(d*z).sum(-1)
    zero = j.zeros_like(h0)
    p = j.zeros_like(r)
    (gh0,u,v,gr,gm),gx = lax.scan(rev,(q,zero,zero,p,p),(x,g),reverse=True)
    return gh0,gx,gr+(h0*u).sum(0),gm+(h0*v).sum(0)

two = jax.custom_vjp(native)
two.defvjp(forward,two_bwd)
one = jax.custom_vjp(native)
one.defvjp(forward,one_bwd)
ops = {"ad":native, "remat":jax.checkpoint(native), "two":two, "one":one}

def apply(op,h0,x,r,m,C):
    T,B,H = x.shape
    if T % C:
        raise ValueError("Select a block length that divides the sequence length")
    def f(h,xb):
        return op(h,xb,r,m)
    last,y = lax.scan(f,h0,x.reshape(T//C,C,B,H))
    return last,y.reshape(T,B,H)

# Balanced order across four arms. Each arm occupies each slot once per cycle.
def order(i):
    return [(k+i)%4 for k in (0,1,3,2)]

def bench(T,C,H=128,B=4,K=8,seed=42):
    rng = np.random.default_rng(seed)
    def rand(*s):
        return j.asarray(rng.standard_normal(s),dtype=j.float32)
    h0,x,q,g = rand(B,H,K),rand(T,B,H),rand(B,H,K),rand(T,B,H)
    r = j.broadcast_to(j.linspace(np.log(.05),np.log(2.5),K,dtype=j.float32),(H,K))
    m = rand(H,K).at[:,0].set(0.)
    args = (h0,x,r,m,q,g)
    def job(op):
        def loss(h0,x,r,m,q,g):
            end,y = apply(op,h0,x,r,m,C)
            return j.sum(y*g)+j.sum(end*q)
        return jax.jit(jax.value_and_grad(loss,argnums=(0,1,2,3))).lower(*args).compile()
    runs = [job(op) for op in ops.values()]
    refval,ref = jax.block_until_ready(runs[0](*args))
    def rel(u,v):
        p = sum(j.sum((a-b)**2) for a,b in zip(u,v))
        den = sum(j.sum(b*b) for b in v)
        return float(j.sqrt(p/j.maximum(den,1e-30)))
    errors,by_tensor = [],[]
    for run in runs:
        value,grad = jax.block_until_ready(run(*args))
        np.testing.assert_allclose(np.asarray(value),np.asarray(refval),rtol=1e-4,atol=1e-4)
        if any(v.devices()!={device} for v in jax.tree.leaves(grad)):raise RuntimeError("Operator spread across devices")
        errors.append(rel(grad,ref))
        by_tensor.append([rel([a],[b]) for a,b in zip(grad,ref)])
        if not np.isfinite(errors[-1]) or errors[-1] > 1e-4:
            raise ArithmeticError((T,C,errors,by_tensor))
    del grad,ref
    times=[[] for _ in runs]
    for rep in range(16):
        for k in order(rep):
            start=time.perf_counter()
            out=jax.block_until_ready(runs[k](*args))
            elapsed=1e3*(time.perf_counter()-start)
            del out
            if rep>=4:
                times[k].append(elapsed)
    for k,name in enumerate(ops):
        info=runs[k].memory_analysis()
        temp=getattr(info,"temp_size_in_bytes",None)
        row=dict(device=jax.devices()[0].device_kind,jax=jax.__version__,method=name,
                 T=T,C=C,H=H,B=B,K=K,seed=seed,rel=errors[k],
                 errors_h0_x_r_m=by_tensor[k],ms=times[k],
                 median_ms=float(np.median(times[k])),compiler_temp_bytes=temp)
        print("OP",T,C,name,"err",format(errors[k],".3g"),"ms",round(row["median_ms"],4),flush=True)
        with (OUT/"operators.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")

# The block size of 25 matches the small-block diagnostic.
# Keep C=T comparisons as a separate stratum.


if (OUT/"operators.jsonl").exists() and len((OUT/"operators.jsonl").read_text().splitlines())!=36:
    raise RuntimeError("Incomplete operator log present. Keep it and start in a clean working directory.")
if not (OUT/"operators.jsonl").exists():
    bench(17,17,H=7,B=2)
    for T in (100,400,1600,6400):
        for C in (25,T):
            bench(T,C)
            jax.clear_caches()
print("OPERATOR CASES",len((OUT/"operators.jsonl").read_text().splitlines()),flush=True)
assert len((OUT/"operators.jsonl").read_text().splitlines())==36

# Run after the definitions of ops, apply and order above. Requires optax.
# NPZs contain train_x, train_y, valid_x, valid_y, with train_x in [N,T,D].
# No test labels are used. Select a new output folder per device/run.
from pathlib import Path
import hashlib, optax

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()

config={
 "shd":(4,256,128,24,25,85.,20,"3e3bfedce766582eedd8c5685e5ed9ba3c978128115210f6576b4737f3ef2432"),
 "dvs":(2,256,128,36,4,60.,11,"df06d391205461878b7181cd2bc07464447ce10ddda940dec7ca4e6e4dc0d276"),
 "ssc":(4,256,128,24,25,50.,35,None)
}

def train_compare(ds,path,folder,seeds=(51001,51002,51003,51004,51005)):
    L,H,B,E,C,target,nclass,expected=config[ds]
    path,folder=Path(path),Path(folder)
    checksum=digest(path)
    if expected and checksum!=expected:
        print("Repacked archive. Verifying all four array hashes against the original development split.")
    with np.load(path,allow_pickle=False) as data:
        X,Y,V,Z=(data[k] for k in ("train_x","train_y","valid_x","valid_y"))
    expected_arrays={"shd":{"train_x":"1d23c670646b1481827e69e894abf38d5b3f1e04facb68764a4ae64780773983","train_y":"e0a178b345605ad6c8840289291405ce45ad98fd1bee1e2b7397f85c6d6e3e57","valid_x":"8caa10021ab328117b8f336b133fd23b0fcac63917382518f9d4b591d371b3d1","valid_y":"89d54c5e3d86258e628daefc0e67217076a4baa551878a7a8c7507abf00ef632"},"dvs":{"train_x":"e0e1bbef622e02fad8c4bad3beaeb9cd6872a919eb574ede4234b6a5d001036f","train_y":"ca69ca0b95ffab11314472d78ea071e4428eaedd789af9adf26332948fe59986","valid_x":"b0547fa07321a32653e59076e8de08d85bfd8a97e433f088baddf72b78bc14ac","valid_y":"7abb94b76ef2a4a299df79b13b5349506e46ff9966995da525d097cd6fdf8abd"},"ssc":{"train_x":"69a3fdef6e081039c202882181571dcbf3ebb925727a5c746e483d5168abb980","train_y":"03c9de2761e3f981c6dd23649f9e4a0841b347e0e9d4f91e701da2910646d469","valid_x":"6b20051c151f701fbb3b44ba0c9736e87c17bfb1da511f4e1cb73b610510f929","valid_y":"7472b6fcd8441417fd5655e30291c53684dd9bb4ab2defc1060901642f13d72e"}}
    for k,arr in zip(('train_x','train_y','valid_x','valid_y'),(X,Y,V,Z)):
        v=np.ascontiguousarray(arr if k.endswith('_x') else arr.astype('<i8',copy=False))
        if hashlib.sha256(memoryview(v).cast('B')).hexdigest()!=expected_arrays[ds][k]:
            raise ValueError((ds,k,'array differs from the CUDA development split'))
    n,T,D=X.shape
    assert V.shape[1:]==(T,D) and T%C==0 and len(V)==len(Z) and len(X)==len(Y)
    assert Y.ndim==Z.ndim==1 and min(Y.min(),Z.min())>=0
    assert Y.max()+1==nclass and Z.max()<nclass
    if ds=="ssc":
        assert (len(X),len(V),T,D)==(75466,9981,100,700)
    steps=(n+B-1)//B
    tx=optax.chain(optax.clip_by_global_norm(1.),
        optax.adamw(optax.cosine_decay_schedule(.0015,E*steps,alpha=.05),weight_decay=.0001))
    folder.mkdir(parents=True,exist_ok=True)
    def model(p,x,beta,op,key=None,stats=None):
        z=x.astype(j.float32).swapaxes(0,1)
        saved=[]
        rate=0.
        for i,(W,b,r,m,theta,ga,offset) in enumerate(p):
            h0=j.zeros((z.shape[1],*r.shape),dtype=z.dtype)
            _,v=apply(op,h0,z@W+b,r,m,C)
            if i==L:
                return v.mean(0),rate,saved
            mu,var=(v.mean((0,1)),v.var((0,1))) if stats is None else stats[i]
            saved.append((mu,var))
            z=jax.nn.sigmoid(beta*(ga*(v-mu)*lax.rsqrt(var+1e-5)+offset-theta))
            rate=rate+z.mean()/L
            if key is not None:
                z=z*jax.random.bernoulli(jax.random.fold_in(key,i),.8,z.shape)/.8
    def build(op):
        def loss(p,x,y,beta,key):
            logits,rate,_=model(p,x,beta,op,key)
            return optax.softmax_cross_entropy_with_integer_labels(logits,y).mean()+.02*(rate-.1)**2
        @jax.jit
        def step(state,x,y,beta,key):
            p,o=state
            val,g=jax.value_and_grad(loss)(p,x,y,beta,key)
            updates,o=tx.update(g,o,p)
            return (optax.apply_updates(p,updates),o),val
        return step,jax.jit(jax.value_and_grad(loss))
    methods=list(ops)
    jobs=[build(ops[m]) for m in methods]
    @jax.jit
    def calibrate(p,x,beta):
        return model(p,x,beta,native)[2]
    @jax.jit
    def predict(p,x,beta,stats):
        return model(p,x,beta,native,stats=stats)[0].argmax(-1)
    def batch(ids):
        return j.asarray(X[ids],dtype=j.float32),j.asarray(Y[ids],dtype=j.int32)
    def grad_diff(g,g0):
        pairs=list(zip(jax.tree.leaves(g),jax.tree.leaves(g0)))
        num=sum(j.sum((a-b)**2) for a,b in pairs)
        den=sum(j.sum(b**2) for _,b in pairs)
        return float(j.sqrt(num/j.maximum(den,1e-30)))
    for si,seed in enumerate(seeds):
        prior=folder/(ds+"_"+str(seed)+".jsonl")
        if prior.exists():
            records=[json.loads(line) for line in prior.read_text().splitlines()]
            if records and records[-1].get("status")=="complete" and records[0].get("sha256")==checksum:
                print("Already completed",prior);continue
            raise FileExistsError(f"Keep incomplete log {prior} and choose a fresh output directory")
        rng=np.random.default_rng(seed)
        def layer(di,h,k):
            W=j.asarray(rng.normal(size=(di,h))/np.sqrt(di),dtype=j.float32)
            r=j.asarray(np.linspace(np.log(.05),np.log(2.5),k)[None,:]+rng.normal(0,.01,(h,k)),dtype=j.float32)
            m=j.asarray(rng.normal(size=(h,k))/np.sqrt(k),dtype=j.float32)
            return W,j.zeros(h),r,m,j.zeros(h),j.ones(h),j.zeros(h)
        p0=[layer(D if i==0 else H,H,8) for i in range(L)]+[layer(H,nclass,1)]
        states=[(p0,tx.init(p0)) for _ in methods]
        cal=j.asarray(X[rng.permutation(n)[:min(512,n)]],dtype=j.float32)
        x,y=batch(np.arange(B))
        beta=j.float32(1.)
        key=jax.random.PRNGKey(seed)
        # Unclipped gradients at identical initial weights, including both schedule endpoints.
        checks=[]
        for slope in (1.,5.):
            raw=[jax.block_until_ready(vg(p0,x,y,j.float32(slope),key)) for _,vg in jobs]
            if any(v.devices()!={device}for v in jax.tree.leaves(raw)):raise RuntimeError("Network spread across devices")
            err=[grad_diff(g,raw[0][1]) for _,g in raw]
            np.testing.assert_allclose([float(v) for v,_ in raw],float(raw[0][0]),rtol=1e-4,atol=1e-5)
            if not np.isfinite(err).all() or max(err)>1e-4:
                raise ArithmeticError((ds,seed,slope,err))
            checks.append(err)
            del raw
        # Warm-up results are discarded. The first update and deltas are checked separately.
        warm=[jax.block_until_ready(fn(states[k],x,y,beta,key))[0][0] for k,(fn,_) in enumerate(jobs)]
        deltas=[jax.tree.map(lambda u,v:u-v,w,p0) for w in warm]
        delta_rel=[grad_diff(z,deltas[0]) for z in deltas]
        weight_rel=[grad_diff(z,warm[0]) for z in warm]
        if not np.isfinite(delta_rel+weight_rel).all():raise ArithmeticError("Nonfinite initial update")
        del deltas,warm
        stats=calibrate(p0,cal,beta)
        jax.block_until_ready(predict(p0,x,beta,stats))
        cumulative=np.zeros(4)
        streak=[0]*4
        hits=[None]*4
        filename=folder/(ds+"_"+str(seed)+".jsonl")
        with filename.open("x",encoding="utf-8") as log:
            def record(data):
                log.write(json.dumps(data,allow_nan=False)+"\n")
                log.flush()
            record(dict(task=ds,seed=seed,sha256=checksum,steps=steps,B=B,C=C,T=T,L=L,H=H,
                        device=jax.devices()[0].device_kind,jax=jax.__version__,optax=optax.__version__,
                        methods=methods,errors_beta_1_5=checks,target=target,adam_delta_rel=delta_rel,adam_weights_rel=weight_rel))
            for ep in range(E):
                beta=j.float32(1+4*min(ep/7,1))
                ids=np.resize(rng.permutation(n),steps*B).reshape(steps,B)
                keys=jax.random.split(jax.random.fold_in(key,ep+1),steps)
                elapsed=np.zeros(4)
                losses=np.zeros(4)
                for t,inds in enumerate(ids):
                    x,y=batch(inds)
                    key_t=keys[t]
                    jax.block_until_ready((x,y,beta,key_t))
                    for k in order(si+ep*steps+t):
                        start=time.perf_counter()
                        states[k],loss=jax.block_until_ready(jobs[k][0](states[k],x,y,beta,key_t))
                        elapsed[k]+=time.perf_counter()-start
                        losses[k]+=float(loss)
                cumulative+=elapsed
                if ep==0 or (ep+1)%4==0:print("EPOCH",ds,seed,ep+1,"TPU seconds",cumulative.round(3).tolist(),flush=True)
                for k in order(si+ep):
                    p=states[k][0]
                    stats=calibrate(p,cal,beta)
                    pred=[]
                    for start in range(0,len(V),B):
                        part=V[start:start+B]
                        vb=np.zeros((B,T,D),np.float32)
                        vb[:len(part)]=part
                        pred.extend(np.asarray(predict(p,j.asarray(vb),beta,stats))[:len(part)].tolist())
                    acc=float(100*np.mean(np.asarray(pred)==Z))
                    streak[k]=streak[k]+1 if acc>=target else 0
                    if hits[k] is None and streak[k]>=3:
                        hits[k]=float(cumulative[k])
                    record(dict(epoch=ep+1,method=methods[k],loss=float(losses[k]/steps),
                                correct=int(np.sum(np.asarray(pred)==Z)),nvalid=len(Z),val_pct=acc,train_s=float(elapsed[k]),cum_s=float(cumulative[k]),
                                three_s=hits[k],last_three=bool(streak[k]>=3)))
                if ep==E-1:
                    print("FINAL",ds,seed,"training secs",np.round(cumulative,3).tolist(),flush=True)
            record(dict(status="complete",method_order=methods,first_three_s=hits))
        print("COMPLETE",ds,seed,hits,flush=True)



EXPECTED_FILES={'dvs': {'bytes': 1978625, 'sha256': 'df06d391205461878b7181cd2bc07464447ce10ddda940dec7ca4e6e4dc0d276'}, 'shd': {'bytes': 29367732, 'sha256': '3e3bfedce766582eedd8c5685e5ed9ba3c978128115210f6576b4737f3ef2432'}, 'ssc': {'bytes': 352349175, 'sha256': 'b05497384cdccc83629e6976a0ada9f63c44b5deea7cb553c2d98718ea2bb25a'}}

def ready(ds):
    name=f'crisp_{ds}_dev.npz'
    found=list(DATA.rglob(name))
    if len(found)!=1:raise FileNotFoundError(f'Expected exactly one {name} below {DATA}. Found {len(found)}.')
    f=found[0]
    if not zipfile.is_zipfile(f):raise ValueError(name+' is not an NPZ')
    if digest(f)!=EXPECTED_FILES[ds]['sha256']:raise ValueError(name+' file hash mismatch')
    print('READY',ds,f.stat().st_size,flush=True)
    return f
def archive(label):
    target=ROOT/('Paper2_TPU_'+label+'.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as f:
        for p in sorted(OUT.rglob('*')):
            if p.is_file()and p.suffix in ('.json','.jsonl','.csv'):f.write(p,p.relative_to(OUT).as_posix())
    print('SAVED',target.name,target.stat().st_size,digest(target),flush=True)
    return target
def fit_task(ds):
    train_compare(ds,ready(ds),OUT/ds)
    jax.clear_caches()
    archive(ds+'_complete')
    print('FINISHED TASK',ds,flush=True)
for name in ('dvs','shd','ssc'):ready(name)


fit_task("dvs")

fit_task("shd")

fit_task("ssc")

import csv
summary=[]
for ds in ('shd','ssc','dvs'):
    for seed in range(51001,51006):
        rows=[json.loads(s) for s in (OUT/ds/f"{ds}_{seed}.jsonl").read_text().splitlines()]
        assert rows[-1]["status"]=="complete"
        for name in rows[0]["methods"]:
            z=[r for r in rows[1:-1] if r["method"]==name]
            assert [r["epoch"] for r in z]==list(range(1,config[ds][3]+1))
            summary.append(dict(task=ds,seed=seed,method=name,hit_s=z[-1]["three_s"],
                                final3=z[-1]["last_three"],final_pct=z[-1]["val_pct"],train_s=z[-1]["cum_s"]))
assert len(summary)==60
with (OUT/"tpu_runs.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,list(summary[0]));w.writeheader();w.writerows(summary)
print(OUT/"tpu_runs.csv")
import shutil, hashlib
for ds in ('dvs','shd','ssc'):
 for m in ('ad','remat','two','one'):
  rows=[z for z in summary if z["task"]==ds and z['method']==m]
  hits=[z['hit_s'] for z in rows if z['hit_s'] is not None]
  print("RESULT",ds,m,len(hits),np.round(np.mean([z['final_pct'] for z in rows]),4),np.round(np.median(hits),5) if hits else None)
p=archive('Results')
print('TPU_ARCHIVE',p.name,p.stat().st_size,digest(p))
