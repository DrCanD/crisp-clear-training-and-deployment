"""D35. Exact causal convolution controls for CRISP training updates.

All timings use complete training updates on the same fixed development batch.
They exclude data transfers, mask generation and graph setup. These timings do
not measure learning or epochs. The recurrent controls have a single full-block
comparison and a separately calibrated choice of block. The convolution cases
use zero initial states and no terminal-state loss, like the training task.
"""
import gc
import hashlib
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

SEED = 51001
TOL = 1.e-4
MIB = 2**20
CASES = [('shd',100,8),('ssc',100,8)] + [
    ('activity',t,8) for t in (100,400,1600)
] + [('activity',1600,k) for k in (1,2,4,16)]
METHODS = ('remat','two','one','conv1d','fft')


def convolution(x, r, m, how):
    # x: B,T,H. No B x T x H x K state history. Learnable kernel and its
    # autograd path are rebuilt in each update. No cached spectra or kernels.
    T, H = x.shape[1:]
    rate = r.exp()
    gain = -torch.expm1(-rate) / rate
    lag = torch.arange(T, device=x.device, dtype=x.dtype)
    kernel = ((gain*m)[...,None] * torch.exp(-rate[...,None]*lag)).sum(1)
    signal = x.transpose(1,2).contiguous()
    if how == 'conv1d':
        # Grouped conv1d API, library-selected implementation. Left pad only.
        result = F.conv1d(F.pad(signal,(T-1,0)),kernel.flip(-1)[:,None,:],groups=H)
    elif how == 'fft':
        # 2*T >= 2*T-1 for linear, non-circular convolution.
        X = torch.fft.rfft(signal, n=2*T)
        G = torch.fft.rfft(kernel, n=2*T)
        result = torch.fft.irfft(X * G, n=2*T)[...,:T]
    else:
        raise ValueError(how)
    return result.transpose(1,2).contiguous()


def reference(x,r,m):
    # Independent small FP64 recurrence with native autograd.
    rate = r.exp()
    a, d = torch.exp(-rate), -torch.expm1(-rate)/rate
    state = x.new_zeros(len(x),*r.shape)
    out = []
    for item in x.unbind(1):
        state = a*state + d*item[...,None]
        out.append((state*m).sum(-1))
    return torch.stack(out,1)


def rel(value,ref):
    a,b = value.detach().cpu().double(),ref.detach().cpu().double()
    return ((a-b).norm()/b.norm().clamp_min(1.e-30)).item()


def operator_checks(T, K, device):
    gen = torch.Generator().manual_seed(SEED+T+K)
    def normal(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=gen)
    x,g = normal(2,T,5),normal(2,T,5)
    raw = torch.linspace(math.log(.05),math.log(2.5),K,dtype=torch.float64)
    r,m = raw[None]+.01*normal(5,K),normal(5,K)
    m[0,0] = 0
    args = [z.requires_grad_() for z in (x,r,m)]
    z = reference(*args)
    refs = (z.detach(),*torch.autograd.grad(z,args,g))
    dtype = torch.float32 if device == 'cuda' else torch.float64
    args = [v.detach().to(device=device,dtype=dtype).requires_grad_() for v in args]
    rows = []
    for method in METHODS if device == 'cuda' else ('conv1d','fft'):
        if method in ('conv1d','fft'):
            z = convolution(*args,method)
        else:
            import core
            z = core.op(*args,method,T)[0]
        got = (z.detach(),*torch.autograd.grad(z,args,g.to(z)))
        errors = {key:rel(a,b) for key,a,b in zip(('output','dx','dr','dm'),got,refs)}
        if not all(e < (TOL if device=='cuda' else 1.e-9) for e in errors.values()):
            raise ArithmeticError((T,K,method,errors))
        rows.append(dict(T=T,K=K,method=method,**errors))
    return rows


def objective(net,x,y,mm,beta,method,C):
    # Same projections, batch x time normalization, dropout and regularizer as
    # core.loss. Only the operation for the hidden and output filters changes.
    import core
    def apply(v,bank):
        if method in ('conv1d','fft'):
            return convolution(v,bank.raw_lam,bank.mix,method)
        return core.op(v,bank.raw_lam,bank.mix,method,C)[0]
    rates=[]
    for layer,mask in zip(net.layers,mm):
        v = apply(layer.proj(x),layer.dend)
        bn = layer.norm
        v0 = F.batch_norm(v.flatten(0,1),None,None,bn.weight,bn.bias,True,0.,bn.eps)
        p = torch.sigmoid(beta*(v0.view_as(v)-layer.theta))
        rates.append(p.mean())
        x = p*mask
    logits = apply(net.readout(x),net.ro).mean(1)
    return F.cross_entropy(logits,y)+.02*(torch.stack(rates).mean()-.1).square(),logits


def digest(seq):
    h = hashlib.sha256()
    for x in seq:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gradients(net, batch, how, C):
    x,y,mm,beta = batch
    net.zero_grad(set_to_none=True)
    if how=='original':
        import core
        loss,z = core.loss(net,x,y,'remat',beta,C,mm)
    else:
        loss,z = objective(net,x,y,mm,beta,how,C)
    loss.backward()
    v = torch.cat([p.grad.detach().flatten().cpu() for p in net.parameters()])
    net.zero_grad(set_to_none=True)
    return z.detach().cpu(),v,loss.item()


def stepper(ds,K,batch,how,C,ref_data):
    """Build an independent, replayable optimizer, profiling its incremental
    tensor peak including the net, warm state and capture transients. Each
    replay receives its own graph pool. The input + mask cost is added once."""
    from shared import make_model
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    x,y,mm,beta = batch
    net = make_model(ds=ds,seed=SEED,k=K)
    fingerprint,z0,g0,l0 = ref_data
    assert digest(net.parameters()) == fingerprint
    z,g,loss = gradients(net,batch,how,C)
    ze,ge = rel(z,z0),rel(g,g0)
    if not(ze < TOL and ge < TOL and abs(loss-l0)<TOL):
        raise ArithmeticError((ds,K,how,C,ze,ge,loss,l0))
    start = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    lr = x.new_tensor(.0015)
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001,
                            capturable=True,fused=True)
    def step():
        opt.zero_grad(set_to_none=True)
        v,_ = objective(net,x,y,mm,beta,how,C)
        v.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return v.detach(),norm.detach()
    def restore():
        net.load_state_dict(start)
        for state in opt.state.values():
            for v in state.values():
                if torch.is_tensor(v):
                    v.zero_()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        step()
        torch.cuda.synchronize()
        eager = torch.cuda.max_memory_allocated()-initial
        opt.zero_grad(set_to_none=True)
        restore()
        torch.cuda.synchronize()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.graph(graph,stream=s):
        l,norm = step()
    torch.cuda.synchronize()
    capture = torch.cuda.max_memory_allocated()-initial
    restore()
    graph.replay()
    torch.cuda.synchronize()
    if not(abs(l.item()-l0)<TOL and math.isfinite(norm.item())):
        raise ArithmeticError(('graph',ds,K,how,C,l.item(),l0))
    restore()
    common = sum(v.numel()*v.element_size() for v in (x,y,beta,*mm))
    row = dict(method=how,C=C,gradient_rel=ge,logit_rel=ze,loss=loss,
               input_MiB=common/MIB,eager_MiB=(eager+common)/MIB,
               capture_MiB=(capture+common)/MIB,
               peak_MiB=(max(eager,capture)+common)/MIB)
    return row,graph,restore,l,norm,s


def measure(ds,T,K):
    from shared import make_model,getbatch
    gc.collect()
    torch.cuda.empty_cache()
    x,y,mm = getbatch(ds,T=T) if ds=='activity' else getbatch(ds)
    B,nt,dim = x.shape
    H = mm[0].shape[-1]
    assert nt==T and len(mm)==(2 if ds=='activity' else 4)
    batch = x,y,mm,x.new_tensor(1.)
    net = make_model(ds=ds,seed=SEED,k=K)
    ident = digest(net.parameters())
    ref = (ident,*gradients(net,batch,'original',T))
    meta = dict(task=ds,T=T,K=K,B=B,H=H,depth=len(mm),seed=SEED,
                nparam=sum(v.numel() for v in net.parameters()),
                weights_sha=ident,batch_sha=digest([x,y,*mm]))
    del net
    # Calibration and evaluation are separate. Each control has a full-block
    # run as well. Both convolutions always process the complete sequence.
    grid = {100:(10,25,100),400:(25,100,400),1600:(100,400,1600)}[T]
    paths = [(method,c) for method in METHODS
             for c in (grid if method in METHODS[:3] else (T,))]
    rng = np.random.default_rng(SEED+T+K)
    rng.shuffle(paths)
    arms = [stepper(ds,K,batch,m,c,ref) for m,c in paths]
    count = len(arms)
    raw = []
    def timed(order,stage,i,reps):
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(count+1)]
        for e in evs:
            e.record()
        evs[0].record()
        for slot,j in enumerate(order):
            for _ in range(reps):
                arms[j][1].replay()
            evs[slot+1].record()
        evs[-1].synchronize()
        for slot,j in enumerate(order):
            ms = evs[slot].elapsed_time(evs[slot+1])/reps
            assert ms > 0 and math.isfinite(ms)
            raw.append(dict(task=ds,T=T,K=K,method=paths[j][0],C=paths[j][1],
                            stage=stage,group=i,slot=slot,reps=reps,ms=ms))
    def value(j,stage):
        return float(np.median([r['ms'] for r in raw
                     if r['stage']==stage and (r['method'],r['C'])==paths[j]]))
    for i in range(3):
        timed(rng.permutation(count),'warm',i,1)
    for i in range(5):
        timed(rng.permutation(count),'calibration',i,1)
    cal = [value(j,'calibration') for j in range(count)]
    best = {m:min((j for j,(method,c) in enumerate(paths) if m==method),
                  key=lambda j:cal[j]) for m in METHODS}
    reps = 1 if max(cal)>25 else 3
    for a in arms:
        a[2]()
    torch.cuda.synchronize()
    # Balanced Williams rotations and their reversals. Each implementation
    # occupies each slot twice. Every row is a timing group, not a new seed.
    order0 = [0]+[j for i in range(1,(count+1)//2) for j in (i,count-i)]
    assert len(order0) == count
    for i in range(2*count):
        order = [(j+i)%count for j in order0]
        timed(order if i<count else order[::-1],'eval',i,reps)
    rows = []
    for j,(m,c) in enumerate(paths):
        row,graph,restore,l,norm,s = arms[j]
        assert math.isfinite(float(l)+float(norm))
        rows.append(dict(**meta,**row,full_block=int(T==c),chosen=int(best[m]==j),
                         cal_ms=cal[j],eval_ms=value(j,'eval'),
                         groups=2*count,reps=reps))
    return rows,raw


def cpu_check():
    torch.set_num_threads(1)
    rows = []
    for t,k in ((1,1),(17,2),(100,8),(400,4),(1600,16)):
        rows.extend(operator_checks(t,k,'cpu'))
    print('D35 FP64 CPU',len(rows),'tests, max relative error',
          max(v for r in rows for k,v in r.items() if k in ('output','dx','dr','dm')))


def main():
    from shared import OUT
    import core
    started=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    meta = dict(cases=CASES,methods=METHODS,seed=SEED,tolerance=TOL,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    core.write(OUT/'d35_setup.json',meta)
    print('D35 start',meta['gpu'],len(CASES),'shapes',flush=True)
    checks,rows,raw = [],[],[]
    for T,K in sorted({(t,k) for ds,t,k in CASES}):
        checks.extend(operator_checks(T,K,'cuda'))
        core.csvout(OUT/'d35_operator.csv',checks)
    print('D35 pass',len(checks),'operator checks against CPU FP64',flush=True)
    for i,(ds,T,K) in enumerate(CASES):
        batch,times = measure(ds,T,K)
        rows.extend(batch)
        raw.extend(times)
        core.csvout(OUT/'d35_updates.csv',rows)
        core.csvout(OUT/'d35_timings.csv',raw)
        print('D35',i+1,'/',len(CASES),ds,'T',T,'K',K,'chosen C, ms, peak MiB',
              {r['method']:(r['C'],round(r['eval_ms'],4),round(r['peak_MiB'],2))
               for r in batch if r['chosen']},round(time.monotonic()-started,1),'s',flush=True)
    assert len(rows)==11*len(CASES) and len(raw)==len(rows)*30
    core.write(OUT/'d35_done.json',dict(**meta,updates=len(rows),groups=len(raw),
                                      seconds=time.monotonic()-started))
    print('D35 complete',len(rows),'configurations',len(raw),'timing groups',flush=True)
    return rows


if __name__=='__main__':
    if '--cpu-check' in sys.argv:
        cpu_check()
    else:
        main()
