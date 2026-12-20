"""D38 | Filter histories, block choice and finite full-update capacity.

python -B -u d38.py            run both phases, resume completed rows if present
python -B -u d38.py --check    CPU arithmetic and implementation smoke checks

One persistent process per phase. No model training trajectories are claimed.
Training samples repeat in file order beyond the number of available recordings.
The capacity estimand is the largest completed batch on a finite grid under
an explicit PyTorch allocator budget. It is not the physical failure threshold.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from functools import lru_cache
import os,sys,subprocess,argparse,time,math,hashlib,csv,json,gc,traceback
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
MIB=2**20
SEED=51001
THRESHOLD=1.e-4
KS=(1,4,8,16,32)
METHODS=('bptt','remat','two','one','fft')
# T, width, hidden layers, development batch, block grid, batch search quantum
SPEC={'shd':(100,256,4,128,(10,25,100),32),
      'activity':(1600,64,2,8,(100,400,1600),2)}
CASES=[(ds,k) for k in KS for ds in SPEC]
N_WARM,N_CAL,N_EVAL=3,5,26
TZ=timezone(timedelta(hours=3))
AT=time.monotonic()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.now(timezone.utc).isoformat()


def eta(seconds):
    return (datetime.now(TZ)+timedelta(seconds=float(seconds))).strftime('%Y-%m-%d %H:%M TSİ')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def loadobj(name):
    f=OUT/('d38_'+name+'.json')
    return json.loads(f.read_bytes()) if f.exists() else {}


def save(name,data):
    f=OUT/('d38_'+name+'.json')
    t=f.with_suffix('.part')
    t.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    t.replace(f)


def rows(name):
    f=OUT/('d38_'+name+'.csv')
    if not f.is_file():return []
    with f.open(newline='',encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def record(name,items):
    if not items:return
    f=OUT/('d38_'+name+'.csv')
    t=f.with_suffix('.part')
    with t.open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    t.replace(f)


def report_error(where,ex):
    data=loadobj('errors')
    detail=dict(case=str(where),error=str(ex)[:1600],trace=traceback.format_exc()[-2200:],time=now())
    data.setdefault('items',[]).append(detail)
    save('errors',data)
    print('D38 error',str(where),str(ex)[:600],flush=True)


def progress(phase,i,n,start,desc):
    elapsed=time.monotonic()-start
    estimate=elapsed/max(i,1)*(n-i)
    base=dict(phase=phase,completed=i,total=n,seconds=round(elapsed,2),updated=now(),
              remaining_s_estimate=round(estimate,1),phase_eta_istanbul=eta(estimate),detail=desc)
    save('status',base)
    print(f'D38 {phase} {i}/{n} {desc}. {elapsed:.1f}s, approx {estimate:.0f}s remaining in phase, {eta(estimate)}',flush=True)


def provenance():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in
            sorted(ROOT.glob('*.py'))+[ROOT/'data'/f for f in ('shd.npz','activity1600.npz')]}


def init(phase):
    global torch,core,d35,shared
    import torch,core,d35,shared,kernels
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.is_available(),'CUDA required')
    # NVRTC uses the CUDA driver API on this thread. PyTorch device queries
    # alone do not guarantee that a primary context is current for module load.
    device=torch.cuda.current_device()
    torch.cuda.set_device(device)
    gpu=torch.cuda.get_device_name(device)
    require(('A100' in gpu or 'L4' in gpu),'Expected A100 or L4')
    context_probe=torch.ones(1,dtype=torch.float32,device=torch.device('cuda',device))
    context_probe.mul_(2.)
    torch.cuda.synchronize(device)
    require(context_probe.item()==2.,'Could not initialize CUDA on the selected device')
    keys=kernels._init(device)[2]
    del context_probe
    require(all(f'{prefix}{k}' in keys for prefix in 'fbsth' for k in KS),'Incomplete CUDA kernel set')
    gc.collect()
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info()
    common=loadobj('setup')
    if not common:
        require(phase=='fixed','No fixed phase')
        reserve=max(2048,math.ceil(.08*total/MIB))
        cap=free//MIB-reserve
        common=dict(started=now(),gpu=gpu,device_total_MiB=total/MIB,initial_free_MiB=free/MIB,
                    reserve_MiB=reserve,cap_MiB=cap,torch=str(torch.__version__),cuda=torch.version.cuda,
                    python=sys.version.split()[0],numpy=np.__version__,K=KS,methods=METHODS,
                    specification=SPEC,seed=SEED,tolerance=THRESHOLD,warm=N_WARM,
                    calibration=N_CAL,evaluation=N_EVAL,confirmation=5,sha256=provenance(),
                    precision='FP32, TF32 off',step='Eager, reset before each complete AdamW update',
                    inputs='Training order, cyclic after last example. Same input and mask seed at matched B.',
                    allocator='Per-process PyTorch reserved limit. Measured peak allocated and reserved separately.',
                    selection='Primary lowest calibration peak, tie lowest median calibration ms. Extra fastest C when different.',
                    search='Double batch then bisect to max(5 percent of lower batch, quantum).')
        require(cap>4096,'Not enough free memory to start')
        save('setup',common)
    else:
        require(common['gpu']==gpu and common['device_total_MiB']==total/MIB and
                common['torch']==str(torch.__version__) and common['sha256']==provenance(),
                'Device or files changed. Use a fresh results folder.')
    cap=common['cap_MiB']
    require(free/MIB>=cap+max(1024,common['reserve_MiB']*.5),
            'Available VRAM changed before the phase. The common budget would no longer be safe.')
    torch.cuda.set_per_process_memory_fraction(cap*MIB/total)
    print('D38',phase,gpu,'free MiB',round(free/MIB),'common cap MiB',cap,
          'reserve MiB',common['reserve_MiB'],flush=True)
    return common


@lru_cache(maxsize=2)
def training(ds):
    # Only load the training split. Keep its original compact CPU dtype.
    with np.load(ROOT/'data'/('shd.npz' if ds=='shd' else 'activity1600.npz'),allow_pickle=False) as z:
        x=torch.from_numpy(z['train_x'])
        y=torch.from_numpy(z['train_y']).long()
    require(len(x)==len(y)==(7340 if ds=='shd' else 40),'Wrong training set')
    require(tuple(x.shape[1:])==((100,700) if ds=='shd' else (1600,21)),'Unexpected tensor shape')
    return x,y


def batch(ds,B):
    T,H,L,_,_,_=SPEC[ds]
    raw,target=training(ds)
    x=torch.empty((B,T,raw.shape[2]),dtype=torch.float32,device='cuda')
    y=torch.empty(B,dtype=torch.long,device='cuda')
    n=min(B,len(raw))
    for j in range(0,n,256):
        end=min(j+256,n)
        x[j:end].copy_(raw[j:end].cuda())
        y[j:end].copy_(target[j:end])
    # Never expand the full repeated batch in host RAM.
    filled=n
    while filled<B:
        cnt=min(filled,B-filled)
        x[filled:filled+cnt].copy_(x[:cnt])
        y[filled:filled+cnt].copy_(y[:cnt])
        filled+=cnt
    masks=[x.new_empty((B,T,H)) for _ in range(L)]
    core.masks_(masks,torch.Generator(device='cuda').manual_seed(SEED+340))
    return x,y,masks,x.new_tensor(1.)


def summary(ms):
    require(min(ms)>0 and all(math.isfinite(x) for x in ms),'Invalid duration')
    p25,med,p75=np.percentile(ms,[25,50,75])
    return dict(median_ms=float(med),q1_ms=float(p25),q3_ms=float(p75),iqr_ms=float(p75-p25))


def parameter_check(net):
    # Check all updated parameters without allocating a full second model.
    values=torch.stack([torch.isfinite(p.detach()).all() for p in net.parameters()])
    return bool(values.all())


class Step:
    """One live model, one optimizer. CPU copies and resets lie outside timing."""
    def __init__(self,ds,K,B):
        self.args=batch(ds,B)
        self.net=shared.make_model(ds=ds,seed=SEED,k=K)
        self.weights_sha=d35.digest(self.net.parameters())
        self.initial={k:t.detach().cpu().clone() for k,t in self.net.state_dict().items()}
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001,fused=True)
        # Materialize moments without a large temporary history, then reset.
        for p in self.net.parameters():p.grad=torch.zeros_like(p)
        self.opt.step()
        self.reset()
        self.begin=torch.cuda.Event(enable_timing=True)
        self.end=torch.cuda.Event(enable_timing=True)
        self.begin.record()
        self.end.record()
        self.end.synchronize()

    def reset(self):
        self.opt.zero_grad(set_to_none=True)
        self.net.load_state_dict(self.initial)
        for state in self.opt.state.values():
            for val in state.values():
                if torch.is_tensor(val):val.zero_()

    def measure(self,method,C):
        self.reset()
        x,y,mm,beta=self.args
        torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        self.begin.record()
        self.opt.zero_grad(set_to_none=True)
        loss,_=d35.objective(self.net,x,y,mm,beta,method,C)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.)
        self.opt.step()
        self.end.record()
        self.end.synchronize()
        ms=float(self.begin.elapsed_time(self.end))
        peak=torch.cuda.max_memory_allocated()
        reserved=torch.cuda.max_memory_reserved()
        loss,norm=float(loss.detach()),float(norm.detach())
        if not (math.isfinite(loss) and math.isfinite(norm) and ms>0 and parameter_check(self.net)):
            raise ArithmeticError('Non-finite loss, gradient norm or post-step parameter')
        return dict(ms=ms,loss=loss,grad_norm=norm,base_MiB=base/MIB,peak_MiB=peak/MIB,
                    reserved_MiB=reserved/MIB,extra_MiB=(peak-base)/MIB)


def designs(ds):
    t,_,_,_,grid,_=SPEC[ds]
    return [(m,c) for m in METHODS for c in (grid if m!='fft' else (t,))]


def rotations(n):
    require(n%2==1,'Odd design expected')
    base=[0]+[j for i in range(1,(n+1)//2) for j in (i,n-i)]
    for i in range(2*n):
        order=[(j+i)%n for j in base]
        yield order if i<n else order[::-1]


def fixed_case(ds,K):
    T,H,L,B,_,_=SPEC[ds]
    task=Step(ds,K,B)
    x,y,mm,_=task.args
    tags=dict(task=ds,T=T,K=K,B=B,H=H,depth=L,weights_sha=task.weights_sha,
              batch_sha=d35.digest([x,y,*mm]),seed=SEED,parameters=sum(p.numel() for p in task.net.parameters()))
    z0,g0,l0=d35.gradients(task.net,task.args,'original',T)
    rng=np.random.default_rng(SEED+K+T)
    paths=designs(ds)
    rng.shuffle(paths)
    ids=[]
    for method,c in paths:
        z,g,loss=d35.gradients(task.net,task.args,method,c)
        ge,ze=d35.rel(g,g0),d35.rel(z,z0)
        require(ge<THRESHOLD and ze<THRESHOLD and abs(loss-l0)<THRESHOLD,
                ('Gradient mismatch',ds,K,method,c,ge,ze,loss,l0))
        ids.append(dict(**tags,method=method,C=c,gradient_rel=ge,logit_rel=ze,loss=loss))
    n=len(paths)
    require(2*n==N_EVAL,'Wrong timing design')
    raw=[]
    for stage,count in [('warm',N_WARM),('calibration',N_CAL),('eval',N_EVAL)]:
        orders=rotations(n) if stage=='eval' else (rng.permutation(n) for _ in range(count))
        for group,order in enumerate(orders):
            for slot,j in enumerate(order):
                method,c=paths[j]
                info=task.measure(method,c)
                require(abs(info['loss']-l0)<THRESHOLD,'Input update changed during fixed trials')
                raw.append(dict(task=ds,T=T,B=B,K=K,method=method,C=c,stage=stage,
                                group=group,slot=slot,**info))
    for row in ids:
        matches=[a for a in raw if a['method']==row['method'] and a['C']==row['C']]
        cal=[a for a in matches if a['stage']=='calibration']
        ev=[a for a in matches if a['stage']=='eval']
        require(len(ev)==N_EVAL and len(cal)==N_CAL,'Count mismatch')
        timing=summary([a['ms'] for a in ev])
        row.update(**timing,cal_ms=float(np.median([a['ms'] for a in cal])),
                   samples_s=1000*B/timing['median_ms'],
                   peak_MiB=max(a['peak_MiB'] for a in cal),
                   eval_peak_MiB=max(a['peak_MiB'] for a in ev),
                   reserved_MiB=max(a['reserved_MiB'] for a in cal+ev),
                   extra_MiB=max(a['extra_MiB'] for a in ev),
                   full_block=int(row['C']==T))
    for m in METHODS:
        subset=[r for r in ids if r['method']==m]
        speed=min(subset,key=lambda r:(r['cal_ms'],r['C']))
        memory=min(subset,key=lambda r:(r['peak_MiB'],r['cal_ms'],r['C']))
        for r in subset:
            r.update(chosen=int(r is speed),memory_chosen=int(r is memory))
    return ids,raw


def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def fixed():
    init('fixed')
    out,times=rows('fixed'),rows('times')
    t=time.monotonic()
    for i,(ds,K) in enumerate(CASES,1):
        same=lambda r:r['task']==ds and int(r['K'])==K
        if sum(map(same,out))==13 and sum(map(same,times))==13*(N_WARM+N_CAL+N_EVAL):
            continue
        try:
            clean()
            ids,raw=fixed_case(ds,K)
            out=[r for r in out if not same(r)]+ids
            times=[r for r in times if not same(r)]+raw
            record('times',times)
            record('fixed',out)
            details=' '.join(f"{r['method']}={r['median_ms']:.3f}ms" for r in ids if r['chosen'])
            progress('fixed',i,len(CASES),t,f'{ds} K={K} '+details)
        except Exception as ex:
            report_error(('fixed',ds,K),ex)

def upper_guard(ds,K,B,m,C,cap):
    T,H,L,_,_,_=SPEC[ds]
    # Guard CUDA indices separately from memory limits. History offsets are int64.
    if m!='fft' and ((B+1)*C*H>=2**31 or B*H*64>=2**31 or B*C*H*K>=2**63):
        return 'index_limit'
    if m=='fft' and (B*H>=2**31 or 2*T>=2**31):
        return 'fft_index_limit'
    dim=700 if ds=='shd' else 21
    # x, masks and at least one hidden output are simultaneously live.
    # Also include saved tapes retained by BPTT until backward starts.
    mandatory=4*B*T*(dim+H*L+H+(H*L*K if m=='bptt' else 0))
    if mandatory>cap*MIB:
        return 'budget_lower_bound'
    return ''


def search(B0,q,probe):
    lo=B0
    hi=2*lo
    while True:
        status=probe(hi,'grow')
        if status!='ok':break
        lo=hi
        hi*=2
    while hi-lo>max(q,.05*lo):
        mid=((lo+hi)//(2*q))*q
        require(lo<mid<hi,'Grid refinement')
        result=probe(mid,'bisect')
        if result=='ok':
            lo=mid
        else:
            hi,status=mid,result
    return lo,hi,status


def test_step(ds,K,B,m,C,ident,n):
    work=Step(ds,K,B)
    require(work.weights_sha==ident,'Capacity weights changed')
    if n>1:
        work.measure(m,C)
    results=[work.measure(m,C) for _ in range(n)]
    t=[r['ms'] for r in results]
    s=summary(t)
    return dict(**s,ms_json=json.dumps(t),samples_s=1000*B/s['median_ms'],
                peak_MiB=max(r['peak_MiB'] for r in results),
                reserved_MiB=max(r['reserved_MiB'] for r in results),
                extra_MiB=max(r['extra_MiB'] for r in results),
                loss=results[-1]['loss'],grad_norm=results[-1]['grad_norm'])


def estimate_limit(exc):
    s=str(exc).lower()
    if isinstance(exc,torch.cuda.OutOfMemoryError) or 'out of memory' in s:
        return 'allocator_oom'
    if 'cufft_alloc_failed' in s or 'cublas_status_alloc_failed' in s:
        return 'library_allocation_limit'
    if 'index range' in s or 'int32' in s:
        return 'index_limit'
    return 'runtime_error'


def one_search(meta,row,selection,attempts):
    ds=row['task']
    K,C,m=int(row['K']),int(row['C']),row['method']
    T,H,L,B0,_,q=SPEC[ds]
    cap=meta['cap_MiB']
    base=dict(task=ds,T=T,K=K,method=m,C=C,selection=selection,
              cap_MiB=cap,weights_sha=row['weights_sha'],seed=SEED)
    t0=time.monotonic()
    def probe(B,phase):
        clean()
        free,total=torch.cuda.mem_get_info()
        r=dict(**base,B=B,phase=phase,free_before_MiB=free/MIB,
               repeated=max(0,B-len(training(ds)[0])),median_ms='',q1_ms='',q3_ms='',
               iqr_ms='',ms_json='',samples_s='',peak_MiB='',reserved_MiB='',
               extra_MiB='',loss='',grad_norm='',detail='',status='')
        guard=upper_guard(ds,K,B,m,C,cap)
        if free/MIB<cap+max(1024,meta['reserve_MiB']*.5):
            guard='external_pressure'
        if guard:
            r['status']=guard
        else:
            try:
                info=test_step(ds,K,B,m,C,base['weights_sha'],5 if phase=='confirm' else 1)
                require(info['reserved_MiB']<=cap+.001,'Allocator cap exceeded')
                r.update(info,status='ok')
            except Exception as ex:
                r.update(status=estimate_limit(ex),detail=str(ex).replace('\n',' ')[:340])
        attempts.append(r)
        record('attempts',attempts)
        if r['status'] in ('runtime_error','external_pressure'):
            raise RuntimeError((ds,K,m,C,B,r['status'],r['detail']))
        return r['status']
    lower,upper,why=search(B0,q,probe)
    status=probe(lower,'confirm')
    item=dict(attempts[-1],upper_B=upper,limit=why,quantum=q,seconds=time.monotonic()-t0)
    if status!='ok':
        raise RuntimeError(('Confirmation failed',ds,K,m,C,lower,status))
    return item


def choices(fixed_rows):
    todo=[]
    for kind in ('memory','speed'):
        for ds,K in CASES:
            eligible=[r for r in fixed_rows if r['task']==ds and int(r['K'])==K]
            for m in METHODS:
                for row in eligible:
                    if row['method']!=m:continue
                    primary=int(row['memory_chosen'])==1
                    secondary=int(row['chosen'])==1 and not primary
                    if (kind=='memory' and primary) or (kind=='speed' and secondary):
                        todo.append((row,kind))
    return todo


def jobkey(row):
    return row['task'],int(row['K']),row['method'],int(row['C']),row['selection']


def capacity():
    meta=init('capacity')
    attempts=rows('attempts')
    checked=rows('capacity')
    todo=choices(rows('fixed'))
    t=time.monotonic()
    print('D38 capacity searches',len(todo),flush=True)
    for i,(r,kind) in enumerate(todo,1):
        key=jobkey(dict(r,selection=kind))
        if any(jobkey(x)==key and x['status']=='ok' for x in checked):
            continue
        attempts=[x for x in attempts if jobkey(x)!=key]
        try:
            result=one_search(meta,r,kind,attempts)
            checked.append(result)
            record('capacity',checked)
            msg=(f"{kind} {r['task']} K={r['K']} {r['method']} C={r['C']} "
                 f"B={result['B']} ({result['peak_MiB']:.0f} MiB), upper={result['upper_B']} {result['limit']}")
            progress('capacity',i,len(todo),t,msg)
        except Exception as ex:
            report_error(key,ex)
            if 'external_pressure' in str(ex) or 'illegal memory' in str(ex).lower():
                raise
    clean()


def check():
    # No CUDA initialization or input generation in this mode.
    import torch,shared,kernels,d35
    torch.set_num_threads(1)
    require(all(f'{f}{k}(' in kernels._SRC for f in 'fbsth' for k in KS),'Missing compiled symbol')
    require(kernels._SRC.count('(long long)')>=3,'Expected wide tape offsets')
    for ds in SPEC:
        _,H,L,B0,grid,q=SPEC[ds]
        for k in KS:
            n=shared.make_model(ds=ds,seed=SEED,k=k,device='cpu')
            require(len(n.layers)==L and all(tuple(v.dend.mix.shape)==(H,k) for v in n.layers),'Model K')
            require(len(designs(ds))==13,'Shape count')
            for ceiling in [B0,4*B0-1,B0*11,16383]:
                lo,hi,why=search(B0,q,lambda b,p:'ok' if b<=ceiling else 'budget')
                require(lo<=ceiling<hi and hi-lo<=max(q,.05*lo) and why=='budget','Bisection')
    for slot in range(13):
        require(all(sum(t[slot]==x for t in rotations(13))==2 for x in range(13)),'Timing order')
    d35.operator_checks(100,32,'cpu')
    print('D38 CPU checks passed. No GPU timings.',flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    codes={}
    for phase in ('fixed','capacity'):
        if phase=='capacity' and not rows('fixed'):break
        p=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',phase],
                         cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        codes[phase]=p.returncode
        if p.returncode!=0:
            print('D38 worker failed',phase,p.returncode,flush=True)
            if phase=='fixed':break
    f=rows('fixed')
    c=rows('capacity')
    expected=choices(f)
    ok=(len(f)==130 and len(rows('times'))==4420 and len(expected)==len(c)
        and len([x for x in c if x['selection']=='memory' and x['status']=='ok'])==50
        and not any(codes.values()))
    res=dict(status='complete' if ok else 'partial',fixed_rows=len(f),capacity_rows=len(c),
             attempts=len(rows('attempts')),timing_groups=len(rows('times')),expected_searches=len(expected),
             errors=len(loadobj('errors').get('items',[])),worker_codes=codes,
             elapsed_s=round(time.monotonic()-AT,2),finished=now())
    save('done',res)
    print('D38 FINAL',json.dumps(res),flush=True)
    return 0 if ok else 1


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker',choices=('fixed','capacity'))
    ap.add_argument('--check',action='store_true')
    options=ap.parse_args()
    if options.check:
        check()
    elif options.worker:
        try:
            {'fixed':fixed,'capacity':capacity}[options.worker]()
        except Exception as ex:
            report_error(options.worker,ex)
            raise
    else:
        raise SystemExit(run())
