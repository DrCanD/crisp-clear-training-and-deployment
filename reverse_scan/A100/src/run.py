"""Colab runner. Separate clean processes, atomic recovery bundles, no cloud writes."""
from pathlib import Path
import json, os, sys, hashlib, platform, subprocess, csv, traceback, time, zipfile, importlib.metadata
from datetime import datetime,timezone
P=Path(__file__).resolve().parent
O=P/'results'
O.mkdir(exist_ok=True)
stages={
  'd35':('d35_done.json', {'updates':99,'groups':2970}, {'d35_updates.csv':99,'d35_timings.csv':2970}),
  'd36':('d36_done.json', {'complete':True,'runs':20}, {'d36_runs.csv':20,'d36_sweep.csv':100}),
  'd37':('d37_summary.json', {'status':'complete','cases':32,'timings':768}, {'d37_operators.csv':32,'d37_times.csv':768})
}

def stamp():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,info):
    temp=f.with_suffix('.writing')
    temp.write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    temp.replace(f)
def package(name):
    payload=[v for v in O.rglob('*') if v.is_file() and v.suffix!='.writing' and v.name!='checksums.json']
    payload.extend(sorted(P.glob('*.py')))
    payload.extend([P/'data/inputs.json',P/'protocol.md'])
    save(O/'checksums.json',{str(p.relative_to(P).as_posix()):sha(p) for p in payload})
    tmp=P/(name+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in [*payload,O/'checksums.json']:
            z.write(p,p.relative_to(P).as_posix())
    tmp.replace(P/(name+'.zip'))

def complete(stage):
    fname,fields,counts=stages[stage]
    if not (O/fname).is_file():return False
    q=json.loads((O/fname).read_text())
    if any(q.get(k)!=v for k,v in fields.items()):return False
    for filename,n in counts.items():
        with (O/filename).open(newline='') as f:
            if sum(1 for _ in csv.DictReader(f))!=n:return False
    if stage=='d36':
        with (O/'d36_runs.csv').open(newline='') as f:
            items=list(csv.DictReader(f))
        for r in items:
            assert int(r['strict_n'])==1840 and int(r['test_n'])==2264
            assert sha(O/('d36_K'+r['K']+'_'+r['seed']+'.pt'))==r['model_sha256']
    return True

def run():
    started=time.monotonic()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',
             PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    versions={}
    for key in ['torch','numpy','jax','jaxlib','nvidia-cuda-nvrtc-cu12','nvidia-cuda-nvrtc','nvidia-cudnn-cu12']:
        try:versions[key]=importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:pass
    info=dict(started=stamp(),python=platform.python_version(),platform=platform.platform(),versions=versions,stages={})
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
        print('GPU',gpu,'versions',versions,flush=True)
        info['gpu']=gpu
        if 'A100' not in gpu.splitlines()[0]: raise RuntimeError('A100 was requested. Runtime kept as is. No benchmark started.')
        m=json.loads((P/'data/inputs.json').read_text())
        for filename,row in m.items():assert sha(P/'data'/filename)==row['sha256'],filename
        info['data_checked']=True
        save(O/'run.json',info)
        for stage in stages:
            t=time.monotonic()
            state=info['stages'][stage]=dict(started=stamp())
            save(O/'run.json',info)
            try:
                if complete(stage):
                    state.update(status='complete',reused=True)
                    print(stage,'previously verified',flush=True)
                else:
                    print(stage.upper(),'started',stamp(),flush=True)
                    with (O/(stage+'.log')).open('a',encoding='utf8') as log:
                        args=[sys.executable,'-B','-u',stage+'.py']
                        if stage=='d37':args+=['--out','results']
                        with subprocess.Popen(args,env=env,cwd=P,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                              text=True,encoding='utf8',errors='replace',bufsize=1) as proc:
                            for line in proc.stdout:
                                log.write(line);log.flush()
                                print(line,end='',flush=True)
                            state['returncode']=proc.wait()
                    if state['returncode'] or not complete(stage):raise RuntimeError(stage+' incomplete. See log for diagnosis.')
                    state.update(status='complete',reused=False)
            except Exception:
                state.update(status='failed',error=traceback.format_exc())
                print(state['error'],flush=True)
            state.update(seconds=round(time.monotonic()-t,3),ended=stamp())
            save(O/'run.json',info)
            package('after_'+stage)
            print('RECOVERY',P/('after_'+stage+'.zip'),state['status'],state['seconds'],'s',flush=True)
    except Exception:
        info['error']=traceback.format_exc();print(info['error'],flush=True)
    finally:
        info['status']='complete' if len(info['stages'])==len(stages) and all(s.get('status')=='complete' for s in info['stages'].values()) else 'partial'
        info.update(ended=stamp(),seconds=round(time.monotonic()-started,3))
        save(O/'run.json',info)
        package('D35_D36_D37_results')
        print('FINAL',info['status'],info['seconds'],'s',P/'D35_D36_D37_results.zip',flush=True)
    return 0 if info['status']=='complete' else 1
if __name__=='__main__':raise SystemExit(run())
