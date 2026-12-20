"""Terra D38. Self-contained runner for a fresh work directory, A100 only."""
from pathlib import Path
import csv,hashlib,importlib.metadata,json,os,platform,shutil,subprocess,sys,time,traceback,zipfile
from datetime import datetime,timezone
from data38 import asjson,validate,train_only,sha,NAMES
P=Path(__file__).resolve().parent
R=P/'results'
def stamp():return datetime.now(timezone.utc).isoformat()

def hydrate(mode,source,manifest):
    D=P/'data'
    if mode=='DELTA':
        for rel,digest in manifest['legacy'].items():
            if sha(source/rel)!=digest:raise RuntimeError('D35 source mismatch '+rel)
        for rel in manifest['python']:
            if not (P/rel).exists():shutil.copyfile(source/rel,P/rel)
    for rel,digest in manifest['python'].items():
        if sha(P/rel)!=digest:raise RuntimeError('D38 source mismatch '+rel)
    if sha(D/'inputs.json')!=manifest['inputs']:raise RuntimeError('D38 data manifest mismatch')
    spec=json.loads((D/'inputs.json').read_text())
    if mode=='CODE':
        # Copy only the two private train-only files. Never modify the DATA stage.
        if not (source/'verified_inputs.json').is_file():raise ValueError('Run the D38 data cell first')
        for name in NAMES:shutil.copyfile(source/'data'/name,D/name)
    elif mode=='DELTA':
        for name in NAMES:
            if train_only(source/'data'/name,D/name,spec[name]['source_sha256'])!=spec[name]['npy_sha256']:
                raise ValueError('Training arrays differ for '+name)
    elif mode!='FULL':raise ValueError(mode)
    # Compression libraries can differ between systems. DELTA verifies each original
    # archive and its extracted NPY bytes. FULL and CODE also check the packed SHA.
    return validate(D,spec,compressed=(mode!='DELTA'))

def pack(basename):
    # Read each atomic result file once. Never include input tensors or hidden files.
    files=[p for p in R.iterdir() if p.is_file() and p.name.startswith(('d38','run')) and p.suffix in ('.csv','.json','.log')]
    files.extend([P/'data/inputs.json',P/'bundle.json',*P.glob('*.py')])
    tmp=P/(basename+'.writing')
    sums={}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(files):
            key=f.relative_to(P).as_posix()
            data=f.read_bytes()
            z.writestr(key,data)
            sums[key]=hashlib.sha256(data).hexdigest()
        z.writestr('results/checksums.json',json.dumps(sums,sort_keys=True,indent=2)+'\n')
    path=P/(basename+'.zip')
    tmp.replace(path)
    return path

def rows(name):
    with (R/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def final_ok():
    done=json.loads((R/'d38_done.json').read_text())
    fixed=rows('d38_fixed.csv')
    expected=50+sum(1 for r in fixed if int(r['chosen']) and not int(r['memory_chosen']))
    return (done['status']=='complete' and len(fixed)==130 and len(rows('d38_times.csv'))==4420
        and len(rows('d38_capacity.csv'))==expected and len(rows('d38_attempts.csv'))>=expected)

def main(source):
    if (R/'run.json').exists():raise RuntimeError('Use a fresh directory for a new run')
    R.mkdir(exist_ok=True)
    begun=time.monotonic()
    m=json.loads((P/'bundle.json').read_text())
    state=dict(started=stamp(),status='starting',mode=m['mode'],python=platform.python_version(),versions={})
    for name in ('torch','numpy','nvidia-cuda-nvrtc','nvidia-cuda-nvrtc-cu12','nvidia-cudnn-cu12','nvidia-cudnn-cu13'):
        try:state['versions'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
        state['gpu']=gpu
        print('D38',gpu,state['versions'],P,flush=True)
        if 'A100' not in gpu.splitlines()[0]:raise RuntimeError('No A100. Runtime unchanged.')
        state['inputs']=hydrate(m['mode'],source,m)
        state.update(status='running',run_started=stamp())
        asjson(R/'run.json',state)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
        with (R/'d38.log').open('w',encoding='utf8') as log:
            proc=subprocess.Popen([sys.executable,'-B','-u','d38.py'],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['pid']=proc.pid
            asjson(R/'run.json',state)
            update=0.
            while proc.poll() is None:
                if time.monotonic()>=update:
                    state.update(seconds=round(time.monotonic()-begun,2),updated=stamp())
                    asjson(R/'run.json',state)
                    try:pack('D38_partial')
                    except Exception as e:print('Checkpoint delayed',repr(e),flush=True)
                    update=time.monotonic()+90
                time.sleep(1.)
            state['returncode']=proc.wait()
        if state['returncode'] or not final_ok():raise RuntimeError('Incomplete sweep. See results/d38.log and d38_done.json.')
        state['status']='complete'
    except Exception:
        state.update(status='partial',error=traceback.format_exc())
        print(state['error'],flush=True)
    finally:
        state.update(ended=stamp(),seconds=round(time.monotonic()-begun,2))
        asjson(R/'run.json',state)
        result=pack('D38_results_v2')
        # Publish only a new name. Leave earlier archives untouched.
        target=P.parent/result.name
        if not target.exists():
            try:os.link(result,target)
            except OSError:pass
        print('D38 FINAL',state['status'],state['seconds'],'s',result,result.stat().st_size,sha(result),flush=True)
    return 0 if state['status']=='complete' else 1

if __name__=='__main__':
    raise SystemExit(main(Path(sys.argv[1]) if len(sys.argv)>1 else None))
