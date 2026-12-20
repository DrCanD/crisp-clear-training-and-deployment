"""D39 launcher. Source-checked, fresh directory, no writes to D38."""
from pathlib import Path
import csv,json,os,time,traceback,sys,shutil,subprocess,zipfile,platform
from datetime import datetime,timezone
from data38 import sha,asjson,validate
P=Path(__file__).resolve().parent
O=P/'results'
def stamp():return datetime.now(timezone.utc).isoformat()

def prepare(src):
    manifest=json.loads((P/'d39_manifest.json').read_text())
    for path,digest in manifest['files'].items():
        f=P/path
        if not f.exists() and src and path in ('data/shd.npz','data/activity1600.npz'):
            prior=src/path
            if sha(prior)!=digest:raise RuntimeError('Source mismatch '+path)
            shutil.copyfile(prior,f)
        if sha(f)!=digest:raise RuntimeError('D39 mismatch '+path)
    return validate(P/'data',json.loads((P/'data/inputs.json').read_text()))

def count(name):
    with (O/name).open(encoding='utf8',newline='') as f:return sum(1 for _ in csv.DictReader(f))

def produce():
    temp=P/'D39_results.writing'
    files=sorted(P.glob('*.py'))+[P/'data/inputs.json',P/'d39_manifest.json']
    files+=[f for f in sorted(O.glob('*')) if f.is_file() and f.name.startswith(('d39','run')) and f.suffix in ('.json','.csv','.log')]
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        sums={}
        for f in files:
            n=f.relative_to(P).as_posix()
            z.write(f,n)
            sums[n]=sha(f)
        z.writestr('results/checksums.json',json.dumps(sums,indent=2,sort_keys=True)+'\n')
    final=P/'D39_results.zip'
    temp.replace(final)
    if not (P.parent/final.name).exists():
        try:os.link(final,P.parent/final.name)
        except OSError:pass
    return final

def main():
    if (O/'run.json').exists():raise RuntimeError('Fresh work directory required.')
    O.mkdir(exist_ok=True)
    origin=Path(sys.argv[1]) if len(sys.argv)>1 else None
    start=time.monotonic()
    state=dict(started=stamp(),status='starting',python=platform.python_version(),mode='CODE' if origin else 'FULL')
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
        print('D39',gpu,flush=True)
        if 'A100' not in gpu.splitlines()[0]:raise RuntimeError('Expected A100, runtime left unchanged.')
        state['gpu']=gpu
        state['inputs']=prepare(origin)
        state.update(status='running',ready=stamp())
        asjson(O/'run.json',state)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
        with (O/'d39.log').open('w',encoding='utf8') as out:
            proc=subprocess.run([sys.executable,'-B','-u','d39.py'],cwd=P,env=env,stdout=out,stderr=subprocess.STDOUT)
        state['returncode']=proc.returncode
        if proc.returncode:raise RuntimeError('D39 worker failed. Inspect d39.log.')
        done=json.loads((O/'d39_done.json').read_text())
        if done['status']!='complete' or count('d39_checks.csv')!=12 or count('d39_times.csv')!=432:
            raise RuntimeError('Partial output counts.')
        state['status']='complete'
    except Exception:
        state['status']='partial'
        state['error']=traceback.format_exc()
        print(state['error'],flush=True)
    finally:
        state.update(ended=stamp(),elapsed_s=round(time.monotonic()-start,3))
        asjson(O/'run.json',state)
        f=produce()
        print('D39 FINAL',state['status'],state['elapsed_s'],'s',f,f.stat().st_size,sha(f),flush=True)
    return int(state['status']!='complete')

if __name__=='__main__':raise SystemExit(main())
