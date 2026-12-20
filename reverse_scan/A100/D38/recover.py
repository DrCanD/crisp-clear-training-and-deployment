"""D38 CODE v2 recovery. Run outside the original directory, after run38 exits.

python -B -u recover.py ORIGINAL_WORK NEW_DIRECTORY

Only missing capacity jobs are eligible. No source or result in the original
directory is written. The recovery ZIP is a separate, additive record.
"""
import csv,hashlib,io,json,os,shutil,sys,time,zipfile
from pathlib import Path

MANIFEST='aa4e60e865191822ca2f4bbdc7002e1c7ae296a5fd0cbd1c83f20cfadaddc163'
LIMITS={'allocator_oom','library_allocation_limit','budget_lower_bound','index_limit','fft_index_limit'}

def need(condition,message):
    if not condition:raise RuntimeError(message)

def digest(data):return hashlib.sha256(data).hexdigest()

def prepare(src,dest):
    need(src!=dest and src not in dest.parents and not dest.exists(),'Use a new external directory')
    archive=src/'D38_results_v2.zip'
    blob=archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        hashes=json.loads(z.read('results/checksums.json'))
        need(sorted(z.namelist())==sorted([*hashes,'results/checksums.json']),'Archive membership')
        for p,h in hashes.items():need(digest(z.read(p))==h,'Archive mismatch '+p)
        need(hashes['bundle.json']==MANIFEST,'Only the original CODE v2 archive is supported')
        bundle=json.loads(z.read('bundle.json'))
        need(hashes['data/inputs.json']==bundle['inputs'],'Input identity')
        inputs=json.loads(z.read('data/inputs.json'))
        expected={**bundle['python'],**{'data/'+p:a['sha256'] for p,a in inputs.items()}}
        meta=json.loads(z.read('results/d38_setup.json'))
        run=json.loads(z.read('results/run.json'))
        done=json.loads(z.read('results/d38_done.json'))
        need(run.get('ended') and run['status'] in ('partial','complete'),'No terminal run record')
        need(done['fixed_rows']==130 and done['timing_groups']==4420,'Fixed phase incomplete')
        need(meta['sha256']==expected and meta['seed']==51001 and meta['cap_MiB']==74155,
             'Different source, data, seed or budget')
        tables={}
        for name in ('fixed','capacity','attempts'):
            key='results/d38_'+name+'.csv'
            tables[name]=list(csv.DictReader(io.StringIO(z.read(key).decode()))) if key in hashes else []
        need(len(tables['capacity'])==done['capacity_rows'] and len(tables['attempts'])==done['attempts'],
             'Terminal counts differ')
        dest.mkdir()
        (dest/'data').mkdir()
        (dest/'results').mkdir()
        for p,h in expected.items():
            shutil.copyfile(src/p,dest/p)
            need(digest((dest/p).read_bytes())==h,'Source mismatch '+p)
        (dest/'results/d38_setup.json').write_bytes(z.read('results/d38_setup.json'))
    return tables,dict(original_zip_sha256=digest(blob),original_files=hashes,setup=meta,
                       status='partial',completed=[],errors=[])

def bracket(previous,B0,q,probe):
    """A failed confirmation is a hard upper bound for this recovery search."""
    last=previous[-1] if previous else {}
    if last.get('phase')=='confirm' and last['status'] in LIMITS:
        hi,reason=int(last['B']),last['status']
        lower={int(x['B']) for x in previous if x['status']=='ok' and B0<=int(x['B'])<hi}
        for b in sorted(lower|{B0},reverse=True):
            need(B0<=b<hi and b%q==0,'No safe lower batch on the original grid')
            attempt=probe(b,'repeat_down')
            if attempt['status']=='ok':
                best=attempt
                break
            hi,reason=b,attempt['status']
        else:raise RuntimeError('No confirmed batch including B0')
    else:
        best=probe(B0,'repeat_down')
        need(best['status']=='ok','Unconfirmed B0')
        hi=2*B0
        while True:
            attempt=probe(hi,'repeat_grow')
            if attempt['status']!='ok':
                reason=attempt['status']
                break
            best=attempt
            hi*=2
    lo=int(best['B'])
    while hi-lo>max(q,.05*lo):
        mid=((lo+hi)//(2*q))*q
        need(lo<mid<hi,'Refinement stalled')
        attempt=probe(mid,'repeat_bisect')
        if attempt['status']=='ok':best,lo=attempt,mid
        else:hi,reason=mid,attempt['status']
    need(reason in LIMITS,'Invalid upper limit')
    return best,hi,reason

def repeat(d,meta,row,previous,attempts):
    ds,K,m,C,selection=d.jobkey(row)
    T,_,_,B0,_,q=d.SPEC[ds]
    cap=meta['cap_MiB']
    t0=time.monotonic()
    def probe(B,phase):
        d.clean()
        free,_=d.torch.cuda.mem_get_info()
        rec=dict(task=ds,T=T,K=K,method=m,C=C,selection=selection,cap_MiB=cap,
                 weights_sha=row['weights_sha'],seed=d.SEED,B=B,phase=phase,free_before_MiB=free/d.MIB,
                 repeated=max(0,B-len(d.training(ds)[0])),median_ms='',q1_ms='',q3_ms='',iqr_ms='',
                 ms_json='',samples_s='',peak_MiB='',reserved_MiB='',extra_MiB='',loss='',grad_norm='',
                 detail='',status='')
        guard=d.upper_guard(ds,K,B,m,C,cap)
        if free/d.MIB<cap+max(1024,meta['reserve_MiB']*.5):guard='external_pressure'
        if guard:rec['status']=guard
        else:
            try:
                # Original test_step warms once, then resets and measures five full updates.
                result=d.test_step(ds,K,B,m,C,row['weights_sha'],5)
                need(result['reserved_MiB']<=cap+.001,'Allocator cap exceeded')
                rec.update(result,status='ok')
            except Exception as ex:
                rec.update(status=d.estimate_limit(ex),detail=str(ex).replace('\n',' ')[:340])
        attempts.append(rec)
        d.record('recovery_attempts',attempts)
        print('D38 recovery',d.jobkey(rec),phase,B,rec['status'],flush=True)
        need(rec['status']=='ok' or rec['status'] in LIMITS,(rec['status'],rec['detail']))
        return rec
    best,upper,why=bracket(previous,B0,q,probe)
    return dict(best,upper_B=upper,limit=why,quantum=q,seconds=time.monotonic()-t0)

def pack(d,dest,report):
    d.save('recovery',report)
    entries={'recover.py':Path(__file__).resolve().read_bytes()}
    for f in d.OUT.glob('d38_recovery*'):
        if f.suffix in ('.csv','.json'):entries['results/'+f.name]=f.read_bytes()
    tmp=dest/'d38_recovery.part'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p,b in entries.items():z.writestr(p,b)
        z.writestr('results/checksums.json',json.dumps({p:digest(b) for p,b in entries.items()},indent=2))
    target=dest/'d38_recovery.zip'
    tmp.replace(target)
    return target

def main(src,dest):
    tables,report=prepare(src,dest)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0,str(dest))
    import d38 as d
    need(d.ROOT==dest and d.provenance()==report['setup']['sha256'],'Different module directory')
    choices=[dict(r,selection=s) for r,s in d.choices(tables['fixed'])]
    present={d.jobkey(r) for r in tables['capacity'] if r['status']=='ok'}
    need(len(present)==len(tables['capacity']) and present<={d.jobkey(r) for r in choices},
         'Duplicate or unexpected original entries')
    jobs=[r for r in choices if d.jobkey(r) not in present]
    report.update(started=d.now(),missing=[list(d.jobkey(r)) for r in jobs])
    if not jobs:
        print('Original capacity complete. No GPU work requested.')
        return 0
    attempts,completed=[],[]
    try:
        meta=d.init('capacity')
        t=d.torch
        live=dict(gpu=t.cuda.get_device_name(),device_total_MiB=t.cuda.mem_get_info()[1]/d.MIB,
                  cap_MiB=meta['cap_MiB'],precision='FP32, TF32 off',torch=str(t.__version__),
                  cuda=t.version.cuda,sha256=d.provenance())
        need(all(meta[k]==v for k,v in live.items()),'Runtime changed')
        report['environment']=live
        for row in jobs:
            key=d.jobkey(row)
            old=[a for a in tables['attempts'] if d.jobkey(a)==key]
            try:
                result=repeat(d,meta,row,old,attempts)
            except Exception as ex:
                report['errors'].append(dict(key=list(key),message=str(ex)[:600]))
                print('D38 unresolved',key,ex,flush=True)
                if 'external_pressure' in str(ex) or 'illegal memory' in str(ex).lower():break
            else:
                completed.append(result)
                d.record('recovery_capacity',completed)
                report['completed'].append(list(key))
                print('D38 recovered',key,result['B'],result['upper_B'],flush=True)
            pack(d,dest,report)
        d.clean()
        if len(jobs)==len(completed) and not report['errors']:report['status']='complete'
    except Exception as ex:
        report['errors'].append(dict(message=str(ex)[:600]))
        raise
    finally:
        report['finished']=d.now()
        out=pack(d,dest,report)
        print('D38 overlay',report['status'],len(completed),'/',len(jobs),out,d.sha(out),flush=True)
    return int(report['status']!='complete')

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('recover.py ORIGINAL_WORK NEW_DIRECTORY')
    raise SystemExit(main(*(Path(p).resolve() for p in sys.argv[1:])))
