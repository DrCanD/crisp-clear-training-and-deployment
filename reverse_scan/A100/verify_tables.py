"""Check the distributed numerical records without data, checkpoints or GPUs."""
from pathlib import Path
import json, math
from collections import Counter
import numpy as np
from .verify_results import Source, audit35, audit37, require, check, index, maximum, contrast, number, positive

HERE=Path(__file__).resolve().parent

def count36(src):
    ks=(1,2,4,8)
    grid=ks+(16,)
    seeds=range(51001,51006)
    meta=src.obj('d36_done.json')
    require(meta['complete'] and meta['runs']==20 and tuple(meta['K'])==ks
            and meta['epochs']==24 and 'A100' in meta['gpu'],'D36 design')
    errors=src.csv('d36_checks.csv',5)
    index(errors,lambda r:int(r['K']),grid,'D36 operator checks')
    hi=maximum(errors,('output','gradient','dx','dr','dm','dh0'))
    sweep=index(src.csv('d36_sweep.csv',100),lambda r:(int(r['K']),int(r['group'])),
                ((k,i) for k in grid for i in range(1,21)),'D36 sweep')
    fixed={}
    for i in range(1,21):
        require(sorted(int(sweep[k,i]['slot']) for k in grid)==list(range(1,6)), 'D36 sweep slots')
    for k in grid:
        for i in range(1,21):
            require(sweep[k,i]['phase']==('warmup' if i<=10 else 'evaluation'),'D36 phase')
        ev=[sweep[k,i] for i in range(11,21)]
        require(Counter(int(r['slot']) for r in ev)==Counter({i:2 for i in range(1,6)}),'D36 sweep order')
        fixed[k]=dict(median_ms=float(np.median([positive(r['update_ms']) for r in ev])),
                      extra_MiB=positive(ev[0]['extra_MiB']),parameters=int(ev[0]['parameters']))
    runs=index(src.csv('d36_runs.csv',20),lambda r:(int(r['seed']),int(r['K'])),
               ((s,k) for s in seeds for k in ks),'D36 runs')
    for seed in seeds:
        epochs=range(1,25)
        steps=range(1,59)
        ep=index(src.csv(f'd36_epochs_{seed}.csv',96),lambda r:(int(r['K']),int(r['epoch'])),
                 ((k,e) for k in ks for e in epochs),'D36 epochs')
        ts=index(src.csv(f'd36_timings_{seed}.csv',5568),lambda r:(int(r['K']),int(r['epoch']),int(r['step'])),
                 ((k,e,j) for k in ks for e in epochs for j in steps),'D36 update records')
        require(all(int(r['seed'])==seed for r in [*ep.values(),*ts.values()]),'D36 seed IDs')
        for e in epochs:
            for j in steps:
                require(sorted(int(ts[k,e,j]['slot']) for k in ks)==[1,2,3,4],'D36 update order')
        for k in ks:
            row=runs[seed,k]
            require(int(row['parameters'])==fixed[k]['parameters'],'D36 size')
            require(Counter(int(ts[k,e,j]['slot']) for e in epochs for j in steps)==
                    Counter({i:348 for i in range(1,5)}),'D36 execution balance')
            hit=None
            streak=0
            elapsed=0.
            for e in epochs:
                a=ep[k,e]
                require(int(a['valid_n'])==816,'D36 validation size')
                v=number(a['valid_pct'])
                check(v*816/100,round(v*816/100),'D36 validation integer')
                check(a['beta'],1+4*min((e-1)/7.,1.),'D36 slope')
                ms=sum(positive(ts[k,e,j]['ms']) for j in steps)
                elapsed+=ms*.001
                check(a['epoch_ms'],ms,'D36 epoch duration')
                check(a['update_ms'],ms/58,'D36 batch duration')
                check(a['cumulative_update_s'],elapsed,'D36 cumulative duration')
                streak=streak+1 if v>=85 else 0
                if hit is None and streak>=3:
                    hit=e
                    check(row['seconds85'],elapsed,'D36 seconds to target')
                require(a['epoch85']==str(hit or ''),'D36 epoch history')
            require(row['epoch85']==str(hit or '') and (hit or not row['seconds85']),'D36 target')
            check(row['valid_pct'],round(v,2),'D36 final validation')
            check(row['total_update_s'],elapsed,'D36 total duration')
            check(row['update_ms'],1000*elapsed/(24*58),'D36 mean update')
            for n,key,nn,cc in [(2264,'test_pct','test_n','correct'),(1840,'strict_pct','strict_n','strict_correct')]:
                require(int(row[nn])==n and 0<=int(row[cc])<=n,'D36 denominator')
                check(row[key],100*int(row[cc])/n,'D36 accuracy')
    sums=index(src.csv('d36_summary.csv',4),lambda r:int(r['K']),ks,'D36 summaries')
    summary,paired=[],[]
    def arr(k,field):
        return np.array([number(runs[s,k][field]) for s in seeds])
    for k in ks:
        row=dict(K=k,parameters=fixed[k]['parameters'],hit85=sum(bool(runs[s,k]['epoch85']) for s in seeds))
        for field in ('test_pct','strict_pct','update_ms','extra_MiB'):
            v=arr(k,field)
            for suffix,val in [('mean',v.mean()),('sd',v.std(ddof=1)),('median',np.median(v))]:
                name=field+'_'+suffix
                check(sums[k][name],val,'D36 '+name)
                row[name]=float(val)
        summary.append(row)
        for ref in (s for s in ks if s<k):
            item=dict(K=k,baseline_K=ref,time=contrast(arr(k,'update_ms'),arr(ref,'update_ms')))
            for field in ('test_pct','strict_pct'):
                d=arr(k,field)-arr(ref,field)
                item[field]=dict(mean_diff_pp=float(d.mean()),median_diff_pp=float(np.median(d)),
                                 improved=int((d>0).sum()),per_seed_pp=d.tolist())
            paired.append(item)
    return dict(runs=len(runs),epochs=480,training_update_records=27840,
                strict_subset_per_model=1840,max_check_error=hi,
                cost_only_sweep=fixed,summary=summary,paired=paired)

def same_tree(actual,recorded,label):
    if isinstance(recorded,dict):
        require(recorded.keys()==actual.keys(),label+' fields')
        for k in recorded:
            same_tree(actual[k],recorded[k],label+'.'+k)
    elif isinstance(recorded,list):
        require(len(actual)==len(recorded),label+' rows')
        for i,(a,b) in enumerate(zip(actual,recorded)):
            same_tree(a,b,label+str(i))
    elif isinstance(recorded,(int,float)):
        check(actual,recorded,label)
    else:
        require(actual==recorded,label)

def validate():
    src=Source(HERE/'results')
    archived=json.loads((HERE/'paired_summary.json').read_bytes())
    result=dict(d35=audit35(src),d36=count36(src),d37=audit37(src))
    src.close()
    same_tree(json.loads(json.dumps(result,allow_nan=False)),archived,'A100')
    print('D35 verified 99 configurations and 2,970 timing groups.')
    print('D36 verified counts and timing arithmetic for 20 models and 27,840 updates.')
    print('D37 verified 32 operator cases and 768 synchronized measurements.')
    for a in result['d35']['comparisons']:
        if a['scope']=='chosen' and a['K']==8:
            m=a['methods']
            ratio=100*m['one']['peak_MiB']/m['fft']['peak_MiB']
            gain=m['two']['one_vs_method']['median_gain_pct']
            print(a['task'],a['T'],f'one vs two time saving {gain:.3f}%, one/FFT peak {ratio:.3f}%')
    acc={r['K']:r['strict_pct_mean'] for r in result['d36']['summary']}
    print('SHD restricted test, mean accuracy by K',acc)
    print('Share of K=8 improvement at K=4, percent',100*(acc[4]-acc[1])/(acc[8]-acc[1]))
    print('D37 maximum joint error',result['d37']['max_joint_error'])
