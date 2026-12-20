"""Check article figures and tables, all D38 search paths and all D39 timing pairs."""
from pathlib import Path
import csv, json, math, hashlib, collections
import numpy as np
from .D38 import verify_fixed as a
from .D38 import verify_recovery as b
from .D39 import verify as c
A=Path(__file__).resolve().parent
ROOT=A.parent
P=A/'D38'/'results'
Q=A/'D39'/'results'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def eq(x,y):
    if str(x)!=str(y):assert math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-9),(x,y)
def subset(got,source,labels):
    def k(r):return tuple(str(r[f]) for f in labels.split())
    index={k(r):r for r in source}
    assert len(index)==len(source) and len(set(k(r) for r in got))==len(got)
    for r in got:
        for field,value in r.items():eq(value,index[k(r)][field])
def same(path,computed):
    saved=rows(path)
    assert len(saved)==len(computed) and saved
    for r,y in zip(saved,computed):
        assert set(r)==set(y)
        for f in r:eq(r[f],y[f])
def verify_map():
    names=rows(ROOT/'SOURCE_MAP.csv')
    subjects={r['member'] for r in names}
    assert len(subjects)==len(names)
    sums={line.split('  ',1)[1]:line[:64] for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines()}
    assert subjects==set(sums)-{'SOURCE_MAP.csv'}
    for r in names:
        assert digest(ROOT/r['member'])==r['distributed_sha256']==sums[r['member']]
    print('Verified the source map for',len(names),'members.')
def verify_shd_blocks(fixed, timing):
    """Contrast complete SHD updates within a common block length and group."""
    def shd(r):
        return r['task']=='shd' and r['B']=='128' and r['T']=='100' and r['K']=='4'
    methods=('one','two','bptt','remat')
    cells={(int(r['C']),r['method']):r for r in fixed if shd(r) and r['method'] in methods}
    assert len({(r['weights_sha'],r['batch_sha']) for r in cells.values()})==1
    checks=[]
    for block in (25,100):
        seq={}
        peaks={}
        for m in methods:
            record=cells[block,m]
            assert int(record['chosen'])==int(block==100)
            group=[r for r in timing if shd(r) and int(r['C'])==block
                   and r['method']==m and r['stage']=='eval']
            x={int(r['group']):float(r['ms']) for r in group}
            assert len(group)==26 and set(x)==set(range(26))
            seq[m]=np.array([x[j] for j in range(26)])
            peaks[m]=float(record['eval_peak_MiB'])
            eq(peaks[m],max(float(r['peak_MiB']) for r in group))
            eq(peaks[m],record['peak_MiB'])
            for f,v in zip(('q1_ms','median_ms','q3_ms'),np.percentile(seq[m],[25,50,75])):
                eq(record[f],v)
        eq(peaks['one'],peaks['two'])
        for ref in ('bptt','remat','two'):
            paired=100*(1-seq['one']/seq[ref])
            q1,med,q3=np.percentile(paired,[25,50,75])
            checks.append(dict(C=block,comparison='secondary' if block==25 else 'calibrated',
                               reference=ref,groups=len(paired),one_ms=np.median(seq['one']),
                               reference_ms=np.median(seq[ref]),one_peak_MiB=peaks['one'],
                               reference_peak_MiB=peaks[ref],peak_saved_pct=100*(1-peaks['one']/peaks[ref]),
                               paired_q1_pct=q1,paired_median_pct=med,paired_q3_pct=q3,
                               one_shorter=int(np.sum(paired>0))))
    same(P/'shd_k4_matched_blocks.csv',checks)
    print('D38 verified six paired comparisons for SHD at K=4, B=128, 26 groups per block length.')
    for r in checks:
        print("C={C} ({comparison}) one vs {reference}: {paired_median_pct:.2f}% "
              "(Q1 {paired_q1_pct:.2f}%, Q3 {paired_q3_pct:.2f}%), "
              "peak saving {peak_saved_pct:.2f}%, wins {one_shorter}/26".format(**r))

def verify38():
    setup=obj(P/'d38_setup.json');finished=obj(P/'d38_done.json')
    overlay=obj(P/'d38_recovery.json')
    assert '80GB' in setup['gpu'] and setup['precision']=='FP32, TF32 off' and setup['seed']==51001
    assert setup['K']==list(a.KS) and setup['methods']==list(a.METHODS)
    assert setup['specification']==json.loads(json.dumps({d:s[:6] for d,s in a.SPECS.items()}))
    assert [setup[k] for k in ['warm','calibration','evaluation','confirmation']]==[3,5,26,5]
    assert setup['reserve_MiB']==max(2048,math.ceil(.08*setup['device_total_MiB']))
    assert setup['cap_MiB']==math.floor(setup['initial_free_MiB'])-setup['reserve_MiB']==74155
    assert overlay['setup']==setup and all(setup[f]==v for f,v in overlay['environment'].items())
    assert overlay['original_zip_sha256']==obj(A/'extended_history.json')['D38']
    assert overlay['status']=='complete' and not overlay['errors']
    assert finished['status']=='partial' and finished['errors']==22 and finished['capacity_rows']==38
    assert finished['worker_codes']=={'fixed':0,'capacity':0}
    t={n:rows(P/('d38_'+n+'.csv')) for n in ['fixed','times','capacity','attempts','recovery_capacity','recovery_attempts']}
    assert [len(col) for col in t.values()]==[130,4420,38,868,22,73]
    for key,n in [('fixed_rows','fixed'),('timing_groups','times'),('capacity_rows','capacity'),('attempts','attempts')]:
        assert finished[key]==len(t[n])
    report={};out={}
    choices=a.verify_fixed(setup,t,report,out)
    same(P/'fixed_pairs.csv',out['fixed_pairs'])
    verify_shd_blocks(t['fixed'],t['times'])
    selected=b.selection_map(choices)
    assert len(selected)==finished['expected_searches']==60
    original=a.unique(t['capacity'],a.searchkey)
    extra=a.unique(t['recovery_capacity'],a.searchkey)
    attempts=a.group(t['attempts'],a.searchkey)
    repeat=a.group(t['recovery_attempts'],a.searchkey)
    assert set(attempts)==set(selected)==set(original)|set(extra) and not set(original)&set(extra)
    assert set(repeat)==set(extra)==set(map(tuple,overlay['missing']))==set(map(tuple,overlay['completed']))
    assert {str(k) for k in extra}=={r['case'] for r in obj(P/'d38_errors.json')['items']}
    checked={}
    for k,r in original.items():
        row=a.verify_search(k,selected[k],attempts[k],r,setup)
        checked[k]=b.annotate(row,'original','original')
    for k,r in extra.items():
        failed=b.verify_interrupted(k,selected[k],attempts[k],setup)
        assert failed['failed_confirmation_status']=='allocator_oom'
        row,origin=b.repeat_search(k,selected[k],setup,attempts[k],repeat[k],r)
        assert row['B']<failed['failed_confirmation_B']
        checked[k]=b.annotate(row,'recovery',origin)
    assert all(r['confirmed_updates']==5 and r['upper_kind']=='runtime' and r['limit']=='allocator_oom' for r in checked.values())
    same(P/'brackets.csv',[checked[k] for k in sorted(checked)])
    same(P/'capacity_pairs.csv',b.compare(choices,checked))
    print('D38 verified 130 configurations, 4,420 times, 941 attempts, 38 original and 22 additional confirmations.')
    print('D38 largest relative gradient error', report['max_gradient_rel'])
    return t['fixed'],[dict(source='original',**r) for r in original.values()]+[dict(source='recovery',**r) for r in extra.values()]
def verify39(fixed):
    setup=obj(Q/'d39_setup.json');done=obj(Q/'d39_done.json')
    assert '40GB' in setup['gpu'] and setup['precision']=='FP32, TF32 off' and setup['optimizer']=='fused capturable AdamW'
    assert setup['groups']==36 and setup['warm']==3 and setup['K']==8 and setup['seed']==51001 and setup['mask_seed']==51341
    assert setup['lr']==.0015 and setup['weight_decay']==.0001 and setup['tolerance']==1e-4
    assert setup['spec']==c.SPECS and setup['arms']==list(map(list,c.ARMS))
    assert done['status']=='complete' and done['timing_rows']==432 and done['check_rows']==12
    ref=obj(A/'D39'/'workload_reference.json')['reference']
    for src in [rows(A/'results'/'d35_updates.csv'),fixed]:
        for ds,id0 in ref.items():
            match=[r for r in src if r['task']==ds and r['K']=='8' and r['C']==r['T']==id0['T'] and r['method'] in ('one','two','fft')]
            assert len(match)==3 and all(all(r[n]==v for n,v in id0.items()) for r in match)
    for name,s in obj(A/'extended_sources'/'inputs.json').items():
        assert obj(P/'d38_setup.json')['sha256']['data/'+name]==setup['sha256']['data/'+name]==s['sha256']
    checks=rows(Q/'d39_checks.csv');times=rows(Q/'d39_times.csv')
    r={};c.verify(checks,times,ref,r)
    assert not r['mismatches_with_prior'] and r['max_error']['mode_parameter_rel']==0
    analysis=c.comparable(times)
    for name,values in analysis.items():same(Q/(name+'.csv'),values)
    inverse=[100*(1-r['reference_ms']/r['ms']) for r in analysis['paired_groups']
             if r['task']=='activity' and r['mode']=='graph' and r['method']=='one' and r['reference']=='fft']
    assert len(inverse)==36
    print('D39 verified 12 initial checks, 432 complete updates, 14 contrasts and 504 group ratios.')
    print('MHEALTH graphs, percentage saved by FFT over one scan, quartiles',c.quartiles(inverse))
    print('D39 diagnostics and largest absolute or relative deviations',r['max_error'])
    return times,analysis['arm_times']
def verify_figures(fixed,capacity,times,stats):
    def fig(n):return rows(ROOT/'FigureData'/f'fig{n}.csv')
    states=[0.,0.]
    assert len(fig(2))==12
    for j,r in enumerate(fig(2),1):
        assert int(r['step'])==j and int(r['input'])==int(j in (2,7,8))
        total=0.
        for i,prefix in enumerate(('short','long')):
            ret=float(r[prefix+'_retention'])
            states[i]=ret*states[i]+(1-ret)/(-math.log(ret))*float(r['input'])
            eq(states[i],r[prefix+'_state'])
            total+=states[i]*float(r[prefix+'_weight'])
        eq(total,r['mixed']);eq(1/(1+math.exp(-float(r['slope'])*(total-float(r['threshold'])))),r['probability'])
    assert list(map(lambda j:len(fig(j)),range(1,7)))==[10,12,20,50,432,40]
    subset(fig(1),fixed,'task T K C method')
    for k in a.KS:
        g={r['method']:r for r in fig(1) if int(r['K'])==k and r['C']==r['T']=='100' and r['task']=='shd'}
        observed=float(g['bptt']['eval_peak_MiB'])-float(g['one']['eval_peak_MiB'])
        model=4*128*100*256*4*k/2**20
        eq(observed-model,1 if k==1 else 0)
    subset(fig(3),rows(A/'results'/'d36_runs.csv'),'K seed')
    subset(fig(4),capacity,'task K method selection')
    assert all(r['selection']=='memory' for r in fig(4))
    values={(r['task'],int(r['K']),r['method']):int(r['B']) for r in fig(4)}
    for ds in a.SPECS:
        for k in a.KS:assert values[ds,k,'one']==values[ds,k,'two']
        for k in (8,32):
            print('D38',ds,k,'confirmed batches', {m:values[ds,k,m] for m in a.METHODS})
    by_arm={(r['task'],r['method'],r['mode']):r for r in stats}
    joined=[dict(r,**{name:by_arm[r['task'],r['method'],r['mode']][name] for name in ['q1_ms','median_ms','q3_ms']}) for r in times]
    subset(fig(5),joined,'task group slot')
    subset(fig(6),rows(ROOT/'SourceData'/'training_times.csv'),'device task seed')
    print('Verified all six figure source tables, including the 50 K MiB history calculation.')
def table4():
    t=rows(A/'results'/'d35_timings.csv')
    selected=rows(A/'results'/'d35_updates.csv')
    ready=[]
    for ds,T in [('shd',100),('ssc',100),('activity',100),('activity',400),('activity',1600)]:
        chosen={r['method']:r for r in selected if r['task']==ds and int(r['T'])==T and r['K']=='8' and r['chosen']=='1'}
        item=dict(task=ds,T=T,K=8,groups=22)
        seq={}
        for m in ('remat','two','one','conv1d','fft'):
            e=chosen[m]
            seq[m]={int(r['group']):float(r['ms']) for r in t if r['stage']=='eval' and r['method']==m
                    and r['task']==ds and int(r['T'])==T and r['K']=='8' and r['C']==e['C']}
            assert set(seq[m])==set(range(22))
            item[m+'_C']=int(e['C'])
            item[m+'_ms']=float(np.median(list(seq[m].values())))
            item[m+'_peak_MiB']=max(float(e['capture_MiB']),float(e['eager_MiB']))
            eq(e['eval_ms'],item[m+'_ms']);eq(e['peak_MiB'],item[m+'_peak_MiB'])
        gains=[100*(1-seq['one'][j]/seq['two'][j]) for j in range(22)]
        item['one_vs_two_q1_pct'],item['one_vs_two_median_pct'],item['one_vs_two_q3_pct']=c.quartiles(gains)
        ready.append(item)
    same(A/'table4.csv',ready)
    print('Table 4 verified 25 time and allocation pairs and 5 paired quartile triples.')
def validate():
    verify_map()
    fixed,capacity=verify38()
    times,stats=verify39(fixed)
    verify_figures(fixed,capacity,times,stats)
    table4()
