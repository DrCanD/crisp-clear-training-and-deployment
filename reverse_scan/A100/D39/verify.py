"""Check shared records without loading the GPU or training data."""
from collections import Counter,defaultdict
import hashlib,math,re
import numpy as np
SPECS={'shd':[100,128,256,4],'activity':[1600,8,64,2]}
ARMS=[(m,s) for m in ('one','two','fft') for s in ('eager','graph')]
PAIRS=[(('one',s),(m,s)) for s in ('eager','graph') for m in ('two','fft')]+[((m,'graph'),(m,'eager')) for m in ('one','two','fft')]
NUM=['loss_abs','logit_rel','gradient_rel','parameter_rel']
REQUIRED=NUM+['mode_'+n for n in NUM]
DIAGNOSTICS=['delta_rel','mode_delta_rel']
TOL=1e-4
def need(ok,why):
    if not ok:raise ValueError(str(why))
def sha(blob):return hashlib.sha256(blob).hexdigest()
def num(x):
    y=float(x);need(math.isfinite(y),('nonfinite',x));return y
def read_csv(data):
    rows=list(csv.DictReader(io.StringIO(data.decode('utf8'))))
    need(all(None not in r and None not in r.values() for r in rows),'malformed CSV')
    return rows
def quartiles(seq):
    a=sorted(map(num,seq))
    def at(f):
        t=(len(a)-1)*f;k=int(t)
        return a[k]+(a[math.ceil(t)]-a[k])*(t-k)
    return at(.25),at(.5),at(.75)
def width(seq):
    q1,med,q3=quartiles(seq)
    return q1,med,q3,q3-q1
def arms(row):return row['method'],row['mode']
def check_design(ds,rows):
    ordered=sorted(rows,key=lambda r:(int(r['group']),int(r['slot'])))
    need([(int(r['group']),int(r['slot'])) for r in ordered]==[(g,s) for g in range(36) for s in range(6)],'group and position coverage')
    matrix=[[ARMS.index(arms(r)) for r in ordered[i:i+6]] for i in range(0,216,6)]
    rng=np.random.default_rng(51001+SPECS[ds][0]+8)
    for b in range(6):
        square=matrix[6*b:6*b+6]
        need(all(sorted(row)==list(range(6)) for row in square),'every arm once per group')
        need(all(sorted(col)==list(range(6)) for col in zip(*square)),'each arm once in each position within square')
        transitions=Counter((u,v) for row in square for u,v in zip(row,row[1:]))
        need(len(transitions)==30 and max(transitions.values())==1,'directed predecessor balance within square')
        perm=rng.permutation(6);offset=rng.permutation(6)
        williams=(np.asarray([0,1,-1,2,-2,3])[None,:]+offset[:,None])%6
        need(perm[williams].tolist()==square,'seeded treatment order')
    return dict(groups=36,arms=6,squares=6,each_arm_per_slot=6,each_ordered_pair=6,
                order_sha256=sha(bytes(i for row in matrix for i in row)))

def verify(checks,times,reference,report):
    need(len(times)==432 and len(checks)==12,'row count')
    start={(r['task'],*arms(r)):r for r in checks}
    need(set(start)=={(ds,*arm) for ds in SPECS for arm in ARMS},'equivalence checks')
    report['design']={}
    report['mismatches_with_prior']=[]
    allrows=checks+times
    for ds in SPECS:
        group=[r for r in times if r['task']==ds]
        report['design'][ds]=check_design(ds,group)
        same=[r for r in allrows if r['task']==ds]
        for name,expected in reference[ds].items():
            values={x[name] for x in same}
            need(len(values)==1,('inconsistent identity',ds,name))
            actual=next(iter(values))
            if name.endswith('_sha'):
                need(re.fullmatch('[a-f0-9]{64}',actual),'invalid digest')
                if actual!=expected:report['mismatches_with_prior'].append((ds,name,actual,expected))
            else:need(actual==expected,('workload',ds,name,actual,expected))
    for row in allrows:
        ds=row['task']
        a=start[ds,*arms(row)]
        for name in REQUIRED:
            need(0<=num(row[name])<TOL,('numerical check failed',ds,arms(row),name,row[name]))
        for name in DIAGNOSTICS:need(num(row[name])>=0,('diagnostic',name))
        need(num(row['loss'])>=0 and num(row['grad_norm'])>=0,'invalid loss or gradient norm')
        need(abs(num(a['loss'])-num(row['loss']))<2*TOL,'loss drift between check and timed update')
        if 'ms' in row:need(num(row['ms'])>0,'duration')
    for row in checks:
        need(0<=num(row['raw_gradient_rel'])<TOL,'pre-clipping derivative')
        if row['mode']=='eager':
            need(all(num(row['mode_'+k])==0 for k in NUM+['delta_rel']),'eager self-check')
    for ds in SPECS:
        for m in ('one','two','fft'):
            need(start[ds,m,'eager']['raw_gradient_rel']==start[ds,m,'graph']['raw_gradient_rel'],'preclip reference by method')
    report['max_error']={key:max(num(r[key]) for r in allrows) for key in REQUIRED+DIAGNOSTICS}
    report['max_error']['raw_gradient_rel']=max(num(r['raw_gradient_rel']) for r in checks)
    report['within_run_digests']='verified'
    report['prior_digests']='matched D35 and D38' if not report['mismatches_with_prior'] else 'different session identities'
    report['diagnostic_only']=DIAGNOSTICS

def comparable(times):
    bypath=defaultdict(dict)
    for row in times:bypath[(row['task'],*arms(row))][int(row['group'])]=row
    updates=[];pairs=[];group_rows=[]
    for ds,(t,b,h,l) in SPECS.items():
        workload=dict(task=ds,T=t,B=b,H=h,depth=l,K=8,C=t)
        def measured(path):
            return [bypath[(ds,*path)][g] for g in range(36)]
        for path in ARMS:
            rows=measured(path)
            q1,med,q3,iqr=width(r['ms'] for r in rows)
            updates.append(dict(**workload,method=path[0],mode=path[1],groups=36,q1_ms=q1,median_ms=med,
                q3_ms=q3,iqr_ms=iqr,median_samples_s=1000*b/med))
        for method,ref in PAIRS:
            ids=dict(**workload,method=method[0],mode=method[1],reference=ref[0],reference_mode=ref[1])
            percentages=[]
            for g,(a,z) in enumerate(zip(measured(method),measured(ref))):
                x=num(a['ms']);y=num(z['ms'])
                pct=100*(1-x/y)
                percentages.append(pct)
                group_rows.append(dict(**ids,group=g,slot=int(a['slot']),reference_slot=int(z['slot']),
                                       ms=x,reference_ms=y,saved_ms=y-x,saved_pct=pct))
            q1,med,q3,iqr=width(percentages)
            pairs.append(dict(**ids,groups=36,q1_pct=q1,paired_median_pct=med,q3_pct=q3,iqr_pp=iqr,
                              positive_groups=sum(p>0 for p in percentages),
                              tied_groups=sum(p==0 for p in percentages)))
    need((len(updates),len(pairs),len(group_rows))==(12,14,504),'paired output dimensions')
    return {'arm_times':updates,'paired_summary':pairs,'paired_groups':group_rows}
