"""Check shared records without loading the GPU or training data."""
import collections, csv, hashlib, io, json, math, re, statistics
SPECS={'shd':(100,256,4,128,(10,25,100),32,7340,700),
       'activity':(1600,64,2,8,(100,400,1600),2,40,21)}
KS=(1,4,8,16,32)
METHODS=('bptt','remat','two','one','fft')
PAIRS=[(m,r) for m in ('one','two') for r in ('bptt','remat','fft')]+[('one','two')]
STAGES={'warm':3,'calibration':5,'eval':26}
THRESHOLD=1e-4
KEYS=('task','K','method','C')
FAILS={'allocator_oom','library_allocation_limit','index_limit','fft_index_limit','budget_lower_bound'}

def need(ok,why):
    if not ok:raise ValueError(str(why))
def sha(blob):return hashlib.sha256(blob).hexdigest()
def num(v):
    f=float(v)
    need(math.isfinite(f),('nonfinite',v))
    return f
def near(a,b,what):
    need(math.isclose(num(a),num(b),rel_tol=1e-9,abs_tol=1e-9),(what,a,b))
def summ(seq):
    values=sorted(num(x) for x in seq)
    def q(p):
        x=(len(values)-1)*p
        a,b=math.floor(x),math.ceil(x)
        return values[a]+(x-a)*(values[b]-values[a])
    return q(.25),q(.5),q(.75)
def check_timing(row,seq):
    need(all(num(ms)>0 for ms in seq),'non-positive duration')
    low,mid,high=summ(seq)
    for key,val in [('q1_ms',low),('median_ms',mid),('q3_ms',high),('iqr_ms',high-low),
                    ('samples_s',int(row['B'])*1000/mid)]:near(row[key],val,key)
def key(row):return (row['task'],int(row['K']),row['method'],int(row['C']))
def searchkey(row):return (*key(row),row['selection'])
def unique(rows,func):
    out={}
    for r in rows:
        k=func(r);need(k not in out,('duplicate',k));out[k]=r
    return out
def group(rows,func):
    out=collections.defaultdict(list)
    for r in rows:out[func(r)].append(r)
    return dict(out)
def verify_fixed(setup,tables,report,outputs):
    fixed=unique(tables['fixed'],key)
    timings=group(tables['times'],key)
    plan={(ds,k,m,c) for ds,(t,_,_,_,grid,*_) in SPECS.items() for k in KS for m in METHODS for c in ((t,) if m=='fft' else grid)}
    need(set(fixed)==set(timings)==plan and len(tables['times'])==4420,('fixed paths',len(fixed),len(timings),sorted(plan-set(fixed))))
    seen_orders=group(tables['times'],lambda r:(r['task'],int(r['K']),r['stage'],int(r['group'])))
    for _,block in seen_orders.items():
        need(sorted(int(r['slot']) for r in block)==list(range(13)),'position imbalance')
    for ds in SPECS:
        for k in KS:
            for i in range(13):
                orders=[[key(x) for x in sorted(seen_orders[(ds,k,'eval',j)],key=lambda r:int(r['slot']))] for j in (i,i+13)]
                need(orders[0]==orders[1][::-1],('evaluation order',ds,k,i))
    eval_ms={}
    for path,f in fixed.items():
        ds,k,m,c=path
        t,h,depth,b,*_=SPECS[ds]
        need((int(f['T']),int(f['H']),int(f['depth']),int(f['B']),int(f['seed']))==(t,h,depth,b,51001),path)
        need(all(re.fullmatch(r'[a-f0-9]{64}',f[name]) for name in ('batch_sha','weights_sha')),'batch hash')
        need(0<=num(f['gradient_rel'])<THRESHOLD and 0<=num(f['logit_rel'])<THRESHOLD,('gradient or output mismatch',path))
        block=timings[path]
        stages=group(block,lambda r:r['stage'])
        need(set(stages)==set(STAGES),('stages',path))
        for stage,n in STAGES.items():
            need(sorted(int(r['group']) for r in stages[stage])==list(range(n)),(path,stage))
        for r in block:
            need(int(r['T'])==t and int(r['B'])==b and num(r['ms'])>0 and num(r['grad_norm'])>=0 and abs(num(r['loss'])-num(f['loss']))<2*THRESHOLD,path)
            need(0<num(r['base_MiB'])<=num(r['peak_MiB'])<=num(r['reserved_MiB'])<=setup['cap_MiB']+.001,('fixed memory',path))
            near(r['extra_MiB'],num(r['peak_MiB'])-num(r['base_MiB']),'extra MiB')
        ev=sorted(stages['eval'],key=lambda r:int(r['group']));cal=stages['calibration']
        need(sorted(int(r['slot']) for r in ev)==sorted(list(range(13))*2),('evaluation slots',path))
        eval_ms[path]=[num(r['ms']) for r in ev]
        check_timing(f,eval_ms[path])
        near(f['cal_ms'],statistics.median(num(r['ms']) for r in cal),'calibration median')
        for col,src,records in [('peak_MiB','peak_MiB',cal),('eval_peak_MiB','peak_MiB',ev),
                                ('reserved_MiB','reserved_MiB',cal+ev),('extra_MiB','extra_MiB',ev)]:
            near(f[col],max(num(r[src]) for r in records),col)
        need(int(f['full_block'])==int(c==t),'full block flag')
    report['max_gradient_rel']=max(num(r['gradient_rel']) for r in fixed.values())
    report['max_logit_rel']=max(num(r['logit_rel']) for r in fixed.values())
    selections={}
    for ds in SPECS:
        for k in KS:
            sub=[f for path,f in fixed.items() if path[:2]==(ds,k)]
            need(all(len({r[col] for r in sub})==1 for col in ('weights_sha','batch_sha','parameters')),('unmatched runs',ds,k))
            ref=next(r for r in sub if r['method']=='remat' and int(r['C'])==int(r['T']))
            need(all(abs(num(r['loss'])-num(ref['loss']))<THRESHOLD for r in sub),('loss',ds,k))
            for m in METHODS:
                paths=[r for r in sub if r['method']==m]
                cal=lambda r:(num(r['cal_ms']),int(r['C']))
                speed=min(paths,key=cal)
                memory=min(paths,key=lambda r:(num(r['peak_MiB']),*cal(r)))
                full=next(r for r in paths if int(r['full_block']))
                for r in paths:
                    need(int(r['chosen'])==int(r is speed) and int(r['memory_chosen'])==int(r is memory),('block choice',key(r)))
                for s,r in [('full',full),('memory',memory),('speed',speed)]:selections[ds,k,m,s]=r
    report['extra_speed_searches']=sum(1 for p,f in fixed.items() if int(f['chosen']) and not int(f['memory_chosen']))
    outputs['fixed_130']=[fixed[k] for k in sorted(fixed)]
    paired=[]
    for ds in SPECS:
        for k in KS:
            for select in ['memory','speed','full']:
                for method,ref in PAIRS:
                    a=selections[ds,k,method,select];b=selections[ds,k,ref,select]
                    reductions=[100*(1-x/y) for x,y in zip(eval_ms[key(a)],eval_ms[key(b)])]
                    p25,med,p75=summ(reductions)
                    paired.append(dict(task=ds,T=int(a['T']),B=int(a['B']),K=k,selection=select,method=method,reference=ref,
                      C=int(a['C']),reference_C=int(b['C']),groups=len(reductions),median_ms=num(a['median_ms']),
                      reference_ms=num(b['median_ms']),paired_q1_pct=p25,paired_median_pct=med,paired_q3_pct=p75,
                      paired_iqr_pct=p75-p25,positive_groups=sum(x>0 for x in reductions),
                      peak_MiB=num(a['eval_peak_MiB']),reference_peak_MiB=num(b['eval_peak_MiB']),
                      peak_saved_pct=100*(1-num(a['eval_peak_MiB'])/num(b['eval_peak_MiB'])),
                      cal_peak_saved_pct=100*(1-num(a['peak_MiB'])/num(b['peak_MiB']))))
    outputs['fixed_pairs']=paired
    report['fixed_checks']='passed'
    return selections

def guard(ds,k,b,m,c,cap):
    t,h,depth,_,_,_,_,width=SPECS[ds]
    if m!='fft' and ((b+1)*c*h>=2**31 or b*h*64>=2**31 or b*c*h*k>=2**63):return 'index_limit'
    if m=='fft' and (b*h>=2**31 or 2*t>=2**31):return 'fft_index_limit'
    minimum=4*b*t*(width+h*depth+h+(h*depth*k if m=='bptt' else 0))
    return 'budget_lower_bound' if minimum>cap*(2**20) else None

def verify_search(tag,reference,events,result,setup):
    ds,k,m,c,selection=tag
    t,_,_,b0,_,q,train_n,_=SPECS[ds]
    cap=setup['cap_MiB']
    lower=b0;upper=None;status=None;confirmed=False
    for i,r in enumerate(events):
        b=int(r['B']);phase=r['phase'];code=r['status']
        need(int(r['T'])==t and int(r['cap_MiB'])==cap and int(r['seed'])==51001 and r['weights_sha']==reference['weights_sha'],'trial identity')
        need(int(r['repeated'])==max(0,b-train_n) and b%q==0,'cyclic training rows or batch grid')
        need(num(r['free_before_MiB'])>=cap+max(1024,setup['reserve_MiB']*.5),'physical memory changed')
        if upper is None:
            need((b,phase)==(2*lower,'grow'),('growth',tag,b,lower,phase))
        elif upper-lower>max(q,.05*lower):
            target=(lower+upper)//(2*q)*q
            need((b,phase)==(target,'bisect') and lower<b<upper,('bisection',tag,b,lower,upper,phase))
        else:
            need(phase=='confirm' and b==lower and i==len(events)-1 and code=='ok',('confirmation',tag,b))
            confirmed=True
        bound=guard(ds,k,b,m,c,cap)
        if bound:need(code==bound,('guard',tag,b,bound,code))
        if code=='ok':
            times=json.loads(r['ms_json'])
            need(len(times)==(5 if phase=='confirm' else 1),('trial timing count',tag,b,phase))
            check_timing(r,times)
            need(0<num(r['peak_MiB'])<=num(r['reserved_MiB'])<=cap+.001 and 0<=num(r['extra_MiB'])<=num(r['peak_MiB']),('capacity memory',tag,b))
            need(num(r['grad_norm'])>=0 and num(r['loss'])>=0,'nonfinite confirmation')
            lower=b
        else:
            need(code in FAILS and not r['ms_json'] and not r['median_ms'],('failed trial',tag,b,code))
            if not bound:
                need(code in ('allocator_oom','library_allocation_limit','index_limit') and bool(r['detail']),('unexplained failure',tag,b,code))
            upper=b;status=code
    need(confirmed and lower<upper and (upper-lower)<=max(q,.05*lower),('unclosed search',tag,lower,upper))
    need(int(result['B'])==lower and int(result['upper_B'])==upper and int(result['quantum'])==q and result['limit']==status,'bracket mismatch')
    need(all(result[k]==v for k,v in events[-1].items()),('confirmation fields',tag))
    need(num(result['seconds'])>0,'elapsed search time')
    reason='guard' if guard(ds,k,upper,m,c,cap) else 'runtime'
    return dict(task=ds,T=t,K=k,method=m,C=c,selection=selection,B=lower,upper_B=upper,
             gap_pct=100*(upper-lower)/lower,quantum=q,limit=status,upper_kind=reason,
             attempts=len(events),confirmed_updates=5,duplicates=int(result['repeated']),cap_MiB=cap,
             median_ms=num(result['median_ms']),samples_s=num(result['samples_s']),peak_MiB=num(result['peak_MiB']),
             reserved_MiB=num(result['reserved_MiB']))
