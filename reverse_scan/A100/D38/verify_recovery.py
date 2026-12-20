"""Check shared records without loading the GPU or training data."""
import json
from . import verify_fixed as v
from .verify_fixed import need,num,key,searchkey,SPECS,KS,METHODS,PAIRS
ID=('task','K','method','C','selection')
def name_tag(tag):return dict(zip(ID,tag))
def selection_map(choices):
    return {(*key(f),s):f for (ds,k,m,s),f in choices.items()
            if s!='full' and not(s=='speed' and int(f['memory_chosen']))}

def phase_check(row,tag,ref,setup,repeat):
    ds,k,m,c,selection=tag
    t,_,_,b0,_,quantum,train_n,_=SPECS[ds]
    cap=setup['cap_MiB']
    b=int(row['B'])
    need(searchkey(row)==tag and int(row['T'])==t and int(row['cap_MiB'])==cap,'task, selection, C or common cap')
    need(int(row['seed'])==51001 and row['weights_sha']==ref['weights_sha'],'changed model')
    need(b>=b0 and b%quantum==0 and int(row['repeated'])==max(0,b-train_n),'batch grid or cyclic count')
    status=row['status']
    if status!='external_pressure':
        need(num(row['free_before_MiB'])>=cap+max(1024,setup['reserve_MiB']*.5),'external pressure')
    guard=v.guard(ds,k,b,m,c,cap)
    if guard and status!='external_pressure':need(guard==status,('guard',tag,status))
    if status=='ok':
        times=json.loads(row['ms_json'])
        need(len(times)==(5 if repeat else 1),'wrong measured updates per successful trial')
        v.check_timing(row,times)
        need(0<num(row['peak_MiB'])<=num(row['reserved_MiB'])<=cap+.001,'allocator budget')
        need(0<=num(row['extra_MiB'])<=num(row['peak_MiB']),'incremental memory')
        need(num(row['grad_norm'])>=0 and num(row['loss'])>=0,'loss or gradient')
    else:
        need(status in v.FAILS|{'runtime_error','external_pressure'} and not row['ms_json'] and not row['median_ms'],'failure mistaken for timing')
        if not guard and status!='external_pressure':
            need(status in {'allocator_oom','library_allocation_limit','index_limit','runtime_error'} and row['detail'],'unexplained failure')
    return status

def verify_interrupted(tag,ref,events,setup):
    """Replay the original single-update grid up to the actual interruption."""
    ds=tag[0];lo=SPECS[ds][3];q=SPECS[ds][5];hi=None
    reason=None
    for n,e in enumerate(events):
        b=int(e['B']);phase=e['phase']
        if hi is None:
            need((phase,b)==('grow',2*lo),('original grow',tag,b))
        elif hi-lo>max(q,.05*lo):
            need((phase,b)==('bisect',(lo+hi)//(2*q)*q),('original bisect',tag,b))
        else:
            need((phase,b)==('confirm',lo) and n==len(events)-1,('original final trial',tag,b))
        status=phase_check(e,tag,ref,setup,phase=='confirm')
        if phase=='confirm':
            need(status!='ok',('original confirmation cannot be replaced',tag))
            break
        if status in ('runtime_error','external_pressure'):
            need(n==len(events)-1,'a runtime error was used as a bound')
            break
        if status=='ok':lo=b
        else:hi=b;reason=status
    failed=events[-1] if events and events[-1]['phase']=='confirm' and events[-1]['status'] in v.FAILS else None
    return dict(**name_tag(tag),single_ok_B=lo,single_upper_B=hi,single_limit=reason,
                failed_confirmation_B=int(failed['B']) if failed else None,
                failed_confirmation_status=failed['status'] if failed else None,
                previous_attempts=len(events))

def repeat_search(tag,ref,setup,old,attempts,r):
    ds,k,m,c,s=tag
    t,_,_,b0,_,q,_,_=SPECS[ds]
    prior=old[-1] if old and old[-1]['phase']=='confirm' and old[-1]['status'] in v.FAILS else None
    upper=int(prior['B']) if prior else None
    upper_status=prior['status'] if prior else None
    upper_origin='original_confirmation' if prior else None
    descend=sorted({b0}|{int(e['B']) for e in old if e['status']=='ok' and upper and int(e['B'])<upper},reverse=True)
    lower=None;best=None
    for e in attempts:
        b=int(e['B']);phase=e['phase']
        if lower is None:
            need(descend and phase=='repeat_down' and b==descend.pop(0),('recovery descent',tag,b))
        elif upper is None:
            need((phase,b)==('repeat_grow',2*lower),('recovery growth',tag,b))
        else:
            need(upper-lower>max(q,.05*lower) and lower<b<upper and
                 (phase,b)==('repeat_bisect',(lower+upper)//(2*q)*q),('recovery bisection',tag,b,lower,upper))
        status=phase_check(e,tag,ref,setup,True)
        if status=='ok':
            lower=b;best=e
        else:
            need(status in v.FAILS,'external pressure or runtime error is not an upper bound')
            upper=b;upper_status=status;upper_origin='recovery'
    need(lower and upper and lower<upper and (upper-lower)<=max(q,.05*lower),('open repeat bracket',tag,lower,upper))
    need(int(r['B'])==lower and int(r['upper_B'])==upper and r['limit']==upper_status and int(r['quantum'])==q,('repeat bracket',tag))
    need(all(r[f]==v0 for f,v0 in best.items()),('result must exactly reproduce largest confirmed trial',tag))
    need(num(r['seconds'])>0,'search seconds')
    return dict(task=ds,T=t,K=k,method=m,C=c,selection=s,B=lower,upper_B=upper,
                gap_pct=100*(upper-lower)/lower,quantum=q,limit=upper_status,
                upper_kind='guard' if v.guard(ds,k,upper,m,c,setup['cap_MiB']) else 'runtime',
                attempts=len(old)+len(attempts),confirmed_updates=5,duplicates=int(r['repeated']),
                cap_MiB=setup['cap_MiB'],median_ms=num(r['median_ms']),samples_s=num(r['samples_s']),
                peak_MiB=num(r['peak_MiB']),reserved_MiB=num(r['reserved_MiB'])),upper_origin

def annotate(row,source,upper_origin):
    protocol='single_update' if source=='original' else 'repeat_protocol'
    return dict(**row,source=source,upper_origin=upper_origin,
                upper_protocol='guard' if row['upper_kind']=='guard' else protocol)

def compare(choices,checked):
    def lookup(ds,k,m,sel):
        f=choices[ds,k,m,sel]
        return checked[(*key(f),'memory' if int(f['memory_chosen']) else 'speed')]
    comparisons=[]
    for ds in SPECS:
        for k in KS:
            for sel in ['memory','speed']:
                for method,ref in PAIRS:
                    a=lookup(ds,k,method,sel);b=lookup(ds,k,ref,sel)
                    ratio=a['B']/b['B']
                    comparisons.append(dict(task=ds,T=a['T'],K=k,selection=sel,method=method,reference=ref,
                        C=a['C'],reference_C=b['C'],actual_selection=a['selection'],actual_reference_selection=b['selection'],
                        source=a['source'],reference_source=b['source'],B=a['B'],reference_B=b['B'],
                        upper_B=a['upper_B'],reference_upper_B=b['upper_B'],limit=a['limit'],reference_limit=b['limit'],
                        upper_kind=a['upper_kind'],reference_upper_kind=b['upper_kind'],
                        upper_protocol=a['upper_protocol'],reference_upper_protocol=b['upper_protocol'],
                        batch_ratio=ratio,batch_gain_pct=100*(ratio-1),samples_s=a['samples_s'],reference_samples_s=b['samples_s'],
                        throughput_ratio=a['samples_s']/b['samples_s'],cap_MiB=a['cap_MiB']))
    return comparisons
