"""Recompute storage formulas and verify every archived numerical assertion."""
from pathlib import Path
import sys,csv
base=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else base/'irregular'
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
a=rows(base/'results.csv')
b=rows(folder/'paired.csv')
c=rows(folder/'file_replay.csv')
assert (len(a),len(b),len(c))==(12,36,6)
sizes={100,1600,25600}
clocks={'unit','irregular'}
methods={'one_reverse','two_traces','two_buffer','two_block100','two_block256','two_block512'}
def verify(row):
    t=int(row['T'])
    name=row['schedule']
    nclocks=4 if row.get('clock')=='irregular' else 1
    assert t in sizes and name in methods
    # A bank's H x K array occupies 2048 bytes, while an H row uses 512.
    bank=64*4*8
    vec=64*8
    coeff=2*4*bank*nclocks
    one=name=='one_reverse'
    trace=name=='two_traces'
    c=0 if one or trace else min(t,int(name[9:]) if name.startswith('two_block') else t)
    # Each layer owns m, h0, Q, the two parameter gradients and either
    # the two derivative states or the pair of forward states (h,e).
    # Buffering methods retain an extra terminal Q within each block.
    scratch=vec+2*(3 if one else 2)*bank
    fixed=coeff+2*((7+int(c>0))*bank+vec)+scratch
    history=4*bank*t if trace else 2*vec*c
    checkpoints=2*bank*((t-1)//c) if c else 0
    fields=dict(in_rows=t,out_rows=t,dx_lag=0,full_history_arrays=4 if trace else 2*int(c==t),
        g_rows_per_bank=c,g_max_lag=max(c-1,0),state_rebuilds_per_bank=t if c else 0,
        x_reads_per_bank=0 if trace else t,fixed_incl_scratch=fixed,scratch=scratch,
        history=history,checkpoints=checkpoints,workspace=fixed+history+checkpoints,
        source=vec,external_tapes=2*t*vec)
    if 'clock' in row:
        fields['coeff_bytes']=coeff
    for key,val in fields.items():
        assert int(row[key])==val,(key,row[key],val)
    for key in ('joint_rel','complex_rel'):
        assert 0<=float(row[key])<1.e-10
    for key in ('max_abs_rate','max_abs_mix','max_abs_entry','max_abs_x'):
        assert 0<=float(row[key])<1.e-8
for r in a+b:
    verify(r)
indexed={(r['clock'],int(r['T']),r['schedule']):r for r in b}
assert set(indexed)=={(clock,t,kind) for clock in clocks for t in sizes for kind in methods}
if len(sys.argv)==1:
    for r in a:
        other=indexed['unit',int(r['T']),r['schedule']]
        assert all(other[k]==value for k,value in r.items())
for r in c:
    t=int(r['T'])
    pair=indexed[r['clock'],t,'one_reverse']
    assert r['digest']==pair['digest'] and len(r['digest'])==64
    assert int(r['input_gradient_rows'])==t
    assert r['disk_bytes']==pair['external_tapes']
    assert r['workspace']==pair['workspace']
    assert int(r['explicit_io_rows'])==3*64*8
    assert int(r['workspace_plus_io'])==int(r['workspace'])+int(r['explicit_io_rows'])
print('12 initial checks, 36 paired schedule checks and 6 streaming digest checks passed.')
import math
opt=rows(base/'optimum'/'optimal.csv')
assert len(opt)==6 and {(r['clock'],int(r['T'])) for r in opt}=={(k,t) for k in clocks for t in sizes}
for r in opt:
    t=int(r['T'])
    c=int(r['C'])
    assert c*c==4*t and t%c==0
    assert int(r['enumerated'])==t
    costs=[j+4*((t-1)//j) for j in range(1,t+1)]
    assert min(costs)==int(r['extra_kib'])==4*math.isqrt(t)-4
    assert costs.index(min(costs))+1==c and costs.count(min(costs))==1
    assert int(r['one_reverse'])==int(indexed[r['clock'],t,'one_reverse']['workspace'])
    assert int(r['workspace'])==int(r['one_reverse'])+1024*min(costs)
    assert int(r['history'])==1024*c and int(r['checkpoints'])==4096*(t//c-1)
    assert int(r['g_rows_per_bank'])==c and int(r['g_max_lag'])==c-1
    assert int(r['in_rows'])==t==int(r['out_rows']) and int(r['dx_lag'])==0
    assert 0<=float(r['joint_rel'])<1.e-10
    assert all(0<=float(r['max_abs_'+k])<1.e-8 for k in ('entry','rate','mix','x'))
print('6 optimized sensitivities checked against all integer block lengths.')
for clock in sorted(clocks):
    x=[r for r in b if r['clock']==clock]
    print(clock,'one-scan worst relative error',max(float(r['joint_rel']) for r in x if r['schedule']=='one_reverse'))
    print(clock,'all-schedule worst relative error',max(float(r['joint_rel']) for r in x))
    for t in sorted(sizes):
        print(t,{v['schedule']:int(v['workspace'])/1024 for v in x if int(v['T'])==t},'KiB')
