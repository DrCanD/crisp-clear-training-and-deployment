"""Independent audit of paired.csv. Python standard library only."""
import sys
import csv
import itertools
from pathlib import Path

base=Path(__file__).resolve().parent
Tset=(100,400,1600)
clocks=('unit','irregular')
methods=('serial','two_affine','reverse_tree')
seeds=(4701,4702,4703)
f=64*4*8
v=64*8

def levels(n):
    if n<2:
        return []
    return [n//2]+levels(n//2)+([(n-1)//2] if n>=3 else [])

def audit(t,clock,method,group):
    assert sorted(int(q['seed']) for q in group)==list(seeds)
    u=(clock=='irregular')
    common=t*(2*v+8)+(3+4*(4 if u else 1))*f
    output=v*t+3*f
    if method=='serial':
        estimate=t*v+7*f
        phase='local_reverse'
        scans=0
        largest=t*v
        widths=[]
    else:
        # Top-level interleave. For p-component scans the reduced, odd and
        # even tensors each occupy p*T/2 map rows. The outputs occupy p*T.
        # The input leaves and live rows outside this recursion are added next.
        p=2 if method=='two_affine' else 4
        interleave=(3*p*t//2+p*t)*f
        leaf_count=p//2*(1+int(u))
        persistent=t*(f if p==2 else v)
        estimate=interleave+leaf_count*t*f+persistent+8*t
        phase='reverse_affine' if p==2 else 'reverse_augmented'
        scans=2 if p==2 else 1
        largest=t*f
        widths=levels(t)
    for q in group:
        assert q['peak_phase']==phase
        assert int(q['inputs'])==common
        assert int(q['outputs'])==output
        assert int(q['peak'])==estimate
        assert int(q['largest_new_storage'])==largest
        assert int(q['serial_steps'])==(0 if scans else t)
        assert int(q['scans'])==scans
        assert int(q['levels_per_scan'])==len(widths)
        assert list(map(int,q['level_widths'].split()))==widths
        assert int(q['maps_per_scan'])==sum(widths)
        assert 0<=float(q['joint_relative'])<1.e-10
        for k in ('x','r','m','entry'):
            assert 0<=float(q['max_abs_'+k])<1.e-9
    return [t,clock,method,len(group),common,output,estimate,
            f'{estimate/2**20:.9f}',scans,len(widths),sum(widths),
            max(float(q['joint_relative']) for q in group)]

def main():
    path=base/'paired.csv'
    if len(sys.argv)>1 and sys.argv[1]!='--write':
        path=Path(sys.argv[1])
    with path.open() as f0:
        records=list(csv.DictReader(f0))
    assert len(records)==54
    table=[['T','clock','schedule','seeds','input_bytes','output_bytes','peak_bytes',
            'peak_MiB','scans','levels_per_scan','maps_per_scan','worst_relative']]
    for t,c,m in itertools.product(Tset,clocks,methods):
        selected=[q for q in records if (int(q['T']),q['clock'],q['schedule'])==(t,c,m)]
        table.append(audit(t,c,m,selected))
    if '--write' in sys.argv:
        with (base/'summary.csv').open('w',newline='') as f0:
            csv.writer(f0).writerows(table)
    if path==base/'paired.csv':
        with (base/'summary.csv').open() as f0:
            assert list(csv.reader(f0))==[list(map(str,r)) for r in table]
    print('Verified 54 paired records, peak storage, 18 groups and all prefix levels.')
    print('Largest joint relative error',max(float(q['joint_relative']) for q in records))

if __name__=='__main__':
    main()
