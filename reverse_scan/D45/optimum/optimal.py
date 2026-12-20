"""Enumerate all integer capacities and run the analytical optimum on both clocks."""
import csv
import math
import sys
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'irregular'))
from paired import CLOCKS,LENGTHS,generate,reference,run

def optimum(t):
    cost=lambda c:c+4*((t-1)//c)
    c=2*math.isqrt(t)
    assert c*c==4*t and t%c==0
    minimum=min(cost(z) for z in range(1,t+1))
    assert minimum==4*math.isqrt(t)-4
    assert [z for z in range(1,t+1) if cost(z)==minimum]==[c]
    return c,minimum

def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('optimal_rerun.csv')
    with (base.parent/'irregular'/'paired.csv').open() as f:
        baseline={(x['clock'],int(x['T'])):int(x['workspace'])
                  for x in csv.DictReader(f) if x['schedule']=='one_reverse'}
    reports=[]
    for clock,dt in CLOCKS.items():
        for T in LENGTHS:
            C,kib=optimum(T)
            params,x=generate(T)
            tapes,grads,dx,g=reference(params,x,dt)
            for tape in tapes:
                tape.flags.writeable=False
            del g
            row=run(params,tapes,grads,dx,f'two_block{C}',dt)
            row.update(clock=clock,C=C,enumerated=T,extra_kib=kib,one_reverse=baseline[clock,T])
            assert row['workspace']==row['one_reverse']+1024*kib
            assert row['history']==1024*C and row['checkpoints']==4096*(T//C-1)
            reports.append(row)
            print(clock,T,C,kib,row['workspace']/1024,row['joint_rel'],flush=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
if __name__=='__main__':
    main()
