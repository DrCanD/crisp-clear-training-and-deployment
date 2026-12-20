"""Exploratory order check at calibrated audio and gesture block lengths.
After the serial sweep, SHD and SSC had opposite rankings. Do not reuse these
additional timings for tuning. Only the published calibrated choices are loaded.
One matched input/mask and seed per task. Not an accuracy or a memory run.
"""
from pathlib import Path
import csv,statistics as st,itertools,random,sys
P=Path(__file__).resolve().parent;R=P/'results'
def read(p):
 with p.open(encoding='utf8')as f:return list(csv.DictReader(f))
def selected(task):
 rows=[r for r in read(R/'memory_caps.csv')if r['task']==task and r['arm'] in ('fast_bptt','two','one') and int(r['cap_MiB'])==dict(shd=512,ssc=512,dvs=64)[task]]
 assert len(rows)==3 and all(r['C'] for r in rows)
 return {r['arm']:(r['implementation'],int(r['C']))for r in rows}
def measure():
 import torch,core,train
 from device import clean,init_minibatch
 allrows=[]
 def one(ds):
  opts=selected(ds);names=['fast_bptt','two','one'];x,y,mm=init_minibatch(ds,128,256)
  lr=torch.tensor(.0015,device='cuda');beta=torch.ones((),device='cuda')
  arms=[train.Arm(ds,51001,opts[k][0],x,y,beta,lr,mm,opts[k][1])for k in names]
  assert len({a.ini for a in arms})==1 and len({a.initial_loss for a in arms})==1
  rng=random.Random(52399);events=[]
  for group in range(-2,12):
   perms=list(itertools.permutations(range(3)));rng.shuffle(perms)
   for step,p in enumerate(perms):
    ev=[train.event()for _ in range(4)]
    events.append((group,step,p,ev))
  for *_,events_at_step in events:
   for ev in events_at_step:ev.record()
  core.sync()
  for group,step,p,ev in events:
   ev[0].record()
   for i,k in enumerate(p):
    arms[k].graph.replay();ev[i+1].record()
  core.sync()
  assert all(torch.isfinite(a.l).item()for a in arms)
  for group,step,p,ev in events:
   for i,k in enumerate(p):
    name=names[k];m,c=opts[name]
    allrows.append(dict(task=ds,group=group,step=step,slot=i,arm=name,implementation=m,C=c,ms=ev[i].elapsed_time(ev[i+1])))
 for ds in ['shd','ssc','dvs']:
  clean();one(ds);clean();core.csvout(R/'order_check.csv',allrows);print('ORDER',ds,flush=True)
def summarize():
 q=read(R/'order_check.csv');assert len(q)==3*14*6*3;out=[]
 for ds in ['shd','ssc','dvs']:
  cfg=selected(ds);z=[]
  for k in range(-2,12):
   rows=[r for r in q if r['task']==ds and int(r['group'])==k];a={}
   for name,(m,C)in cfg.items():
    rr=[r for r in rows if r['arm']==name]
    assert len(rr)==6 and sorted(int(r['slot'])for r in rr)==[0,0,1,1,2,2]
    assert all(r['implementation']==m and int(r['C'])==C and float(r['ms'])>0 for r in rr)
    a[name]=st.mean(float(r['ms'])for r in rr)
   if k>=0:z.append(a)
  for ref in ['fast_bptt','two']:
   v=[100*(1-r['one']/r[ref])for r in z]
   out.append(dict(task=ds,reference=ref,implementation=cfg[ref][0],ref_C=cfg[ref][1],one_C=cfg['one'][1],groups=len(v),median_one_ms=st.median(r['one']for r in z),median_ref_ms=st.median(r[ref]for r in z),median_gain=st.median(v),minimum=min(v),maximum=max(v),wins=sum(x>0 for x in v)))
 with (P/'tables'/'order_summary.csv').open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
 for r in out:print(r['task'],r['reference'],round(r['median_gain'],3),r['wins'])
if __name__=='__main__':
 if '--check-only'not in sys.argv:measure()
 summarize()
