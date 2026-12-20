"""Recover prior long-task arms, verify every archived epoch and score new holdouts.
Timings are discarded. The new fits can overlap other jobs.
"""
from pathlib import Path
import long_tasks as lt,train,torch,math,sys,json,numpy as np,gc,os
from core import P, O, SEEDS, SPEC, write, shaf
D=P/'frozen/long';W=P/'models'
base=lt.small
def slow(ds,seed,m):
 n=base(ds,seed,m);T=SPEC[ds][2]
 grid=lambda r:torch.linspace(math.log(r),math.log(2.5),8,device='cuda')
 with torch.no_grad():
  for l in n.layers:l.dend.raw_lam.add_(grid(1./T)-grid(.05))
 return n
def recover(task,tag,T,seed):
 key=f'{task}_{T}_{seed}';dest=O/f'{tag}_{T}_{seed}_heldout.json'
 if dest.exists():return
 lt.O=P/'cache'/'refits'/tag;lt.O.mkdir(exist_ok=True,parents=True)
 train.model=slow if tag=='scaled'else base
 lt.ALL=train.ALL if task=='activity'else ('one',)
 models=[]
 class Collect(train.Arm):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs);models.append(self)
 lt.Arm=Collect
 # If interrupted after a training pass, retain the previous log and use a fresh temporary directory.
 if (lt.O/(key+'.json')).exists():
  import tempfile
  lt.O=Path(tempfile.mkdtemp(dir=lt.O))
 lt.fit(task,T,seed)
 old=D/(('scaled_' if tag=='scaled'else '')+key+'_predictions.npz')
 with np.load(old)as u,np.load(lt.O/(key+'_predictions.npz'))as v:
  diffs={m:int(np.count_nonzero(u[m]!=v[m]))for m in (*lt.ALL,'target','subject')}
  assert max(diffs.values())==0 and len(models)==len(lt.ALL),(key,diffs)
 if task=='activity':
  dev=np.load(P/'cache'/f'activity{T}.npz')
  z=np.load(P/'cache'/f'activity_test{T}.npz')
  cal=torch.as_tensor(dev['train_x'],device='cuda');v=torch.from_numpy(z['x']);y=z['y'];g=z['g']
 else:
  z=np.load(O/'quartets_main.npz');idx=z['ids'];idx=np.column_stack((idx[:,:T//100-1],idx[:,-1]))
  y=z['target'];g=z['speaker']
  from cue_test import raw_input
  w=raw_input('fixed')
  # Batch separately to bound the memory of inference on entire sequences.
  v=None
  td=np.load(P/'cache/equality.npz');ix=td['train_ids'].reshape(16,16,4,8)[:,0].reshape(64,8)
  ix=np.column_stack((ix[:,:T//100-1],ix[:,-1]))
  cal=torch.as_tensor(td['x'][ix].reshape(64,T,70),device='cuda').float()
 targets=torch.as_tensor(y,device='cuda')
 state={};rep={};records=dict(target=y,subject=g)
 for a in models:
  m=a.m
  if task=='activity':pred=a.evaluate(cal,v,targets,5.)[1].cpu().numpy()
  else:
   pred=[]
   with torch.no_grad():
    stats=train.netcall(a.n,cal,'inference',5.,100,calc=True)[2]
    for j in range(0,len(idx),128):
     seq=w[idx[j:j+128]].reshape(-1,T,70)
     z0=train.netcall(a.n,seq.float(),'inference',5.,100,stats=stats)[0]
     pred.append(z0.argmax(1).cpu().numpy())
   pred=np.concatenate(pred)
  correct=pred==y;records[m]=pred.astype('uint8')
  rep[m]=dict(n=len(y),correct=int(correct.sum()),percent=100*float(correct.mean()),by_subject={int(s):100*float(correct[g==s].mean())for s in np.unique(g)},digest=train.digest(a.n))
  state[m]={k:t.cpu()for k,t in a.n.state_dict().items()}
 np.savez_compressed(dest.with_suffix('.npz'),**records)
 if task=='activity':assert np.array_equal(records['bptt'],records['remat'])
 ck=W/f'{tag}_{T}_{seed}.pt';torch.save(state,ck)
 write(dest,dict(heldout=rep,seed=seed,task=task,tag=tag,T=T,dev_mismatches=diffs,prior=shaf(old),source=shaf(P/'long_test.py'),sha=shaf(ck)))
 print('HELDOUT',tag,T,seed,rep['one']['percent'],flush=True)
 models.clear()
if __name__=='__main__':
 for tag in sys.argv[1:]or ['activity']:
  task='activity'if tag=='activity'else'equality'
  for T in ([100,400,1600]if task=='activity'else[800,400,200]):
   for seed in SEEDS:
    recover(task,tag,T,seed);gc.collect();torch.cuda.empty_cache()
