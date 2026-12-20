"""Balanced delayed-equality and continuous native-rate development experiments."""
from core import *
import train, argparse
from train import ALL,Arm,balanced,event,digest
H=64
def small(ds,seed,m):return model(ds,seed,m,H=H)
# The in-house parallel control is initialized by train.setup from a LIF network.
# Its call to model is redirected in this process only, so all arms have H=64.
train.model=small
def materialize(task,T):
 if task=='activity':
  z=np.load(P/'cache'/('activity%d.npz'%T))
  return [torch.from_numpy(z[k]).cuda() for k in ['train_x','train_y','valid_x','valid_y']],z['valid_speakers'],None
 z=np.load(P/'cache'/'equality.npz')
 w=torch.from_numpy(z['x']).cuda()
 def get(part,shuf=False):
  a=z[part+'_ids'].copy()
  if shuf:a[:,0]=z[part+'_shuffle']
  idx=np.column_stack((a[:,:T//100-1],a[:,-1]))
  return w[torch.as_tensor(idx,device='cuda')].flatten(1,2),torch.as_tensor(z[part+'_y'],device='cuda')
 x,y=get('train');v,t=get('valid');sh=get('valid',True)[0]
 assert torch.equal(sh[0::4],sh[2::4]) and torch.equal(sh[1::4],sh[3::4])
 last=v.clone();last[:,:-100]=0
 assert torch.equal(last[0::4],last[2::4]) and torch.equal(last[1::4],last[3::4])
 return [x,y,v,t],z['valid_speakers'],{'last_only':last,'permuted':sh}
def fit(task,T,seed):
 f=O/f'{task}_{T}_{seed}.json'
 if f.exists():return
 print('SETUP',task,T,seed,flush=True)
 data,who,controls=materialize(task,T);tx,ty,v,t=data
 N,_,dim=tx.shape;C=100;L=2
 if task=='activity':B,E,classes=8,32,10;cal=tx.float()
 else:B,E,classes=32,16,2;cal=tx.reshape(16,16,4,T,dim)[:,0].reshape(64,T,dim).float()
 SPEC[task]=(dim,classes,T,L,C,E,None)
 steps=N//B;assert steps*B==N
 gen=torch.Generator(device='cuda').manual_seed(seed+340)
 ordergen=torch.Generator().manual_seed(seed+182)
 x=tx[:B].float().clone();y=ty[:B].long().clone()
 masks=[x.new_empty(B,T,H) for _ in range(L)];masks_(masks,gen)
 beta=torch.ones((),device='cuda');lr=torch.tensor(.0015,device='cuda')
 arms=[Arm(task,seed,m,x,y,beta,lr,masks,C)for m in ALL]
 assert len({a.ini for a in arms[:4]})==1 and len({a.initial_loss for a in arms[:4]})==1
 meta=dict(task=task,seed=seed,T=T,C=C,B=B,H=H,L=L,epochs=E,n=N,nvalid=len(t),steps=steps,params={a.m:a.len for a in arms},extra_MiB={a.m:a.extra for a in arms},initial={a.m:a.ini for a in arms},initial_loss={a.m:a.initial_loss for a in arms},script=shaf(P/'long_tasks.py'),protocol=shaf(P/'extension_protocol.md'),device=torch.cuda.get_device_name())
 preds={'target':t.cpu().numpy(),'subject':who};preds.update({a.m:[] for a in arms})
 ev=[[event()for _ in range(len(ALL)+1)]for j in range(steps)]
 for row in ev:
  for item in row:item.record()
 start=sync()
 for e in range(E):
  order=torch.randperm(N,generator=ordergen).reshape(steps,B).cuda()
  bt=1.+4.*min(e/7.,1.);beta.fill_(bt);seq=[]
  for j,idx in enumerate(order):
   lr.fill_(.0015*(.05+.95*.5*(1+math.cos(math.pi*(e*steps+j)/(E*steps)))))
   x.copy_(tx[idx]);y.copy_(ty[idx]);masks_(masks,gen)
   ks=balanced(seed+e*steps+j,len(arms));seq.append(ks);ev[j][0].record()
   for slot,k in enumerate(ks):arms[k].graph.replay();ev[j][slot+1].record()
  sync();dur=np.zeros(len(arms))
  for row,ks in zip(ev,seq):
   for slot,k in enumerate(ks):dur[k]+=row[slot].elapsed_time(row[slot+1])/1e3
  for k in balanced(seed+e,len(arms)):
   a=arms[k];assert math.isfinite(float(a.l)+float(a.g))
   right,pred=a.evaluate(cal,v,t,bt);a.train_s+=dur[k];preds[a.m].append(pred.byte().cpu().numpy())
   a.hist.append(dict(epoch=e+1,accuracy=100*int(right)/len(t),correct=int(right),last_loss=float(a.l),train_s=dur[k],cumulative_train_s=a.train_s))
  if e==0 or e+1==E:print(task,T,seed,e+1,[round(a.hist[-1]['accuracy'],2) for a in arms],round(sync()-start,2),flush=True)
 meta['all_arms_wall_s']=sync()-start
 meta['history']={a.m:a.hist for a in arms}
 meta['observed_controls']={}
 for a in arms:
  preds[a.m]=np.stack(preds[a.m]);assert all(p.isfinite().all().item() for p in a.n.parameters())
  if controls is not None:
   meta['observed_controls'][a.m]={}
   for label,data in controls.items():
    good,pred=a.evaluate(cal,data,t,bt);q=pred.byte().cpu().numpy()
    assert int(good)*2==len(t) and np.array_equal(q[::4],q[2::4]) and np.array_equal(q[1::4],q[3::4])
    meta['observed_controls'][a.m][label]=100*int(good)/len(t);preds[a.m+'_'+label]=q
 meta['completed']=True
 np.savez_compressed(f.with_name(f.stem+'_predictions.npz'),**preds);write(f,meta)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--tasks',nargs='+',default=['activity']);a.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
 args=a.parse_args()
 for task in args.tasks:
  for T in ([100,400,1600] if task=='activity' else [200,400,800]):
   for seed in args.seeds:
    fit(task,T,seed);gc.collect();torch.cuda.empty_cache()
