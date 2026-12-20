"""Replay frozen development fits. No test inputs or targets are read."""
from core import *
import train,argparse
I=json.loads((P/'frozen/index.json').read_text())
assert shaf(P/'frozen/index.json')=='34054ab93410c135a27837475def362c458e0bbc9f4c269a77cb17f0961dce0b'
storage=P/'models';storage.mkdir(exist_ok=True)
def recover(ds,seed,methods):
 key=f'{ds}_{seed}';f=storage/(key+'.pt');log=O/(key+'_recovery.json')
 if f.exists()and log.exists():return
 a=I[key];print('RECOVER',key,methods,flush=True)
 for k in ['train','core','kernels','protocol']:assert shaf(P/(k+('.md'if k=='protocol'else'.py')))==a[k]
 dim,nc,T,L,C,E,target=SPEC[ds];B=128;h=256
 tx,ty=dataset(ds,'train');v,t=dataset(ds,'valid');t=t.cuda()
 if ds!='ssc':tx=tx.cuda();ty=ty.cuda();v=v.cuda()
 n=len(tx);steps=math.ceil(n/B)
 cpu_order=torch.Generator().manual_seed(seed+182)
 gpu_gen=torch.Generator(device='cuda').manual_seed(seed+340)
 cal=tx[torch.randperm(n,generator=torch.Generator().manual_seed(seed+7))[:512]].cuda().float()
 x=tx[:B].cuda().float().clone();y=ty[:B].cuda().clone()
 beta=torch.ones((),device='cuda');lr=torch.tensor(.0015,device='cuda')
 masks=[x.new_empty((B,T,h)) for _ in range(L)];masks_(masks,gpu_gen)
 arms=[train.Arm(ds,seed,m,x,y,beta,lr,masks,C)for m in methods]
 for arm in arms:assert arm.ini==a['initial'][arm.m]
 if ds=='ssc':
  buf=torch.empty((B,T,dim),dtype=tx.dtype,pin_memory=True)
  staging=torch.empty_like(buf,device='cuda');ty=ty.cuda()
 for ep in range(E):
  order=torch.randperm(n,generator=cpu_order)
  order=torch.cat((order,order[:steps*B-n])).reshape(steps,B)
  if ds!='ssc':order=order.cuda()
  beta.fill_(1.+4.*min(ep/7.,1.))
  for j in range(steps):
   ix=order[j];lr.fill_(.0015*(.05+.95*.5*(1+math.cos(math.pi*(ep*steps+j)/(E*steps)))))
   if ds=='ssc':torch.index_select(tx,0,ix,out=buf);staging.copy_(buf);x.copy_(staging);y.copy_(ty[ix.cuda()])
   else:x.copy_(tx[ix]);y.copy_(ty[ix])
   masks_(masks,gpu_gen)
   for k in train.balanced(seed+ep*steps+j,len(arms)):arms[k].graph.replay()
  sync()
  if (ep+1)%4==0:print('epoch',key,ep+1,time.strftime('%H:%M:%S'),flush=True)
 bundle={};r={}
 with np.load(P/'frozen'/(key+'.npz'))as z:
  for arm in arms:
   m=arm.m;digest=train.digest(arm.n);_,pred=arm.evaluate(cal,v,t,5.)
   r[m]=dict(digest=digest,matched=digest==a['final_digest'][m],validation_mismatches=int(np.count_nonzero(z[m]!=pred.cpu().numpy())))
   bundle[m]={name:v.detach().cpu()for name,v in arm.n.state_dict().items()}
  assert np.array_equal(z['bptt'],z['remat'])
 write(O/(key+'_checks.json'),r)
 assert all(row['matched'] and row['validation_mismatches']==0 for row in r.values()),r
 tmp=f.with_suffix('.tmp');torch.save(bundle,tmp);os.replace(tmp,f)
 write(log,dict(arms=r,file_sha=shaf(f),code=shaf(P/'recover.py'),test_opened=False))
 print('VERIFIED',key,len(bundle),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('tasks',nargs='+');ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS);op=ap.parse_args()
 for ds in op.tasks:
  for seed in op.seeds:
   recover(ds,seed,('remat','two','one','lif','psn'));gc.collect();torch.cuda.empty_cache()
