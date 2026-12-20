from core import *
from torch import nn
import argparse,statistics,platform
ALL=METHODS+('lif','psn')
B=128
def setup(ds,seed,method):
 if method!='psn':return model(ds,seed,method)
 n=model(ds,seed,'lif');T=SPEC[ds][2]
 for i,l in enumerate(n.layers):
  l.raw_tau.requires_grad_(False)
  t=torch.arange(T,device='cuda')
  l.register_buffer('causal',(t[:,None]>=t[None,:]).float())
  l.time=nn.Parameter((.7**(t[:,None]-t[None,:]).clamp_min(0))*l.causal)
 return n
def netcall(n,x,kind,beta,C,mm=None,calc=False,stats=None):
 if kind!='psn':return forward(n,x,kind,beta,C,mm,calc,stats)
 rates=[];st=[]
 for i,l in enumerate(n.layers):
  v=l.proj(x);bn=l.norm;f=v.flatten(0,1)
  if stats is None:
   if calc:
    var,mu=torch.var_mean(f,dim=0,unbiased=False);st.append((mu,var))
    a=F.batch_norm(f,mu,var,bn.weight,bn.bias,False,0.,bn.eps)
   else:a=F.batch_norm(f,None,None,bn.weight,bn.bias,True,0.,bn.eps)
  else:a=F.batch_norm(f,*stats[i],bn.weight,bn.bias,False,0.,bn.eps)
  p=lif.SurrogateSpike.apply((l.time*l.causal)@a.view_as(v)-l.theta,l.beta)
  if not calc and stats is None:rates.append(p.mean())
  x=p if mm is None else p*mm[i]
 y=lif34.Cell.apply(n.ro.proj(x),n.ro.alpha(),None,0.)
 return y.mean(1),torch.stack(rates).mean() if rates else None,st
def digest(n):
 h=hashlib.sha256()
 for p in n.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def event():return torch.cuda.Event(enable_timing=True)
def balanced(i,n):
 q=[0]+[a for k in range(1,(n+1)//2) for a in (k,n-k)]
 if n%2==0:q+=[n//2]
 return [(i+j)%n for j in q]
class Arm:
 def __init__(self,ds,seed,m,x,y,beta,lr,masks,C):
  self.m=m;self.n=n=setup(ds,seed,m);self.C=C
  self.ini=digest(n);self.len=sum(p.numel() for p in n.parameters() if p.requires_grad)
  opt=self.opt=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=.0001,capturable=True,fused=True)
  self.hist=[]
  def step():
   opt.zero_grad(set_to_none=True)
   z,r,_=netcall(n,x,m,beta,C,masks)
   loss=F.cross_entropy(z,y)+.02*(r-.1).square()
   loss.backward()
   norm=torch.nn.utils.clip_grad_norm_(n.parameters(),1.)
   opt.step()
   return loss.detach(),norm.detach()
  fresh=copy.deepcopy(n.state_dict())
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):step()
   opt.zero_grad(set_to_none=True)
   sync();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   loss,norm=step();sync();self.extra=(torch.cuda.max_memory_allocated()-base)/2**20
   del loss,norm
  torch.cuda.current_stream().wait_stream(stream)
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph):self.l,self.g=step()
  def reset():
   n.load_state_dict(fresh)
   for state in opt.state.values():
    for v in state.values():
     if torch.is_tensor(v):v.zero_()
  reset()
  self.graph.replay();sync()
  self.initial_loss=float(self.l);self.initial_norm=float(self.g)
  assert math.isfinite(self.initial_loss+self.initial_norm)
  reset();assert self.ini==digest(n)
  self.train_s=0.;self.feed_s=0.;self.val_s=0.;self.streak=0;self.first=None
 @torch.no_grad()
 def evaluate(self,cal,v,t,beta):
  kind='inference' if self.m in METHODS else self.m
  _,_,st=netcall(self.n,cal,kind,beta,self.C,calc=True)
  preds=[]
  for part in v.split(256):
   z=netcall(self.n,part.cuda().float(),kind,beta,self.C,stats=st)[0]
   preds.append(z.argmax(1))
  pred=torch.cat(preds)
  score=(pred==t).sum()
  return score,pred
def fit(ds,seed,methods=ALL,smoke=False,cap=None):
 dim,nc,T,L,C,E,target=SPEC[ds];steps=0
 name=('test_' if smoke else '')+ds+'_'+str(seed)
 f=O/(name+'.json')
 if f.exists() and not smoke:return
 print('SETUP',ds,seed,methods,flush=True)
 start=sync();tx,ty=dataset(ds,'train');v,t=dataset(ds,'valid');t=t.cuda()
 if ds!='ssc':tx=tx.cuda();ty=ty.cuda();v=v.cuda()
 n=len(tx);steps=math.ceil(n/B);h=256
 cpu_order=torch.Generator().manual_seed(seed+182)
 gpu_gen=torch.Generator(device='cuda').manual_seed(seed+340)
 cal=tx[torch.randperm(n,generator=torch.Generator().manual_seed(seed+7))[:512]].cuda().float()
 x=tx[:B].cuda().float().clone();y=ty[:B].cuda().clone()
 beta=torch.ones((),device='cuda');lr=torch.tensor(.0015,device='cuda')
 masks=[x.new_empty((B,T,h)) for _ in range(L)];masks_(masks,gpu_gen)
 arms=[Arm(ds,seed,m,x,y,beta,lr,masks,C) for m in methods]
 assert len({a.ini for a in arms if a.m in METHODS})<=1
 assert len({a.initial_loss for a in arms if a.m in METHODS})<=1
 if ds=='ssc':
  buf=torch.empty((B,T,dim),dtype=tx.dtype,pin_memory=True)
  # Double buffering is avoided. Blocking copies keep host buffer reuse explicit.
  staging=torch.empty_like(buf,device='cuda');ty=ty.cuda()
 narm=len(arms); ne=2 if smoke else E;ns=min(steps,4) if smoke else steps
 events=[[event() for k in range(narm+2)] for _ in range(ns)]
 for es in events:
  for ev in es:ev.record()
 setup_s=sync()-start
 print('READY',ds,seed,'extra MiB',[round(a.extra,1) for a in arms], 'mem MiB',round(torch.cuda.memory_allocated()/2**20),flush=True)
 metadata={'ds':ds,'seed':seed,'methods':methods,'B':B,'H':h,'T':T,'C':C,'L':L,'epochs':ne,'steps':ns,'n':n,'nvalid':len(t),'target':target,'setup_s':setup_s,'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'params':{a.m:a.len for a in arms},'initial':{a.m:a.ini for a in arms},'initial_loss':{a.m:a.initial_loss for a in arms},'initial_norm':{a.m:a.initial_norm for a in arms},'extra_MiB':{a.m:a.extra for a in arms},'protocol':shaf(P/'protocol.md'),'train':shaf(P/'train.py'),'core':shaf(P/'core.py'),'kernels':shaf(P/'kernels.py')}
 allpred={a.m:[] for a in arms}
 wall=sync()
 for ep in range(ne):
  order=torch.randperm(n,generator=cpu_order)
  order=torch.cat((order,order[:steps*B-n])).reshape(steps,B)
  if ds!='ssc':order=order.cuda()
  bt=1.+4.*min(ep/7.,1.)
  beta.fill_(bt);seq=[]
  for j in range(ns):
   ix=order[j];ev=events[j];ev[0].record()
   lr.fill_(.0015*(.05+.95*.5*(1+math.cos(math.pi*(ep*steps+j)/(E*steps)))))
   if ds=='ssc':
    torch.index_select(tx,0,ix,out=buf);staging.copy_(buf);x.copy_(staging);y.copy_(ty[ix.cuda()])
   else:x.copy_(tx[ix]);y.copy_(ty[ix])
   masks_(masks,gpu_gen)
   ev[1].record()
   ks=balanced(seed+ep*steps+j,narm);seq.append(ks)
   for slot,k in enumerate(ks):
    arms[k].graph.replay();ev[slot+2].record()
  sync()
  ts=np.zeros(narm);feed=0.
  for ev,ks in zip(events,seq):
   feed+=ev[0].elapsed_time(ev[1])*.001
   for slot,k in enumerate(ks):ts[k]+=ev[slot+1].elapsed_time(ev[slot+2])*.001
  for k in balanced(seed+ep,narm):
   a=arms[k];duration=ts[k]
   l=float(a.l);gn=float(a.g);assert math.isfinite(l+gn)
   tick=sync();score,pred=a.evaluate(cal,v,t,bt);val=sync()-tick
   acc=100*int(score)/len(t);allpred[a.m].append(pred.byte().cpu().numpy())
   a.train_s+=duration;a.feed_s+=feed;a.val_s+=val
   a.streak=(a.streak+1 if acc>=target else 0)
   if a.streak>=3 and a.first is None:a.first=ep+1
   a.hist.append(dict(epoch=ep+1,beta=bt,accuracy=acc,correct=int(score),last_loss=l,last_norm=gn,train_s=duration,feed_s=feed,cal_val_s=val,cumulative_train_s=a.train_s,cumulative_accounted_s=a.train_s+a.feed_s+a.val_s,streak=a.streak,first3=a.first))
  metadata['history']={a.m:a.hist for a in arms}
  write(O/(name+'_partial.json'),metadata)
  if ep==0 or (ep+1)%4==0 or ep+1==ne:print('EPOCH',ds,seed,ep+1, 'acc',[round(a.hist[-1]['accuracy'],2) for a in arms], 'ms/batch',np.round(ts*1000/ns,3).tolist(),'elapsed',round(sync()-wall,1),flush=True)
  if cap and ep+1==cap:return
 metadata['wall_all_arms_s']=sync()-wall
 metadata['final_digest']={a.m:digest(a.n) for a in arms}
 for a in arms:assert all(bool(p.isfinite().all()) for p in a.n.parameters())
 np.savez_compressed(O/(name+'_predictions.npz'),**{k:np.stack(q) for k,q in allpred.items()})
 metadata['completed']=True;write(f,metadata)
 print('DONE',name,round(sync()-wall,1),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='+',default=['dvs','shd','ssc']);ap.add_argument('--smoke',action='store_true');ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS);ap.add_argument('--methods',nargs='+',default=list(ALL));args=ap.parse_args()
 for ds in args.tasks:
  for seed in args.seeds:
   fit(ds,seed,tuple(args.methods),args.smoke)
   gc.collect();torch.cuda.empty_cache()
