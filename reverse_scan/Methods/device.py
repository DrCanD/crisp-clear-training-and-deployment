"""Supplementary device audit. Run after training and prepare_long.py."""
from core import *
import core, train, argparse, random
from torch.utils.checkpoint import checkpoint
from train import ALL,Arm,balanced,event,digest
MIB=2**20;STD=train.model;DEFAULT=core.op
def clean():
 sync();gc.collect()
 # PyTorch caches cuBLAS scratch per stream. Release it after the previous
 # graph and optimizer have left scope. Never clear it during an active graph.
 if hasattr(torch._C,'_cuda_clearCublasWorkspaces'):torch._C._cuda_clearCublasWorkspaces()
 torch.cuda.empty_cache();sync()
def before():
 clean()
 pre=torch.cuda.memory_allocated()/MIB
 assert pre<.5,('Residual allocation between isolated workloads',pre)
 return pre
class Isolated(Arm):
 """Run the same optimizer with the checkpoint for reset held on the CPU.
 Sample peak allocated memory *during* capture: graph replay alone does not
 expose all of the temporary tensors to the allocator."""
 def __init__(self,ds,seed,m,x,y,beta,lr,mm,C):
  self.m=m;self.C=C;self.n=n=train.setup(ds,seed,m)
  fresh={k:v.detach().cpu().clone()for k,v in n.state_dict().items()}
  self.opt=opt=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=.0001,capturable=True,fused=True)
  def step():
   opt.zero_grad(set_to_none=True)
   z,r,_=train.netcall(n,x,m,beta,C,mm)
   v=F.cross_entropy(z,y)+.02*(r-.1).square()
   v.backward();gn=torch.nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step()
   return v.detach(),gn.detach()
  def reset():
   n.load_state_dict(fresh)
   for st in opt.state.values():
    for v in st.values():
     if torch.is_tensor(v):v.zero_()
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):step()
   opt.zero_grad(set_to_none=True);sync();torch.cuda.reset_peak_memory_stats()
   step();sync();self.eager=torch.cuda.max_memory_allocated()/MIB
   opt.zero_grad(set_to_none=True);reset();sync()
  torch.cuda.current_stream().wait_stream(stream)
  self.graph=torch.cuda.CUDAGraph();sync();torch.cuda.reset_peak_memory_stats()
  with torch.cuda.graph(self.graph,stream=stream):self.l,self.g=step()
  sync();self.capture=torch.cuda.max_memory_allocated()/MIB
  reset();self.graph.replay();sync();self.initial_loss=float(self.l)
  assert math.isfinite(self.initial_loss+float(self.g))
  reset();sync()
  self.stream=stream
def native_op(x,r,m,method,C,h=None):
 if method not in ('native','checkpoint'):return DEFAULT(x,r,m,method,C,h)
 if h is None:h=x.new_zeros(len(x),*r.shape)
 def block(x,r,m,h):return DEFAULT(x,r,m,'ref',C,h)
 out=[]
 for u in x.split(C,dim=1):
  if method=='native':y,h=block(u,r,m,h)
  else:y,h=checkpoint(block,u,r,m,h,use_reentrant=False,preserve_rng_state=False)
  out.append(y)
 return torch.cat(out,1),h
def init_minibatch(ds,B,H):
 if ds=='activity':
  f=np.load(P/'cache'/'activity1600.npz')
  tx,ty=torch.from_numpy(f['train_x']),torch.from_numpy(f['train_y'])
  SPEC[ds]=(21,10,1600,2,100,32,None)
 else:tx,ty=dataset(ds,'train')
 x=tx[:B].float().cuda();y=ty[:B].long().cuda()
 masks=[x.new_empty(B,x.size(1),H) for _ in range(SPEC[ds][3])]
 masks_(masks,torch.Generator(device='cuda').manual_seed(51341))
 return x,y,masks
def gridpoint(ds,m,C):
 pre=before()
 B,H=(8,64) if ds=='activity' else (128,256)
 train.model=lambda ds,seed,method:STD(ds,seed,method,H=H)
 x,y,mm=init_minibatch(ds,B,H)
 beta=torch.ones((),device='cuda');lr=torch.tensor(.0015,device='cuda')
 arm=Isolated(ds,51001,m,x,y,beta,lr,mm,C)
 first=arm.initial_loss
 sync();torch.cuda.reset_peak_memory_stats()
 times=[];rep=10 if ds=='dvs' else 3
 for it in range(3+5+9):
  a,b=event(),event();a.record()
  for k in range(rep):arm.graph.replay()
  b.record();b.synchronize()
  times.append(a.elapsed_time(b)/rep)
 peak=torch.cuda.max_memory_allocated()/MIB
 assert np.isfinite(times).all() and math.isfinite(float(arm.l)) and min(times)>0
 peak=max(peak,arm.capture);eager=arm.eager;train.model=STD
 row=dict(task=ds,T=x.size(1),B=B,H=H,C=C,method=m,pre_MiB=pre,initial_loss=first,cal_ms=float(np.median(times[3:8])),eval_ms=float(np.median(times[8:])),graph_peak_MiB=peak,eager_peak_MiB=eager,peak_MiB=max(peak,eager),repeats=rep)
 return row,[dict(task=ds,C=C,method=m,stage='warm' if i<3 else 'cal' if i<8 else 'eval',group=i,ms=t)for i,t in enumerate(times)]
def grid():
 rows=[];timings=[];choices=[]
 for ds,blocks,caps in [('dvs',[1,2,4,8],[32,64]),('shd',[10,20,25,50,100],[512,1024]),('ssc',[10,20,25,50,100],[512,1024]),('activity',[25,50,100,200,400,800,1600],[48,128])]:
  order=[(c,m) for c in blocks for m in METHODS]
  random.Random(52123).shuffle(order)
  for C,m in order:
   clean();r,t=gridpoint(ds,m,C);rows.append(r);timings.extend(t)
  subset=[r for r in rows if r['task']==ds];assert np.ptp([r['initial_loss']for r in subset])<1e-4
  for cap in caps:
   for name in (*METHODS,'fast_bptt'):
    opts=[r for r in subset if r['peak_MiB']<=cap and (r['method']==name or (name=='fast_bptt' and r['method']in METHODS[:2]))]
    best=min(opts,key=lambda r:r['cal_ms']) if opts else {}
    choices.append(dict(task=ds,cap_MiB=cap,arm=name,feasible=len(opts),implementation=best.get('method'),C=best.get('C'),eval_ms=best.get('eval_ms'),cal_ms=best.get('cal_ms'),peak_MiB=best.get('peak_MiB')))
  csvout(O/'block_grid.csv',rows);csvout(O/'block_times.csv',timings);csvout(O/'memory_caps.csv',choices)
  print('GRID',ds,[(r['arm'],r['C'],round(r['eval_ms']or 0,3),round(r['peak_MiB']or 0,1)) for r in choices[-5:]],flush=True)
def eagerpoint(ds,m):
 pre=before()
 B=8;H=64;L=2;C=SPEC[ds][4];x,y,mm=init_minibatch(ds,B,H);mm=mm[:L]
 n=STD(ds,51001,m,H=H,L=L);opt=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0001,fused=True)
 def step(getgrad=False):
  opt.zero_grad(set_to_none=True)
  v,z=loss(n,x,y,m,1.,C,mm);v.backward()
  g=torch.cat([q.grad.ravel() for q in n.parameters()]).cpu() if getgrad else None
  torch.nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step()
  return g
 g=step(True);step();step();sync()
 opt.zero_grad(set_to_none=True);base=torch.cuda.memory_allocated()/MIB;torch.cuda.reset_peak_memory_stats()
 times=[]
 for _ in range(7):
  start=sync();step();times.append(1e3*(sync()-start))
 peak=torch.cuda.max_memory_allocated()/MIB
 return dict(task=ds,method=m,pre_MiB=pre,B=B,H=H,L=L,C=C,T=x.size(1),median_wall_ms=float(np.median(times)),min_ms=min(times),max_ms=max(times),peak_MiB=peak,extra_MiB=peak-base),g
def eager():
 rows=[];core.op=native_op
 try:
  for ds in ['dvs','shd','ssc']:
   for m in ('native','checkpoint',*METHODS):
    clean();r,g=eagerpoint(ds,m)
    if m=='native':ref=g
    r['gradient_rel']=rel(g,ref);assert r['gradient_rel']<1e-4,r
    rows.append(r);print('EAGER',ds,m,round(r['median_wall_ms'],3),r['gradient_rel'],flush=True)
   csvout(O/'native_eager.csv',rows)
 finally:core.op=DEFAULT
def isolated_arm(ds,m):
 pre=before()
 seed=51001;B=128;dim,nc,T,L,C,E,target=SPEC[ds];begin=sync()
 tx,ty=dataset(ds,'train');v,t=dataset(ds,'valid');t=t.cuda();n=len(tx);steps=math.ceil(n/B)
 if ds!='ssc':tx=tx.cuda();ty=ty.cuda();v=v.cuda()
 cpu_order=torch.Generator().manual_seed(seed+182);gpu_gen=torch.Generator(device='cuda').manual_seed(seed+340)
 cal=tx[torch.randperm(n,generator=torch.Generator().manual_seed(seed+7))[:512]].cuda().float()
 x=tx[:B].cuda().float().clone();y=ty[:B].cuda().clone()
 beta=torch.ones((),device='cuda');lr=torch.tensor(.0015,device='cuda')
 masks=[x.new_empty((B,T,256)) for _ in range(L)];masks_(masks,gpu_gen)
 a=Isolated(ds,seed,m,x,y,beta,lr,masks,C)
 if ds=='ssc':
  buf=torch.empty((B,T,dim),dtype=tx.dtype,pin_memory=True);staging=torch.empty_like(buf,device='cuda');ty=ty.cuda()
 sync();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()/MIB
 start=sync()
 order=torch.randperm(n,generator=cpu_order);order=torch.cat((order,order[:steps*B-n])).reshape(steps,B)
 if ds!='ssc':order=order.cuda()
 beta.fill_(1.)
 for j in range(steps):
  ix=order[j]
  lr.fill_(.0015*(.05+.95*.5*(1+math.cos(math.pi*j/(E*steps)))))
  if ds=='ssc':
   torch.index_select(tx,0,ix,out=buf);staging.copy_(buf);x.copy_(staging);y.copy_(ty[ix.cuda()])
  else:x.copy_(tx[ix]);y.copy_(ty[ix])
  masks_(masks,gpu_gen);a.graph.replay()
 end=sync();train_peak=max(a.capture,torch.cuda.max_memory_allocated()/MIB)
 score,pred=a.evaluate(cal,v,t,1.);finish=sync();peak=max(train_peak,torch.cuda.max_memory_allocated()/MIB)
 with np.load(O/f'{ds}_{seed}_predictions.npz')as q:
  unequal=int((pred.cpu().numpy()!=q[m][0]).sum())
 return dict(task=ds,method=m,seed=seed,epoch=1,B=B,C=C,steps=steps,pre_MiB=pre,capture_MiB=a.capture,setup_s=start-begin,train_wall_s=end-start,calibration_validation_s=finish-end,epoch_wall_s=finish-start,base_MiB=base,train_peak_MiB=train_peak,epoch_peak_MiB=peak,correct=int(score),nvalid=len(t),prediction_differences=unequal)
def wall():
 rows=[]
 for i,ds in enumerate(['dvs','shd','ssc']):
  for slot,k in enumerate(balanced(12+i,len(ALL))):
   clean();r=isolated_arm(ds,ALL[k]);r['order']=slot;rows.append(r);csvout(O/'isolated_epoch.csv',rows)
   print('WALL',ds,ALL[k],round(r['epoch_wall_s'],4),round(r['epoch_peak_MiB'],1),r['prediction_differences'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--parts',nargs='+',default=['eager','grid','wall'])
 for part in ap.parse_args().parts:
  {'eager':eager,'grid':grid,'wall':wall}[part]();clean()
