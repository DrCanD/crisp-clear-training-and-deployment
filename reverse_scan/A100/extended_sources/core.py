"""Paper 2. Fused CUDA paths with identical forward objectives. No test data."""
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F, json, math, time, os, hashlib, gc, csv, sys, copy
import kernels as K, crisp, lif, lif34
P=Path(__file__).resolve().parent
D=Path(os.environ.get('CRISP_DEV',str(P/'development')))
O=P/'results';O.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
SPEC={'dvs':(128,11,8,2,4,36,60.),'shd':(700,20,100,4,25,24,85.),'ssc':(700,35,100,4,25,24,50.)}
SEEDS=[51001,51002,51003,51004,51005]
METHODS=('bptt','remat','two','one')
def sync():
 torch.cuda.synchronize();return time.perf_counter()
def shaf(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(f,data):
 f=Path(f);tmp=f.with_suffix('.writing')
 tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8');os.replace(tmp,f)
def csvout(f,data):
 f=Path(f);tmp=f.with_suffix('.writing')
 with tmp.open('w',newline='',encoding='utf8') as fp:
  w=csv.DictWriter(fp,list(data[0]));w.writeheader();w.writerows(data)
 os.replace(tmp,f)
def dataset(ds,part):
 assert part in ('train','valid')
 stem=D/(ds+str(SPEC[ds][2])+'_'+part)
 X=np.load(str(stem)+'.npy',mmap_mode='c')
 y=np.load(str(stem)+'_ids.npz')['y']
 return torch.from_numpy(X),torch.from_numpy(y).long()
def rel(x,y):
 if isinstance(x,(list,tuple)):
  x=torch.cat([p.flatten() for p in x]);y=torch.cat([p.flatten() for p in y])
 return float((x.double()-y.double()).norm()/y.double().norm().clamp_min(1.e-30))
def hist(x,r,m,h,output):
 B,T,D=x.shape;k=r.size(1)
 if not (min(B,T,D)>0 and B*T*D<2**31 and B*D*64<2**31 and T*B*D*k<2**63):
  raise ValueError('history shape outside CUDA index range')
 tape=x.new_empty((T,k,B,D))
 y=torch.empty_like(x) if output else None
 last=torch.empty_like(h) if output else None
 K._run('h'+str(k),x,[x,r,m,h,y,last,tape],1.)
 return y,last,tape
class Rec(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,r,m,h,method):
  x=x.contiguous()
  assert x.dtype==torch.float32 and x.is_cuda and r.is_contiguous() and m.is_contiguous()
  if method=='bptt':y,last,tape=hist(x,r,m,h,True)
  else:y,last=K.forward(x,r,m,1.,h);tape=None
  ctx.save_for_backward(x,r,m,h,tape);ctx.method=method
  return y,last
 @staticmethod
 def backward(ctx,gy,cot):
  x,r,m,h,tape=ctx.saved_tensors;kind=ctx.method
  gy=gy.contiguous();cot=cot.contiguous();k=r.size(1)
  if kind=='remat':tape=hist(x,r,m,h,False)[2]
  dx=torch.empty_like(x);dh=torch.empty_like(h);tmp=x.new_empty(2,*h.shape)
  mode={'bptt':'t','remat':'t','two':'b','one':'s'}[kind]
  ptr=[gy,x,r,m,h,cot]+([tape] if tape is not None else [])+[dx,dh,tmp]
  K._run(mode+str(k),x,ptr,1.)
  dr,dm=tmp.sum(1).unbind(0)
  return dx,dr,dm,dh,None
def op(x,r,m,method,C,h=None):
 if h is None:h=x.new_zeros((len(x),*r.shape))
 if method=='ref':
  a=(-r.exp()).exp();b=-torch.expm1(-r.exp())/r.exp();out=[]
  for xx in x.unbind(1):
   h=a*h+b*xx[...,None]
   out.append((h*m).sum(-1))
  return torch.stack(out,1),h
 if method=='inference':
  return K.forward(x,r,m,1.,h)
 results=[]
 for chunk in x.split(C,1):
  y,h=Rec.apply(chunk,r,m,h,method);results.append(y)
 return (results[0] if len(results)==1 else torch.cat(results,1)),h
def model(ds,seed,method,H=256,L=None):
 dim,nc,T,l,C,E,target=SPEC[ds];L=L or l
 torch.manual_seed(seed)
 if method in ('lif','parallel'):
  return lif.LIFNet(lif.Config(n_in=dim,n_hidden=H,n_layers=L),nc).cuda()
 n=crisp.DendStochAudioNet(crisp.Config(n_in=dim,n_classes=nc,n_hidden=H,n_layers=L,k_modes=8))
 with torch.no_grad():
  for ly in n.layers:
   ly.dend.raw_lam.add_(torch.linspace(math.log(.05),math.log(2.5),8)-torch.linspace(.05,2.5,8).log())
 return n.cuda()
def forward(n,x,kind,beta,C,masks=None,calc=False,stats=None):
 rates=[];st=[]
 cr=kind not in ('lif','parallel')
 for i,l in enumerate(n.layers):
  v=l.proj(x)
  if cr:v=op(v,l.dend.raw_lam,l.dend.mix,kind,C)[0]
  bn=l.norm;f=v.flatten(0,1)
  if stats is None:
   if calc:
    var,mu=torch.var_mean(f,dim=0,unbiased=False);st.append((mu,var))
    a=F.batch_norm(f,mu,var,bn.weight,bn.bias,False,0.,bn.eps)
   else:a=F.batch_norm(f,None,None,bn.weight,bn.bias,True,0.,bn.eps)
  else:a=F.batch_norm(f,*stats[i],bn.weight,bn.bias,False,0.,bn.eps)
  a=a.view_as(v)
  if cr:p=torch.sigmoid(beta*(a-l.theta))
  elif kind=='lif':p=lif34.Cell.apply(a,l.alpha(),l.theta,l.beta)
  else:p=lif.SurrogateSpike.apply(lif34.par(a,l.alpha())-l.theta,l.beta)
  if not calc and stats is None:rates.append(p.mean())
  x=p if masks is None else p*masks[i]
 if cr:y=op(n.readout(x),n.ro.raw_lam,n.ro.mix,kind,C)[0]
 elif kind=='lif':y=lif34.Cell.apply(n.ro.proj(x),n.ro.alpha(),None,0.)
 else:y=lif34.par(n.ro.proj(x),n.ro.alpha())
 return y.mean(1),torch.stack(rates).mean() if rates else None,st
def loss(n,x,y,kind,beta,C,masks):
 z,r,_=forward(n,x,kind,beta,C,masks)
 return F.cross_entropy(z,y)+.02*(r-.1).square(),z
def masks_(masks,gen):
 for mask in masks:mask.bernoulli_(.8,generator=gen).mul_(1.25)
def verify():
 tests=[]
 for T,C,b,H,k in [(1,1,4,13,1),(17,4,5,31,4),(100,25,8,32,8),(103,25,4,11,8),(400,100,4,32,8),(1600,400,2,7,8)]:
  torch.manual_seed(51+T); R=lambda *s:torch.randn(*s,device='cuda')
  x=R(b,T,H);r=torch.linspace(math.log(.05),math.log(2.5),k,device='cuda').repeat(H,1)
  m=R(H,k);m[0,0]=0;h=R(b,H,k);g=R(b,T,H);q=R(b,H,k)
  args=[z.requires_grad_() for z in (x,r,m,h)]
  for method in ('ref',)+METHODS:
   z,last=op(x,r,m,method,C,h);v=torch.autograd.grad((z*g).sum()+(q*last).sum(),args)
   if method=='ref':base=v;y0=z.detach();continue
   err=rel(v,base);score=rel(z,y0);assert max(err,score)<1e-4,(T,method,err,score)
   tests.append(dict(T=T,C=C,K=k,method=method,rel=err,forward=score,**{k:rel(a,b) for k,a,b in zip(['x','r','m','h0'],v,base)}))
 csvout(O/'operator_checks.csv',tests)
 print('GPU operator checked',len(tests),max(t['rel'] for t in tests),flush=True)
 tests=[]
 for ds in SPEC:
  xx,yy=dataset(ds,'train');x=xx[:8].cuda().float();y=yy[:8].cuda()
  n=model(ds,51001,'one');C=SPEC[ds][4];mm=[torch.empty((*x.shape[:2],256),device='cuda') for _ in n.layers]
  masks_(mm,torch.Generator(device='cuda').manual_seed(111))
  for beta in (1.,5.):
   for method in ('ref',)+METHODS:
    net=copy.deepcopy(n);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001,fused=True)
    l,z=loss(net,x,y,method,beta,C,mm);l.backward()
    grad=[p.grad.clone() for p in net.parameters()]
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    delta=[(b-a).detach() for a,b in zip(n.parameters(),net.parameters())]
    if method=='ref':base=grad;zb=z.detach();db=delta;continue
    err=rel(grad,base);d=rel(delta,db);rz=rel(z,zb)
    tests.append(dict(ds=ds,beta=beta,method=method,rel=err,logit_rel=rz,adam_delta_rel=d,adam_parameter_rel=rel([p.detach() for p in net.parameters()],[a.detach()+b for a,b in zip(n.parameters(),db)])))
    assert max(rz,err)<1e-4,(ds,beta,method,rz,err)
 csvout(O/'network_checks.csv',tests)
 print('GPU network checked',len(tests),max(t['rel'] for t in tests),max(t['adam_delta_rel'] for t in tests),flush=True)
if __name__=='__main__': verify()
