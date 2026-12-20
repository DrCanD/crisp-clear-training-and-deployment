"""Fused version of the archived LIF: hard reset with full surrogate reset derivative."""
from functools import lru_cache
from pathlib import Path
import torch,ctypes as ct,os
import lif
SRC=r"""
extern "C" __global__ void cell(const float*x,const float*a,const float*h,float*v,float*s,int B,int T,int D,float beta){
 int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=B*D)return;
 int d=id%D, j=(id/D)*T*D+d;float r=0.f;
 for(int t=0;t<T;t++,j+=D){
  float z=__fadd_rn(__fmul_rn(a[d],r),x[j]);v[j]=z;
  float p= h ? (float)(z>h[d]) : 0.f;
  if(h) s[j]=p;
  r=z*(1.f-p);
 }
}
extern "C" __global__ void rev(const float*g,const float*v,const float*a,const float*h,float*dx,float*grad,int B,int T,int D,float beta){
 int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=B*D)return;
 int d=id%D, j=(id/D)*T*D+d+(T-1)*D;
 float f=0.f, da=0.f, dh=0.f;
 for(int t=T-1;t>=0;t--,j-=D){
  float z=v[j], prev=t?v[j-D]:0.f;
  float dz;
  if(h){
   float p=(float)(z>h[d]), m=1.f+beta*fabsf(z-h[d]);
   float q=(g[j]-f*(a[d]*z))*(beta/(2.f*m*m));
   dh-=q;dz=q+f*(1.f-p)*a[d]; da+=dz*prev*(float)(prev<=h[d]);
  }else {dz=g[j]+a[d]*f;da+=dz*prev;}
  dx[j]=dz; f=dz;
 }
 grad[id]=da; if(h)grad[B*D+id]=dh;
}
"""
def ck(x):
 if x:raise RuntimeError("CUDA status "+str(x))
@lru_cache(None)
def compile34(index):
 v=ct.c_void_p;i=ct.c_int;p=ct.POINTER;s=ct.c_char_p
 if os.name=='nt':
  rtc=ct.WinDLL(str(sorted((Path(torch.__file__).parent/'lib').glob('nvrtc64_*.dll'))[-1]));drv=ct.WinDLL('nvcuda.dll')
 else:rtc=ct.CDLL('libnvrtc.so');drv=ct.CDLL('libcuda.so.1')
 drv.cuModuleLoadData.argtypes=[p(v),v];drv.cuModuleGetFunction.argtypes=[p(v),v,s]
 drv.cuLaunchKernel.argtypes=[v,i,i,i,i,i,i,i,v,p(v),v]
 pr=v();ck(rtc.nvrtcCreateProgram(ct.byref(pr),SRC.encode(),b'lif34.cu',0,None,None))
 try:
  a,b=torch.cuda.get_device_capability(index);opts=[f'--gpu-architecture=compute_{a}{b}'.encode(),b'--fmad=false']
  status=rtc.nvrtcCompileProgram(pr,2,(s*2)(*opts));sz=ct.c_size_t()
  if status:
   rtc.nvrtcGetProgramLogSize(pr,ct.byref(sz));t=ct.create_string_buffer(sz.value);rtc.nvrtcGetProgramLog(pr,t);raise RuntimeError(t.value)
  ck(rtc.nvrtcGetPTXSize(pr,ct.byref(sz)));ptx=ct.create_string_buffer(sz.value);ck(rtc.nvrtcGetPTX(pr,ptx))
 finally:rtc.nvrtcDestroyProgram(ct.byref(pr))
 mod=v();ck(drv.cuModuleLoadData(ct.byref(mod),ptx));ks={}
 for name in ('cell','rev'):
  fn=v();ck(drv.cuModuleGetFunction(ct.byref(fn),mod,name.encode()));ks[name]=fn
 return drv,mod,ks
def launch(name,x,args,b):
 B,T,D=x.shape
 assert x.device.index==torch.cuda.current_device() and 0<B*T*D<2**30
 assert all(t is None or (t.device==x.device and t.dtype==torch.float32 and t.is_contiguous()) for t in args)
 drv,mod,ks=compile34(x.device.index)
 pars=[ct.c_void_p(t.data_ptr() if t is not None else 0) for t in args]+[ct.c_int(B),ct.c_int(T),ct.c_int(D),ct.c_float(b)]
 pack=(ct.c_void_p*len(pars))(*(ct.addressof(t) for t in pars))
 ck(drv.cuLaunchKernel(ks[name],(B*D+127)//128,1,1,128,1,1,0,torch.cuda.current_stream().cuda_stream,pack,None))
class Cell(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,a,h,b):
  x=x.contiguous();v=torch.empty_like(x);s=None if h is None else torch.empty_like(x)
  launch('cell',x,[x,a,h,v,s],b);ctx.save_for_backward(v,a,h);ctx.beta=b
  return s if h is not None else v
 @staticmethod
 def backward(ctx,g):
  v,a,h=ctx.saved_tensors;B,T,D=v.shape
  buf=v.new_empty((1 if h is None else 2,B,D));dx=torch.empty_like(v)
  launch('rev',v,[g.contiguous(),v,a,h,dx,buf],ctx.beta)
  grad=buf.sum(1)
  return dx,grad[0],grad[1] if h is not None else None,None
@lru_cache(None)
def matrix(T,dev):
 i=torch.arange(T,device=dev);j=i[:,None]-i[None,:]
 return j.clamp(min=0),j>=0
def par(x,a):
 t=x.size(1);lag,mask=matrix(t,x.device)
 powers=(a[:,None,None]**lag)*mask
 return torch.bmm(x.permute(2,0,1),powers.transpose(1,2)).permute(1,2,0).contiguous()
def serial(x,a):
 v=0.;u=[]
 for t in range(x.size(1)):
  v=v*a+x[:,t];u.append(v)
 return torch.stack(u,1)
def forward(net,x,method,reference=False,events=False):
 if method=='lif' and reference:return net(x)[0]
 ns=0.
 fn=serial if reference else par
 for l in net.layers:
  i=l.norm_apply(l.proj(x));a=l.alpha()
  if method=='lif':x=Cell.apply(i,a,l.theta,l.beta)
  else:x=lif.SurrogateSpike.apply(fn(i,a)-l.theta,l.beta)
  if events:ns=ns+x.sum(dtype=torch.double)
 i=net.ro.proj(x);a=net.ro.alpha()
 v=Cell.apply(i,a,None,0.) if method=='lif' else fn(i,a)
 return (net.pool(v),ns) if events else net.pool(v)
