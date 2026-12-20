"""Bounded-block CUDA CRISP recurrence, exact terminal adjoint, eligibility replay.

The initial state h0 is held fixed for the block-local parameter Jacobian.
Backward accounts for the downstream derivative adj1 with respect to h1 and
returns the derivative adj0 wrt h0 to the preceding block. No state histories.
FP32, one thread for each batch/channel pair. Uses PyTorch's current stream.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import torch

_SRC=r"""
// x, y, gy [B,T,D], pole and mixing arrays [D,K]. One lane per (b,d).
template<int K>
__device__ __forceinline__ void fwd(const float* __restrict__ x,
  const float* __restrict__ raw, const float* __restrict__ mix,
  const float* __restrict__ h0, float* __restrict__ y, float* __restrict__ h1, int B, int T, int D, float dt) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= B*D) return;
    int d = id % D, off = (id / D) * T * D + d;
    float a[K], b[K], h[K], m[K];
    #pragma unroll
    for (int k=0;k<K;++k) {
        float lam = -expf(raw[d*K+k]);
        a[k]=expf(lam*dt); b[k]=expm1f(lam*dt)/lam;
        h[k]=h0[id*K+k]; m[k]=mix[d*K+k];
    }
    #pragma unroll 2
    for (int t=0;t<T;++t) {
        float u=x[off], v=0.f;
        #pragma unroll
        for (int k=0;k<K;++k) {
            h[k]=fmaf(a[k],h[k],b[k]*u);
            v=fmaf(m[k],h[k],v);
        }
        y[off]=v;
        off+=D;
    }
    #pragma unroll
    for(int k=0;k<K;++k) h1[id*K+k]=h[k];
}
template<int K>
__device__ __forceinline__ void bwd(const float* __restrict__ g,
  const float* __restrict__ x, const float* __restrict__ raw,
  const float* __restrict__ mix, const float* __restrict__ h0, const float* __restrict__ adj1,
  float* __restrict__ gx, float* __restrict__ adj0,
  float* __restrict__ grad, int B, int T, int D, float dt) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= B*D) return;
    int d = id % D, off = (id / D) * T * D + d;
    float a[K], b[K], h[K], e[K], da[K], db[K], gh[K], ge[K];
    #pragma unroll
    for (int k=0;k<K;++k) {
        float lam=-expf(raw[d*K+k]), ld=lam*dt;
        a[k]=expf(ld); b[k]=expm1f(ld)/lam;
        da[k]=ld*a[k]; db[k]=dt*a[k]-b[k];
        h[k]=h0[id*K+k]; e[k]=gh[k]=ge[k]=0.f;
    }
    #pragma unroll 1
    for (int t=0;t<T;++t) {
        float u=x[off], z=g[off];
        #pragma unroll
        for(int k=0;k<K;++k) {
            e[k]=fmaf(a[k],e[k],fmaf(da[k],h[k],db[k]*u));
            h[k]=fmaf(a[k],h[k],b[k]*u);
            gh[k]=fmaf(z,h[k],gh[k]); ge[k]=fmaf(z,e[k],ge[k]);
        }
        off+=D;
    }
    #pragma unroll
    for(int k=0;k<K;++k) {
        grad[id*K+k]=fmaf(e[k],adj1[id*K+k],ge[k]*mix[d*K+k]);
        grad[(B*D+id)*K+k]=gh[k];
    }
    float carry[K], m[K];
    #pragma unroll
    for(int k=0;k<K;++k) {
        carry[k]=adj1[id*K+k]; m[k]=mix[d*K+k];
    }
    #pragma unroll 2
    for(int t=T-1;t>=0;--t) {
        off-=D;
        float z=g[off], out=0.f;
        #pragma unroll
        for(int k=0;k<K;++k) {
            float v=fmaf(m[k],z,carry[k]);
            out=fmaf(b[k],v,out);
            carry[k]=a[k]*v;
        }
        gx[off]=out;
    }
    #pragma unroll
    for(int k=0;k<K;++k) adj0[id*K+k]=carry[k];
}

template<int K>
__device__ __forceinline__ void single(const float* __restrict__ g,
  const float* __restrict__ x, const float* __restrict__ raw,
  const float* __restrict__ mix, const float* __restrict__ h0, const float* __restrict__ adj1,
  float* __restrict__ gx, float* __restrict__ adj0,
  float* __restrict__ grad, int B, int T, int D, float dt) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B*D)return;
    int d=id%D, off=(id/D*T+T-1)*D+d;
    float a[K],b[K],da[K],db[K],m[K],q[K],u[K],v[K],gr[K],gm[K];
    #pragma unroll
    for(int k=0;k<K;k++){
        float lam=-expf(raw[d*K+k]),ld=lam*dt;
        a[k]=expf(ld);b[k]=expm1f(ld)/lam;da[k]=ld*a[k];db[k]=dt*a[k]-b[k];
        m[k]=mix[d*K+k];q[k]=adj1[id*K+k];
        u[k]=v[k]=gr[k]=gm[k]=0.f;
    }
    #pragma unroll 1
    for(int t=T-1;t>=0;--t,off-=D){
        float y=g[off],xx=x[off],s=0.f;
        #pragma unroll
        for(int k=0;k<K;k++){
            float z=fmaf(m[k],y,q[k]), w=v[k]+y;
            s=fmaf(b[k],z,s);
            gr[k]=fmaf(xx,fmaf(db[k],z,b[k]*u[k]),gr[k]);
            gm[k]=fmaf(xx*b[k],w,gm[k]);
            u[k]=fmaf(a[k],u[k],da[k]*z);
            v[k]=a[k]*w; q[k]=a[k]*z;
        }
        gx[off]=s;
    }
    #pragma unroll
    for(int k=0;k<K;k++){
        adj0[id*K+k]=q[k];
        grad[id*K+k]=fmaf(h0[id*K+k],u[k],gr[k]);
        grad[(B*D+id)*K+k]=fmaf(h0[id*K+k],v[k],gm[k]);
    }
}
template<int K>
__device__ __forceinline__ void saved(const float*x,const float*raw,const float*mix,
    const float*h0,float*y,float*h1,float*hist,int B,int T,int D,float dt){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B*D)return;
    int d=id%D,off=id/D*T*D+d;
    float a[K],b[K],h[K],m[K];
    #pragma unroll
    for(int k=0;k<K;k++){
        float lam=-expf(raw[d*K+k]);
        a[k]=expf(lam*dt);b[k]=expm1f(lam*dt)/lam;
        h[k]=h0[id*K+k];m[k]=mix[d*K+k];
    }
    #pragma unroll 1
    for(int t=0;t<T;t++,off+=D){
        float xx=x[off],s=0.f;
        #pragma unroll
        for(int k=0;k<K;k++){
            h[k]=fmaf(a[k],h[k],b[k]*xx);
            hist[((long long)t*K+k)*B*D+id]=h[k];
            if(y)s=fmaf(m[k],h[k],s);
        }
        if(y)y[off]=s;
    }
    if(h1){
        #pragma unroll
        for(int k=0;k<K;k++)h1[id*K+k]=h[k];
    }
}
template<int K>
__device__ __forceinline__ void tape(const float*g,const float*x,const float*raw,const float*mix,
  const float*h0,const float*adj1,const float*hist,float*gx,float*adj0,float*grad,int B,int T,int D,float dt){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B*D)return;
    int d=id%D,off=(id/D*T+T-1)*D+d;
    float a[K],b[K],da[K],db[K],m[K],q[K],gr[K],gm[K],h[K];
    #pragma unroll
    for(int k=0;k<K;k++){
        float lam=-expf(raw[d*K+k]),ld=lam*dt;
        a[k]=expf(ld);b[k]=expm1f(ld)/lam;da[k]=ld*a[k];db[k]=dt*a[k]-b[k];
        m[k]=mix[d*K+k];q[k]=adj1[id*K+k];
        h[k]=hist[((long long)(T-1)*K+k)*B*D+id]; gr[k]=gm[k]=0.f;
    }
    #pragma unroll 1
    for(int t=T-1;t>=0;t--,off-=D){
        float y=g[off],xx=x[off],s=0.f;
        #pragma unroll
        for(int k=0;k<K;k++){
            float z=fmaf(m[k],y,q[k]);
            float prev=t?hist[((long long)(t-1)*K+k)*B*D+id]:h0[id*K+k];
            s=fmaf(b[k],z,s);
            gm[k]=fmaf(y,h[k],gm[k]);h[k]=prev;
            gr[k]=fmaf(z,fmaf(da[k],prev,db[k]*xx),gr[k]);
            q[k]=a[k]*z;
        }
        gx[off]=s;
    }
    #pragma unroll
    for(int k=0;k<K;k++){
        adj0[id*K+k]=q[k];grad[id*K+k]=gr[k];grad[(B*D+id)*K+k]=gm[k];
    }
}
extern "C" __global__ void s1(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<1>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h1(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<1>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t1(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<1>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
extern "C" __global__ void s4(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<4>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h4(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<4>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t4(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<4>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
extern "C" __global__ void s8(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<8>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h8(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<8>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t8(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<8>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
extern "C" __global__ void s2(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<2>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h2(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<2>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t2(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<2>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
extern "C" __global__ void s16(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<16>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h16(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<16>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t16(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<16>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
extern "C" __global__ void s32(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,int B,int T,int D,float dt){single<32>(p0,p1,p2,p3,p4,p5,p6,p7,p8,B,T,D,dt);}
extern "C" __global__ void h32(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,int B,int T,int D,float dt){saved<32>(p0,p1,p2,p3,p4,p5,p6,B,T,D,dt);}
extern "C" __global__ void t32(float* p0,float* p1,float* p2,float* p3,float* p4,float* p5,float* p6,float* p7,float* p8,float* p9,int B,int T,int D,float dt){tape<32>(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,B,T,D,dt);}
"""
for _k in (1,2,4,8,16,32):
    _SRC += f'extern "C" __global__ void f{_k}(const float* x,const float* raw,const float* m,const float* h0,float* y,float* h1,int B,int T,int D,float dt){{fwd<{_k}>(x,raw,m,h0,y,h1,B,T,D,dt);}}\n'
    _SRC += f'extern "C" __global__ void b{_k}(const float* g,const float* x,const float* raw,const float* m,const float* h0,const float* a1,float* gx,float* a0,float* grad,int B,int T,int D,float dt){{bwd<{_k}>(g,x,raw,m,h0,a1,gx,a0,grad,B,T,D,dt);}}\n'

def _check(val,what):
    if val:
        raise RuntimeError(f'{what} failed with CUDA status {val}')

@lru_cache(None)
def _init(index):
    if torch.cuda.current_device()!=index:
        raise ValueError("CUDA context and input devices must match")
    if os.name=='nt':
        nvlib=sorted((Path(torch.__file__).parent/'lib').glob('nvrtc64_*.dll'))
        rtc=ct.WinDLL(str(nvlib[-1]) if nvlib else 'nvrtc64_112_0.dll')
        drv=ct.WinDLL('nvcuda.dll')
    else:
        import glob,sys
        candidates=['libnvrtc.so']+[p for d in sys.path for p in glob.glob(d+'/nvidia/cu*/lib/libnvrtc.so*')]
        candidates+=glob.glob('/usr/local/cuda*/targets/*/lib/libnvrtc.so*')+['libnvrtc.so.12','libnvrtc.so.13']
        for so in candidates:
            try: rtc=ct.CDLL(so);break
            except OSError: pass
        else: raise RuntimeError('No CUDA runtime compiler library found')
        drv=ct.CDLL('libcuda.so.1')
    v=ct.c_void_p
    p=ct.POINTER
    i=ct.c_int
    s=ct.c_char_p
    drv.cuModuleLoadData.argtypes=[p(v),v]
    drv.cuModuleGetFunction.argtypes=[p(v),v,s]
    drv.cuLaunchKernel.argtypes=[v,i,i,i,i,i,i,i,v,p(v),v]
    prog=v()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog),_SRC.encode(),b'crisp_bound.cu',0,None,None),'create')
    try:
        major,minor=torch.cuda.get_device_capability(index)
        args=[f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++14']
        status=rtc.nvrtcCompileProgram(prog,len(args),(s*len(args))(*args))
        size=ct.c_size_t()
        if status:
            rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
            buf=ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,buf)
            raise RuntimeError(buf.value.decode(errors='replace'))
        _check(rtc.nvrtcGetPTXSize(prog,ct.byref(size)),'ptx size')
        ptx=ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX(prog,ptx),'ptx')
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    mod=v()
    _check(drv.cuModuleLoadData(ct.byref(mod),ptx),'module load')
    kdict={}
    for k in (1,2,4,8,16,32):
        for name in [f'f{k}',f'b{k}',f's{k}',f'h{k}',f't{k}']:
            fn=v()
            _check(drv.cuModuleGetFunction(ct.byref(fn),mod,name.encode()),'function '+name)
            kdict[name]=fn
    return drv,mod,kdict

def _run(name,x,pointers,dt):
    B,T,D=x.shape
    if not (min(B,T,D)>0 and B*T*D<2**31 and B*D*64<2**31 and B*T*D*int(name[1:])<2**63):
        raise ValueError('shape outside int32 index range')
    if torch.cuda.current_device()!=x.device.index:
        raise ValueError('activate the torch CUDA device of x before use')
    drv,_,ks=_init(x.device.index)
    params=[ct.c_void_p(t.data_ptr() if t is not None else 0) for t in pointers]
    params.extend([ct.c_int(B),ct.c_int(T),ct.c_int(D),ct.c_float(dt)])
    packed=(ct.c_void_p*len(params))(*(ct.addressof(p) for p in params))
    _check(drv.cuLaunchKernel(ks[name],(B*D+127)//128,1,1,128,1,1,0,
             torch.cuda.current_stream().cuda_stream,packed,None),name)

def _inputs(x,raw,mix):
    if not x.is_cuda or x.ndim!=3 or raw.ndim!=2 or raw.shape[0]!=x.shape[2] or raw.shape[1] not in (1,2,4,8,16,32) or mix.shape!=raw.shape:
        raise ValueError('expected CUDA x[B,T,D], raw and mix[D,K] with K=1,2,4,8,16,32')
    if any(t.dtype!=torch.float32 or t.device!=x.device for t in (x,raw,mix)):
        raise ValueError('all inputs must be FP32 on the same CUDA device')
    return x.contiguous(),raw.contiguous(),mix.contiguous()


def _boundary(h,x,raw):
    if h.shape!=(x.shape[0],*raw.shape) or h.dtype!=x.dtype or h.device!=x.device:
        raise ValueError('expected state or adjoint [B,D,K] with input dtype/device')
    return h.contiguous()

@torch.no_grad()
def forward(x,raw,mix,dt,h0):
    x,raw,mix=_inputs(x,raw,mix)
    h0=_boundary(h0,x,raw)
    y=torch.empty_like(x)
    h1=torch.empty_like(h0)
    _run(f'f{raw.shape[1]}',x,[x,raw,mix,h0,y,h1],dt)
    return y,h1

@torch.no_grad()
def backward(g,x,raw,mix,dt,h0,adj1):
    x,raw,mix=_inputs(x,raw,mix)
    h0,adj1=_boundary(h0,x,raw),_boundary(adj1,x,raw)
    if g.shape!=x.shape or g.dtype!=x.dtype or g.device!=x.device:
        raise ValueError('g and x must have matching devices, shapes and dtypes')
    g=g.contiguous()
    dx=torch.empty_like(x)
    adj0=torch.empty_like(h0)
    tmp=torch.empty((2,*h0.shape),device=x.device,dtype=x.dtype)
    _run(f'b{raw.shape[1]}',x,[g,x,raw,mix,h0,adj1,dx,adj0,tmp],dt)
    dr,dm=tmp.sum(1).unbind(0)
    return dx,dr,dm,adj0
