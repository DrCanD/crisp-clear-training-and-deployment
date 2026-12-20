"""Common D46 constants and input encoding. D43's source hash is checked."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib
import numpy as np
SOURCE='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
H,K,F,D=64,4,700,20
ETA=.01
SEED=46001
def initialize():
    rng=np.random.default_rng(SEED)
    N=rng.standard_normal
    p=dict(W1=N((F,H))*.1,b1=N(H)*.02,W2=N((H,H))/8,b2=N(H)*.02,
           W3=N((D,H))/8,b3=N(D)*.02)
    for j in (1,2):
        p[f'r{j}']=np.log([1/64,1/16,1/4,1])+.09*N((H,K))
        p[f'm{j}']=.17*N((H,K))
        p[f'h{j}']=.1*N((H,K))
    assert len(p)==12 and all(t.dtype==np.float64 for t in p.values())
    return p

def digest(p):
    result=hashlib.sha256()
    for k,t in p.items():
        result.update(k.encode())
        result.update(memoryview(t))
    return result.hexdigest()

def recording(src,i):
    assert str(src['source_hash'])==SOURCE
    dt=src[f'dt{i}'].copy()
    group=src[f'at{i}']
    u=src[f'ch{i}']
    order=np.argsort(group,kind='stable')
    channel=u[order].astype('uint16')
    offset=np.r_[0,np.bincount(group).cumsum()].astype('int32')
    assert (channel<F).all() and len(offset)==len(dt)+1 and (dt>0).all()
    assert (offset[1:]>offset[:-1]).all() and offset[-1]==len(channel)
    assert dt.dtype==np.float64 and dt[-1]==1.
    return (dt,offset,channel),int(src['y'][i])

def best_length(T):
    return min(range(1,T+1),key=lambda c:1024*c+4096*((T-1)//c))
