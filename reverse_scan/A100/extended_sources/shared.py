"""Common CRISP model, input and timing definitions for the revision experiments."""
import torch,math,numpy as np,os,hashlib
from pathlib import Path
import core, crisp
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
core.SPEC['activity']=(21,10,1600,2,100,32,None)

def load(ds,T=1600):
    name='activity'+str(T) if ds=='activity' else ds
    with np.load(DATA/(name+'.npz')) as z:
        return {k:torch.from_numpy(z[k]).long() if k.endswith('_y') else torch.from_numpy(z[k]) for k in z.files}

def getbatch(ds,seed=51001,T=1600):
    z=load(ds,T);b,h=(8,64) if ds=='activity' else (128,256)
    x=z['train_x'][:b].cuda().float();y=z['train_y'][:b].cuda()
    mm=[x.new_empty(b,x.shape[1],h) for _ in range(core.SPEC[ds][3])]
    core.masks_(mm,torch.Generator(device='cuda').manual_seed(seed+340))
    return x,y,mm

def make_model(ds='shd',seed=51001,k=8,device='cuda'):
    """The original K=8 model defines the non-filter tensors for every K.
    The K=8/16 grids retain their original draws. K=32 adds a separate draw for columns 17..32.
    The one-filter initial log rate is centered across the original log grid.
    """
    assert k in (1,2,4,8,16,32)
    dim,nc,_,l,*_=core.SPEC[ds]
    h=64 if ds=='activity' else 256
    torch.manual_seed(seed)
    def create(K):
        return crisp.DendStochAudioNet(crisp.Config(n_in=dim,n_classes=nc,n_hidden=h,n_layers=l,k_modes=K))
    ref=create(8)
    with torch.no_grad():
        for ly in ref.layers:
            ly.dend.raw_lam.add_(torch.linspace(math.log(.05),math.log(2.5),8)-torch.linspace(.05,2.5,8).log())
        if k==8:return ref.to(device)
        model=create(k)
        for name,v in ref.state_dict().items():
            if '.dend.' not in name: model.state_dict()[name].copy_(v)
        rg=torch.Generator().manual_seed(seed+2980)
        rg32=torch.Generator().manual_seed(seed+32107)
        def grid(n):return torch.linspace(math.log(.05),math.log(2.5),n) if n!=1 else torch.tensor([math.log(.05*2.5)/2])
        for ly,rl in zip(model.layers,ref.layers):
            n=rl.dend.raw_lam-grid(8)
            w=rl.dend.mix*math.sqrt(8)
            if k>8:
                n=torch.cat([n,.01*torch.randn(h,8,generator=rg)],1)
                w=torch.cat([w,torch.randn(h,8,generator=rg)],1)
            if k==32:
                n=torch.cat([n,.01*torch.randn(h,16,generator=rg32)],1)
                w=torch.cat([w,torch.randn(h,16,generator=rg32)],1)
            ly.dend.raw_lam.copy_(grid(k)+n[:,:k])
            ly.dend.mix.copy_(w[:,:k]/math.sqrt(k))
        return model.to(device)
