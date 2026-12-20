"""Two independent coefficient calculations. AD differentiates the entire loss."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import csv, io, json, sys, hashlib, zipfile, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
HERE=Path(__file__).resolve().parent
MODEL='models/shd_51001.pt'
MD='169a18e7170667f26bb46e4ceaede9076a0661bbea7edf971a86f3023cc37252'
ZIP='bd75d97cd8620360ed77f9ea8c934768aaeec5e017c61e6155076f70d4111bdf'
SOURCE='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
C=25
NAMES=('x','r','m','h0')

def model(root):
    path=root/'Models/Paper2_Models.zip'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ZIP
    with zipfile.ZipFile(path) as z:
        buf=z.read(MODEL)
    assert hashlib.sha256(buf).hexdigest()==MD
    raw=torch.load(io.BytesIO(buf),weights_only=True,map_location='cpu')['one']
    return {k:v.double() for k,v in raw.items()}

def reference(x,w,key,dt,saved):
    # Use a separate closed form inside chunks of 32, retaining the entire AD graph.
    # exp(-lambda * cumulative_time) gives the homogeneous solution within a chunk.
    x=x.requires_grad_()
    r=w[key+'raw_lam'].detach().requires_grad_()
    m=w[key+'mix'].detach().requires_grad_()
    h0=torch.zeros_like(m,requires_grad=True)
    rate=r.exp()
    h=h0
    out=[]
    for u,t in zip(x.split(32),dt.split(32)):
        decay=torch.exp(-t.cumsum(0)[:,None,None]*rate)
        drive=-torch.expm1(-t[:,None,None]*rate)/rate
        hs=decay*(h+torch.cumsum(u[:,:,None]*drive/decay,dim=0))
        h=hs[-1]
        out.append((hs*m).sum(-1))
    y=torch.cat(out)
    saved.append((x,r,m,h0,y))
    return y

def network(inputs,w,dt,target):
    x=torch.from_numpy(inputs)
    t=torch.from_numpy(dt)
    saved=[]
    probs=[]
    for j in range(4):
        k=f'layers.{j}.'
        x=F.linear(x,w[k+'proj.weight'],w[k+'proj.bias'])
        raw=reference(x,w,k+'dend.',t,saved)
        var,mu=torch.var_mean(raw,0,unbiased=False)
        z=(raw-mu)/torch.sqrt(var+1e-5)
        x=torch.sigmoid(5.*(z*w[k+'norm.weight']+w[k+'norm.bias']-w[k+'theta']))
        probs.append(x.mean())
    proj=F.linear(x,w['readout.weight'],w['readout.bias'])
    y=reference(proj,w,'ro.',t,saved)
    loss=F.cross_entropy(y.mean(0)[None,:],torch.tensor([int(target)]))
    loss=loss+.02*(torch.stack(probs).mean()-.1)**2
    deriv=torch.autograd.grad(loss,[q for item in saved for q in item])
    results=[]
    for j,(x,r,m,h0,y) in enumerate(saved):
        conv=lambda t:t.detach().numpy()
        results.append(([conv(v) for v in (x,r,m,h0,y)],list(map(conv,deriv[5*j:5*j+5]))))
    return results

def scans(x,r,m,h0,y,g,dt):
    # Use the finite alphabet of observed intervals to reuse coefficient evaluations.
    # No intermediate h values are used by the one-scan derivative.
    values,at=np.unique(dt,return_inverse=True)
    lam=np.exp(r)
    term=values[:,None,None]*lam
    a=np.exp(-term)
    d=-np.expm1(-term)/lam
    coeff=list(zip(a,d,-term*a,values[:,None,None]*a-d))
    H=h0
    entering=[]
    direct=np.empty_like(x)
    for t,k in enumerate(at):
        if t%C==0:
            entering.append(H)
        A,D,_,_=coeff[k]
        H=A*H+D*x[t,:,None]
        direct[t]=(H*m).sum(1)
    q=np.zeros_like(m)
    dx=np.empty_like(x)
    dr=np.zeros_like(m)
    dm=np.zeros_like(m)
    for j in reversed(range(len(entering))):
        u=np.zeros_like(m)
        v=np.zeros_like(m)
        for t in reversed(range(j*C,min((j+1)*C,len(x)))):
            A,D,Ar,Dr=coeff[at[t]]
            z=q+m*g[t,:,None]
            b=v+g[t,:,None]
            dx[t]=(D*z).sum(1)
            dr+=x[t,:,None]*(Dr*z+D*u)
            dm+=x[t,:,None]*D*b
            q,u,v=A*z,A*u+Ar*z,A*b
        dr+=entering[j]*u
        dm+=entering[j]*v
    one=(dx,dr,dm,q)
    # Older two-scan CLEAR. The forward derivative is reset in each block.
    q=np.zeros_like(m)
    dx=np.empty_like(x)
    dr=np.zeros_like(m)
    dm=np.zeros_like(m)
    for j in reversed(range(len(entering))):
        H=entering[j]
        E=np.zeros_like(m)
        block=range(j*C,min((j+1)*C,len(x)))
        for t in block:
            A,D,Ar,Dr=coeff[at[t]]
            E=A*E+Ar*H+Dr*x[t,:,None]
            H=A*H+D*x[t,:,None]
            dr+=m*g[t,:,None]*E
            dm+=g[t,:,None]*H
        dr+=q*E
        for t in reversed(block):
            A,D,_,_=coeff[at[t]]
            z=m*g[t,:,None]+q
            dx[t]=(D*z).sum(1)
            q=A*z
    return one,(dx,dr,dm,q),np.abs(direct-y).max()

def compare(record,inp,w):
    dt=inp[f'dt{record}']
    x=np.zeros((len(dt),700))
    np.add.at(x,(inp[f'at{record}'],inp[f'ch{record}']),1.)
    assert int(x.sum())==len(inp[f'ch{record}'])
    results=[]
    rates=[]
    for grid,intervals in [('observed',dt),('mean',np.full_like(dt,dt.mean()))]:
        assert abs(intervals.sum()-dt.sum())<1e-10
        reference_vals=network(x,w,intervals,inp['y'][record])
        rates.append(np.concatenate([vals[1].ravel() for _,vals in reference_vals]))
        for j,(bank,ref) in enumerate(reference_vals):
            one,two,forward=scans(*bank,ref[4],intervals)
            for mode,diffs in [('one',one),('two',two)]:
                for name,a,b in zip(NAMES,diffs,ref):
                    norm=np.linalg.norm(b)
                    change=np.linalg.norm(a-b)
                    results.append(dict(record=record,grid=grid,bank=j+1,mode=mode,
                                  gradient=name,n=a.size,ref_l2=norm,abs_max=np.max(np.abs(a-b)),
                                  rel_l2=change/max(norm,1e-30),forward_abs_max=forward))
    diff=np.linalg.norm(rates[1]-rates[0])/max(np.linalg.norm(rates[0]),1e-30)
    details=dict(record=record,events=int(x.sum()),steps=len(dt),blocks=(len(dt)+C-1)//C,
                min_dt=dt.min(),median_dt=np.median(dt),max_dt=dt.max(),mean_dt=dt.mean(),
                summed_dt=dt.sum(),rate_gradient_relative_difference=diff)
    return results,details

def save(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)

def main(root,private,start,end):
    w=model(root)
    inp=np.load(private/'events.npz',allow_pickle=False)
    assert str(inp['source_hash'])==SOURCE
    t0=time.perf_counter()
    for record in range(start,end):
        rows,details=compare(record,inp,w)
        save(private/f'checks{record}.csv',rows)
        save(private/f'input{record}.csv',[details])
        print(record,len(rows),round(time.perf_counter()-t0,2),'s',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
