"""Independent full BPTT through the original dense 700-channel count arrays."""
from common import *
import sys
import torch
from torch.nn import functional as Fnn
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def reference(src,i,private):
    # Build a dense input directly from D43, independently of sparse projection.
    dt=torch.from_numpy(src[f'dt{i}'])
    counts=torch.zeros(len(dt),F)
    counts.index_put_((torch.from_numpy(src[f'at{i}']),torch.from_numpy(src[f'ch{i}'])),
                      torch.ones(len(src[f'ch{i}'])),accumulate=True)
    truth=torch.tensor([int(src['y'][i])])
    p={k:torch.from_numpy(t).requires_grad_() for k,t in initialize().items()}
    x=counts@p['W1']+p['b1']
    for j in (1,2):
        lam=p[f'r{j}'].exp()
        a=torch.exp(-dt[:,None,None]*lam)
        d=-torch.expm1(-dt[:,None,None]*lam)/lam
        h=p[f'h{j}']
        seq=[]
        for retention,addition in zip(a.unbind(),(d*x[:,:,None]).unbind()):
            h=retention*h+addition
            seq.append(h)
        v=(torch.stack(seq)*p[f'm{j}']).sum(-1).tanh()
        if j==1:
            x=Fnn.linear(v,p['W2'],p['b2'])
    logits=Fnn.linear(v.mean(0),p['W3'],p['b3'])
    loss=Fnn.cross_entropy(logits[None],truth)
    loss.backward()
    optimizer=torch.optim.SGD(list(p.values()),lr=ETA,foreach=False)
    optimizer.step()
    fields={k:t.grad.detach().numpy() for k,t in p.items()}
    fields.update({'new_'+k:t.detach().numpy() for k,t in p.items()})
    assert np.isfinite(loss.item()) and all(np.isfinite(v).all() for v in fields.values())
    np.savez(private/f'ref{i}.npz',loss=loss.item(),torch_version=torch.__version__,**fields)

if __name__=='__main__':
    private=Path(sys.argv[1])
    with np.load(private/'events.npz',allow_pickle=False) as src:
        assert str(src['source_hash'])==SOURCE
        for i in range(32):
            reference(src,i,private)
            print('Reference',i,flush=True)
