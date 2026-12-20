"""Numerical harness. Reference values are not part of the Step array counts."""
from step import Step
from common import *
import sys,csv,json,math

def compare(out,expected):
    error=out-expected
    denom=float(np.linalg.norm(expected))
    delta=float(np.linalg.norm(error))
    rel=delta/max(denom,1.e-30)
    maxabs=float(np.max(np.abs(error)))
    assert all(math.isfinite(x) for x in (rel,maxabs,denom))
    assert rel<1.e-9 or maxabs<1.e-11,(rel,maxabs)
    return dict(max_abs=maxabs,rel_l2=rel,ref_norm=denom,diff_norm=delta)

def joint(rows,field):
    sel=[d for d in rows if d['kind']==field]
    return math.hypot(*(v['diff_norm'] for v in sel))/math.hypot(*(v['ref_norm'] for v in sel))

def execute(src,private,i,mode,policy):
    arrays,label=recording(src,i)
    op=Step(arrays,label,mode,policy,private)
    start_hash=digest(op.p)
    loss=op.forward()
    op.backward()
    grad_hash=digest(op.grad)
    rows=[]
    key=dict(record=i,mode=mode,tape=policy)
    with np.load(private/f'ref{i}.npz',allow_pickle=False) as ref:
        loss_error=abs(loss-float(ref['loss']))
        assert loss_error<1.e-10
        for name,g in op.grad.items():
            rows.append(dict(**key,kind='gradient',tensor=name,**compare(g,ref[name])))
        op.update()
        new_hash=digest(op.p)
        start=initialize()
        assert start_hash==digest(start)
        for name,p in op.p.items():
            target=ref['new_'+name]
            rows.append(dict(**key,kind='updated',tensor=name,**compare(p,target)))
            rows.append(dict(**key,kind='increment',tensor=name,**compare(p-start[name],target-start[name])))
    assert grad_hash!=start_hash!=new_hash
    size=lambda k:op.total.get(k,0)
    core=size('fixed')+size('pending')+size('checkpoints')
    out=dict(**key,T=op.T,events=len(op.channel),C=op.C,blocks=op.nb,
             input_bytes=size('input'),activation_bytes=size('tape'),
             weights_bytes=size('model'),gradients_bytes=size('gradients'),common_bytes=size('common'),
             fixed_bytes=size('fixed'),pending_bytes=size('pending'),checkpoint_bytes=size('checkpoints'),
             reverse_bytes=core,all_bytes=op.arrays,file_write=op.written,file_read=op.read,
             rows_consumed=op.consumed,bank_steps_replayed=op.replayed,
             loss=loss,loss_abs=loss_error,gradient_rel=joint(rows,'gradient'),
             increment_rel=joint(rows,'increment'),updated_rel=joint(rows,'updated'),
             initial_sha256=start_hash,gradient_sha256=grad_hash,updated_sha256=new_hash)
    return out,rows

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main(private,start,end):
    with np.load(private/'events.npz',allow_pickle=False) as src:
        for i in range(start,end):
            summary,checks=[],[]
            for mode in ['one','two']:
                for policy in ['ram','file']:
                    out,rows=execute(src,private,i,mode,policy)
                    summary.append(out)
                    checks.extend(rows)
                for field in ('gradient_sha256','updated_sha256','loss','reverse_bytes'):
                    assert summary[-1][field]==summary[-2][field]
            assert len({d['initial_sha256'] for d in summary})==1
            assert len({d['loss'] for d in summary})==1
            write(private/f'steps{i}.csv',summary)
            write(private/f'errors{i}.csv',checks)
            print('Checked',i,summary[0]['T'],flush=True)
if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
