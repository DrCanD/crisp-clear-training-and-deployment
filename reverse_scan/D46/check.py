"""Verify D46 released aggregates without NumPy, PyTorch, model weights or SHD."""
import csv, math, json, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent

def read(stem):
    with (HERE/f'{stem}.csv').open() as f:
        return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1.e-12,abs_tol=1.e-28),(a,b)

def quantile(sequence,q):
    seq=sorted(float(x) for x in sequence)
    p=(len(seq)-1)*q
    i=math.floor(p)
    return seq[i]+(p-i)*(seq[math.ceil(p)]-seq[i])

def main():
    meta=json.loads((HERE/'summary.json').read_text())
    steps,pairs,errors=map(read,('steps','pairs','errors'))
    assert hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()==meta['protocol_sha256']
    assert meta['source_sha256']=='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
    assert len(steps)==meta['updates']==128 and len(pairs)==meta['records']==32
    assert len(errors)==meta['gradient_tensors']*3==4608
    assert meta['eta']==.01 and meta['seed']==46001
    assert sum(int(p['T']) for p in pairs)==meta['original_steps']==86294
    assert sum(int(p['events']) for p in pairs)==meta['original_events']==266295
    key=lambda r:(int(r['record']),r['mode'],r['tape'])
    indexed={key(row):row for row in steps}
    details={key(row)+(row['kind'],row['tensor']):row for row in errors}
    assert len(indexed)==128 and len(details)==4608
    assert len({r['initial_sha256'] for r in steps})==1
    # Derive buffer sizes independently from the shapes described in README.md.
    H,K,F,D=64,4,700,20
    n=F*H+H+H*H+H+H*D+D+2*3*H*K
    assert n==51860==meta['trainable_scalars']
    fixed=8*(3*H+(2+5+2+4)*H*K)
    common=8*(2*H+H+H+D+H*H)
    assert fixed==28160 and common==34976
    tensors=['W1','b1','W2','b2','W3','b3','r1','r2','m1','m2','h1','h2']
    for i,pair in enumerate(pairs):
        assert int(pair['record'])==i
        T,E=int(pair['T']),int(pair['events'])
        assert T>0 and E>=T
        # Enumerate capacities with an independent ceiling expression.
        costs=[(2*H*8*c+2*H*K*8*(math.ceil(T/c)-1),c) for c in range(1,T+1)]
        extra,C=min(costs)
        assert C==int(pair['C']) and int(pair['blocks'])==math.ceil(T/C)
        close(pair['one_reverse_KiB'],fixed/1024)
        close(pair['two_reverse_KiB'],(fixed+extra)/1024)
        close(pair['saved_KiB'],extra/1024)
        close(pair['reverse_reduction_pct'],100*extra/(fixed+extra))
        for tape in ('ram','file'):
            values={}
            for mode in ('one','two'):
                r=indexed[i,mode,tape]
                assert int(r['T'])==int(r['rows_consumed'])==T and int(r['events'])==E
                same=indexed[i,mode,'ram']
                for field in ('loss','initial_sha256','gradient_sha256','updated_sha256'):
                    assert same[field]==r[field]
                assert r['loss']==indexed[i,'one','ram']['loss']
                assert 0<=float(r['loss_abs'])<1.e-10 and math.isfinite(float(r['loss']))
                assert r['updated_sha256']!=r['initial_sha256']
                blocked=mode=='two'
                cap=C if blocked else T
                B=math.ceil(T/cap)
                assert int(r['C'])==cap and int(r['blocks'])==B
                assert int(r['bank_steps_replayed'])==(2*T if blocked else 0)
                expected=dict(input_bytes=8*T+4*(T+1)+2*E,activation_bytes=1024*T if tape=='ram' else 0,
                              weights_bytes=8*n,gradients_bytes=8*n,common_bytes=common,fixed_bytes=fixed,
                              pending_bytes=1024*C if blocked else 0,checkpoint_bytes=4096*(B-1))
                total=sum(expected.values())
                for field,amount in expected.items():
                    assert int(r[field])==amount
                assert int(r['reverse_bytes'])==fixed+(extra if blocked else 0)
                assert int(r['all_bytes'])==total
                assert int(r['file_write'])==(1024*T if tape=='file' else 0)
                assert int(r['file_read'])==((1536 if blocked else 1024)*T if tape=='file' else 0)
                close(pair[f'{tape}_{mode}_KiB'],total/1024)
                values[mode]=total
                for kind in ('gradient','increment','updated'):
                    block=[details[i,mode,tape,kind,k] for k in tensors]
                    for a in block:
                        rel,absolute,ref,diff=[float(a[k]) for k in ('rel_l2','max_abs','ref_norm','diff_norm')]
                        assert all(math.isfinite(x) and x>=0 for x in (rel,absolute,ref,diff))
                        assert ref>0 and (rel<1.e-9 or absolute<1.e-11)
                        close(rel,diff/ref)
                        assert absolute<=diff*(1+1.e-12)
                    joint=lambda k:math.hypot(*(float(a[k]) for a in block))
                    close(r[kind+'_rel'],joint('diff_norm')/joint('ref_norm'))
            assert values['two']-values['one']==extra
            close(pair[tape+'_reduction_pct'],100*extra/values['two'])
    for metric,report in meta['description'].items():
        for name,q in zip(('minimum','q25','median','q75','maximum'),(0,.25,.5,.75,1)):
            close(report[name],quantile((r[metric] for r in pairs),q))
    for k,val in meta['max_error'].items():
        if '_tensor_' in k:
            kind,name=k.split('_tensor_')
            maximum=max(float(r[name]) for r in errors if r['kind']==kind)
        else:
            maximum=max(float(r[k]) for r in steps)
        close(maximum,val)
    print('D46 verified. 32 recordings, 128 numerical updates, 1536 parameter-gradient tensors.')
    for tape in ('ram','file'):
        print(tape, 'median array reduction %.4f%%'%meta['description'][tape+'_reduction_pct']['median'])

if __name__=='__main__':
    main()
