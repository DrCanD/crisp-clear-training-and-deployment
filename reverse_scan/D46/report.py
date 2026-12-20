"""Summarize paired numerical updates. Metrics are descriptive over 32 recordings."""
from common import *
from run import write
import sys,csv,json
HERE=Path(__file__).resolve().parent

def collect(private,kind):
    result=[]
    for i in range(32):
        with (private/f'{kind}{i}.csv').open() as f:
            for row in csv.DictReader(f):
                assert int(row['record'])==i
                result.append(row)
    return result

def quantiles(x):
    return dict(zip(['minimum','q25','median','q75','maximum'],np.percentile(x,[0,25,50,75,100]).tolist()))

def main(private):
    steps=collect(private,'steps')
    errors=collect(private,'errors')
    assert len(steps)==128 and len(errors)==4608
    write(HERE/'steps.csv',steps)
    write(HERE/'errors.csv',errors)
    pairs=[]
    idx={(int(row['record']),row['tape'],row['mode']):row for row in steps}
    for i in range(32):
        a=idx[i,'ram','one']
        b=idx[i,'ram','two']
        row=dict(record=i,T=int(a['T']),events=int(a['events']),C=int(b['C']),blocks=int(b['blocks']),
                 one_reverse_KiB=int(a['reverse_bytes'])/1024,two_reverse_KiB=int(b['reverse_bytes'])/1024,
                 saved_KiB=(int(b['all_bytes'])-int(a['all_bytes']))/1024,
                 reverse_reduction_pct=100*(1-int(a['reverse_bytes'])/int(b['reverse_bytes'])))
        for tape in ('ram','file'):
            one,two=[int(idx[i,tape,m]['all_bytes']) for m in ('one','two')]
            row[f'{tape}_one_KiB']=one/1024
            row[f'{tape}_two_KiB']=two/1024
            row[f'{tape}_reduction_pct']=100*(1-one/two)
        pairs.append(row)
    write(HERE/'pairs.csv',pairs)
    summary={k:quantiles([r[k] for r in pairs]) for k in pairs[0] if k!='record'}
    max_err={k:max(float(r[k]) for r in steps) for k in ('loss_abs','gradient_rel','increment_rel','updated_rel')}
    for kind in ('gradient','increment','updated'):
        for key in ('max_abs','rel_l2'):
            max_err[f'{kind}_tensor_{key}']=max(float(r[key]) for r in errors if r['kind']==kind)
    with np.load(private/'ref0.npz',allow_pickle=False) as ref:
        version=str(ref['torch_version'])
    with np.load(private/'events.npz',allow_pickle=False) as src:
        assert str(src['source_hash'])==SOURCE
        h5version=str(src['h5py_version'])
    result=dict(dataset='SHD official test rows 0..31 in file order',source_sha256=SOURCE,
                protocol_sha256=hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest(),
                h5py_extraction=h5version,python=sys.version.split()[0],numpy=np.__version__,torch=version,
                seed=SEED,eta=ETA,records=len(pairs),implementations=4,updates=len(steps),gradient_tensors=len(errors)//3,
                original_events=sum(r['events'] for r in pairs),original_steps=sum(r['T'] for r in pairs),
                trainable_scalars=sum(p.size for p in initialize().values()),
                max_error=max_err,description=summary)
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]))
