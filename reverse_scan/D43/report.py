"""Rebuild release CSVs from private run logs, without exporting events or labels."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
from gradients import HERE, MD, SOURCE, MODEL, ZIP, C, save, torch

def merge(private,prefix):
    result=[]
    for i in range(32):
        with (private/f'{prefix}{i}.csv').open() as f:
            for row in csv.DictReader(f):
                assert int(row['record'])==i
                result.append(row)
    return result

def main(private):
    details=merge(private,'input')
    checks=merge(private,'checks')
    raw=np.load(private/'events.npz',allow_pickle=False)
    assert len(checks)==2560 and len(details)==32
    assert str(raw['source_hash'])==SOURCE
    dt=np.concatenate([raw[f'dt{i}'] for i in range(32)])
    spacing=np.concatenate([raw[f'dt{i}'][:-1] for i in range(32)])
    assert len(dt)==sum(int(row['steps']) for row in details)
    assert len(dt)==len(spacing)+32
    assert all(int(row['events'])==len(raw[f'ch{i}']) for i,row in enumerate(details))
    names=('x','r','m','h0')
    summary=[]
    for grid in ('observed','mean'):
        for mode in ('one','two'):
            for name in names:
                g=[r for r in checks if (r['grid'],r['mode'],r['gradient'])==(grid,mode,name)]
                assert len(g)==160
                summary.append(dict(grid=grid,mode=mode,gradient=name,checks=len(g),
                       scalar_entries=sum(int(r['n']) for r in g),
                       median_relative=np.median([float(r['rel_l2']) for r in g]),
                       max_relative=max(float(r['rel_l2']) for r in g),
                       max_absolute=max(float(r['abs_max']) for r in g)))
    save(HERE/'summary.csv',summary)
    save(HERE/'checks.csv',checks)
    save(HERE/'records.csv',details)
    def quant(x):
        return dict(zip(['min','q25','median','q75','max'],np.percentile(x,[0,25,50,75,100]).tolist()))
    rate=[float(row['rate_gradient_relative_difference']) for row in details]
    meta=dict(dataset='SHD official test',source_sha256=SOURCE,rows='0..31 inclusive',
              zip_sha256=ZIP,checkpoint=MODEL,checkpoint_sha256=MD,model_arm='one',
              protocol_sha256=hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest(),
              python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,
              h5py_extraction=str(raw['h5py_version']),records=len(details),
              events=sum(int(row['events']) for row in details),
              steps=len(dt),per_record_steps=quant([int(r['steps']) for r in details]),
              nominal_unit_sec=1.0927734375/100,observed_gaps=len(spacing),
              original_gaps_sec=quant(spacing*(1.0927734375/100)),
              steps_with_terminal_hold=quant(dt),C=C,
              blocks_per_bank_per_grid=sum(int(r['blocks']) for r in details),
              variable_vs_mean_rate_rel_l2=quant(rate),
              forward_abs_max=max(float(r['forward_abs_max']) for r in checks),
              gradient_relative_max=max(float(r['rel_l2']) for r in checks),
              gradient_absolute_max=max(float(r['abs_max']) for r in checks))
    (HERE/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    main(Path(sys.argv[1]))
