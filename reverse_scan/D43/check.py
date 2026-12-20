"""Independent checks of D43 summary arithmetic using the Python standard library."""
from pathlib import Path
from itertools import product
from statistics import median
import csv, json, math, hashlib

BASE=Path(__file__).resolve().parent
def read(stem):
    with (BASE/f'{stem}.csv').open() as f:
        return list(csv.DictReader(f))

def main():
    records=read('records')
    stats=read('summary')
    raw=read('checks')
    meta=json.loads((BASE/'run.json').read_text())
    assert hashlib.sha256((BASE/'protocol.md').read_bytes()).hexdigest()==meta['protocol_sha256']
    assert len(records)==32 and len(stats)==16 and len(raw)==2560
    assert [int(r['record']) for r in records]==list(range(32))
    for row in records:
        n=int(row['steps'])
        assert int(row['events'])>=n>1
        assert int(row['blocks'])==(n+24)//25
        assert math.isclose(float(row['mean_dt'])*n,float(row['summed_dt']),rel_tol=1e-12)
        assert 0<float(row['min_dt'])<=float(row['median_dt'])<=float(row['max_dt'])
    assert sum(int(r['steps']) for r in records)==meta['steps']==meta['observed_gaps']+32
    assert sum(int(r['events']) for r in records)==meta['events']
    assert sum(int(r['blocks']) for r in records)==meta['blocks_per_bank_per_grid']
    assert math.isclose(median(float(r['rate_gradient_relative_difference']) for r in records),
                        meta['variable_vs_mean_rate_rel_l2']['median'])
    keys=tuple(product(range(32),('observed','mean'),range(1,6),('one','two'),('x','r','m','h0')))
    out={(int(r['record']),r['grid'],int(r['bank']),r['mode'],r['gradient']):r for r in raw}
    assert set(out)==set(keys) and len(out)==len(raw)
    for (i,grid,j,mode,grad),r in out.items():
        n=int(records[i]['steps'])
        size=(20 if j==5 else 256)*(n if grad=='x' else (1 if j==5 else 8))
        assert int(r['n'])==size
        assert all(math.isfinite(float(r[k])) for k in ['ref_l2','forward_abs_max','abs_max','rel_l2'])
        assert float(r['ref_l2'])>0
        assert float(r['abs_max'])<1e-11 or float(r['rel_l2'])<1e-8
        assert float(r['ref_l2'])==float(out[i,grid,j,'one',grad]['ref_l2'])
    for row in stats:
        subset=[r for r in raw if all(r[k]==row[k] for k in ('grid','mode','gradient'))]
        assert len(subset)==int(row['checks'])==160
        assert sum(int(r['n']) for r in subset)==int(row['scalar_entries'])
        assert max(float(r['abs_max']) for r in subset)==float(row['max_absolute'])
        assert max(float(r['rel_l2']) for r in subset)==float(row['max_relative'])
        assert math.isclose(median(float(r['rel_l2']) for r in subset),float(row['median_relative']))
    assert max(float(r['rel_l2']) for r in raw)==meta['gradient_relative_max']
    assert max(float(r['abs_max']) for r in raw)==meta['gradient_absolute_max']
    assert max(float(r['forward_abs_max']) for r in raw)==meta['forward_abs_max']
    print('D43 passed:',len(raw),'gradient tensors,',meta['steps'],'steps,',
          meta['events'],'events. Largest relative error',meta['gradient_relative_max'])
if __name__=='__main__':
    main()
