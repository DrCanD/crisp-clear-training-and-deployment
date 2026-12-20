"""Offline validation of the paired SGD updates and associative scan records."""
import csv
from pathlib import Path
import json, subprocess, sys
from statistics import median
from math import isclose

if not __debug__:
    raise RuntimeError("Use Python without -O.")
HERE=Path(__file__).resolve().parent
from check_extensions import inventory

def table(n):
    with (HERE/n).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def same_inputs():
    prev=json.loads((HERE/'D43/run.json').read_bytes())
    new=json.loads((HERE/'D46/summary.json').read_bytes())
    assert new['source_sha256']==prev['source_sha256']
    assert new['records']==prev['records']==32
    assert new['original_events']==prev['events']==266295
    assert new['original_steps']==prev['steps']==86294
    for a,b in zip(table('D43/records.csv'),table('D46/pairs.csv'),strict=True):
        assert a['record']==b['record'] and a['events']==b['events'] and a['steps']==b['T']
    steps=table('D46/steps.csv')
    for policy in ('ram','file'):
        num={(r['record'],r['mode']):int(r['all_bytes']) for r in steps if r['tape']==policy}
        delta=[100*(1.-num[str(i),'one']/num[str(i),'two']) for i in range(32)]
        assert isclose(median(delta),new['description'][policy+'_reduction_pct']['median'])
    print('Verified D43 and D46 use matching input digests, recording lengths and event totals.',flush=True)

def groups():
    results=table('D47/summary.csv')
    assert len(results)==18
    for grid in ('unit','irregular'):
        for n in ('100','400','1600'):
            r={v['schedule']:v for v in results if v['T']==n and v['clock']==grid}
            assert len(r)==3 and all(int(z['seeds'])==3 for z in r.values())
            for k in ('input_bytes','output_bytes'):
                assert len({z[k] for z in r.values()})==1
            assert r['two_affine']['levels_per_scan']==r['reverse_tree']['levels_per_scan']
            assert r['two_affine']['maps_per_scan']==r['reverse_tree']['maps_per_scan']
    print('Verified matching D47 input and return sizes within all six length and clock groups.',flush=True)

if __name__=='__main__':
    inventory()
    for study in ('D46','D47'):
        subprocess.run([sys.executable,'-B','check.py'],cwd=HERE/study,check=True)
    same_inputs()
    groups()
    print('PASS')
