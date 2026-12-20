"""Read-only audit of Terra D35–D37 output. Python 3.10+ and NumPy only.

    python verify_results.py D35_D36_D37_results.zip
    python verify_results.py path/to/results --json
    python verify_results.py after_d35.zip --stages d35

Reads saved predictions and labels. Never imports archived code, unpickles a
model, runs an experiment or extracts a ZIP. SHA-256 checks verify integrity,
not authorship. All timing contrasts use medians of within-pair percentages.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile, BadZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
STAGES = ('d35', 'd36', 'd37')
TOL = 1e-4


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def number(x):
    v = float(x)
    require(math.isfinite(v), f'Nonfinite value {x}')
    return v


def positive(x):
    v = number(x)
    require(v > 0, f'Expected positive value, got {x}')
    return v


def check(got, expected, name):
    require(math.isclose(number(got), number(expected), abs_tol=1e-8, rel_tol=1e-8),
            f'{name} mismatch, {got} vs {expected}')


def index(rows, key, expected, what):
    d = {key(r):r for r in rows}
    target = set(expected)
    require(len(d) == len(rows), f'{what} duplicate rows')
    require(set(d) == target,
            f'{what} expected {len(target)} keys, got {len(d)}, '
            f'missing {list(target-set(d))[:3]}, extra {list(set(d)-target)[:3]}')
    return d


def maximum(rows, keys, inclusive=False):
    values = [number(r[k]) for r in rows for k in keys]
    require(min(values) >= 0 and (max(values)<=TOL if inclusive else max(values)<TOL),
            f'Numerical checks failed for {keys}, max {max(values)}')
    return max(values)


def contrast(new, old):
    """Paired times. Positive gain indicates that the named new arm is faster."""
    require(len(new)==len(old) and len(new)>0, 'Pairing mismatch')
    a, b = np.array(new,dtype=float), np.array(old,dtype=float)
    require(np.isfinite(a+b).all() and np.min([a,b])>0, 'Invalid times')
    gains = 100*(1-a/b)
    return dict(median_gain_pct=float(np.median(gains)), wins=int((a<b).sum()),
                pairs=len(a), min_pct=float(gains.min()), max_pct=float(gains.max()))


class Source:
    """Allow an unpacked runner directory, its results/ child or a ZIP."""
    def __init__(self,path):
        self.z = None
        if path.is_dir():
            self.folder = path/'results' if (path/'results').is_dir() else path
            self.names = {p.name:p for p in self.folder.iterdir() if p.is_file()}
        else:
            self.z = ZipFile(path)
            members = [n for n in self.z.namelist() if not n.endswith('/')]
            require(len(members)==len(set(members)), 'Duplicate ZIP entries')
            roots = {PurePosixPath(p).parent for p in members if PurePosixPath(p).name
                     in {'checksums.json','d35_done.json','d36_done.json','d37_summary.json'}}
            require(len(roots)==1,'Expected one results directory in the ZIP')
            self.folder = roots.pop()
            self.names = {PurePosixPath(p).name:p for p in members if PurePosixPath(p).parent==self.folder}

    def close(self):
        if self.z is not None:
            self.z.close()

    def data(self,name):
        require(name in self.names, f'Missing {name}')
        loc = self.names[name]
        return self.z.read(loc) if self.z is not None else loc.read_bytes()

    def obj(self,name):
        return json.loads(self.data(name))

    def csv(self,name,n):
        rows = list(csv.DictReader(io.StringIO(self.data(name).decode('utf-8-sig'))))
        require(len(rows)==n and all(None not in r and None not in r.values() for r in rows),
                f'{name} expected {n} complete rows, got {len(rows)}')
        return rows

    def audit(self,stages):
        info = dict(verified_sha256=0, missing_optional_payload=[])
        if 'checksums.json' in self.names:
            manifest = self.obj('checksums.json')
            require(manifest, 'Empty checksum manifest')
            for name, expected in manifest.items():
                p = PurePosixPath(name)
                require(not p.is_absolute() and '..' not in p.parts and ':' not in name
                        and chr(92) not in name, 'Invalid manifest key')
                if p.parent == PurePosixPath('results'):
                    blob = self.data(p.name)
                elif self.z is not None:
                    blob = self.z.read(str(self.folder.parent/p))
                else:
                    loc = self.folder.parent/p
                    if not loc.is_file():
                        info['missing_optional_payload'].append(name)
                        continue
                    blob = loc.read_bytes()
                require(sha(blob)==expected, f'SHA-256 mismatch {name}')
                info['verified_sha256'] += 1
                if name=='data/inputs.json':
                    info['shd_sha256'] = json.loads(blob)['shd.npz']['sha256']
            expected = {'results/'+n for n in self.names if n.startswith((*STAGES,'run.json'))}
            require(expected.issubset(manifest), 'Unlisted experiment files')
        else:
            require(self.z is None, 'No checksums.json in results ZIP')
            info['missing_optional_payload'].append('checksums.json')
        if 'run.json' in self.names:
            meta = self.obj('run.json')
            require(meta.get('data_checked') and 'A100' in meta.get('gpu',''), 'Invalid device or inputs')
            info['gpu'] = meta['gpu']
            for s in stages:
                require(meta['stages'].get(s,{}).get('status')=='complete', f'Incomplete run {s}')
        return info


def audit35(src):
    methods = ('remat','two','one','conv1d','fft')
    cases = [('shd',100,8), ('ssc',100,8), ('activity',100,8), ('activity',400,8)]
    cases += [('activity',1600,k) for k in (1,2,4,8,16)]
    grids = {100:[10,25,100],400:[25,100,400],1600:[100,400,1600]}
    meta = src.obj('d35_done.json')
    require(meta['updates']==99 and meta['groups']==2970 and 'A100' in meta['gpu'], 'D35 completion')
    require(set(map(tuple,meta['cases']))==set(cases) and tuple(meta['methods'])==methods, 'D35 design')
    ops = src.csv('d35_operator.csv',35)
    index(ops, lambda r:(int(r['T']),int(r['K']),r['method']),
          ((t,k,m) for d,t,k in cases for m in methods),'D35 operators')
    op_err = maximum(ops, ('output','dx','dr','dm'))
    path = lambda r:(r['task'],int(r['T']),int(r['K']),r['method'],int(r['C']))
    rows = src.csv('d35_updates.csv',99)
    expected = [(d,t,k,m,c) for d,t,k in cases for m in methods
                for c in (grids[t] if m in methods[:3] else [t])]
    configs = index(rows,path,expected,'D35 configurations')
    errors = maximum(rows, ('gradient_rel','logit_rel'))
    phases = {'warm':3,'calibration':5,'eval':22}
    groups = index(src.csv('d35_timings.csv',2970),
                   lambda r:(path(r),r['stage'],int(r['group'])),
                   ((p,st,i) for p in expected for st,n in phases.items() for i in range(n)),
                   'D35 groups')
    out = []
    for case in cases:
        ds,T,K = case
        paths = [p for p in expected if p[:3]==case]
        for name in ('weights_sha','batch_sha','nparam'):
            require(len({configs[p][name] for p in paths})==1, f'D35 unequal {case} {name}')
        cal, ev = {}, {}
        for st,n in phases.items():
            for i in range(n):
                slots = sorted(int(groups[p,st,i]['slot']) for p in paths)
                require(slots==list(range(11)),f'D35 group order {case} {st} {i}')
            for p in paths:
                rs = [groups[p,st,i] for i in range(n)]
                tt = [positive(r['ms']) for r in rs]
                if st=='eval':
                    require(Counter(int(r['slot']) for r in rs)==Counter({j:2 for j in range(11)}),
                            f'D35 unbalanced order {p}')
                    ev[p] = tt
                    check(configs[p]['eval_ms'],np.median(tt),p)
                    require(all(int(r['reps'])==int(configs[p]['reps']) for r in rs),'D35 reps')
                else:
                    require(all(int(r['reps'])==1 for r in rs),'D35 setup reps')
                    if st=='calibration':
                        cal[p] = float(np.median(tt))
                        check(configs[p]['cal_ms'],cal[p],p)
        for p in paths:
            row = configs[p]
            require(int(row['groups'])==22 and int(row['reps'])==(1 if max(cal.values())>25 else 3),
                    f'D35 group counts {p}')
            require(int(row['seed'])==51001 and int(row['full_block'])==int(p[-1]==T),
                    f'D35 design {p}')
            require(abs(number(row['loss'])-number(configs[case+('remat',T)]['loss']))<TOL,
                    f'D35 loss {p}')
            check(row['peak_MiB'],max(positive(row['capture_MiB']),positive(row['eager_MiB'])),p)
        for scope in ('full_block','chosen'):
            selected = [p for p in paths if int(configs[p][scope])==1]
            require(Counter(p[3] for p in selected)==Counter(methods), f'D35 selection {case}')
            one = next(p for p in selected if p[3]=='one')
            summary = dict(task=ds,T=T,K=K,scope=scope,methods={})
            for p in selected:
                m = p[3]
                if scope=='chosen':
                    check(cal[p],min(cal[q] for q in paths if q[3]==m),f'calibration {p}')
                summary['methods'][m] = dict(C=p[4],ms=float(np.median(ev[p])),
                    peak_MiB=positive(configs[p]['peak_MiB']),one_vs_method=contrast(ev[one],ev[p]))
            out.append(summary)
    return dict(configurations=len(rows),timing_groups=len(groups),operator_checks=len(ops),
                max_operator_error=op_err,max_network_error=errors,comparisons=out)


def audit36(src,shd,hash_expected):
    ks = (1,2,4,8)
    grid = ks+(16,)
    seeds = range(51001,51006)
    epochs = range(1,25)
    steps = range(1,59)
    meta = src.obj('d36_done.json')
    require(meta['complete'] and meta['runs']==20 and 'A100' in meta['gpu'],'D36 completion')
    require(tuple(meta['K'])==ks and tuple(meta['seeds'])==tuple(seeds) and meta['epochs']==24,'D36 design')
    if not hash_expected:
        hash_expected = json.loads((shd.parent/'inputs.json').read_text())['shd.npz']['sha256']
    require(sha(shd.read_bytes())==hash_expected,'SHD input checksum')
    with np.load(shd,allow_pickle=False) as z:
        val,test,strict = z['valid_y'],z['test_y'],z['strict'].astype(bool)
        require(len(z['train_y'])==7340 and val.shape==(816,) and test.shape==strict.shape==(2264,)
                and strict.sum()==1840,'SHD counts')
    checks = src.csv('d36_checks.csv',5)
    index(checks,lambda r:int(r['K']),grid,'D36 checks')
    max_err = maximum(checks, ('output','gradient','dx','dr','dm','dh0'))
    sweep = index(src.csv('d36_sweep.csv',100),lambda r:(int(r['K']),int(r['group'])),
                  ((k,i) for k in grid for i in range(1,21)), 'D36 sweep')
    fixed = {}
    for i in range(1,21):
        require(sorted(int(sweep[k,i]['slot']) for k in grid)==list(range(1,6)), 'D36 sweep slots')
    for k in grid:
        vals = []
        for i in range(1,21):
            row = sweep[k,i]
            require(row['phase']==('warmup' if i<=10 else 'evaluation'), 'D36 sweep phase')
            if i>10:
                vals.append(positive(row['update_ms']))
        require(Counter(int(sweep[k,i]['slot']) for i in range(11,21))==
                Counter({i:2 for i in range(1,6)}), 'D36 sweep order')
        fixed[k] = dict(median_ms=float(np.median(vals)),extra_MiB=positive(sweep[k,11]['extra_MiB']),
                        parameters=int(sweep[k,11]['parameters']))
    key = lambda r:(int(r['seed']),int(r['K']))
    runs = index(src.csv('d36_runs.csv',20),key,((s,k) for s in seeds for k in ks),'D36 runs')
    for seed in seeds:
        ep = index(src.csv(f'd36_epochs_{seed}.csv',96),lambda r:(int(r['K']),int(r['epoch'])),
                   ((k,e) for k in ks for e in epochs),'D36 epochs')
        times = index(src.csv(f'd36_timings_{seed}.csv',5568),
                      lambda r:(int(r['K']),int(r['epoch']),int(r['step'])),
                      ((k,e,j) for k in ks for e in epochs for j in steps),'D36 times')
        require(all(int(r['seed'])==seed for r in [*ep.values(),*times.values()]),'D36 seed mismatch')
        for e in epochs:
            for j in steps:
                require(sorted(int(times[k,e,j]['slot']) for k in ks)==[1,2,3,4],'D36 step slots')
        seeds_csv = index(src.csv(f'd36_seed_{seed}.csv',4),key,((seed,k) for k in ks),'D36 seed rows')
        with np.load(io.BytesIO(src.data(f'd36_preds_{seed}.npz')),allow_pickle=False) as z:
            keys = {f'valid_k{k}_e{e}' for k in ks for e in epochs}|{f'test_k{k}' for k in ks}
            require(set(z.files)==keys and len(z.files)==100,'D36 predictions')
            for k in ks:
                tag = f'D36 seed={seed} K={k}'
                run = runs[seed,k]
                require(run==seeds_csv[seed,k],tag+' seed mismatch')
                require(sha(src.data(f'd36_K{k}_{seed}.pt'))==run['model_sha256'],tag+' model checksum')
                require(int(run['parameters'])==fixed[k]['parameters'],tag+' parameter count')
                positive(run['extra_MiB'])
                require(Counter(int(times[k,e,j]['slot']) for e in epochs for j in steps)==
                        Counter({i:348 for i in range(1,5)}),tag+' imbalance')
                hit = None
                streak = 0
                elapsed = 0.
                for e in epochs:
                    v = z[f'valid_k{k}_e{e}']
                    require(v.shape==val.shape and np.issubdtype(v.dtype,np.integer)
                            and np.all((v>=0)&(v<20)),tag+' validation labels')
                    acc = 100*int((v==val).sum())/len(val)
                    row = ep[k,e]
                    require(int(row['valid_n'])==len(val),tag+' validation count')
                    number(row['last_loss'])
                    number(row['last_gradient_norm'])
                    check(row['valid_pct'],acc,tag+' validation')
                    check(row['beta'],1+4*min((e-1)/7.,1.),tag+' slope')
                    ms = sum(positive(times[k,e,j]['ms']) for j in steps)
                    elapsed += ms*.001
                    check(row['epoch_ms'],ms,tag+' epoch time')
                    check(row['update_ms'],ms/58,tag+' step time')
                    check(row['cumulative_update_s'],elapsed,tag+' cumulative time')
                    streak = streak+1 if acc>=85 else 0
                    if streak>=3 and hit is None:
                        hit=e
                        check(run['seconds85'],elapsed,tag+' seconds to target')
                    require(row['epoch85']==str(hit or ''),tag+' threshold history')
                require(run['epoch85']==str(hit or '') and (hit or not run['seconds85']), tag+' threshold')
                check(run['valid_pct'],round(acc,2),tag+' last validation')
                check(run['total_update_s'],elapsed,tag+' time')
                check(run['update_ms'],1000*elapsed/(24*58),tag+' update time')
                pred = z[f'test_k{k}']
                require(pred.shape==test.shape and np.issubdtype(pred.dtype,np.integer)
                        and np.all((pred>=0)&(pred<20)),tag+' test labels')
                for mask,n_field,right,pct in ((np.ones_like(strict),'test_n','correct','test_pct'),
                                             (strict,'strict_n','strict_correct','strict_pct')):
                    n = int(mask.sum())
                    correct = int(((pred==test)&mask).sum())
                    require(int(run[n_field])==n and int(run[right])==correct,tag+' '+right)
                    check(run[pct],100*correct/n,tag+' '+pct)
    sums = index(src.csv('d36_summary.csv',4),lambda r:int(r['K']),ks,'D36 summary')
    summary,paired = [],[]
    def arr(k,field):
        return np.array([number(runs[s,k][field]) for s in seeds])
    for k in ks:
        row = dict(K=k,parameters=fixed[k]['parameters'],
                   hit85=sum(bool(runs[s,k]['epoch85']) for s in seeds))
        for field in ('test_pct','strict_pct','update_ms','extra_MiB'):
            values = arr(k,field)
            for metric,v in [('mean',values.mean()),('sd',values.std(ddof=1)),('median',np.median(values))]:
                name = field+'_'+metric
                check(sums[k][name],v,'D36 '+name)
                row[name] = float(v)
        summary.append(row)
        for ref in ks:
            if ref>=k:
                continue
            record = dict(K=k,baseline_K=ref,time=contrast(arr(k,'update_ms'),arr(ref,'update_ms')))
            for field in ('test_pct','strict_pct'):
                d = arr(k,field)-arr(ref,field)
                record[field] = dict(mean_diff_pp=float(d.mean()),median_diff_pp=float(np.median(d)),
                                     improved=int((d>0).sum()),per_seed_pp=d.tolist())
            paired.append(record)
    return dict(runs=len(runs),epochs=480,training_update_records=27840,
                validation_predictions_checked=480*len(val),test_predictions_checked=20*len(test),
                strict_subset_per_model=1840,model_checksums=20,max_check_error=max_err,
                cost_only_sweep=fixed,summary=summary,paired=paired)


def audit37(src):
    methods = ('ad','hand','jvp','jvp_step')
    shapes = [(100,c,128,256,8) for c in (25,100)]
    shapes += [(t,c,8,64,8) for t in (100,400,1600) for c in (25,t)]
    meta = src.obj('d37_summary.json')
    require(meta['status']=='complete' and not meta['smoke'] and meta['backend']=='gpu'
            and 'A100' in meta['device'] and meta['cases']==32 and meta['timings']==768,
            'D37 completion or device')
    require(tuple(meta['methods'])==methods and meta['measurements_per_method']==24
            and meta['warmups_per_method']==4,'D37 methods')
    key = lambda r:(tuple(int(r[f]) for f in ('T','C','B','H','K')),r['method'])
    ops = index(src.csv('d37_operators.csv',32),key,((s,m) for s in shapes for m in methods),'D37 ops')
    times = index(src.csv('d37_times.csv',768),lambda r:(*key(r),int(r['rep'])),
                  ((s,m,j) for s in shapes for m in methods for j in range(1,25)),'D37 times')
    err = maximum(ops.values(),('rel','rel_h0','rel_x','rel_r','rel_m'),inclusive=True)
    joint = maximum(ops.values(),('rel',),inclusive=True)
    check(meta['max_joint_error'],joint,'D37 joint error')
    out = []
    for i,s in enumerate(shapes):
        row = dict(T=s[0],C=s[1],B=s[2],H=s[3],K=s[4],methods={})
        seq = {m:[positive(times[s,m,j]['ms']) for j in range(1,25)] for m in methods}
        ref = number(ops[s,'ad']['value'])
        for m in methods:
            op = ops[s,m]
            require(abs(number(op['value'])-ref)<=TOL*(1+abs(ref)),f'D37 value {s} {m}')
            for j in range(1,25):
                pos = int(times[s,m,j]['position'])
                require(1<=pos<=4 and m==methods[(i+j-1+(0,1,3,2)[pos-1])%4], 'D37 order')
            p25,med,p75 = np.percentile(seq[m],[25,50,75])
            for name,v in [('p25_ms',p25),('median_ms',med),('p75_ms',p75)]:
                check(op[name],v,'D37 '+name)
            paired = contrast(seq['hand'],seq[m])
            check(op['median_hand_gain_pct'],paired['median_gain_pct'],'D37 paired gain')
            check(op['hand_wins'],paired['wins'],'D37 wins')
            mem = None
            if op['compiled_total_B']:
                total = sum(int(op['compiled_'+k+'_B']) for k in ('argument','output','temp'))
                total -= int(op['compiled_alias_B'])
                require(total==int(op['compiled_total_B']) and total>=0,'D37 memory estimate')
                mem = total/2**20
            row['methods'][m] = dict(median_ms=float(med),compiled_estimate_MiB=mem,
                                     hand_vs_method=paired)
        out.append(row)
    return dict(cases=len(ops),timings=len(times),max_joint_error=joint,
                max_component_or_joint_error=err,operator_only=out)


def display(report):
    print('SHA-256 verified files',report['audit']['verified_sha256'])
    if report['audit']['missing_optional_payload']:
        print('Unavailable manifest or source files',report['audit']['missing_optional_payload'])
    if 'd35' in report:
        r = report['d35']
        print('D35 fixed-batch updates, 99 configurations, 2970 groups. Max operator and network errors',
              r['max_operator_error'],r['max_network_error'])
        print('task T K selection | method C ms peak_MiB paired_one_gain_pct')
        for a in r['comparisons']:
            print(a['task'],a['T'],a['K'],a['scope'], '|', ' | '.join(
                f"{k} {m['C']} {m['ms']:.4f} {m['peak_MiB']:.2f} {m['one_vs_method']['median_gain_pct']:+.2f}"
                for k,m in a['methods'].items()))
    if 'd36' in report:
        r = report['d36']
        print('D36 predictions verified across 480 validation and 20 test runs. Max check error',
              r['max_check_error'])
        print('K nparam test_mean_pct strict_mean_pct median_update_ms median_extra_MiB hits85')
        for a in r['summary']:
            print(a['K'],a['parameters'],*(round(a[k],4) for k in
                  ('test_pct_mean','strict_pct_mean','update_ms_median','extra_MiB_median')),a['hit85'])
        print('K baseline_K mean_test_diff_pp mean_strict_diff_pp paired_time_gain_pct')
        for a in r['paired']:
            print(a['K'],a['baseline_K'],round(a['test_pct']['mean_diff_pp'],4),
                  round(a['strict_pct']['mean_diff_pp'],4),round(a['time']['median_gain_pct'],3))
        print('D36 fixed-batch sweep, timing only, K and median ms',
              [(k,round(v['median_ms'],4)) for k,v in r['cost_only_sweep'].items()])
    if 'd37' in report:
        r = report['d37']
        print('D37 synthetic operators, 32 cases, 768 calls. Max joint error',r['max_joint_error'])
        print('T C B H K | method median_ms paired_hand_gain_pct')
        for a in r['operator_only']:
            print(*(a[k] for k in ('T','C','B','H','K')), '|', ' | '.join(
                f"{k} {m['median_ms']:.4f} {m['hand_vs_method']['median_gain_pct']:+.2f}"
                for k,m in a['methods'].items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Results ZIP, unpacked root or results folder')
    parser.add_argument('--shd',type=Path,default=HERE/'src/data/shd.npz')
    parser.add_argument('--stages',choices=STAGES,nargs='+',default=STAGES)
    parser.add_argument('--json',action='store_true',help='Print all details to standard output')
    args = parser.parse_args()
    src = Source(args.source)
    try:
        report = dict(audit=src.audit(args.stages))
        if 'd35' in args.stages:
            report['d35'] = audit35(src)
        if 'd36' in args.stages:
            report['d36'] = audit36(src,args.shd,report['audit'].get('shd_sha256'))
        if 'd37' in args.stages:
            report['d37'] = audit37(src)
    finally:
        src.close()
    if args.json:
        print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    else:
        display(report)


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,TypeError,IndexError,OSError,BadZipFile) as e:
        print('AUDIT FAILED',str(e),file=sys.stderr)
        raise SystemExit(1)
