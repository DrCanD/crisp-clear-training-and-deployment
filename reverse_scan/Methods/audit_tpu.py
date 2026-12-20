"""Inspect a complete Colab export. Refuse a non-TPU device or any incomplete fit."""
from pathlib import Path
import csv,json,hashlib,zipfile,sys,numpy as np
P=Path(__file__).resolve().parent;Z=P/'tpu_results';A=P/'tables';A.mkdir(exist_ok=True)
names=['ad','remat','two','one']
def save(name,rows):
 with (A/name).open('w',newline='',encoding='utf8')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def lines(f):return [json.loads(t)for t in f.read_text(encoding='utf8').splitlines() if t.strip()]
def install(f):
 # Only accept the expected export members, never interpret downloaded code.
 allow={'operators.jsonl','environment.json','tpu_runs.csv'}|{f'{d}/{d}_{s}.jsonl'for d in ['dvs','shd','ssc']for s in range(51001,51006)}
 with zipfile.ZipFile(f)as z:
  assert not z.testzip()
  assert allow<={m.filename for m in z.infolist()}
  for name in allow:
   assert z.getinfo(name).file_size<5000000
   dest=Z/name;dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():assert dest.read_bytes()==z.read(name),name
   else:dest.write_bytes(z.read(name))
 print('Export SHA-256',hashlib.sha256(Path(f).read_bytes()).hexdigest())
def run():
 env=json.loads((Z/'environment.json').read_text())
 assert env['backend']=='tpu'and 'TPU'in env['device_kind'].upper()
 print(env)
 op=lines(Z/'operators.jsonl');assert len(op)==36
 shapes={(17,17)}|{(n,j)for n in (100,400,1600,6400)for j in (25,n)}
 assert {(r['T'],r['C'],r['method'])for r in op}=={(t,c,m)for t,c in shapes for m in names}
 for r in op:
  assert r['device']==env['device_kind']and 0<=r['rel']<=1e-4
  assert len(r['ms'])==12 and np.all(np.array(r['ms'])>0)and np.isclose(np.median(r['ms']),r['median_ms'])
 save('tpu_operators.csv',[{k:r[k]for k in ['T','C','B','H','K','method','rel','median_ms','compiler_temp_bytes']}for r in op])
 raw=list(csv.DictReader((Z/'tpu_runs.csv').open(encoding='utf8')));assert len(raw)==60
 runrows=[];table=[];check=[];epochs=[]
 filehash=json.loads((P/'results'/'tpu_files.json').read_text())
 for ds,E,N,steps in [('shd',24,816,58),('ssc',24,9981,590),('dvs',36,176,8)]:
  for seed in range(51001,51006):
   log=lines(Z/ds/f'{ds}_{seed}.jsonl');h=log[0];end=log[-1]
   assert (h['task'],h['seed'],h['steps'],h['methods'])==(ds,seed,steps,names)
   assert h['device']==env['device_kind'] and h['sha256']==filehash[ds]['sha256']
   assert end['status']=='complete'and len(log)==2+E*4
   assert np.max(h['errors_beta_1_5'])<=1.e-4
   for k,m in enumerate(names):
    err=dict(task=ds,seed=seed,method=m,beta1=h['errors_beta_1_5'][0][k],beta5=h['errors_beta_1_5'][1][k],step_rel=h['adam_delta_rel'][k],params_rel=h['adam_weights_rel'][k])
    assert np.isfinite(list(err.values())[3:]).all();check.append(err)
    u=[r for r in log[1:-1] if r['method']==m];assert [r['epoch']for r in u]==list(range(1,E+1))
    hit=None;streak=0;cum=0.
    for r in u:
     assert r['nvalid']==N and 0<=r['correct']<=N and np.isclose(100*r['correct']/N,r['val_pct'])
     assert r['train_s']>0;cum+=r['train_s'];assert np.isclose(cum,r['cum_s'])
     streak=streak+1 if r['val_pct']>=h['target']else 0
     if streak==3 and hit is None:hit=cum
     if hit is None:assert r['three_s']is None
     else:assert np.isclose(r['three_s'],hit)
     epochs.append(dict(task=ds,seed=seed,**r))
    a=next(r for r in raw if (r['task'],int(r['seed']),r['method'])==(ds,seed,m))
    assert np.isclose(float(a['train_s']),cum)and np.isclose(float(a['final_pct']),u[-1]['val_pct'])
    runrows.append(dict(task=ds,seed=seed,method=m,epochs=E,steps=steps,final_pct=u[-1]['val_pct'],time_s=cum,avg_ms=1.e3*cum/(E*steps),hit_s=hit,final3=streak>=3))
  for m in names:
   a=[r for r in runrows if r['task']==ds and r['method']==m];b=[r for r in runrows if r['task']==ds and r['method']=='one']
   hits=[r['hit_s']for r in a if r['hit_s']is not None]
   q=[100*(1-j['hit_s']/i['hit_s'])for i,j in zip(a,b)if None not in [i['hit_s'],j['hit_s']]]
   row=dict(task=ds,method=m,hits=len(hits),n=5,mean_final=np.mean([r['final_pct']for r in a]),sd_final=np.std([r['final_pct']for r in a],ddof=1),median_train_s=np.median([r['time_s']for r in a]),median_ms=np.median([r['avg_ms']for r in a]),hit_s=np.median(hits) if hits else None,paired_hits=len(q),one_saving_pct=np.median(q)if q else None)
   table.append(row);print(ds,m,'hits',len(hits),'accuracy',round(row['mean_final'],3),'ms',round(row['median_ms'],4))
 save('tpu_summary.csv',table);save('tpu_fits.csv',runrows);save('tpu_checks.csv',check);save('tpu_epochs.csv',epochs)
 print('Max gradient error',max(r['rel']for r in op),max(max(r['beta1'],r['beta5'])for r in check))
 assert len(epochs)==1680
if __name__=='__main__':
 if len(sys.argv)>1:install(Path(sys.argv[1]))
 run()
