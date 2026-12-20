"""Recompute the calibrated allocation-constrained choices from raw timing groups."""
from pathlib import Path
import csv,json,math,statistics,hashlib
P=Path(__file__).resolve().parent;O=P/'results';A=P/'tables'
def read(n):
 with (O/(n+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
def match(r,**k):return all(r[key]==str(x) for key,x in k.items())
def out(n,rows):
 with (A/(n+'.csv')).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def same(a,b):return math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1.e-9)
def check():
 g=read('block_grid');t=read('block_times');c=read('memory_caps');w=read('isolated_epoch');e=read('native_eager')
 assert [len(x) for x in [g,t,c,w,e]]==[84,84*17,40,18,18]
 assert all(0<=float(i['pre_MiB'])<.5 for data in (g,w,e) for i in data)
 for r in g:
  times=[z for z in t if match(z,task=r['task'],C=r['C'],method=r['method'])]
  assert len(times)==17 and set(int(i['group'])for i in times)==set(range(17))
  assert all(float(u['ms'])>0 for u in times)
  for stage,n in [('cal',5),('eval',9)]:
   arr=[float(z['ms']) for z in times if z['stage']==stage];assert len(arr)==n
   assert same(statistics.median(arr),r[stage+'_ms'])
  assert same(r['peak_MiB'],max(float(r[k])for k in ['eager_peak_MiB','graph_peak_MiB']))
 for r in c:
  m=r['arm'];opts=[x for x in g if x['task']==r['task'] and float(x['peak_MiB'])<=float(r['cap_MiB']) and (x['method']==m or (m=='fast_bptt' and x['method'] in ('bptt','remat')))]
  assert len(opts)==int(r['feasible'])
  if not opts:assert r['eval_ms']==r['C']=='';continue
  best=min(opts,key=lambda z:float(z['cal_ms']))
  assert best['method']==r['implementation'] and best['C']==r['C']
  for k in ['cal_ms','eval_ms','peak_MiB']:assert same(best[k],r[k])
 paired=[]
 for u in c:
  if u['arm']!='one' or not u['C']:continue
  for ref in ['two','fast_bptt']:
   r=next(x for x in c if match(x,task=u['task'],cap_MiB=u['cap_MiB'],arm=ref))
   if not r['C']:continue
   paired.append(dict(task=u['task'],cap_MiB=u['cap_MiB'],reference=ref,chosen_reference=r['implementation'],ref_C=r['C'],one_C=u['C'],ref_ms=r['eval_ms'],one_ms=u['eval_ms'],one_gain_pct=100*(1-float(u['eval_ms'])/float(r['eval_ms']))))
 out('budget_pairs',paired)
 assert len({(x['task'],x['method'])for x in w})==18
 for x in w:
  assert same(float(x['train_wall_s'])+float(x['calibration_validation_s']),x['epoch_wall_s']) and float(x['epoch_peak_MiB'])>=float(x['train_peak_MiB'])>=float(x['base_MiB'])
  a=json.loads((O/(x['task']+'_'+x['seed']+'.json')).read_text())
  assert int(x['nvalid'])==a['nvalid'] and int(x['steps'])==a['steps']
  if int(x['prediction_differences'])==0:assert a['history'][x['method']][0]['correct']==int(x['correct'])
 assert len({(x['task'],x['method']) for x in e})==18
 assert all(float(x['gradient_rel'])<1e-4 and 0<float(x['min_ms'])<=float(x['median_wall_ms'])<=float(x['max_ms']) for x in e)
 a=read('reverse_synthetic');assert len(a)==96 and all(max(float(x['full']),float(x['blocked']))<(1e-9 if int(x['bits'])==64 else 1.e-4) for x in a)
 assert len([x for x in a if x['fd']])==6 and max(float(x['fd'])for x in a if x['fd'])<1.73e-10
 print('Checked',len(g),'grid points,',len(c),'choices,',len(paired),'pairs,',len(e),'native comparisons,',len(w),'wall replays and',len(a),'synthetic checks.')
if __name__=='__main__':check()
