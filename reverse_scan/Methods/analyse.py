"""Check every prediction and time to threshold. NumPy only. No raw data required."""
from pathlib import Path
from itertools import product
from math import comb
import csv,json,hashlib,numpy as np,sys
P=Path(__file__).resolve().parent;R=P/'results';A=P/'tables';A.mkdir(exist_ok=True)
M=('bptt','remat','two','one','lif','psn');S=range(51001,51006)
D=('shd','ssc','dvs');NAMES={'shd':'SHD','ssc':'SSC','dvs':'DVS Gesture','equality':'Equality','activity':'Activity'}
def tab(name,rows):
 if not rows:return
 with (A/name).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def med(a):return float(np.median(a)) if len(a) else None
def avg(a):return float(np.mean(a)) if len(a) else None
def sd(a):return float(np.std(a,ddof=1)) if len(a)>1 else None
def signp(z):
 n=sum(e!=0 for e in z);w=sum(e>0 for e in z)
 return min(1.,2*sum(comb(n,i)for i in range(min(w,n-w)+1))/2**n) if n else None
def main(allow_partial=False):
 y=np.load(R/'validation_labels.npz')
 audit=read(R/'data_audit.json');checks={};rows=[];ep=[];summary=[];pairs=[];comp=[]
 for ds in D:
  ncomplete=0
  for seed in S:
   f=R/f'{ds}_{seed}.json'
   if not f.exists() and allow_partial:continue
   a=read(f);assert a['completed'] and a['seed']==seed and a['ds']==ds and tuple(a['methods'])==M
   assert a['target']==dict(shd=85,ssc=50,dvs=60)[ds]
   assert a['epochs']==(36 if ds=='dvs' else 24)
   assert len(set(a['initial'][m] for m in M[:4]))==1 and len(set(a['initial_loss'][m]for m in M[:4]))==1
   assert hashlib.sha256(y[ds].astype(np.int64).tobytes()).hexdigest()==audit[ds+str(a['T'])+'_valid']['label_sha']
   for k in ['train','protocol','core','kernels']:
    assert a[k]==sha(P/(k+('.md' if k=='protocol' else '.py'))),(ds,k)
   ncomplete+=1
   with np.load(R/f'{ds}_{seed}_predictions.npz')as z:
    for m in M:
     h=a['history'][m];assert len(h)==a['epochs'] and z[m].shape==(len(h),len(y[ds]))
     correct=(z[m]==y[ds]).sum(1);streak=0;hit=None;time=feed=val=0.
     for i,r in enumerate(h):
      acc=100.*int(correct[i])/len(y[ds]);assert r['epoch']==i+1 and acc==r['accuracy'] and correct[i]==r['correct']
      streak=streak+1 if acc>=a['target'] else 0
      if streak>=3 and hit is None:hit=i+1
      time+=r['train_s'];feed+=r['feed_s'];val+=r['cal_val_s']
      assert r['first3']==hit and r['streak']==streak and abs(time-r['cumulative_train_s'])<1e-7
      assert abs(time+feed+val-r['cumulative_accounted_s'])<1e-7
      ep.append(dict(task=ds,seed=seed,method=m,epoch=i+1,correct=int(correct[i]),n=len(y[ds]),accuracy=acc,target=a['target'],step_ms=1e3*r['train_s']/a['steps'],train_s=time,feed_s=feed,validation_s=val,accounted_s=time+feed+val,first3=hit))
     r=h[hit-1] if hit else {}
     row=dict(task=ds,seed=seed,method=m,params=a['params'][m],T=a['T'],C=a['C'],epochs=a['epochs'],steps=a['steps'],n=a['n'],nvalid=a['nvalid'],target=a['target'],confirmed=int(hit!=None),first3=hit,last3=int(streak>=3),final_pct=h[-1]['accuracy'],hit_gpu_s=r.get('cumulative_train_s'),hit_accounted_s=r.get('cumulative_accounted_s'),followup_gpu_s=time,followup_accounted_s=time+feed+val,ms_update=time*1e3/(len(h)*a['steps']),extra_MiB=a['extra_MiB'][m],final_prediction_disagree_one_pct=float(100*np.mean(z[m][-1]!=z['one'][-1])))
     assert np.isfinite([time,feed,val]).all() and time>0
     rows.append(row)
    checks[f.stem]=dict(epochs=len(h),npz_sha256=sha(R/f'{ds}_{seed}_predictions.npz'),bptt_remat_identical=bool(np.array_equal(z['bptt'],z['remat'])),weights_identical=bool(a['final_digest']['bptt']==a['final_digest']['remat']))
  if not ncomplete:continue
  by={m:[r for r in rows if r['task']==ds and r['method']==m]for m in M}
  fast=min(M[:2],key=lambda m:med([r['ms_update']for r in by[m]]))
  for m,rs in by.items():
   def col(k):return [r[k]for r in rs if r[k]!=None]
   summary.append(dict(task=ds,method=m,runs=len(rs),target=rs[0]['target'],params=rs[0]['params'],hits=sum(col('confirmed')),sustained=sum(col('last3')),epoch_median=med(col('first3')),hit_gpu_median_s=med(col('hit_gpu_s')),hit_accounted_median_s=med(col('hit_accounted_s')),final_mean=avg(col('final_pct')),final_sd=sd(col('final_pct')),final_median=med(col('final_pct')),update_median_ms=med(col('ms_update')),extra_median_MiB=med(col('extra_MiB')),stronger_bptt=fast))
  for base in ['bptt','remat','two','lif','psn']:
   q=[]
   for u,b in zip(by['one'],by[base]):
    assert u['seed']==b['seed']
    def gain(k):return 100*(1-u[k]/b[k]) if u[k]!=None and b[k]!=None else None
    pair=dict(task=ds,seed=u['seed'],reference=base,one_success=u['confirmed'],ref_success=b['confirmed'],paired=u['confirmed']*b['confirmed'],gpu_hit_gain=gain('hit_gpu_s'),accounted_hit_gain=gain('hit_accounted_s'),update_gain=gain('ms_update'),mem_gain=gain('extra_MiB'),final_diff_pp=u['final_pct']-b['final_pct'])
    q.append(pair);pairs.append(pair)
   def vals(k):return [z[k] for z in q if z[k]!=None]
   g=vals('gpu_hit_gain');w=vals('update_gain');d=vals('final_diff_pp')
   comp.append(dict(task=ds,reference=base,stronger_bptt=int(fast==base),n=len(q),mutual=len(g),wins_target=sum(i>0 for i in g),median_gpu_hit_gain=med(g),min_gpu_hit_gain=min(g,default=None),max_gpu_hit_gain=max(g,default=None),median_accounted_hit_gain=med(vals('accounted_hit_gain')),wins_update=sum(i>0 for i in w),median_update_gain=med(w),median_mem_gain=med(vals('mem_gain')),mean_final_diff_pp=avg(d),sd_final_diff_pp=sd(d),sign_p_target=signp(g),sign_p_update=signp(w)))
 tab('main_runs.csv',rows);tab('epochs.csv',ep);tab('main_summary.csv',summary);tab('paired_runs.csv',pairs);tab('paired_summary.csv',comp)
 assert allow_partial or len(rows)==90
 for ds in D:
  for r in [x for x in summary if x['task']==ds]:
   print(ds,r['method'],r['hits'],r['sustained'],*[round(r[k],3) if r[k]!=None else '-' for k in ['hit_gpu_median_s','final_mean','update_median_ms','extra_median_MiB']])
 check=dict(files=checks,rows=len(rows),verified_predictions=sum(x['n']for x in ep),methods=list(M),network_gradient_max=max(float(x['rel']) for x in csv.DictReader((R/'network_checks.csv').open())),operator_gradient_max=max(float(x['rel'])for x in csv.DictReader((R/'operator_checks.csv').open())))
 assert max(check['network_gradient_max'],check['operator_gradient_max'])<1e-4
 (A/'audit.json').write_text(json.dumps(check,indent=2),encoding='utf8')
def ext(allow_partial=False):
 rows=[];summary=[];people=[];ncheck=0
 for task,lens in [('activity',[100,400,1600]),('equality',[200,400,800])]:
  for T in lens:
   for seed in S:
    f=R/f'{task}_{T}_{seed}.json'
    if allow_partial and not f.exists():continue
    a=read(f);assert a['completed'] and a['script']==sha(P/'long_tasks.py') and a['protocol']==sha(P/'extension_protocol.md')
    with np.load(f.with_name(f.stem+'_predictions.npz'))as z:
     y=z['target'];g=z['subject'];assert len(y)==a['nvalid']
     for m in M:
      h=a['history'][m];pred=z[m]
      assert np.array_equal((pred==y).sum(1),[r['correct']for r in h])
      assert len(h)==a['epochs'] and np.isclose(sum(r['train_s']for r in h),h[-1]['cumulative_train_s'])
      ncheck+=pred.size
      def acc(q):return float(100*np.mean(q==y))
      row=dict(task=task,T=T,seed=seed,method=m,final_pct=acc(pred[-1]),update_ms=1e3*h[-1]['cumulative_train_s']/(a['steps']*a['epochs']),extra_MiB=a['extra_MiB'][m],params=a['params'][m],last_only=None,permuted=None)
      if task=='equality':
       for c in ['last_only','permuted']:
        q=z[m+'_'+c];row[c]=acc(q);assert row[c]==50 and np.array_equal(q[::4],q[2::4]) and np.array_equal(q[1::4],q[3::4])
      rows.append(row)
      for i in np.unique(g):
       people.append(dict(task=task,T=T,seed=seed,method=m,subject=int(i),n=int(sum(g==i)),final_pct=float(100*np.mean((pred[-1]==y)[g==i]))))
   for m in M:
    s=[x for x in rows if (x['task'],x['T'],x['method'])==(task,T,m)]
    if not s:continue
    def col(k):return [x[k]for x in s if x[k]!=None]
    p=[x for x in people if (x['task'],x['T'],x['method'])==(task,T,m)]
    persons=sorted({x['subject']for x in p})
    means=[avg([x['final_pct']for x in p if x['subject']==sub])for sub in persons]
    assert len(means)==2
    summary.append(dict(task=task,T=T,method=m,runs=len(s),final_mean=avg(col('final_pct')),final_sd=sd(col('final_pct')),update_median_ms=med(col('update_ms')),extra_median_MiB=med(col('extra_MiB')),params=s[0]['params'],last_only=avg(col('last_only')),permuted=avg(col('permuted')),participant1=persons[0],participant2=persons[1],mean1=means[0],mean2=means[1]))
 tab('long_runs.csv',rows);tab('long_summary.csv',summary);tab('by_participant.csv',people)
 print('Long training runs',len(rows),'verified validation predictions',ncheck)
 assert allow_partial or len(rows)==180
if __name__=='__main__':
 partial='--partial' in sys.argv;main(partial);ext(partial)
