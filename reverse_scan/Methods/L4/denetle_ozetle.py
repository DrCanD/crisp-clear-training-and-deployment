#!/usr/bin/env python3
"""D09 kalıcı birim dosyalarını doğrula; eski D06 sürelerinden değer üretmez."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
ARMS=('one','two','remat','bptt','lif','psn','pspike')
TARGETS={'shd':(85.,90.),'ssc':(50.,70.)}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('--baseline',type=Path,required=True);args=a.parse_args();rows=[];errors=[];curve_changes=[]
 with args.baseline.open(encoding='utf-8-sig',newline='') as f:baseline=list(csv.DictReader(f))
 for task in TARGETS:
  for seed in range(51001,51006):
   unit=args.root/f'{task}_{seed}_pilot'
   try:
    sums=json.loads((unit/'D09_SHA256.json').read_text(encoding='utf8'))
    for name,want in sums.items():
     if sha(unit/name)!=want:raise ValueError('hash '+name)
    status=json.loads((unit/'durum.json').read_text(encoding='utf8'))
    if status['status']!='completed' or set(status['completed'])!=set(ARMS):raise ValueError('birim eksik')
    for arm in ARMS:
     result=json.loads((unit/arm/'duvar_saati.json').read_text(encoding='utf8'));identity=result['identity'];epochs=result['epochs']
     if (identity['task'],identity['seed'],identity['arm'])!=(task,seed,arm):raise ValueError('kimlik uyuşmazlığı')
     if [e['epoch'] for e in epochs]!=list(range(1,25)):raise ValueError('epoch eksik')
     times=[e['wall_s'] for e in epochs]
     if any(t<=0 for t in times) or any(a>b for a,b in zip(times,times[1:])):raise ValueError('saat monoton değil')
     prior=sorted([r for r in baseline if (r['task'],int(r['seed']),r['arm'])==(task,seed,arm)],key=lambda r:int(r['epoch']))
     if [int(r['epoch']) for r in prior]!=list(range(1,25)):raise ValueError('D06 başvuru eğrisi eksik')
     curve_changes.append({'task':task,'seed':seed,'arm':arm,'epochs_with_changed_accuracy':sum(abs(e['val_acc']-float(old['val_acc']))>1e-9 for e,old in zip(epochs,prior)),'final_accuracy_changed':abs(epochs[-1]['val_acc']-float(prior[-1]['val_acc']))>1e-9})
     for target in TARGETS[task]:
      idx=next((i for i in range(2,24) if all(epochs[j]['val_acc']>=target for j in range(i-2,i+1))),None)
      old_idx=next((i for i in range(2,24) if all(float(prior[j]['val_acc'])>=target for j in range(i-2,i+1))),None)
      rows.append(dict(task=task,seed=seed,arm=arm,target=target,hit_epoch=None if idx is None else idx+1,baseline_hit_epoch=None if old_idx is None else old_idx+1,hit_epoch_changed=idx!=old_idx,wall_s=None if idx is None else times[idx],first_update_wall_s=None if idx is None else epochs[idx].get('first_update_wall_s'),final_accuracy=epochs[-1]['val_acc'],final3_hold=all(e['val_acc']>=target for e in epochs[-3:]),censored=idx is None))
   except Exception as e:errors.append({'task':task,'seed':seed,'error':str(e)})
 out=args.root/'bagimsiz_denetim.json'
 if out.exists():raise FileExistsError(out)
 complete=not errors and len(rows)==140
 summary=[];comparisons=[]
 if complete:
  for task in TARGETS:
   for target in TARGETS[task]:
    for arm in ARMS:
     matches=[r for r in rows if r['task']==task and r['target']==target and r['arm']==arm]
     successes=[r['wall_s'] for r in matches if r['wall_s'] is not None]
     summary.append({'task':task,'target':target,'arm':arm,'successes':len(successes),'total':len(matches),'median_wall_s':statistics.median(successes) if successes else None})
    for other in ('two','remat','bptt','lif','psn','pspike'):
     ratios=[];second_ratios=[]
     for seed in range(51001,51006):
      left=next(r for r in rows if (r['task'],r['seed'],r['target'],r['arm'])==(task,seed,target,'one'))
      right=next(r for r in rows if (r['task'],r['seed'],r['target'],r['arm'])==(task,seed,target,other))
      if left['wall_s'] is not None and right['wall_s'] is not None:
       ratios.append({'seed':seed,'one_over_other':left['wall_s']/right['wall_s']})
       if left['first_update_wall_s'] is not None and right['first_update_wall_s'] is not None and right['first_update_wall_s']>0:
        second_ratios.append({'seed':seed,'one_over_other':left['first_update_wall_s']/right['first_update_wall_s']})
     vals=[x['one_over_other'] for x in ratios]
     comparisons.append({'task':task,'target':target,'other':other,'pairs':ratios,'n':len(vals),'median_ratio':statistics.median(vals) if vals else None,'range':([min(vals),max(vals)] if vals else None),'wins':sum(x<1 for x in vals),'second_clock_pairs':second_ratios,'second_clock_median':statistics.median([x['one_over_other'] for x in second_ratios]) if second_ratios else None,'second_clock_range':([min(x['one_over_other'] for x in second_ratios),max(x['one_over_other'] for x in second_ratios)] if second_ratios else None),'second_clock_wins':sum(x['one_over_other']<1 for x in second_ratios)})
 out.write_text(json.dumps({'target_rows':rows,'summary':summary,'comparisons':comparisons,'curve_changes':curve_changes,'changed_hit_count':sum(r['hit_epoch_changed'] for r in rows),'changed_accuracy_curve_count':sum(r['epochs_with_changed_accuracy']>0 for r in curve_changes),'baseline_sha256':sha(args.baseline),'errors':errors,'complete':complete},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('hedef satırı',len(rows),'hatalı/eksik birim',len(errors),'rapor',out)
 if errors or len(rows)!=140:raise SystemExit(1)
if __name__=='__main__':main()
