#!/usr/bin/env python3
"""D09 tek komut; birim bitince Drive'a kopyalar ve SHA-256 ile doğrular."""
from pathlib import Path
import argparse,hashlib,json,os,platform,shutil,subprocess,sys,time,uuid
import pilot

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def atomic(p,obj):
 tmp=p.with_suffix('.tmp')
 with tmp.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def persist(src,dst):
 if dst.exists():raise RuntimeError('Kalıcı hedef var; üzerine yazılmaz: '+str(dst))
 shutil.copytree(src,dst)
 files=[x for x in src.rglob('*') if x.is_file()]
 sums={str(x.relative_to(src)):digest(x) for x in files}
 if not all(digest(dst/k)==v for k,v in sums.items()):raise RuntimeError('Kalıcı kopya hash denetimi başarısız')
 atomic(dst/'D09_SHA256.json',sums)
 return len(sums)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',choices=['NVIDIA L4','Tesla T4'],required=True);ap.add_argument('--permanent',type=Path,required=True);ap.add_argument('--local',type=Path,required=True);args=ap.parse_args()
 if args.permanent.exists() or args.local.exists():raise RuntimeError('Yeni benzersiz çıktı dizinleri gerekli')
 args.permanent.mkdir(parents=True);args.local.mkdir(parents=True)
 atomic(args.permanent/'baslangic.json',{'run_key':uuid.uuid4().hex,'gpu':args.gpu,'protocol_sha256':digest(pilot.HERE/'protocol.md'),'pilot_sha256':digest(pilot.HERE/'pilot.py'),'clock_sha256':digest(pilot.HERE/'saat_araci.py'),'status':'running'})
 anchors={};runs=[]
 for task in ('shd','ssc'):
  for seed in range(51001,51006):
   ns=ap.parse_args(['--gpu',args.gpu,'--permanent',str(args.permanent),'--local',str(args.local)])
   ns.archive=pilot.HERE/'d06_arsiv_kod.zip';ns.baseline=pilot.HERE/'baseline_d06_curves_2ce3ae42.csv';ns.device_record=pilot.HERE/'d06_device.json'
   ns.ref=Path('./d06_ref');ns.data=Path('./d06_veri');ns.output=args.local;ns.as_recorded=False;ns.current_env=True;ns.task=task;ns.seed=seed
   caller=pilot.verified_caller(os.getppid(),parent=os.getppid())
   report=pilot.preflight(ns,caller=caller)
   anchor={k:report[k] for k in ('gpu','profile','packages','reference','data','archive_zip_sha256')}
   if task in anchors and anchor!=anchors[task]:raise RuntimeError('Görev içi ortam/veri profili değişti; eğitim durduruldu')
   anchors.setdefault(task,anchor)
   print('D09 UNIT START',task,seed,'tamamlanan',len(runs),flush=True)
   cmd=[sys.executable,str(pilot.HERE/'pilot.py'),'--current-env','--gpu',args.gpu,'--task',task,'--seed',str(seed),'--output',str(args.local),'--caller-pid',str(os.getppid()),'--run-pilot']
   start=time.monotonic();r=subprocess.run(cmd,check=False);elapsed=time.monotonic()-start
   unit=args.local/f'{task}_{seed}_pilot'
   if unit.exists():n=persist(unit,args.permanent/unit.name)
   else:n=0
   runs.append({'task':task,'seed':seed,'returncode':r.returncode,'elapsed_s':elapsed,'files_verified':n})
   atomic(args.permanent/'durum.json',{'units':runs,'updated_utc':time.time(),'status':'failed' if r.returncode else 'running'})
   if r.returncode:raise RuntimeError('Birim başarısız; kayıtlar saklandı, devam durdu')
   print('D09 UNIT SAVED',task,seed,'elapsed_s',round(elapsed,1),'verified_files',n,flush=True)
 atomic(args.permanent/'tamam.json',{'units':runs,'status':'units_completed_audit_pending'})
 print('D09 10 birim tamamlandı; bağımsız sonuç denetimi bekliyor.',flush=True)
if __name__=='__main__':main()
