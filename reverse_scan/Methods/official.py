"""Evaluate verified final development models once on held-out examples. No fitting."""
from core import *
import train,argparse
from recover import I,storage
@torch.no_grad()
def score(ds,seed,x,z):
 key=f'{ds}_{seed}';out=O/(key+'_official.json');preds=out.with_suffix('.npz')
 if out.exists():
  assert shaf(preds)==json.loads(out.read_text())['pred_sha'];return
 rec=json.loads((O/(key+'_recovery.json')).read_text())
 f=storage/(key+'.pt');assert shaf(f)==rec['file_sha']
 b=torch.load(f,map_location='cpu',weights_only=True)
 assert I[key]['final_digest']['remat']==I[key]['final_digest']['bptt']
 tx,_=dataset(ds,'train');sel=torch.randperm(len(tx),generator=torch.Generator().manual_seed(seed+7))[:512]
 cal=tx[sel].cuda().float();C=SPEC[ds][4]
 labels=z['y'];speaker=z['speaker'];dup=z['overlap']
 assert len(x)==len(labels) and not dup.any()
 hold=np.isin(speaker,[4,5])if ds=='shd'else np.ones(len(x),bool)
 if ds=='shd':assert hold.sum()==1840
 stats={};data={'target':labels,'speaker':speaker,'strict':hold}
 for m in ('remat','two','one','lif','psn'):
  v=rec['arms'][m];assert v['matched'] and v['validation_mismatches']==0
  n=train.setup(ds,seed,m);n.load_state_dict(b[m]);n.eval();assert train.digest(n)==v['digest']==I[key]['final_digest'][m]
  k='inference' if m in METHODS else m
  st=train.netcall(n,cal,k,5.,C,calc=True)[2]
  scores=[]
  for ix in x.split(256):
   lg=train.netcall(n,ix.cuda().float(),k,5.,C,stats=st)[0]
   scores.append(lg.cpu())
  logits=torch.cat(scores);assert torch.isfinite(logits).all()
  pred=logits.argmax(1).byte().numpy();data[m]=pred
  ok=pred==labels;per=[np.mean(ok[labels==i])for i in range(SPEC[ds][1])]
  stats[m]=dict(n=len(ok),correct=int(ok.sum()),percent=float(100*ok.mean()),strict_n=int(sum(hold)),strict_correct=int(ok[hold].sum()),strict_percent=float(100*ok[hold].mean()),macro_recall_percent=float(100*np.mean(per)),digest=v['digest'])
  del n,logits,scores
 data['bptt']=data['remat'].copy();stats['bptt']=dict(stats['remat'])
 for m in train.ALL:
  stats[m]['one_disagreements']=int(np.count_nonzero(data[m]!=data['one']))
 np.savez_compressed(preds,**data)
 write(out,dict(task=ds,seed=seed,scores=stats,stored_reused=True,source=shaf(P/'official.py'),pred_sha=shaf(preds),model_sha=shaf(f),protocol=shaf(P/'protocols/01_official.md')))
 print('TEST',key,[round(stats[k]['percent'],3)for k in train.ALL],flush=True)
def run(ds,wait=False):
 xfile=P/'cache'/(ds+'_test.npy')
 assert shaf(xfile)==json.loads((O/(ds+'_test_input.json')).read_text())['tensor_sha256']
 x=torch.from_numpy(np.load(xfile,mmap_mode='c'));z=dict(np.load(P/'cache'/(ds+'_test_meta.npz')))
 for seed in SEEDS:
  rec=O/f'{ds}_{seed}_recovery.json'
  if wait and not rec.exists():
   print('WAIT',ds,seed,flush=True)
   stop=time.monotonic()+3000
   while not rec.exists()and time.monotonic()<stop:time.sleep(15)
  if rec.exists():score(ds,seed,x,z);gc.collect();torch.cuda.empty_cache()
  else:print('NO VERIFIED MODEL',ds,seed,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('tasks',nargs='+');parser.add_argument('--wait',action='store_true')
 args=parser.parse_args()
 for ds in args.tasks:run(ds,args.wait)
