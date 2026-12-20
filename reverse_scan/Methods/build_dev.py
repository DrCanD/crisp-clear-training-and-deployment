"""Optional original-data rebinning. Only raw training and development archives are accepted.
Usage: python build_dev.py --raw path/to/raw --out new_empty_dir
Inputs: shd_train.h5, ssc_train.h5, ssc_valid.h5, gesture_train.tgz, or two
precomputed gesture_{train,valid}.npz files. Built files are checked against hashes.
"""
import argparse,hashlib,os,sys,tarfile,io,re,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
R=P/'results'
EXPECTED=json.loads((R/'data_audit.json').read_text())
SOURCES=json.loads((R/'split_audit.json').read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def split(y):
 g=np.random.RandomState(0);a=[];b=[]
 for c in np.unique(y):
  ix=np.flatnonzero(y==c);g.shuffle(ix);n=max(1,int(round(len(ix)*.1)))
  b.extend(ix[:n]);a.extend(ix[n:])
 g.shuffle(a);g.shuffle(b)
 return np.asarray(a),np.asarray(b)
def save(out,key,src,ids,y,x,users=None):
 f=out/(key+'.npy')
 if x is not None:np.save(f,x)
 rec=EXPECTED[key];assert sha(f)==rec['sha'] and len(y)==rec['n'] and hashlib.sha256(y.tobytes()).hexdigest()==rec['label_sha'],key
 d=dict(ids=ids,y=y)
 if users is not None:d['users']=users
 np.savez(out/(key+'_ids.npz'),**d)
 meta=dict(source=src.name,source_sha=sha(src),sha=rec['sha'],n=len(y),T=8 if users is not None else 100,classes=len(set(y)))
 if users is not None:meta['users']=np.unique(users).tolist()
 (out/(key+'.json')).write_text(json.dumps(meta));print('OK',key,len(y),flush=True)
def audio(raw,out,ds,part):
 import h5py
 key=ds+'100_'+part;src=raw/EXPECTED[key]['source']
 assert sha(src)==SOURCES[ds]['source_sha256'][int(part=='valid')],src
 with h5py.File(src,'r')as f:
  y=f['labels'][:].astype(np.int64)
  ids=split(y)[int(part=='valid')] if ds=='shd' else np.arange(len(y),dtype=np.int64)
  assert len(ids)==EXPECTED[key]['n']
  out_file=out/(key+'.npy')
  x=np.lib.format.open_memmap(out_file,mode='w+',dtype='uint8',shape=(len(ids),100,700))
  mx={'shd':1.0927734375,'ssc':.99951171875}[ds]
  t,u=f['spikes/times'],f['spikes/units']
  for j in range(0,len(ids),512):
   k=ids[j:j+512];n=len(k)
   if np.all(np.diff(k)==1):tt=t[k[0]:k[-1]+1];uu=u[k[0]:k[-1]+1]
   else:tt=[t[i] for i in k];uu=[u[i] for i in k]
   ti=(np.concatenate(tt).astype('float64')/mx*100).astype('int64').clip(0,99)
   ch=np.concatenate(uu).astype('int64').clip(0,699)
   at=(np.repeat(np.arange(n),[len(a) for a in tt])*100+ti)*700+ch
   cnt=np.bincount(at,minlength=n*100*700);assert cnt.max()<=255
   x[j:j+n]=cnt.reshape(n,100,700)
  x.flush();del x
  save(out,key,src,ids,y[ids],None)
def gesture(raw,out):
 if all((raw/('gesture_'+part+'.npz')).exists() for part in ['train','valid']):
  for part in ['train','valid']:
   src=raw/('gesture_'+part+'.npz')
   with np.load(src)as a:save(out,'dvs8_'+part,src,a['ids'],a['y'],a['x'],a['u'])
  return
 src=raw/'gesture_train.tgz';rows=[]
 with src.open('rb')as stream:assert hashlib.file_digest(stream,'md5').hexdigest()=='3a8f0d4120a166bac7591f77409cb105'
 with tarfile.open(src,'r|gz')as tar:
  for member in tar:
   mt=re.search(r'(user(\d+)_[^/]+)/(\d+)\.npy$',member.name)
   if not mt or not member.isfile():continue
   a=np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
   x,y,p=a[:,:3].astype('int64').T;t=a[:,3];span=t.max()-t.min()
   bins=np.minimum(((t-t.min())*8/span).astype(np.int64),7) if span else np.zeros(len(t),dtype=np.int64)
   feat=np.log1p(np.bincount(bins*128+p*64+(y//16)*8+x//16,minlength=1024)).astype('float32').reshape(8,128)
   rows.append((member.name,feat,int(mt[3]),int(mt[2])))
 ids,x,y,u=map(np.asarray,zip(*sorted(rows,key=lambda r:r[0])));valid=np.isin(u,[20,21,22,23])
 seen={}
 for part,mask in [('train',~valid),('valid',valid)]:
  keep=[]
  for j in np.flatnonzero(mask):
   h=hashlib.sha256(x[j].tobytes()).hexdigest()
   if h not in seen or seen[h]==part:keep.append(j);seen[h]=part
  src2=out/('gesture_'+part+'.npz')
  np.savez(src2,x=x[keep],y=y[keep],u=u[keep],ids=ids[keep])
  save(out,'dvs8_'+part,src2,ids[keep],y[keep],x[keep],u[keep])
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--tasks',nargs='+',default=['dvs','shd','ssc'])
 a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
 for ds in a.tasks:
  assert ds in ('dvs','shd','ssc')
  if ds=='dvs':gesture(a.raw,a.out)
  else:
   for part in ['train','valid']:audio(a.raw,a.out,ds,part)
