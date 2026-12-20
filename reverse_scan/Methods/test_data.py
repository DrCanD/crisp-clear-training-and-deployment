"""Rebin official held-out files and compare with every development input, without inference."""
from prepare_long import B,P,D,O,sha,R,write,table
import os,sys,numpy as np,hashlib,pathlib,re,tarfile,io,zipfile,gzip,json
from pathlib import Path
A=R/'raw'
ROOTS={'shd':Path(os.environ.get('SHD_RAW','shd_raw')),'dvs':Path(os.environ.get('DVS_RAW',A/'extension')),'ssc':Path(os.environ.get('SSC_RAW',A))}
def digest(file,mode='sha256'):
 with file as f:return hashlib.file_digest(f,mode).hexdigest()
def verifyraw(ds,f):
 v={'shd':'3062a80ec0c5719404d5b02e166543b1','ssc':'e3cf5aa4524459b8e5141b9b34a9e759','dvs':'56070e45dadaa85fff82e0fbfbc06de5'}[ds]
 assert digest(f.open('rb'),'md5')==v
 return dict(archive=f.name,archive_sha=sha(f),md5=v)
def audio(ds):
 dep=R/'dependencies'
 if dep.is_dir():sys.path.insert(0,str(dep))
 import h5py
 src=ROOTS[ds]/(ds+'_test.h5');arch=src.with_suffix('.h5.gz')
 if not arch.exists():arch=src.parent/'source'/arch.name
 meta=verifyraw(ds,arch);meta['raw_sha']=sha(src)
 assert digest(gzip.open(arch,'rb'))==meta['raw_sha']
 mx={'shd':1.0927734375,'ssc':.99951171875}[ds]
 with h5py.File(src,'r')as f:
  y=f['labels'][:].astype('int64')
  who=f['extra/speaker'][:] if 'extra/speaker' in f else np.full(len(y),-1)
  if ds=='ssc':
   raw_ids=who.copy();u,who=np.unique(raw_ids,return_inverse=True);who=who.astype('int64')
   for phase in ['train','valid']:
    ref=Path(os.environ.get('SSC_DEV_RAW',R/'raw'))/('ssc_'+phase+'.h5')
    if ref.is_file():
     assert sha(ref)==json.loads((D/('ssc100_'+phase+'.json')).read_text())['source_sha']
     with h5py.File(ref,'r')as other:meta['shared_speakers_'+phase]=int(len(np.intersect1d(u,other['extra/speaker'][:])))
  else:who=who.astype('int64')
  assert len(y)=={'shd':2264,'ssc':20382}[ds]
  t,u=f['spikes/times'],f['spikes/units']
  x=np.lib.format.open_memmap(B/(ds+'_test.npy'),mode='w+',dtype='uint8',shape=(len(y),100,700))
  clipped=0
  for j in range(0,len(y),256):
   sl=slice(j,j+256);tt=t[sl];uu=u[sl];n=len(tt)
   ti=(np.concatenate(tt).astype('float64')/mx*100).astype('int64');clipped+=int(((ti>=100)|(ti<0)).sum());ti=ti.clip(0,99)
   ch=np.concatenate(uu).astype('int64').clip(0,699)
   at=(np.repeat(np.arange(n),[len(a) for a in tt])*100+ti)*700+ch
   cnt=np.bincount(at,minlength=n*100*700);assert cnt.max()<=255
   x[sl]=cnt.reshape(n,100,700)
  x.flush();del x
 meta['clip_events']=clipped;meta['bin_max_s']=mx
 return meta,y,who
def dvs():
 src=ROOTS['dvs']/'gesture_test.tgz'
 meta=verifyraw('dvs',src);rows=[]
 with tarfile.open(src,'r|gz')as tar:
  for member in tar:
   mt=re.search(r'(user(\d+)_[^/]+)/(\d+)\.npy$',member.name)
   if not mt or not member.isfile():continue
   a=np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
   x,y,p=a[:,:3].astype('int64').T;t=a[:,3];span=t.max()-t.min()
   bins=np.minimum(((t-t.min())*8/span).astype(np.int64),7) if span else np.zeros(len(t),dtype=np.int64)
   feat=np.log1p(np.bincount(bins*128+p*64+(y//16)*8+x//16,minlength=1024)).astype('float32').reshape(8,128)
   rows.append((member.name,feat,int(mt[3]),int(mt[2])))
 ids,x,y,u=map(np.asarray,zip(*sorted(rows,key=lambda r:r[0])))
 old=src.parent/'gesture_test.npz'
 if old.exists():
  with np.load(old,allow_pickle=False) as v:
   meta['archived_rows']=int(len(v['y']));meta['matched_archived']=all(np.array_equal(v[k],a)for k,a in [('ids',ids),('x',x),('y',y),('u',u)])
   if not meta['matched_archived']:
    meta['check_by_key']={k:bool(np.array_equal(v[k],a)) for k,a in [('ids',ids),('x',x),('y',y),('u',u)]}
 assert not set(u)&set(range(1,24))
 np.save(B/'dvs_test.npy',x);np.save(B/'dvs_ids.npy',ids)
 return meta,y.astype('int64'),u
def audit(ds):
 meta,y,g=dvs()if ds=='dvs'else audio(ds)
 X=B/(ds+'_test.npy');x=np.load(X,mmap_mode='r');meta['tensor_sha256']=sha(X)
 assert len(x)==len(y)==len(g)
 meta.update(n=len(y),classes=len(set(y)),histogram=np.bincount(y).tolist(),source_group_counts={str(j):int(sum(g==j))for j in np.unique(g)} if len(set(g))<30 else {'group_count':len(set(g))})
 hashes=[hashlib.sha256(row.tobytes()).digest()for row in x]
 meta['unique_test_inputs']=len(set(hashes));dup=np.zeros(len(x),bool)
 for part in ['train','valid']:
  a=np.load(D/(ds+('8' if ds=='dvs'else'100')+'_'+part+'.npy'),mmap_mode='r')
  known={hashlib.sha256(row.tobytes()).digest()for row in a}
  mask=np.array([r in known for r in hashes]);dup|=mask
  meta['overlap_'+part]=int(mask.sum())
 meta['source']=sha(P/'test_data.py');meta['n_excluding_overlap']=int(sum(~dup))
 np.savez(B/(ds+'_test_meta.npz'),y=y,speaker=g,overlap=dup)
 write(ds+'_test_input.json',meta);print(ds,meta,flush=True)
if __name__=='__main__':
 for ds in sys.argv[1:]or ['shd','dvs','ssc']:audit(ds)
