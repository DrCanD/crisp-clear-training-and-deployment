"""Create extension inputs from development sources only. Does not import torch."""
from pathlib import Path
import hashlib, os, sys, json, zipfile, csv
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
P=Path(__file__).resolve().parent
R=Path(os.environ.get('CRISP_ROOT','inputs'))
D=Path(os.environ.get('CRISP_DEV',R/'development'))
F=Path(os.environ.get('SHD_TRAIN',R/'raw'/'shd_train.h5'))
M=Path(os.environ.get('MHEALTH_ZIP',R/'raw'/'mhealth.zip'))
O=P/'results';O.mkdir(exist_ok=True)
B=P/'cache';B.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,q):
 (O/name).write_text(json.dumps(q,indent=1,allow_nan=False),encoding='utf8')
def table(name,rows):
 with (O/name).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def speech():
 dep=R/'dependencies'
 if dep.is_dir():sys.path.insert(0,str(dep))
 import h5py
 meta=json.loads((D/'shd100_train.json').read_text());assert meta['source_sha']==sha(F)
 with h5py.File(F,'r')as f:
  y=f['labels'][:].astype(int);g=f['extra/speaker'][:].astype(int)
 n=len(y);seen=np.zeros(n,int);x=np.empty((n,100,70),dtype=np.uint16)
 for part in ['train','valid']:
  s='shd100_'+part
  z=np.load(D/(s+'_ids.npz'));ids=z['ids']; assert np.array_equal(y[ids],z['y'])
  np.add.at(seen,ids,1)
  v=np.load(D/(s+'.npy'),mmap_mode='r')
  for start in range(0,len(ids),128):
   sl=slice(start,start+128);x[ids[sl]]=v[sl].reshape(-1,100,70,10).sum(-1,dtype=np.uint16)
 assert (seen==1).all() and np.unique(g).tolist()==[0,1,2,3,6,7,8,9,10,11]
 rng=np.random.default_rng(52008)
 rows=[];audit={'source_sha256':meta['source_sha'],'seed':52008,'n_source':n}
 arrays={'x':x}
 assert x.max()<256
 arrays['x']=x.astype('uint8')
 for part,speakers in [('train',[0,1,2,3,6,7,8,9]),('valid',[10,11])]:
  ids=[];labels=[];who=[];pool=np.flatnonzero(np.isin(g,speakers))
  for sp in speakers:
   for lang in (0,1):
    for group in range(16):
     a,b=rng.choice(10,size=2,replace=False)+lang*10
     i,j=rng.choice(np.flatnonzero((g==sp)&(y==a)),size=2,replace=False)
     k,l=rng.choice(np.flatnonzero((g==sp)&(y==b)),size=2,replace=False)
     # Distractors are drawn from the development part, independent of the binary label.
     d=rng.choice(np.setdiff1d(pool,[i,j,k,l]),size=6,replace=False)
     for first,last in ((i,j),(i,l),(k,j),(k,l)):
      seq=[int(first),*map(int,d),int(last)];assert len(set(seq))==8
      label=int(y[first]==y[last])
      rows.append(dict(part=part,quartet=len(ids)//4,speaker=int(sp),language=lang,label=label,**{'recording_'+str(t):v for t,v in enumerate(seq)}))
      ids.append(seq);labels.append(label);who.append(sp)
  ids=np.asarray(ids);labels=np.asarray(labels);who=np.asarray(who)
  assert np.isin(g[ids],speakers).all() and np.array_equal(labels,np.tile([1,0,0,1],len(ids)//4))
  assert np.array_equal(ids[::4,1:],ids[2::4,1:]) and np.array_equal(ids[1::4,1:],ids[3::4,1:])
  assert np.array_equal(ids[::4,0],ids[1::4,0]) and np.array_equal(ids[2::4,0],ids[3::4,0])
  # Reassign the first tokens of the following quartet within each language/speaker.
  u=ids[:,0].reshape(-1,16,4)
  shuffled=np.roll(u,-1,axis=1)[:,:,[0,2,1,3]].flatten()
  assert np.array_equal(np.sort(shuffled),np.sort(ids[:,0]))
  assert np.array_equal(shuffled[::4],shuffled[2::4]) and np.array_equal(shuffled[1::4],shuffled[3::4])
  arrays[part+'_ids']=ids;arrays[part+'_shuffle']=shuffled;arrays[part+'_y']=labels;arrays[part+'_speakers']=who
  audit[part]=dict(speakers=speakers,n_recordings=len(pool),n_rows=len(ids),quartets=len(ids)//4,unique_used=len(np.unique(ids)),positive=int(labels.sum()))
 assert not np.intersect1d(arrays['train_ids'],arrays['valid_ids']).size
 table('equality_manifest.csv',rows)
 np.savez(B/'equality.npz',**arrays)
 # Privileged positive control. A ridge classifier is trained with digit labels.
 # Compare the labels decoded at the known endpoints without fitting any threshold.
 z=x.reshape(n,10,10,70).sum(2).reshape(n,-1).astype('float64')
 fit=~np.isin(g,[10,11]);z=(z-z[fit].mean(0))/np.maximum(z[fit].std(0),1e-8)
 target=np.eye(20)[y[fit]];mu=target.mean(0)
 coeff=np.linalg.solve(z[fit].T@z[fit]+(.01*sum(fit))*np.eye(z.shape[1]),z[fit].T@(target-mu))
 pred=(z@coeff+mu).argmax(1);ids=arrays['valid_ids'];pv=(pred[ids[:,0]]==pred[ids[:,-1]]).astype(int)
 out=arrays['valid_y']
 audit['ridge']={'privileged_digit_percent':float(100*np.mean(pred[~fit]==y[~fit])),'valid_equality_percent':float(100*np.mean(pv==out)),'correct':int(sum(pv==out)),'n':len(out),'by_speaker':{int(i):float(100*np.mean((pv==out)[arrays['valid_speakers']==i])) for i in [10,11]}}
 np.savez_compressed(O/'equality_reference.npz',labels=out,speakers=arrays['valid_speakers'],pred=pv)
 write('equality_design.json',audit);print('EQUALITY',audit,flush=True)
def continuous():
 rows=[];seq={};subjects={'train':[1,3,6,8],'valid':[2,7]};labels=[1,2,3,4,6,7,8,9,10,11]
 with zipfile.ZipFile(M)as z:
  for part,S in subjects.items():
   seq[part]=[]
   for sub in S:
    name='MHEALTHDATASET/mHealth_subject%d.log'%sub
    with z.open(name)as f:arr=np.loadtxt(f,dtype='float64')
    assert arr.shape[1]==24 and np.isfinite(arr).all()
    y=arr[:,-1].astype(int);changes=np.r_[0,1+np.flatnonzero(y[1:]!=y[:-1]),len(y)]
    for il,label in enumerate(labels):
     a,b=next((a,b) for a,b in zip(changes,changes[1:]) if y[a]==label and b-a>=1600)
     assert np.all(y[a:a+1600]==label)
     s=arr[a:a+1600][:,[0,1,2,*range(5,23)]]
     rows.append(dict(part=part,subject=sub,activity=label,target=il,start=int(a),stop_exclusive=int(a+1600),available=int(b-a),source_crc=z.getinfo(name).CRC))
     seq[part].append((sub,il,s))
 table('activity_manifest.csv',rows)
 for T in [100,400,1600]:
  v={};hashes=set()
  for part in subjects:
   g,y,x=zip(*seq[part]);x=np.stack(x)[:,:T]
   for r in x:
    key=hashlib.sha256(r.tobytes()).hexdigest();assert key not in hashes;hashes.add(key)
   if part=='train':mu=x.mean((0,1));sd=np.maximum(x.std((0,1)),1e-8)
   v[part+'_x']=((x-mu)/sd).astype('float32');v[part+'_y']=np.array(y);v[part+'_speakers']=np.array(g)
  np.savez(B/('activity%d.npz'%T),**v)
 write('activity_design.json',dict(subjects=subjects,labels=labels,lengths=[100,400,1600],channels=21,n_train=40,n_valid=20))
 print('ACTIVITY',subjects,labels,len(rows),flush=True)
if __name__=='__main__':continuous()
