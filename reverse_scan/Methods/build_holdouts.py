"""Build held-out activity windows from the original study split."""
from prepare_long import *
def act():
 rows=[];missing=[];labels=[1,2,3,4,6,7,8,9,10,11];raw={}
 with zipfile.ZipFile(M)as z:
  for part,people in [('train',[1,3,6,8]),('valid',[2,7]),('test',[4,5,9,10])]:
   raw[part]=[]
   for who in people:
    name=f'MHEALTHDATASET/mHealth_subject{who}.log'
    with z.open(name)as f:x=np.loadtxt(f,dtype='float64')
    assert np.isfinite(x).all()and x.shape[1]==24
    y=x[:,-1].astype(int);ch=np.r_[0,1+np.flatnonzero(y[1:]!=y[:-1]),len(y)]
    for il,label in enumerate(labels):
     seg=[(a,b)for a,b in zip(ch,ch[1:]) if y[a]==label and b-a>=1600]
     if not seg:
      assert part=='test';missing.append([who,label]);continue
     a,b=seg[0];v=x[a:a+1600][:,[0,1,2,*range(5,23)]]
     assert np.all(y[a:a+1600]==label)
     rows.append(dict(split=part,subject=who,label=label,target=il,start=a,stop=a+1600,span=b-a,sha256=hashlib.sha256(v.tobytes()).hexdigest()))
     raw[part].append((who,il,v))
 assert len(set(a['sha256']for a in rows))==len(rows)
 table('activity_holdout_manifest.csv',rows)
 for T in [100,400,1600]:
  dev=np.load(B/f'activity{T}.npz')
  for part in raw:
   g,y,z=zip(*raw[part]);x=np.stack(z)[:,:T]
   if part=='train':mu=x.mean((0,1));sd=np.maximum(x.std((0,1)),1e-8)
   a=((x-mu)/sd).astype('float32')
   if part!='test':
    assert np.array_equal(dev[part+'_x'],a)and np.array_equal(dev[part+'_y'],y)and np.array_equal(dev[part+'_speakers'],g)
   else:np.savez(B/f'activity_test{T}.npz',x=a,y=y,g=g)
 write('activity_holdout.json',dict(n_test=len(raw['test']),missing=missing,training_equal=True,validation_equal=True,raw_sha=sha(M)))
 print('activity',len(raw['test']),missing)
if __name__=='__main__':act()
