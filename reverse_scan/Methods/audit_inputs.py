"""Check six original development arrays. Save compact anonymous outcome keys."""
from pathlib import Path
import hashlib, numpy as np, json, os
P=Path(__file__).resolve().parent;O=P/'results';O.mkdir(exist_ok=True)
D=Path(os.environ.get('CRISP_DEV','development'))
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 expected=json.loads((O/'data_audit.json').read_text()) if (O/'data_audit.json').exists() else None
 audit={};targets={};splits={}
 for ds,T in [('dvs',8),('shd',100),('ssc',100)]:
  ids=[];users=[];sources=[]
  for part in ['train','valid']:
   k=ds+str(T)+'_'+part
   f=D/(k+'.npy');md=json.loads((D/(k+'.json')).read_text());idsfile=np.load(D/(k+'_ids.npz'))
   a=np.load(f,mmap_mode='r');y=idsfile['y'];idx=idsfile['ids'];ids.append(idx);sources.append(md['source_sha'])
   h=sha(f);assert h==md['sha'] and len(y)==len(a)==md['n']==len(np.unique(idx)) and a.shape[1]==md['T']==T
   assert 'test' not in md['source'].lower() and min(y)>=0 and max(y)<md['classes']
   if part=='valid':targets[ds]=y.astype(np.uint8)
   if ds=='dvs':users.append(np.unique(idsfile['users']).tolist())
   audit[k]=dict(sha=h,n=len(a),label_sha=hashlib.sha256(y.tobytes()).hexdigest(),source=md['source'])
   if expected:assert audit[k]==expected[k],k
   print(k,len(a),'OK',flush=True)
  if ds=='shd':
   assert sources[0]==sources[1] and not np.intersect1d(*ids).size
   assert np.array_equal(np.sort(np.concatenate(ids)),np.arange(8156))
  else:assert sources[0]!=sources[1]
  if ds=='dvs':assert not set(users[0])&set(users[1])
  splits[ds]=dict(source_sha256=sources,users=users,recording_id_overlap=int(len(np.intersect1d(*ids))) if ds=='shd' else None)
 if not expected:(O/'data_audit.json').write_text(json.dumps(audit,indent=2))
 (O/'split_audit.json').write_text(json.dumps(splits,indent=2))
 np.savez_compressed(O/'validation_labels.npz',**targets)
if __name__=='__main__':main()
