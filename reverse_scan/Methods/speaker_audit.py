"""Check whether SSC speakers occur on both sides. Only counts are saved."""
from test_data import *
import tempfile,shutil
def run():
 dep=R/'dependencies'
 if dep.is_dir():sys.path.insert(0,str(dep))
 import h5py
 cache=Path(os.environ.get('SSC_DEV_RAW',R/'raw'))
 def groups(f):
  with h5py.File(f,'r')as z:return set(z['extra/speaker'][:])
 tst=groups(ROOTS['ssc']/'ssc_test.h5');s={};a={}
 for part in ('train','valid'):
  filename='ssc_'+part+'.h5'
  src=cache/filename
  expected=json.loads((D/f'ssc100_{part}.json').read_text())['source_sha']
  if src.is_file():
   assert sha(src)==expected;s[part]=groups(src)
  else:
   with tempfile.TemporaryDirectory(dir=B) as folder:
    f=Path(folder)/filename
    with gzip.open(src.with_suffix('.h5.gz'),'rb')as g,f.open('wb')as z:shutil.copyfileobj(g,z,8*1024**2)
    assert sha(f)==expected;s[part]=groups(f)
  a[part]=len(s[part]);a[part+'_test_shared']=len(s[part]&tst)
 a['test']=len(tst);a['train_valid_shared']=len(s['train']&s['valid'])
 write('ssc_speakers.json',a);print(a)
if __name__=='__main__':run()
