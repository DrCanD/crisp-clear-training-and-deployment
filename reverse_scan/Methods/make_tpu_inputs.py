"""Stage original development arrays for the optional TPU notebook. Local files only."""
from pathlib import Path
import numpy as np,hashlib,json,shutil,os,argparse
P=Path(__file__).resolve().parent
D=Path(os.environ.get('CRISP_DEV','development'))
expected=json.loads((P/'results'/'development_arrays.json').read_text())
def checked(k,a,d):
 v=np.ascontiguousarray(a if k.endswith('_x') else a.astype('<i8',copy=False))
 assert hashlib.sha256(memoryview(v).cast('B')).hexdigest()==expected[d][k],(d,k)
def build(d,out):
 f=out/f'crisp_{d}_dev.npz'
 if f.exists():raise FileExistsError(f)
 if d in ('shd','dvs') and (D/f.name).exists():
  with np.load(D/f.name,allow_pickle=False)as z:
   for k in expected[d]:checked(k,z[k],d)
  shutil.copyfile(D/f.name,f)
 else:
  data={}
  for part in ('train','valid'):
   k=d+('8' if d=='dvs' else '100')+'_'+part
   data[part+'_x']=np.load(D/(k+'.npy'),mmap_mode='r')
   data[part+'_y']=np.load(D/(k+'_ids.npz'))['y']
  for k,v in data.items():checked(k,v,d)
  np.savez_compressed(f,**data)
 print('Prepared',f,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--out',type=Path,default=P/'tpu_data');ap.add_argument('--tasks',nargs='+',default=['shd','dvs','ssc'])
 a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 for d in a.tasks:build(d,a.out)
