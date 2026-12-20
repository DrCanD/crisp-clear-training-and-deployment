"""Prepare an isolated D38 or D39 working copy from the D35 training inputs."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('study',choices=['D38','D39'])
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    target=a.out.resolve()
    if target.exists():raise FileExistsError('Choose a new directory')
    target.mkdir(parents=True)
    data=target/'data';data.mkdir()
    for filename in ['core.py','kernels.py','shared.py']:
        shutil.copyfile(HERE/'extended_sources'/filename,target/filename)
    for filename in ['crisp.py','train.py','lif.py','lif34.py']:
        shutil.copyfile(HERE.parent/'Methods'/filename,target/filename)
    shutil.copyfile(HERE/'src'/'d35.py',target/'d35.py')
    study=a.study.lower()+'.py'
    shutil.copyfile(HERE/a.study/study,target/study)
    hashes=json.loads((HERE/'array_digests.json').read_bytes())
    for fname in ('activity1600.npz','shd.npz'):
        with np.load(a.input/fname,allow_pickle=False) as z:
            arrays={k:z[k] for k in ['train_x','train_y']}
        for name,x in arrays.items():
            if hashlib.sha256(x.tobytes(order='C')).hexdigest()!=hashes[fname][name]:
                raise ValueError('Input mismatch '+fname+' '+name)
        np.savez_compressed(data/fname,**arrays)
    print('New directory ready',target)
if __name__=='__main__':main()
