"""Stage a fresh directory from user-supplied inputs. No model fitting."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys
import numpy as np

HERE=Path(__file__).resolve().parent
METHODS=HERE.parent/'Methods'

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--raw',required=True,type=Path)
    arg.add_argument('--development',required=True,type=Path)
    arg.add_argument('--out',required=True,type=Path)
    a=arg.parse_args()
    root=a.out.resolve()
    raw=a.raw.resolve()
    dev=a.development.resolve()
    if root.exists():
        raise FileExistsError('Choose a new output directory')
    os.environ.update(CRISP_ROOT=str(root),CRISP_DEV=str(dev),
                      MHEALTH_ZIP=str(raw/'mhealth.zip'),SHD_RAW=str(raw))
    shutil.copytree(HERE/'src',root)
    copies=json.loads((HERE/'shared_modules.json').read_bytes())
    for file,digest in copies.items():
        p=METHODS/file
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError(file)
        shutil.copyfile(p,root/file)
    for name in ('prepare_long.py','test_data.py'):
        shutil.copyfile(METHODS/name,root/name)
    sys.path.insert(0,str(root))
    import prepare_long,test_data
    output=root/'data'
    for ds,parts in [('ssc',[('train',128)]),('shd',[('train',7340),('valid',816)])]:
        arrays={}
        for split,n in parts:
            prefix=dev/(ds+'100_'+split)
            arrays[split+'_x']=np.load(str(prefix)+'.npy',mmap_mode='r')[:n]
            with np.load(str(prefix)+'_ids.npz',allow_pickle=False) as z:
                arrays[split+'_y']=z['y'][:n]
        if ds=='shd':
            test_data.audit('shd')
            with np.load(root/'cache/shd_test_meta.npz',allow_pickle=False) as z:
                arrays['test_x']=np.load(root/'cache/shd_test.npy',mmap_mode='r')
                arrays['test_y']=z['y']
                arrays['strict']=np.isin(z['speaker'],[4,5])
                if int(arrays['strict'].sum())!=1840:raise ValueError('SHD split')
        np.savez_compressed(output/(ds+'.npz'),**arrays)
    prepare_long.continuous()
    for T in (100,400,1600):
        with np.load(root/f'cache/activity{T}.npz',allow_pickle=False) as z:
            np.savez_compressed(output/f'activity{T}.npz',**{k:z[k] for k in ('train_x','train_y','valid_x','valid_y')})
    inputs=json.loads((output/'inputs.json').read_bytes())
    checked=json.loads((HERE/'array_digests.json').read_bytes())
    for n,row in inputs.items():
        with np.load(output/n,allow_pickle=False) as z:
            if set(z.files)!=set(row['fields']):raise ValueError(n)
            for name,(shape,dtype) in row['fields'].items():
                x=z[name]
                if list(x.shape)!=shape or str(x.dtype)!=dtype:raise ValueError((n,name,'shape'))
                if hashlib.sha256(x.tobytes(order='C')).hexdigest()!=checked[n][name]:
                    raise ValueError((n,name,'array digest mismatch'))
        # Deflate versions can produce different byte streams for identical arrays.
        row.update(sha256=prepare_long.sha(output/n),size=(output/n).stat().st_size)
    (output/'inputs.json').write_text(json.dumps(inputs,indent=2))
    print('Prepared and verified all arrays. No training was started.')

if __name__=='__main__':
    main()
