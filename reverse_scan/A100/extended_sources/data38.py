"""D38. Export only the original training split, preserving every row and byte."""
from pathlib import Path
import hashlib,json,zipfile,shutil,tempfile
import numpy as np
NAMES=('shd.npz','activity1600.npz')
SHAPES={'shd.npz':(7340,100,700),'activity1600.npz':(40,1600,21)}
KEYS=('train_x.npy','train_y.npy')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def asjson(p,obj):
    p=Path(p)
    tmp=p.with_suffix('.writing')
    tmp.write_bytes((json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode())
    tmp.replace(p)

def train_only(src,dst,expected):
    if sha(src)!=expected: raise RuntimeError('Source input SHA-256 mismatch '+src.name)
    hashes={}
    with zipfile.ZipFile(src) as raw,zipfile.ZipFile(dst,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for name in KEYS:
            info=zipfile.ZipInfo(filename=name,date_time=(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            h=hashlib.sha256()
            with raw.open(name) as fi,out.open(info,'w') as fo:
                for b in iter(lambda:fi.read(1<<20),b''):
                    h.update(b)
                    fo.write(b)
            hashes[name]=h.hexdigest()
    return hashes

def validate(data,spec,compressed=True):
    if set(spec)!=set(NAMES):raise RuntimeError('Input list mismatch')
    verified={}
    for name in NAMES:
        p=Path(data)/name
        sha256=sha(p)
        if compressed and sha256!=spec[name]['sha256']: raise RuntimeError('Input SHA-256 mismatch '+name)
        with zipfile.ZipFile(p) as z:
            if tuple(z.namelist())!=KEYS:raise RuntimeError('Unexpected input keys')
            for key in KEYS:
                with z.open(key) as fi:
                    h=hashlib.sha256()
                    for b in iter(lambda:fi.read(1<<20),b''):h.update(b)
                if h.hexdigest()!=spec[name]['npy_sha256'][key]:raise RuntimeError('Array bytes mismatch '+key)
        with np.load(p,allow_pickle=False) as z:
            x,y=z['train_x'],z['train_y']
            if tuple(x.shape)!=SHAPES[name] or y.shape!=(len(x),):raise RuntimeError('Shape mismatch '+name)
            if x.dtype!=np.dtype('uint8' if name=='shd.npz' else 'float32') or y.dtype!=np.int64:raise RuntimeError('Input type mismatch')
            if not np.isfinite(x).all() or y.min()<0 or y.max()>=(20 if name=='shd.npz' else 10): raise RuntimeError('Invalid training data')
            verified[name]=dict(sha256=sha256,shape=list(x.shape),labels=list(y.shape),npy_sha256=spec[name]['npy_sha256'])
            print('Training input verified',name,x.shape,x.dtype,y.shape,y.dtype,sha256,flush=True)
            del x,y
    return verified

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    checked=validate(root/'data',json.loads((root/'data/inputs.json').read_text()))
    asjson(root/'verified_inputs.json',checked)
    print('D38 DATA OK',root,flush=True)
