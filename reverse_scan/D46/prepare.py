"""Use the original SHD test file. Write event arrays only to a private directory."""
from pathlib import Path
import hashlib, sys
import h5py, numpy as np
DIGEST='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
def main(root,out):
    source=root/'Raw/shd_test.h5'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==DIGEST
    arrays={}
    with h5py.File(str(source),'r') as f:
        assert len(f['labels'])==2264
        arrays['y']=f['labels'][:32].astype('int64')
        for i in range(32):
            time=f['spikes/times'][i].astype(np.float64)
            units=f['spikes/units'][i].astype(np.int64)
            assert len(time)==len(units) and np.isfinite(time).all()
            assert (units>=0).all() and (units<700).all()
            stamps,ix=np.unique(time,return_inverse=True)
            delta=np.r_[np.diff(stamps)/(1.0927734375/100.),1.]
            assert (delta>0).all()
            arrays[f'dt{i}']=delta
            arrays[f'at{i}']=ix.astype(np.int64)
            arrays[f'ch{i}']=units
    out.mkdir(exist_ok=True,parents=True)
    arrays['source_hash']=DIGEST
    arrays['h5py_version']=h5py.__version__
    np.savez(out/'events.npz',**arrays)
    n=[len(arrays[f'dt{i}']) for i in range(32)]
    print('Event steps, minimum / total / maximum',min(n),sum(n),max(n))
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
