"""Repeat the single scan with no in-memory sequence arrays or BPTT oracle."""
import csv
import sys
from pathlib import Path
from paired import H,K,np,run,generate,CLOCKS
class ReadRow:
    """Seek one external row at a time. No prefetch or history."""
    def __init__(self,f,T,bank):
        self.f=f
        self.T=T
        self.start=bank*T
        self.reads=0
        self.current=T
        self.row=np.empty(H)
    def __len__(self):
        return self.T
    def __getitem__(self,key):
        t=key[0] if isinstance(key,tuple) else key
        if t!=self.current:
            assert t==self.current-1
            self.current=t
            self.f.seek((self.start+t)*self.row.nbytes)
            assert self.f.readinto(self.row)==self.row.nbytes
            self.reads+=1
        return self.row[:,None] if isinstance(key,tuple) else self.row

def main():
    folder=Path(sys.argv[1])
    reports=[]
    with (folder/'paired.csv').open() as f:
        rows=[v for v in csv.DictReader(f) if v['schedule']=='one_reverse']
    assert len(rows)==6
    for ref in rows:
        T=int(ref['T'])
        clock=ref['clock']
        path=folder/f'{clock}_{T}.bin'
        assert path.stat().st_size==int(ref['external_tapes'])==2*T*H*8
        with path.open('rb',buffering=0) as f:
            reader=[ReadRow(f,T,j) for j in (0,1)]
            params=generate(T,parameters_only=True)
            digest,n=run(params,reader,None,None,'one_reverse',CLOCKS[clock])
            assert digest==ref['digest']
            assert n==int(ref['workspace'])
            assert reader[0].reads==reader[1].reads==T
            streams=sum(r.row.nbytes for r in reader)+H*8
            reports.append(dict(clock=clock,T=T,workspace=n,
                          explicit_io_rows=streams,workspace_plus_io=n+streams,
                          disk_bytes=path.stat().st_size,input_gradient_rows=T,digest=digest))
            print(clock,T,n,streams,'match')
    with (folder/'file_replay.csv').open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(reports[0]))
        c.writeheader()
        c.writerows(reports)
if __name__=='__main__':
    main()
