"""End-to-end NumPy step. The derivative loop allocates no additional owned arrays."""
from common import *
import math, tempfile
add,mul=np.add,np.multiply
sub,dot=np.subtract,np.matmul

class Step:
    def __init__(self,inputs,label,mode,policy,private):
        self.dt,self.offset,self.channel=inputs
        self.T=len(self.dt)
        self.target=label
        self.p=initialize()
        self.grad={k:np.zeros_like(v) for k,v in self.p.items()}
        self.blocked=mode=='two'
        self.C=best_length(self.T) if self.blocked else self.T
        self.nb=(self.T-1)//self.C+1
        self.file=None
        self.total={}
        self.owned=[]
        for a in inputs:
            self.own('input',a)
        for a in self.p.values():
            self.own('model',a)
        for a in self.grad.values():
            self.own('gradients',a)
        self.tape=None
        if policy=='file':
            self.file=tempfile.TemporaryFile(mode='w+b',buffering=0,dir=private)
        else:
            assert policy=='ram'
            self.tape=self.alloc('tape',self.T,2,H)
        self.act=self.alloc('common',2,H)
        self.x=self.alloc('common',H)
        self.mean=self.alloc('common',H)
        self.logits=self.alloc('common',D)
        self.outer=self.alloc('common',H,H)
        self.g,self.dx,self.gmean=self.alloc('fixed',3,H)
        # One set of scalar coefficients reused for both banks at each time.
        self.lam=self.alloc('fixed',2,H,K)
        self.a,self.d,self.ar,self.dr,self.tmp=self.alloc('fixed',5,H,K)
        self.Q=self.alloc('fixed',2,H,K)   # forward states, then adjoints
        self.extra=self.alloc('fixed',4,H,K)
        # One: U1,V1,U2,V2. Two: q_end1,q_end2,h,e. Replay one bank at a time.
        if self.blocked:
            self.wait=self.alloc('pending',2,self.C,H)
            self.edges=self.alloc('checkpoints',self.nb-1,2,H,K)
        self.written=self.read=self.consumed=self.replayed=0
        self.arrays=sum(int(a.nbytes) for a in self.owned)
        assert self.arrays==sum(self.total.values())
        for j in range(2):
            np.exp(self.p[f'r{j+1}'],out=self.lam[j])
            self.Q[j][:]=self.p[f'h{j+1}']

    def own(self,category,a):
        assert a.flags.owndata and a.flags.c_contiguous
        assert all(b is not a for b in self.owned)
        self.owned.append(a)
        self.total[category]=self.total.get(category,0)+a.nbytes
        return a

    def alloc(self,category,*shape):
        return self.own(category,np.empty(shape,dtype='float64'))

    def store(self,t):
        if self.file is None:
            self.tape[t]=self.act
        else:
            assert self.file.write(self.act)==self.act.nbytes
            self.written+=self.act.nbytes

    def fetch(self,t,first_only=False):
        # The replay of the upper bank requires only the lower activation.
        dest=self.act[0] if first_only else self.act
        if self.file is None:
            dest[:]=self.tape[t,0] if first_only else self.tape[t]
        else:
            self.file.seek(t*self.act.nbytes)
            assert self.file.readinto(dest)==dest.nbytes
            self.read+=dest.nbytes

    def coef(self,j,t,sensitivity):
        dt=self.dt[t]
        L=self.lam[j]
        mul(L,-dt,out=self.ar)
        np.exp(self.ar,out=self.a)
        np.expm1(self.ar,out=self.d)
        np.negative(self.d,out=self.d)
        np.divide(self.d,L,out=self.d)
        if sensitivity:
            mul(self.ar,self.a,out=self.ar)
            mul(self.a,dt,out=self.dr)
            sub(self.dr,self.d,out=self.dr)

    def project(self,j,t):
        if j==0:
            self.x[:]=self.p['b1']
            for idx in range(int(self.offset[t]),int(self.offset[t+1])):
                add(self.x,self.p['W1'][self.channel[idx]],out=self.x)
        else:
            dot(self.p['W2'],self.act[0],out=self.x)
            add(self.x,self.p['b2'],out=self.x)

    def forward(self):
        self.mean.fill(0)
        for t in range(self.T):
            if self.blocked and t>0 and t%self.C==0:
                self.edges[t//self.C-1]=self.Q
            for j in (0,1):
                self.project(j,t)
                self.coef(j,t,False)
                h=self.Q[j]
                mul(h,self.a,out=h)
                mul(self.d,self.x[:,None],out=self.tmp)
                add(h,self.tmp,out=h)
                mul(h,self.p[f'm{j+1}'],out=self.tmp)
                np.sum(self.tmp,axis=1,out=self.act[j])
                np.tanh(self.act[j],out=self.act[j])
            add(self.mean,self.act[1],out=self.mean)
            self.store(t)
        np.divide(self.mean,self.T,out=self.mean)
        dot(self.p['W3'],self.mean,out=self.logits)
        add(self.logits,self.p['b3'],out=self.logits)
        sub(self.logits,self.logits.max(),out=self.logits)
        loss=-float(self.logits[self.target])
        np.exp(self.logits,out=self.logits)
        denom=float(self.logits.sum())
        loss+=math.log(denom)
        np.divide(self.logits,denom,out=self.logits)
        self.logits[self.target]-=1.
        self.grad['b3'][:]=self.logits
        mul(self.logits[:,None],self.mean[None,:],out=self.grad['W3'])
        dot(self.p['W3'].T,self.logits,out=self.gmean)
        np.divide(self.gmean,self.T,out=self.gmean)
        return loss

    def adjoint(self,j,t):
        self.coef(j,t,not self.blocked)
        q=self.Q[j]
        mul(self.p[f'm{j+1}'],self.g[:,None],out=self.tmp)
        add(q,self.tmp,out=q)
        mul(self.d,q,out=self.tmp)
        np.sum(self.tmp,axis=1,out=self.dx)
        if self.blocked:
            self.wait[j,t%self.C]=self.g
        else:
            self.project(j,t)
            u,v=self.extra[2*j],self.extra[2*j+1]
            gr,gm=self.grad[f'r{j+1}'],self.grad[f'm{j+1}']
            add(v,self.g[:,None],out=v)
            mul(self.dr,q,out=self.dr)
            mul(self.d,u,out=self.tmp)
            add(self.tmp,self.dr,out=self.tmp)
            mul(self.tmp,self.x[:,None],out=self.tmp)
            add(gr,self.tmp,out=gr)
            mul(self.d,v,out=self.tmp)
            mul(self.tmp,self.x[:,None],out=self.tmp)
            add(gm,self.tmp,out=gm)
            mul(v,self.a,out=v)
            mul(u,self.a,out=u)
            mul(self.ar,q,out=self.tmp)
            add(u,self.tmp,out=u)
        mul(q,self.a,out=q)

    def replay(self,j,block,start,end):
        gr,gm=self.grad[f'r{j+1}'],self.grad[f'm{j+1}']
        h,e=self.extra[2],self.extra[3]
        h[:]=self.edges[block-1,j] if block else self.p[f'h{j+1}']
        e.fill(0)
        for t in range(start,end):
            if j:
                self.fetch(t,True)
            self.project(j,t)
            self.coef(j,t,True)
            mul(e,self.a,out=e)
            mul(self.ar,h,out=self.tmp)
            add(e,self.tmp,out=e)
            mul(self.dr,self.x[:,None],out=self.tmp)
            add(e,self.tmp,out=e)
            mul(h,self.a,out=h)
            mul(self.d,self.x[:,None],out=self.tmp)
            add(h,self.tmp,out=h)
            g=self.wait[j,t-start,:,None]
            mul(e,g,out=self.tmp)
            mul(self.tmp,self.p[f'm{j+1}'],out=self.tmp)
            add(gr,self.tmp,out=gr)
            mul(h,g,out=self.tmp)
            add(gm,self.tmp,out=gm)
            self.replayed+=1
        mul(e,self.extra[j],out=self.tmp)
        add(gr,self.tmp,out=gr)

    def backward(self):
        self.Q.fill(0)
        self.extra.fill(0)
        for block in reversed(range(self.nb)):
            start=block*self.C
            end=min(start+self.C,self.T)
            if self.blocked:
                self.extra[:2]=self.Q
            for t in reversed(range(start,end)):
                assert t==self.T-1-self.consumed
                self.fetch(t)
                mul(self.act[1],self.act[1],out=self.g)
                sub(1.,self.g,out=self.g)
                mul(self.g,self.gmean,out=self.g)
                self.adjoint(1,t)
                add(self.grad['b2'],self.dx,out=self.grad['b2'])
                mul(self.dx[:,None],self.act[0][None,:],out=self.outer)
                add(self.grad['W2'],self.outer,out=self.grad['W2'])
                dot(self.p['W2'].T,self.dx,out=self.x)
                mul(self.act[0],self.act[0],out=self.g)
                sub(1.,self.g,out=self.g)
                mul(self.g,self.x,out=self.g)
                self.adjoint(0,t)
                add(self.grad['b1'],self.dx,out=self.grad['b1'])
                for idx in range(int(self.offset[t]),int(self.offset[t+1])):
                    row=self.grad['W1'][self.channel[idx]]
                    add(row,self.dx,out=row)
                self.consumed+=1
            if self.blocked:
                for j in (1,0):
                    self.replay(j,block,start,end)
        for j in range(2):
            self.grad[f'h{j+1}'][:]=self.Q[j]
            if not self.blocked:
                for k,v in enumerate(('r','m')):
                    buf=self.grad[f'{v}{j+1}']
                    mul(self.extra[2*j+k],self.p[f'h{j+1}'],out=self.tmp)
                    add(buf,self.tmp,out=buf)
        assert self.consumed==self.T
        assert self.replayed==(2*self.T if self.blocked else 0)
        if self.file is not None:
            assert self.file.seek(0,2)==self.T*2*H*8==self.written
            assert self.read==self.T*H*8*(3 if self.blocked else 2)
            self.file.close()

    def update(self):
        for k,v in self.p.items():
            g=self.grad[k]
            mul(g,ETA,out=g)
            sub(v,g,out=v)
