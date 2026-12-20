function runAudit() {
  const rows = [];
  const Tlist = [1,17,100,400,1600,6400,25600,65536];
  const K=8, block=25;
  for (const bits of [64,32]) for (const stress of [0,1])
  for (const T of Tlist) for (const seed of [42,123,999]) {
    const R=bits===32?Math.fround:(v=>v);
    const A=bits===32?Float32Array:Float64Array;
    let z=seed|0;
    function rnd(){z^=z<<13;z^=z>>>17;z^=z<<5;return (z>>>0)/2147483648-1}
    const series=n=>A.from({length:n},rnd);
    const x=series(T), g=series(T), m=series(K);
    const h0=stress?series(K):new A(K), q=stress?series(K):new A(K);
    if(stress) m[0]=0;
    const low=stress?0.0001:0.05;
    const r=A.from({length:K},(_,k)=>Math.log(low)+Math.log(2.5/low)*k/(K-1));
    const lambda=r.map(v=>Math.exp(v)), a=lambda.map(v=>Math.exp(-v));
    const d=lambda.map(v=>-Math.expm1(-v)/v);
    const ap=a.map((v,k)=>-lambda[k]*v), dp=a.map((v,k)=>v-d[k]);
    const h=new A((T+1)*K);
    h.set(h0);
    for(let t=0;t<T;t++) for(let k=0;k<K;k++)
      h[(t+1)*K+k]=R(a[k]*h[t*K+k])+R(d[k]*x[t]);
    // Layout of each gradient vector: x, log rate, mixing weight, h0.
    const N=T+3*K, ref=new A(N), adj=q.slice();
    for(let t=T-1;t>=0;t--) for(let k=0;k<K;k++){
      const w=R(adj[k]+R(g[t]*m[k]));
      ref[t]+=R(w*d[k]);
      ref[T+k]+=R(w*R(R(ap[k]*h[t*K+k])+R(dp[k]*x[t])));
      ref[T+K+k]+=R(g[t]*h[(t+1)*K+k]);
      adj[k]=R(a[k]*w);
    }
    ref.set(adj,T+2*K);
    function reverse(C,detach){
      const out=new A(N), carry=q.slice();
      const u=new A(K), v=new A(K);
      for(let s=Math.floor((T-1)/C)*C;s>=0;s-=C){
        const end=Math.min(s+C,T);
        u.fill(0); v.fill(0);
        if(detach && end<T)carry.fill(0);
        for(let t=end-1;t>=s;t--) for(let k=0;k<K;k++){
          const w=R(carry[k]+R(m[k]*g[t])), b=R(g[t]+v[k]);
          out[t]+=R(d[k]*w);
          out[T+k]+=R(x[t]*R(R(dp[k]*w)+R(d[k]*u[k])));
          out[T+K+k]+=R(R(d[k]*x[t])*b);
          u[k]=R(a[k]*u[k])+R(ap[k]*w);
          v[k]=R(a[k]*b);
          carry[k]=R(a[k]*w);
        }
        for(let k=0;k<K;k++){
          // Only the block input state is read. The trajectory above
          // belongs to the reference and provides shared boundaries.
          out[T+k]+=R(h[s*K+k]*u[k]);
          out[T+K+k]+=R(h[s*K+k]*v[k]);
        }
      }
      out.set(carry,T+2*K);
      return out;
    }
    function rel(y,lo=0,hi=N){
      let diff=0, base=0;
      for(let i=lo;i<hi;i++){
        diff+=(y[i]-ref[i])**2; base+=ref[i]**2;
      }
      return Math.sqrt(diff)/Math.max(Math.sqrt(base),1e-30);
    }
    const full=reverse(T,false), blocked=reverse(block,false);
    const cut=reverse(block,true);
    let fd=null;
    if(bits===64 && T===17){
      const dir=series(N);
      function phi(eps){
        let val=0;
        for(let k=0;k<K;k++){
          const w=Math.exp(r[k]+eps*dir[T+k]);
          const ak=Math.exp(-w),dk=-Math.expm1(-w)/w;
          const mk=m[k]+eps*dir[T+K+k];
          let state=h0[k]+eps*dir[T+2*K+k];
          for(let t=0;t<T;t++){
            state=ak*state+dk*(x[t]+eps*dir[t]);
            val+=g[t]*mk*state;
          }
          val+=q[k]*state;
        }
        return val;
      }
      const eps=1e-5, approx=(phi(eps)-phi(-eps))/(2*eps);
      const exact=full.reduce((acc,u,i)=>acc+u*dir[i],0);
      fd=Math.abs(approx-exact)/Math.max(1,Math.abs(exact));
    }
    const row={bits,stress,T,seed,full:rel(full),blocked:rel(blocked),
      cut:rel(cut),fd,dx:rel(blocked,0,T),dr:rel(blocked,T,T+K),
      dm:rel(blocked,T+K,T+2*K),dh:rel(blocked,T+2*K,N)};
    if(!Object.values(row).every(v=>v===null || Number.isFinite(v)))
      throw Error("Non-finite result");
    rows.push(row);
  }
  return rows;
}
const results = runAudit();
for (const row of results) console.log(JSON.stringify(row));
