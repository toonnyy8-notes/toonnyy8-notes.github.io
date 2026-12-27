// Math core for the branching-flows tutorial. The page copies these functions verbatim (design.md §5.4).
'use strict';
function mulberry32(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const hashSeed=s=>Math.imul(s,2654435761)>>>0;   // decorrelated seeds for averages / noise floor
function gauss(r){const u1=r(),u2=r();return Math.sqrt(-2*Math.log(1-u1))*Math.cos(2*Math.PI*u2)}

// Beta(1,b) rescaled to [0,c]. F = 1-(1-t/c)^b, S = (1-t/c)^b, h = b/(c-t).
function hazard(b,c=1){return{b,c,
  F:t=>1-Math.pow(Math.max(0,1-t/c),b),          // max(0,.) guards t>c (negative base, non-integer b -> NaN)
  S:t=>Math.pow(Math.max(0,1-t/c),b),
  h:t=>t>=c?Infinity:b/(c-t),
  next:(t,R,U)=>c-(c-t)*Math.pow(1-U,1/(b*R)),   // Thm B.1.3 / Cor B.1.4 with F^{-1}(u)=c(1-(1-u)^{1/b})
  cond:(t,U)=>c-(c-t)*Math.pow(1-U,1/b)}}        // one event time conditioned on T>t

/* ---------- C1 ---------- */
function c1Stats(b,c,R,t){const H=hazard(b,c),k=b*R;
  return{h:H.h(t),S:H.S(t),meanV:t+(c-t)/(k+1),medV:c-(c-t)*Math.pow(.5,1/k),
    pdf:y=>y<t||y>=c?0:k/(c-t)*Math.pow((c-y)/(c-t),k-1)}}
function c1MC(b,c,R,t,seed,N=2000){const H=hazard(b,c),r=mulberry32(seed),q=new Float64Array(N),m=new Float64Array(N);
  for(let i=0;i<N;i++)q[i]=H.next(t,R,r());
  for(let i=0;i<N;i++){let v=Infinity;for(let j=0;j<R;j++)v=Math.min(v,H.cond(t,r()));m[i]=v}
  return{q,m}}

/* ---------- C2 ---------- */
const X1=[-1.4,-0.4,0.6,1.5];
const LEAVES=[{v:-1.4,del:false},{v:-0.4,del:true},{v:-0.4,del:false},{v:0.6,del:false},{v:1.5,del:false}]; // x1+(2)ø copies x1(2)
const GRID=200;
function leafNodes(){return LEAVES.map((L,i)=>({label:String(i+1),lo:i,hi:i,w:1,a:L.v,del:L.del,left:null,right:null}))}
function merge(A,B,label,anchorMode,r){const w=A.w+B.w;
  const a=anchorMode==='mean'?(A.w*A.a+B.w*B.a)/w:(r()<A.w/w?A.a:B.a);
  return{label,lo:A.lo,hi:B.hi,w,a,del:false,left:A,right:B}}
function buildForest(policy,L0,anchorMode,r){const lv=leafNodes();
  if(policy==='fig2'){const n6=merge(lv[0],lv[1],'6',anchorMode,r),n7=merge(lv[3],lv[4],'7',anchorMode,r),n8=merge(lv[2],n7,'8',anchorMode,r);return[n6,n8]}
  const list=lv.slice();let lab=6;
  while(list.length>L0){const m=list.length;let i=0;
    if(policy==='uniform')i=Math.floor(r()*(m-1));
    else if(policy==='rich'){let tot=0;for(let j=0;j<m-1;j++)tot+=list[j].w+list[j+1].w;let u=r()*tot;for(i=0;i<m-2;i++){u-=list[i].w+list[i+1].w;if(u<0)break}}
    else{let best=Infinity;for(let j=0;j<m-1;j++){const d=Math.abs(list[j].a-list[j+1].a);if(d<best-1e-9){best=d;i=j}}} // proximity: first minimum
    list.splice(i,2,merge(list[i],list[i+1],String(lab++),anchorMode,r))}
  return list}
// Forest layout shared by the S4 forest figure and the C2 minimap (design.md 4.5).
// x: leaves evenly spaced by planar order; internal node x = midpoint of its two children.
// y: by height (leaf = 0, parent = 1 + max child height); leaves on the bottom line, tallest root on the top line.
function forestLayout(roots,W,H,pad={l:24,r:24,t:36,b:40}){const nodes=[],edges=[],stems=[];
  const nLeaves=roots.reduce((m,n)=>Math.max(m,n.hi+1),0);
  const ht=n=>n.left?1+Math.max(ht(n.left),ht(n.right)):0,maxH=Math.max(1,...roots.map(ht));
  const xLeaf=i=>pad.l+(i+0.5)*(W-pad.l-pad.r)/nLeaves,yOf=h=>H-pad.b-h*(H-pad.t-pad.b)/maxH;
  function place(n,tree,path,depth){let x;
    if(n.left){const L=place(n.left,tree,path+'↑',depth+1),R=place(n.right,tree,path+'↓',depth+1);x=(L.x+R.x)/2;
      const me={node:n,tree,path,depth,x,y:yOf(ht(n))};edges.push({parent:me,child:L},{parent:me,child:R});nodes.push(me);return me}
    const me={node:n,tree,path,depth,x:xLeaf(n.lo),y:yOf(0)};nodes.push(me);return me}
  roots.forEach((r,k)=>{const me=place(r,k+1,'',0);stems.push({root:me,tree:k+1,x:me.x,y0:pad.t-24,y1:me.y})});
  return{nodes,edges,stems,W,H}}
function c2Sample(o){ // o={seed,policy,L0,anchorMode,b,sigma}
  const r=mulberry32(o.seed),H=hazard(o.b,1),x0=[];for(let k=0;k<o.L0;k++)x0.push(gauss(r));
  const roots=buildForest(o.policy,o.L0,o.anchorMode,r),segs=[],events=[];
  const step=(tau,x,u,a)=>{const m=x+(u-tau)/(1-tau)*(a-x),v=o.sigma*o.sigma*(u-tau)*(1-u)/(1-tau);return m+Math.sqrt(Math.max(0,v))*gauss(r)};
  function branch(node,tree,path,s,xs){let V,type;
    if(node.left){V=H.next(s,node.w-1,r());type='split'}
    else if(node.del){V=1-(1-s)*(1-r());type='del'}   // U(0,1) deletion hazard, R=1 (Remark B.2.1)
    else{V=1;type='leaf'}
    const pts=[[s,xs]];let tau=s,x=xs;
    for(let j=Math.floor(s*GRID)+1;j<GRID;j++){const u=j/GRID;if(u<=s)continue;if(u>=V)break;x=step(tau,x,u,node.a);tau=u;pts.push([u,x])}
    if(type==='leaf')pts.push([1,node.a]);else{x=step(tau,x,V,node.a);pts.push([V,x])}
    segs.push({node,tree,path,t0:s,t1:V,type,pts});
    if(type!=='leaf')events.push({type,label:node.label,t:V,x});
    if(type==='split'){branch(node.left,tree,path+'↑',V,x);branch(node.right,tree,path+'↓',V,x)}}
  roots.forEach((n,k)=>branch(n,k+1,'',0,x0[k]));
  return{x0,roots,segs,events}}
function c2State(sm,t){ // elements alive at grid time t, planar order
  const out=[];for(const s of sm.segs){const alive=(s.t0<=t&&t<s.t1)||(t===1&&s.type==='leaf');if(!alive)continue;
    let p=s.pts[0];for(const q of s.pts)if(Math.abs(q[0]-t)<1e-12){p=q;break}
    out.push({x:p[1],lo:s.node.lo,g:`(${s.tree}, <${s.path}>)`,R:s.node.left?s.node.w-1:0,rho:s.node.del?1:0,a:s.node.a,label:s.node.label})}
  return out.sort((u,v)=>u.lo-v.lo)}

/* ---------- C3 ---------- */
const NMAX=60,LOGFACT=new Float64Array(NMAX+1);for(let n=1;n<=NMAX;n++)LOGFACT[n]=LOGFACT[n-1]+Math.log(n);
function prior(o){const p=new Float64Array(NMAX+1); // o={kind:'poisson',lam} | {kind:'two',n1,n2,pi}
  if(o.kind==='poisson'){for(let n=0;n<=NMAX;n++)p[n]=Math.exp(-o.lam+n*Math.log(o.lam)-LOGFACT[n])}
  else{p[o.n1]+=1-o.pi;p[o.n2]+=o.pi}               // n1=n2 merges into one atom; order of n1,n2 irrelevant
  let z=0;for(let n=0;n<=NMAX;n++)z+=p[n];for(let n=0;n<=NMAX;n++)p[n]/=z;   // renormalise truncated Poisson
  return p}
function posterior(p,b,t,k){const S=Math.pow(1-t,b),F=1-S,lF=F>0?Math.log(F):-Infinity,lS=Math.log(S),lw=new Float64Array(NMAX+1).fill(-Infinity);let m=-Infinity;
  for(let n=k;n<=NMAX;n++){if(!(p[n]>0))continue;const tk=k>0?k*lF:0,tn=n>k?(n-k)*lS:0;const v=Math.log(p[n])+LOGFACT[n]-LOGFACT[k]-LOGFACT[n-k]+tk+tn;if(v>-Infinity){lw[n]=v;if(v>m)m=v}}
  const w=new Float64Array(NMAX+1);if(m===-Infinity)return{w,R:NaN,marg:0};
  let z=0;for(let n=k;n<=NMAX;n++)if(lw[n]>-Infinity){w[n]=Math.exp(lw[n]-m);z+=w[n]}
  let mu=0;for(let n=k;n<=NMAX;n++){w[n]/=z;mu+=w[n]*n}
  return{w,R:mu-k,marg:Math.exp(m)*z}}
function cosGrid(N){return Float64Array.from({length:N+1},(_,j)=>1-(Math.cos(Math.PI*j/N)+1)/2)}
function c3Euler(p,b,seed,runs=2000,N=1000){const tg=cosGrid(N),RT=[];
  for(let j=0;j<N;j++){const row=new Float64Array(NMAX+1);for(let k=0;k<=NMAX;k++){const q=posterior(p,b,tg[j],k);row[k]=q.marg>0?q.R:0}RT.push(row)} // full 0..NMAX: x never indexes out of range
  const r=mulberry32(seed),fin=new Int32Array(runs);let clipped=0;
  for(let i=0;i<runs;i++){let x=0;for(let j=0;j<N;j++){const dt=tg[j+1]-tg[j],raw=dt*b/(1-tg[j])*RT[j][x];if(raw>1)clipped++;if(r()<Math.min(1,raw))x++}fin[i]=x}
  const cnt=new Float64Array(NMAX+1);fin.forEach(x=>cnt[x]++);let tv=0,mean=0;for(let n=0;n<=NMAX;n++){tv+=Math.abs(cnt[n]/runs-p[n]);mean+=n*cnt[n]/runs}
  return{fin,cnt,tv:tv/2,mean,clipped}}
function priorTV(p,seed,runs=2000){ // noise floor: TV of `runs` direct draws from p (inverse CDF), independent stream
  const r=mulberry32(hashSeed(seed)),cnt=new Float64Array(NMAX+1);
  for(let i=0;i<runs;i++){let u=r(),n=0;while(n<NMAX&&(u-=p[n])>=0)n++;cnt[n]++}
  let tv=0;for(let n=0;n<=NMAX;n++)tv+=Math.abs(cnt[n]/runs-p[n]);return tv/2}
function c2MeanSplits(o,t,K=200){let n=0;for(let s=1;s<=K;s++)n+=c2Sample({...o,seed:hashSeed(s),sigma:0}).events.filter(e=>e.type==='split'&&e.t<=t).length;return n/K}
function bregLoss(w,k,bb){let L=0;for(let n=k;n<=NMAX;n++)if(w[n]>0)L+=w[n]*(bb-(n-k)*Math.log(bb));return L}

module.exports={forestLayout,hashSeed,priorTV,c2MeanSplits,mulberry32,gauss,hazard,c1Stats,c1MC,X1,LEAVES,GRID,buildForest,c2Sample,c2State,NMAX,prior,posterior,cosGrid,c3Euler,bregLoss};
