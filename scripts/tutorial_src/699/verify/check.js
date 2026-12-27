// Prints every acceptance value in design.md §5 (run: node check.js).
'use strict';
const C=require('./core.js'),f=(x,d=4)=>Number.isFinite(x)?x.toFixed(d):String(x);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
let bad=0;const assert=(c,m)=>{if(!c){bad++;console.log('ASSERT FAIL',m)}};

console.log('== C1 closed forms (b, c, R, t) -> h(t), S(t), E[V], median V; MC means (seed 1, N=2000)');
for(const [b,c,R,t] of [[1.5,1,3,0.5],[1.5,1,1,0],[1,1,1,0.5],[2,1,5,0.2],[2,0.95,3,0.5],[1.5,1,20,0.9],[1,1,1,0.9]]){
  const s=C.c1Stats(b,c,R,t),mc=C.c1MC(b,c,R,t,1);
  console.log(`b=${b} c=${c} R=${R} t=${t}: h=${f(s.h)} S=${f(s.S)} E[V]=${f(s.meanV)} med=${f(s.medV)} | MC quantile mean=${f(mean(mc.q))} MC min-of-R mean=${f(mean(mc.m))}`);
  assert(Math.abs(mean(mc.q)-s.meanV)<0.01&&Math.abs(mean(mc.m)-s.meanV)<0.01,'C1 MC');
  // pdf integrates to 1 (midpoint, 4000 cells)
  let I=0;const M=4000;for(let i=0;i<M;i++){I+=s.pdf(t+(c-t)*(i+.5)/M)*(c-t)/M}assert(Math.abs(I-1)<1e-3,'C1 pdf norm '+I);
}

{const H=C.hazard(2,0.95);console.log('C1 guard: c=0.95 S(0.97)=',H.S(0.97),'F(0.97)=',H.F(0.97),'; b=1.5,c=0.95 S(0.97)=',C.hazard(1.5,0.95).S(0.97));assert(H.S(0.97)===0&&C.hazard(1.5,0.95).S(0.97)===0,'C1 clamp')}
console.log('\n== C2 Fig.2 forest, mean anchors');
const roots=C.buildForest('fig2',2,'mean',null);
const walk=(n,d=0)=>{console.log(' '.repeat(d*2)+`node ${n.label}: leaves ${n.lo+1}-${n.hi+1}, w=${n.w}, anchor=${f(n.a)}${n.del?' (deleted)':''}`);if(n.left){walk(n.left,d+1);walk(n.right,d+1)}};
roots.forEach(n=>walk(n));
const base={seed:7,policy:'fig2',L0:2,anchorMode:'mean',b:1.5,sigma:0.5};
const sm=C.c2Sample(base);
console.log('seed 7, b=1.5, sigma=0.5: x0 =',sm.x0.map(v=>f(v)).join(', '));
sm.events.forEach(e=>console.log(`  event ${e.type} at node ${e.label}: t=${f(e.t)} x=${f(e.x)}`));
for(const t of [0.25,0.5,0.75,1]){const st=C.c2State(sm,t);console.log(` t=${t}: L_t=${st.length}; `+st.map(e=>`[${e.g} x=${f(e.x,3)} R=${e.R} rho=${e.rho} a=${f(e.a,3)}]`).join(' '))}
const sm0=C.c2Sample({...base,sigma:0});console.log('sigma=0 same seed: event times',sm0.events.map(e=>e.label+':'+f(e.t)).join(' '),'(must equal sigma=0.5 times)');
assert(sm0.events.every((e,i)=>Math.abs(e.t-sm.events[i].t)<1e-15),'sigma independence of event times');

// closed forms: E[#splits by t] = (L1+ø - L0) F(t); Fig.2 P(deleted by t) = ∫_0^t f_split(s)(t-s)/(1-s) ds
function pdel(b,t){const H=C.hazard(b,1);let I=0;const M=20000;for(let i=0;i<M;i++){const s=t*(i+.5)/M;I+=b*Math.pow(1-s,b-1)*(t-s)/(1-s)*t/M}return I}
for(const b of [1.5,1]){const H=C.hazard(b,1);
  for(const t of [0.25,0.5,0.75]){
    const Es=3*H.F(t),Pd=pdel(b,t),EL=2+Es-Pd;let ns=0,nd=0,nl=0;const K=4000;
    for(let s=1;s<=K;s++){const q=C.c2Sample({...base,seed:s,b});ns+=q.events.filter(e=>e.type==='split'&&e.t<=t).length;nd+=q.events.filter(e=>e.type==='del'&&e.t<=t).length;nl+=C.c2State(q,t).length}
    console.log(`b=${b} t=${t}: E[splits]=${f(Es)} (MC ${f(ns/K)}), P(del)=${f(Pd)} (MC ${f(nd/K)}), E[L_t]=${f(EL)} (MC ${f(nl/K)})`);
    assert(Math.abs(ns/K-Es)<0.04&&Math.abs(nd/K-Pd)<0.02&&Math.abs(nl/K-EL)<0.05,'C2 MC');
  }}
// independent (hashed) seeds: the seq-seed MC excess above is sampling noise (SE of split count at K=4000 ~ 0.0125)
for(const [K,t] of [[4000,0.25],[4000,0.5],[40000,0.25]]){let ns=0,nd=0;for(let s=1;s<=K;s++){const q=C.c2Sample({...base,sigma:0,seed:C.hashSeed(s)});ns+=q.events.filter(e=>e.type==='split'&&e.t<=t).length;nd+=q.events.filter(e=>e.type==='del'&&e.t<=t).length}
  const H=C.hazard(1.5);console.log(`hashed seeds K=${K} t=${t}: splits MC=${f(ns/K)} vs ${f(3*H.F(t))}; del MC=${f(nd/K)} vs ${f(pdel(1.5,t))}`);assert(Math.abs(ns/K-3*H.F(t))<0.04,'hashed MC')}
{const m=C.c2MeanSplits({policy:'fig2',L0:2,anchorMode:'mean',b:1.5},0.5);console.log('c2MeanSplits (200 hashed seeds, fig2, b=1.5, t=0.5) =',f(m),'; at t=0.25 =',f(C.c2MeanSplits({policy:'fig2',L0:2,anchorMode:'mean',b:1.5},0.25)))}
{let n=0;for(let s=1;s<=1000;s++)n+=C.c2Sample({...base,seed:s}).events.filter(e=>e.type==='split'&&e.t<=0.5).length;console.log('selfTest value: seeds 1-1000 mean splits t=0.5 =',f(n/1000,3))}
// invariants over policies
for(const policy of ['uniform','rich','proximity'])for(const L0 of [1,2,3,4])for(const anchorMode of ['mean','child'])for(let s=1;s<=50;s++){
  const q=C.c2Sample({seed:s,policy,L0,anchorMode,b:1.5,sigma:0.5}),end=C.c2State(q,1);
  assert(q.roots.length===L0,'roots');assert(end.length===4&&end.every((e,i)=>Math.abs(e.x-C.X1[i])<1e-12),'end = x1 '+policy+L0);
  assert(q.events.filter(e=>e.type==='split').length===5-L0,'split count');
  for(const t of [0.1,0.5,0.9]){const st=C.c2State(q,t),done=q.events.filter(e=>e.type==='split'&&e.t<=t).length;assert(st.reduce((a,e)=>a+e.R,0)===5-L0-done,'sum R = remaining splits')}}
console.log('seed 7 trees: uniform L0=2 ->',C.buildForest('uniform',2,'mean',C.mulberry32(99)).map(n=>n.lo+1+'-'+(n.hi+1)).join(' | '),
  '; proximity L0=2 ->',C.buildForest('proximity',2,'mean',null).map(n=>n.lo+1+'-'+(n.hi+1)).join(' | '),
  '; proximity L0=1 root anchor ->',f(C.buildForest('proximity',1,'mean',null)[0].a));

{const lay=C.forestLayout(C.buildForest('fig2',2,'mean',null),640,260);
  console.log('forestLayout fig2 640x260:',lay.nodes.map(n=>`${n.node.label}(${n.x.toFixed(1)},${n.y.toFixed(1)}) g=(${n.tree},<${n.path}>)`).join(' '),'| stems',lay.stems.map(s=>`${s.tree}:x=${s.x.toFixed(1)} y ${s.y0}->${s.y1.toFixed(1)}`).join(' '),'| edges',lay.edges.length);
  assert(lay.edges.length===6&&lay.nodes.length===8&&lay.stems.length===2,'layout counts')}
console.log('\n== C3 posterior R_t(k)');
const two=C.prior({kind:'two',n1:3,n2:12,pi:0.5}),poi=C.prior({kind:'poisson',lam:8});
for(const t of [0,0.3,0.7]){const row=[];for(let k=0;k<=12;k++){const q=C.posterior(two,1.5,t,k);row.push(`k=${k}:${q.marg>0?f(q.R,3):'—'}`)}console.log(`two-point {3,12},pi=.5,b=1.5,t=${t}: `+row.join(' '))}
{const q=C.posterior(two,1.5,0.3,2);console.log('t=0.3,k=2 posterior P(Zc=3)=',f(q.w[3]),'P(Zc=12)=',f(q.w[12]),'marg P(x_t=2)=',f(q.marg,5))}
for(const t of [0,0.3,0.7]){const rs=[0,4,8,15].map(k=>f(C.posterior(poi,1.5,t,k).R));console.log(`poisson lam=8,b=1.5,t=${t}: R at k=0,4,8,15 = ${rs.join(', ')}; lam*S(t)=${f(8*Math.pow(1-t,1.5))}`);
  rs.forEach(v=>assert(v==='NaN'||Math.abs(+v-8*Math.pow(1-t,1.5))<1e-3,'poisson thinning'))}
{const q=C.posterior(two,1.5,0.3,2);let best=Infinity,bb=0;for(let i=1;i<=20000;i++){const x=i*0.001;const L=C.bregLoss(q.w,2,x);if(L<best){best=L;bb=x}}console.log('argmin_b E[b - a log b] at t=.3,k=2:',f(bb,3),'vs R_t(2)=',f(q.R,3));assert(Math.abs(bb-q.R)<2e-3,'breg argmin')}
{const q=C.posterior(two,1.5,0.3,3);console.log('t=.3,k=3 (state compatible with both): R=',f(q.R,4))}
{const q=C.posterior(two,1.5,0.3,12);console.log('t=.3,k=12: R=',f(q.R,4),'(posterior all on 12 -> R=0, loss infimum at b->0)')}
console.log('\n== C3 Euler marginal sampler (cos grid N=1000, 2000 runs, seed 1)');
for(const [name,p,b] of [['poisson lam=8, b=1.5',poi,1.5],['two {3,12} pi=.5, b=1.5',two,1.5],['two {3,12} pi=.5, b=1',two,1],['two {0,20} pi=.3, b=2',C.prior({kind:'two',n1:0,n2:20,pi:0.3}),2],['poisson lam=15, b=1',C.prior({kind:'poisson',lam:15}),1]]){
  const e=C.c3Euler(p,b,1),fl=C.priorTV(p,1);let pm=0;for(let n=0;n<=C.NMAX;n++)pm+=n*p[n];
  console.log(`${name}: prior mean=${f(pm,3)} sample mean=${f(e.mean,3)} TV=${f(e.tv,4)} noise-floor TV(direct 2000 draws)=${f(fl,4)} clipped steps=${e.clipped}`);
  assert(e.tv<fl+0.02,'euler TV within noise floor + 0.02')}
{const a=C.prior({kind:'two',n1:12,n2:3,pi:0.5}),b2=C.prior({kind:'two',n1:3,n2:12,pi:0.5}),c=C.prior({kind:'two',n1:7,n2:7,pi:0.3});
  console.log('prior n1>n2 equals swapped:',a.every((v,i)=>Math.abs(v-b2[i])<1e-15),'; n1=n2 single atom p[7]=',c[7]);
  const e=C.c3Euler(C.prior({kind:'two',n1:0,n2:30,pi:0.5}),1,1);console.log('two {0,30} U(0,1): mean',f(e.mean,3),'TV',f(e.tv,4),'max final',Math.max(...e.fin));
  let z=0;const pp=C.prior({kind:'poisson',lam:15});pp.forEach(v=>z+=v);assert(Math.abs(z-1)<1e-12,'poisson renorm')}

console.log('\n== Wald intervals (N=500): p ± 2 sqrt(p(1-p)/N)');
for(const p of [0.990,0.972,0.966,0.952,0.964,0.950])console.log(p,'±',f(2*Math.sqrt(p*(1-p)/500),4));
console.log('\n== Beta(1,3/2) at t=0.5 (advisor example) F=',f(C.hazard(1.5).F(0.5),6),' 1+17*F=',f(1+17*C.hazard(1.5).F(0.5),3),'; uniform 1+17*0.5=9.5');
console.log(bad?`${bad} ASSERTS FAILED`:'all asserts passed');
