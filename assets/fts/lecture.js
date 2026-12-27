(function lecture(){
'use strict';
const root=document.querySelector('#fts');
const get=id=>root.querySelector('#'+id);
const sea='#5bdcd5',sun='#ffd073',rose='#ff9396',blue='#84baff',chalk='#eff5fc',ash='#afc4d9',wire='#395268',ink='#0b1422';
const txt=(x,y,s,c=chalk,size=19,anchor='middle',italic=false)=>`<text x="${x}" y="${y}" fill="${c}" font-size="${size}" font-family="${italic?'Georgia,serif':'Lato,Arial,sans-serif'}" font-style="${italic?'italic':'normal'}" text-anchor="${anchor}">${s}</text>`;
const box=(x,y,w,h,c,opacity=1,r=4)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}" opacity="${opacity}"/>`;
const line=(x,y,a,b,c=wire,w=1,d='')=>`<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${d}"/>`;
const dot=(x,y,c,r=6)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="${ink}" stroke-width="1.8"/>`;
const path=(d,c,w=2)=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`;
const arr=(x,y,a,b,c,w=3)=>{let t=Math.atan2(b-y,a-x),co=Math.cos(t),si=Math.sin(t);return line(x,y,a,b,c,w)+`<path d="M${a} ${b}l${-10*co+5*si} ${-10*si-5*co}l${-10*si} ${10*co}Z" fill="${c}"/>`};
const scene=(el,h,s,w=600)=>{el.querySelector('.scene').innerHTML=`<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${s}</svg>`};
const put=(el,s)=>{el.querySelector('.explain').innerHTML=s};
const trace=(el,lines,active)=>{el.querySelector('.trace').innerHTML=lines.map((l,i)=>`<span class="${active.includes(i)?'on':''}">${l}</span>`).join('')};
const options=(el,key,cb)=>{const buttons=[...el.querySelectorAll(`[data-${key}]`)];for(let b of buttons)b.onclick=()=>{for(let a of buttons)a.setAttribute('aria-pressed',String(a===b));cb(+b.dataset[key])}};
const symbols=['12','+','10','−','1','=21'],probs=[.80,.90,.50,.82,.87,.94];
const avg=a=>a.reduce((v,x)=>v+Math.log(x),0)/a.length;
const fmt=x=>x.toFixed(3).replace('-','−');
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');
function rewrite(){
 const el=get('rewriteLab'),range=el.querySelector('input'),play=el.querySelector('.play');
 const base=['12','+','8','+','1','=21'],p=[.80,.90,.05,.7,.45,.8];
 const cases=[[symbols,probs],[symbols.slice(0,5).concat('=22'),probs.slice(0,5).concat(.05)],[['12','+','7','+','2','=21'],[.8,.9,.04,.25,.2,.72]]];
 let selected=0,timer;
 function render(){
  let k=+range.value,[candidate,q]=cases[selected],win=avg(q)>avg(p),col=win?sea:rose;
  el.querySelector('output').textContent=(k+1)+' / 5';
  const row=(words,values,y,n,second)=>seq(n,i=>{
    let x=26+93*i,c=i<2?blue:second?sun:chalk;
    return `<g class="${second&&i>=2&&k===2?'enter':''}" style="animation-delay:${Math.max(i-2,0)*85}ms">`+box(x,y,82,44,c,k===1&&i>=2?.06:.16,6)+txt(x+41,y+30,words[i],c,25)+
     (k>=3?box(x+1,y+51,80,4,wire)+box(x+1,y+51,80*values[i],4,c)+txt(x+41,y+78,values[i].toFixed(2),c,19):'')+'</g>';
  });
  let s=txt(26,27,'Current response',chalk,20,'start')+txt(574,27,k>=3?'mean log p  '+fmt(avg(p)):'6 symbols',ash,19,'end')+row(base,p,42,6,false);
  if(k>=1)s+=line(206,35,206,259,blue,2,'5 6')+txt(26,165,'Candidate',sun,20,'start')+txt(574,165,k>=3?'mean log p  '+fmt(avg(q)):'cut at 2',sun,19,'end')+row(candidate,q,179,k>=2?6:2,true);
  if(k===1)s+=seq(4,i=>box(212+i*93,179,82,44,wire,.34)+txt(253+i*93,207,'?',ash,21));
  if(k===0)s+=txt(300,158,'Keep the answer. Change the route.',sun,25,'middle',true)+txt(300,205,'The expert knows that 12 + 9 = 21.',ash,20);
  s+=line(26,276,574,276)+txt(300,310,[ 'Start with a scored block','Keep two symbols · redraw four','Expert visible during generation','Expert hidden during scoring',win?'Accept the candidate':'Keep the current response'][k],k===4?col:chalk,22);
  scene(el,330,s);
  trace(el,['x = extend(prefix, q, expert)','m = randint(0, len(x) - 1)','y = propose(q, expert, x[:m], len(x)-m)','sx, sy = score(q, x), score(q, y)','if sy > sx: x = y'],[k]);
  put(el,['An extension becomes the current response. The frozen model scores it with the task prompt alone.','The cut can reach anywhere in the current response. This example keeps the blue prefix.','The proposal sees a worked solution. Its own generation probabilities do not decide the comparison.','Take the natural log of each probability and average across six positions. Use the last arrow to apply the comparison.',`<strong>${win?'Accepted':'Rejected'} · ${win?'+':''}${fmt(avg(q)-avg(p))} nats/token.</strong> `+['Both answers are correct. The second route is easier for the toy student to predict.','The final answer is wrong. The score improvement on the preceding symbols outweighs the last error.','The candidate is correct, but the current response scores higher.'][selected]][k]);
 }
 function stop(){clearInterval(timer);timer=null;play.textContent='▶ Play'}
 function go(i){range.value=String((i+5)%5);render()}
 options(el,'case',i=>{stop();selected=i;go(4)});
 range.oninput=()=>{stop();render()};
 for(const [key,d] of [['prev',-1],['next',1]])el.querySelector('.'+key).onclick=()=>{stop();go(+range.value+d)};
 play.onclick=()=>{if(timer){stop();return}if(+range.value===4||+range.value===3)go(0);play.textContent='Ⅱ Pause';timer=setInterval(()=>{go(+range.value+1);if(+range.value===4)stop()},2200)};
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
 render();
}
rewrite();
function simplex(){
 const el=get('simplexLab'),mass=get('mass');
 const D=a=>(a?a*Math.log(a/.24):0)+(a<1?(1-a)*Math.log((1-a)/.06):0);
 function render(){
  const a=+mass.value/100,xx=t=>24+276*t,yy=t=>224-60*(D(t)-1),cx=t=>354+220*t;
  let s=path('M24 224 L162 30 L300 224 Z',wire)+line(24,224,300,224,sea,3);
  for(let i=1;i<5;i++)s+=line(162-i*27.6,30+38.8*i,162+i*27.6,30+38.8*i,wire,.8);
  s+=txt(162,21,'C · wrong',ash,18)+txt(24,251,'B',chalk,21)+txt(300,251,'A',chalk,21);
  s+=line(162,30,xx(.8),224,sea,2,'6 4')+dot(162+.3*(xx(.8)-162),88.2,blue,7)+txt(130,89,'base',blue,19)+dot(xx(.8),224,sea,8)+txt(xx(.8),253,'p*',sea,21,'middle',true)+dot(xx(a),224,sun,6);
  s+=line(354,45,354,224)+line(354,224,574,224)+txt(464,28,'KL along the edge',ash,19);
  s+=path(seq(101,i=>(i?'L':'M')+cx(i/100)+' '+yy(i/100)),chalk,2.5)+line(cx(.8),yy(.8),cx(.8),224,sea,2)+dot(cx(.8),yy(.8),sea,7);
  s+=line(cx(a),yy(a),cx(a),224,sun,1.5,'4 4')+dot(cx(a),yy(a),sun,6)+txt(464,79,fmt(D(a))+' nats',sun,25)+txt(354,251,'0',ash)+txt(574,251,'1',ash)+txt(464,251,'mass on A',ash,17);
  scene(el,270,s);el.querySelector('output').textContent=mass.value+'%';
  put(el,`<strong>r = (${a.toFixed(2)}, ${(1-a).toFixed(2)}, 0).</strong> KL = 1.204 nats of unavoidable cost + ${fmt(Math.max(0,D(a)-D(.8)))} nats from changing the ratio of the two correct solutions.`);
 }
 let frame;
 mass.oninput=()=>{cancelAnimationFrame(frame);for(const b of el.querySelectorAll('[data-a]')) b.setAttribute('aria-pressed',String(b.dataset.a===mass.value));render()};
 options(el,'a',v=>{
   cancelAnimationFrame(frame);
   const start=performance.now(),from=+mass.value;
   function move(now){
     const u=matchMedia('(prefers-reduced-motion: reduce)').matches?1:Math.min(1,Math.max(0,(now-start)/760));
     mass.value=String(Math.round(from+(v-from)*u*u*(3-2*u)));render();
     if(u<1)frame=requestAnimationFrame(move);
   }
   frame=requestAnimationFrame(move);
 });render();
}
simplex();
function tensor(){
 const el=get('tensorLab'),sym=get('symbol'),head=get('headQ');
 function render(){
  const i=+sym.value,j=3+i,v=4+i,h=+head.value,g=Math.floor(h/7),X=n=>48+n*56;
  el.querySelectorAll('output')[0].textContent='i = '+i;el.querySelectorAll('output')[1].textContent='h = '+h;
  let s=txt(23,22,'ID positions',ash,18,'start')+txt(578,22,`row ${j} predicts position ${v}`,sun,19,'end');
  const ids=['q₀','q₁','q₂','q₃',...symbols];
  s+=seq(10,n=>txt(X(n),51,n,n===v?sun:n===j?sea:ash,17)+box(X(n)-25,61,50,40,n===v?sun:n===j?sea:wire,n===v||n===j?1:n<=j?.7:.25)+txt(X(n),88,ids[n],n===v||n===j?ink:n<=j?chalk:ash,20));
  s+=seq(10,n=>line(X(n),105,X(n),119,n===j?sea:wire,1.5)+seq(5,r=>box(X(n)-20,120+5*r,40,3.4,n===j?sea:n<=j?blue:wire,n<=j?.9:.48,1)));
  s+=txt(300,172,'10 embedding rows  ×  3,584 coordinates',chalk,20);
  s+=line(24,190,576,190)+txt(24,218,'Causal attention',chalk,20,'start')+txt(325,218,'28 queries → 4 KV heads',chalk,20,'start');
  s+=seq(10,r=>seq(10,k=>box(27+19*k,235+19*r,16.5,16.5,k>r?wire:r===j?sea:blue,k>r?.19:r===j?1:.31,2)));
  s+=arr(262,243+19*j,221,243+19*j,sea,2.5)+txt(121,449,`${j+1} visible positions`,sea,18);
  s+=seq(28,n=>{
    let x=321+n*9.25,group=Math.floor(n/7);
    return line(x,269,349+65*group,318,n===h?sun:group===g?blue:wire,n===h?2.8:1)+box(x-3.6,240,7.2,29,n===h?sun:group===g?blue:wire,1,1);
  });
  s+=seq(4,k=>box(323+65*k,318,53,39,k===g?sun:wire)+txt(349+65*k,344,k,k===g?ink:chalk,20));
  s+=txt(446,392,`Q ${h} reads KV ${g}`,sun,21)+txt(446,423,'128 features per head',ash,18)+txt(446,449,'× 28 decoder blocks',ash,18);
  s+=line(24,468,576,468)+txt(24,504,`H[${j}]`,sea,22,'start')+txt(24,534,'3,584',ash,18,'start')+arr(98,510,155,510,sea);
  s+=txt(255,504,`logits[${j}]`,chalk,22)+txt(255,534,'152,064 scores',ash,18)+arr(354,510,411,510,sun)+txt(500,504,`log p(${symbols[i]})`,sun,22)+txt(500,534,fmt(Math.log(probs[i])),sun,19);
  scene(el,550,s);
  trace(el,[`j = 4 + ${i} - 1             # row ${j}`,`vec = decoder(ids)[0, j]  # [3584]`,`z = W_out @ vec           # [152064]`,`lp = z.log_softmax(-1)[ids[0, ${v}]]`],[0,3]);
  put(el,`<strong>Predict ${symbols[i]} from row ${j}.</strong> ${i===0?'The final prompt row makes the first prediction.':`The model can see the prompt and ${i} answer symbol${i===1?'':'s'}.`} Head ${h} shares KV head ${g} with the other queries in ${g*7}–${g*7+6}. The displayed log-probability is from Figure 1’s correct candidate.`);
 }
 sym.oninput=head.oninput=render;render();
}
tensor();
function gradient(){
 const el=get('gradientLab'),angle=get('angle');
 let target=0;
 function render(){
  const a=Number(angle.value)*Math.PI/180,cs=Math.cos(a),sn=Math.sin(a);
  let s='';
  for(let i=0;i<3;i++){
   let x=102+198*i,y=143,k=i===0?1:Number(target===i-1)-(i===1?.05:.5),c=i===0?blue:k>0?sea:rose;
   s+=txt(x,32,['Hidden h','Row 8','Row 10'][i],chalk,21);
   for(let n=-3;n<=3;n++)s+=line(x+n*23,y-80,x+n*23,y+80,wire,n===0?1.6:.55)+line(x-80,y+n*23,x+80,y+n*23,wire,n===0?1.6:.55);
   s+=`<circle cx="${x}" cy="${y}" r="74" fill="none" stroke="${wire}" stroke-dasharray="4 4"/>`;
   let xx=x+74*cs*k,yy=y-74*sn*k;
   if(Math.abs(k)<.15)s+=line(x,y,xx,yy,c,4)+dot(xx,yy,c,4);
   else s+=arr(x,y,xx,yy,c,3.2)+dot(x,y,c,3.5);
   s+=txt(x,253,i===0?'unit vector':(k>0?'+':'−')+Math.abs(k).toFixed(2)+' h',c,22);
  }
  scene(el,275,s);el.querySelector('output').textContent=angle.value+'°';
  put(el,`<strong>Loss = ${fmt(-Math.log(target===0?.05:.5))} nats.</strong> ${target===0?'Row 8 moves toward h. Row 10 moves against it.':'Row 10 moves toward h. Row 8 now moves slightly against it.'} The two displayed rows cover .55 probability mass. The others share the remaining .45.`);
 }
 options(el,'y',v=>{target=v;render()});angle.oninput=render;render();
}
gradient();
function cost(){
 const el=get('costLab'),m=get('tries');
 let n=58;
 function render(){
  const t=+m.value,b=1856/n,w=550/n,count=t*(b*n*(n+1)/4+n/2),calls=n*(t+1);
  let s=txt(24,27,'Expected suffix tokens',ash,19,'start')+txt(577,29,count.toLocaleString('en-US'),sun,27,'end');
  s+=line(25,184,575,184)+line(25,58,575,58,wire,1,'4 6')+txt(25,53,'18,570 per block',ash,16,'start');
  s+=seq(n,k=>{let height=126*t*((k+1)*b+1)/(20*1857);return box(25+k*w,184-height,w*.8,height,k===n-1?sun:sea,.6+.4*k/n,1)});
  s+=txt(25,213,'Block 1',ash,18,'start')+txt(575,213,'Block '+n,ash,18,'end');
  scene(el,226,s);el.querySelector('output').textContent=t;
  put(el,`<strong>${n} blocks × ${b} tokens each.</strong> ${calls} proposal calls and ${calls} scoring calls, including the initial extension in every block. ${t===0?'At zero trials, the guided extensions still run.':'Later trials cost more because a cut can reach the first token.'}`);
 }
 options(el,'n',v=>{n=v;render()});m.oninput=render;render();
}
cost();
})();
