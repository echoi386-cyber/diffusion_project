{
const $=id=>document.getElementById(id);
// Noise schedule from section 5 of the manuscript
const V=1024/24, f=t=>Math.cos((t+.008)/1.008*Math.PI/2)**2;
const ab=t=>f(t)/f(0);
const noise=(t,s)=>{const a=ab(t),b=9*(1-a),d=.85*b*a;return{c:b+s*d,t:b,r:b-s*d}};
const rho2=(t,s)=>{const a=ab(t);return a*V/(a*V+noise(t,s).c)};
// Fixed random draws, so only the noise level moves the points
let seed=7;
const u=()=>{seed=seed+0x6D2B79F5|0;let x=Math.imul(seed^seed>>>15,1|seed);x=x+Math.imul(x^x>>>7,61|x)^x;return((x^x>>>14)>>>0)/4294967296};
const g=()=>Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());
const q=c=>(c*c-1)/Math.SQRT2;
const pts=Array.from({length:1100},()=>({c:g(),z:g(),o:g()}));
let scrambled=false;

function draw(i,t){
  const s=i?1:-1,r2=rho2(t,s),r=Math.sqrt(r2),n=Math.sqrt(1-r2),cv=$('c'+i),w=cv.clientWidth,h=cv.clientHeight,k=devicePixelRatio||1;
  cv.width=w*k;cv.height=h*k;
  const x=cv.getContext('2d');x.scale(k,k);
  const X=v=>w/2+v*w/6.4,Y=v=>h-30-(v+.9)*(h-44)/5;
  x.fillStyle='rgba(91,101,112,.42)';
  for(const p of pts){const py=Y(q(scrambled?p.o:p.c));if(py<0)continue;x.beginPath();x.arc(X(r*p.c+n*p.z),py,w<300?1.5:2.1,0,7);x.fill()}
  x.strokeStyle=i?'#c05a12':'#1a63b3';x.lineWidth=2.5;x.lineJoin='round';x.beginPath();
  for(let v=-3.2;v<=3.2;v+=.05)x.lineTo(X(v),Y(scrambled?0:r2*q(v)));
  x.stroke();
  x.font='400 14px "Hanken Grotesk",system-ui,sans-serif';
  x.fillStyle='#5b6570';x.textAlign='center';x.fillText('noisy context',w/2,h-7);
  x.fillStyle='#fff';x.fillRect(w/2-56,2,112,44);
  x.fillStyle='#5b6570';x.fillText('hidden target ↑',w/2,19);
  x.fillStyle=i?'#c05a12':'#1a63b3';x.fillText('best guess',w/2,39);
  const e=scrambled?1:1-r2*r2;$('e'+i).textContent=e.toFixed(2);return e;
}
function render(){
  const t=+$('t').value;$('to').textContent=t.toFixed(2);
  const a=draw(0,t),b=draw(1,t),d=b-a;
  $('say').textContent=scrambled
    ?'The pairs are shuffled, so the context says nothing about the target. The best guess is flat, and noise in the context no longer matters.'
    :d<.03?'At this time the two schedules are almost the same, so the errors match. Move toward the middle.'
    :`The target's own noise is the same in both schedules. Noisier context alone raises the error by ${d.toFixed(2)}, where 1 means knowing nothing.`;
}
const pick=v=>{scrambled=v;$('real').setAttribute('aria-pressed',!v);$('scr').setAttribute('aria-pressed',v);render()};
$('t').addEventListener('input',render);
$('real').addEventListener('click',()=>pick(false));
$('scr').addEventListener('click',()=>pick(true));

const bar=(l,v,max,c,d)=>`<div class="bar"><span>${l}</span><i style="width:${Math.max(.6,v/max*100)}%;--c:var(--${c})"></i><span>${v.toFixed(d)}</span></div>`;
$('budget').innerHTML=[['Preserve',-1],['Destroy',1]].map(([name,s])=>{const n=noise(.5,s);
  return`<div><h3>${name}</h3>${bar('Context',n.c,7,s>0?'warm':'link',1)}${bar('Target',n.t,7,'soft',1)}${bar('Reservoir',n.r,7,s>0?'link':'warm',1)}</div>`}).join('');
$('syn').innerHTML=bar('Real pairs',.02659,.02659,'link',4)+bar('Scrambled',.00055,.02659,'link',4);

const rows=[['CNN',[.04638,.03391,.03024,.02931,.046],.03717,.02672,.04761],['U-Net',[.0495,.03362,.0344],.03917,.01694,.0614],['Linear',[],.0092]];
function dots(){
  const s=$('dots'),w=s.clientWidth,x=v=>70+v/.065*(w-84);
  s.innerHTML=[0,.02,.04,.06].map(v=>`<line x1="${x(v)}" x2="${x(v)}" y1="6" y2="196" stroke="var(--line)"/><text x="${x(v)}" y="218" text-anchor="middle">${v}</text>`).join('')
  +rows.map(([n,p,m,a,b],i)=>{const y=40+i*62;return`<text x="0" y="${y+5}">${n}</text>`
    +(a?`<line x1="${x(a)}" x2="${x(b)}" y1="${y}" y2="${y}" stroke="var(--link)" stroke-width="3"/>`:'')
    +p.map(v=>`<circle cx="${x(v)}" cy="${y}" r="6" fill="var(--link)" fill-opacity=".55"/>`).join('')
    +`<rect x="${x(m)-3}" y="${y-13}" width="6" height="26" fill="var(--warm)"/><text x="${x(m)}" y="${y-19}" text-anchor="middle">${m.toFixed(3)}</text>`}).join('');
}
const ro=new ResizeObserver(()=>{render();dots()});ro.observe($('c0'));ro.observe($('dots'));
render();dots();
document.fonts?.ready.then(render);
}
