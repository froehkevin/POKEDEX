// Reconnaissance sur l'appareil : ressemblance visuelle (CLIP, ONNX) + lecture du texte (Tesseract).
// Exposé : window.DexLocal = {prepare(onProgress), recognize(canvas, D, onStep)}
(function(){
const base=new URL('.',document.baseURI).href;
let meta=null,sess=null,IMG=null,TXT=null,ocr=null,ready=null,pre=null;
const half=h=>{const s=(h&0x8000)?-1:1,e=(h>>10)&31,f=h&1023;return e===0?s*Math.pow(2,-14)*(f/1024):e===31?(f?NaN:s*Infinity):s*Math.pow(2,e-15)*(1+f/1024)};
async function f16(url){const b=new Uint16Array(await (await fetch(url)).arrayBuffer());const o=new Float32Array(b.length);for(let i=0;i<b.length;i++)o[i]=half(b[i]);return o}
function loadScript(src){return new Promise((ok,ko)=>{if(document.querySelector(`script[src="${src}"]`))return ok();const s=document.createElement('script');s.src=src;s.onload=ok;s.onerror=()=>ko(new Error('chargement '+src));document.head.appendChild(s)})}
async function fetchProgress(url,onP,label){
  const r=await fetch(url);if(!r.ok)throw new Error(url+' '+r.status);
  const tot=+r.headers.get('content-length')||0,rd=r.body.getReader(),parts=[];let got=0;
  for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);got+=value.length;onP&&onP(label+' '+(got/1048576).toFixed(1)+(tot?' / '+(tot/1048576).toFixed(1):'')+' Mo')}
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
async function prepare(onP){
  if(ready)return ready;
  ready=(async()=>{
    meta=await (await fetch(base+'models/meta.json')).json();
    pre=meta.pre;
    await loadScript(base+'vendor/ort/ort.wasm.min.js');
    ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=base+'vendor/ort/';
    const model=await fetchProgress(base+'models/'+meta.file,onP,'Modèle de reconnaissance :');
    onP&&onP('Préparation du modèle…');
    sess=await ort.InferenceSession.create(model,{executionProviders:['wasm']});
    IMG=await f16(base+'models/'+meta.img);TXT=meta.txt?await f16(base+'models/'+meta.txt):null;
    return true;
  })();
  ready.catch(()=>{ready=null});
  return ready;
}
function tensorFrom(src,mode){
  // mode 'center' : recadrage carré au centre ; 'full' : image entière avec marges blanches
  const C=meta.size,cv=document.createElement('canvas');cv.width=cv.height=C;const g=cv.getContext('2d');
  const w=src.width||src.videoWidth,h=src.height||src.videoHeight;
  g.fillStyle='#fff';g.fillRect(0,0,C,C);g.imageSmoothingQuality='high';
  if(mode==='full'){const k=C/Math.max(w,h);g.drawImage(src,(C-w*k)/2,(C-h*k)/2,w*k,h*k)}
  else{const s=Math.min(w,h)*(mode==='zoom'?0.7:1);g.drawImage(src,(w-s)/2,(h-s)/2,s,s,0,0,C,C)}
  const d=g.getImageData(0,0,C,C).data,N=C*C,x=new Float32Array(3*N),m=pre.mean,sd=pre.std;
  for(let i=0;i<N;i++)for(let c=0;c<3;c++)x[c*N+i]=(d[i*4+c]/255-m[c])/sd[c];
  return new ort.Tensor('float32',x,[1,3,C,C]);
}
async function embed(src,mode){
  const out=await sess.run({[meta.input]:tensorFrom(src,mode)});const e=out[meta.output].data;
  let n=0;for(const v of e)n+=v*v;n=Math.sqrt(n);return Float32Array.from(e,v=>v/n);
}
function sims(e,M){const D=e.length,N=M.length/D,o=new Float32Array(N);for(let j=0;j<N;j++){let s=0;const b=j*D;for(let k=0;k<D;k++)s+=e[k]*M[b+k];o[j]=s}return o}

// --- texte ---
const norm=s=>String(s||'').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g,'').replace(/[^a-z0-9]/g,'');
function lev(a,b,max){if(Math.abs(a.length-b.length)>max)return max+1;let p=Array.from({length:b.length+1},(_,i)=>i);for(let i=1;i<=a.length;i++){const c=[i];let mn=i;for(let j=1;j<=b.length;j++){c[j]=Math.min(p[j]+1,c[j-1]+1,p[j-1]+(a[i-1]===b[j-1]?0:1));mn=Math.min(mn,c[j])}if(mn>max)return max+1;p=c}return p[b.length]}
let NAMES=null;
function names(D){
  if(NAMES)return NAMES;NAMES=[];
  for(const p of D)if(p.forme_par_defaut)for(const n of new Set([p.nom_fr,p.nom_en])){const k=norm(n);if(k.length>=3)NAMES.push({k,p})}
  return NAMES;
}
async function readText(src,onStep){
  if(!ocr){
    onStep&&onStep('Préparation de la lecture du texte…');
    await loadScript(base+'vendor/tesseract/tesseract.min.js');
    ocr=await Tesseract.createWorker(['fra','eng'],1,{workerPath:base+'vendor/tesseract/worker.min.js',corePath:base+'vendor/tesseract/',langPath:base+'vendor/tesseract/lang',gzip:true});
  }
  const cv=document.createElement('canvas'),w=src.width||src.videoWidth,h=src.height||src.videoHeight,k=Math.min(1,1600/Math.max(w,h));
  cv.width=w*k;cv.height=h*k;cv.getContext('2d').drawImage(src,0,0,cv.width,cv.height);
  const r=await ocr.recognize(cv,{},{blocks:true,text:true});
  const words=[];
  for(const b of r.data.blocks||[])for(const pa of b.paragraphs||[])for(const l of pa.lines||[])for(const w of l.words||[])words.push({t:w.text,c:w.confidence,h:w.bbox.y1-w.bbox.y0});
  return {text:r.data.text||'',words};
}
function textHits(o,D){
  const L=names(D),H=new Map(),maxH=Math.max(1,...o.words.map(w=>w.h));
  const add=(p,s,why)=>{const x=H.get(p.id);if(!x||x.s<s)H.set(p.id,{p,s,why})};
  const ws=o.words.filter(w=>w.c>=40);
  for(let i=0;i<ws.length;i++){
    for(const span of [1,2]){
      const grp=ws.slice(i,i+span);if(grp.length<span)continue;
      const raw=grp.map(w=>w.t).join(' '),k=norm(raw);if(k.length<3)continue;
      const size=Math.max(...grp.map(w=>w.h))/maxH,conf=Math.min(...grp.map(w=>w.c))/100;
      for(const n of L){
        let d;
        if(k===n.k)d=0;else if(n.k.length>=5&&(d=lev(k,n.k,n.k.length>=8?2:1))<=(n.k.length>=8?2:1));else continue;
        if(n.k.length<=3&&d)continue;
        add(n.p,(1-d*0.15)*(0.5+0.5*size)*(0.6+0.4*conf),raw);
      }
    }
  }
  // numéro du Pokédex national imprimé (cartes récentes, jeux) : « N° 025 », « No. 0025 »
  const re=/\bN\s*[°ºo0]\s*\.?\s*(\d{3,4})\b/gi;let m;
  while((m=re.exec(o.text))){const n=+m[1],p=D.find(x=>x.forme_par_defaut&&x.numero_national===n);if(p)add(p,0.9,m[0].trim())}
  return [...H.values()].sort((a,b)=>b.s-a.s);
}
async function recognize(src,D,onStep){
  const byId=new Map(D.map(p=>[p.id,p]));
  const ocrP=readText(src,onStep).catch(e=>({text:'',words:[],err:e}));
  onStep&&onStep('Analyse de l\'image sur l\'appareil…');
  const N=meta.ids.length,score=new Float32Array(N);
  for(const mode of ['center','full','zoom']){
    const e=await embed(src,mode),si=sims(e,IMG),st=TXT?sims(e,TXT):null;
    for(let j=0;j<N;j++){const v=si[j]+(st?meta.wtxt*st[j]:0);score[j]=mode==='center'?v:Math.max(score[j],v)}
  }
  const order=[...score.keys()].sort((a,b)=>score[b]-score[a]).slice(0,10);
  const T=meta.temp,ex=order.map(j=>Math.exp((score[j]-score[order[0]])*T)),Z=ex.reduce((a,b)=>a+b,0);
  // regrouper les formes d'une même espèce
  const vis=[];const seen=new Set();
  order.forEach((j,i)=>{const p=byId.get(meta.ids[j]);if(!p)return;const key=p.numero_national;const pr=ex[i]/Z;const v=vis.find(x=>x.p.numero_national===key);if(v)v.prob+=pr;else vis.push({p,prob:pr,sim:score[j]})});
  onStep&&onStep('Lecture du texte de l\'image…');
  const o=await ocrP,th=textHits(o,D);
  // combinaison
  const res=[];
  if(th.length){
    const t=th[0],v=vis.find(x=>x.p.numero_national===t.p.numero_national);
    const vp=v?v.p:t.p;
    res.push({p:vp,conf:Math.min(0.99,0.75+0.25*t.s+(v?0.1:0)),how:'texte',hint:`nom lu sur l'image : « ${t.why} »`+(v?' et ressemblance visuelle':'')});
  }
  for(const v of vis){if(res.some(r=>r.p.numero_national===v.p.numero_national))continue;res.push({p:v.p,conf:v.prob*(th.length?0.5:1),how:'image',hint:'ressemblance avec l\'image officielle'})}
  return {results:res.slice(0,3),ocrText:o.text,ocrErr:o.err};
}
window.DexLocal={prepare,recognize,ready:()=>!!sess,_ocr:(src,D)=>readText(src).then(o=>({o,h:textHits(o,D).slice(0,3).map(x=>[x.p.nom_fr,+x.s.toFixed(2),x.why])}))};
})();
