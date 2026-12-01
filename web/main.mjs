import {AXES} from './aff.mjs';

const COPY={
  en:{choose:'Choose AFF',change:'Change file',axes:AXES,reading:'Reading chart\u2026',parsing:'Parsing chart\u2026',loading:'Loading model\u2026',predicting:'Predicting\u2026',file:'Choose an .aff file.',large:'This file exceeds the 20 MB limit.',readError:'Could not read this file.',workerError:'Could not start inference. Refresh and try again.',invalid:'This AFF could not be processed.'},
  zh:{choose:'\u9009\u62e9 AFF',change:'\u66f4\u6362\u6587\u4ef6',axes:['\u5e95\u529b','\u5b9a\u4f4d','\u534f\u8c03','\u8bfb\u8c31','\u8282\u594f'],reading:'\u8bfb\u53d6\u4e2d\u2026',parsing:'\u89e3\u6790\u4e2d\u2026',loading:'\u52a0\u8f7d\u6a21\u578b\u2026',predicting:'\u9884\u6d4b\u4e2d\u2026',file:'\u8bf7\u9009\u62e9 .aff \u6587\u4ef6\u3002',large:'\u6587\u4ef6\u8d85\u8fc7 20 MB\u3002',readError:'\u65e0\u6cd5\u8bfb\u53d6\u6587\u4ef6\u3002',workerError:'\u65e0\u6cd5\u542f\u52a8\u63a8\u7406\uff0c\u8bf7\u5237\u65b0\u91cd\u8bd5\u3002',invalid:'\u65e0\u6cd5\u5904\u7406\u6b64 AFF\u3002'}
};
const $=id=>document.getElementById(id);
const METADATA_COPY={
  en:{cover:'Cover +',title:'Song title',chooseCover:'Choose cover',removeCover:'Remove cover',imageError:'Choose a PNG, JPEG, WebP, GIF or AVIF image under 12 MB.',imageSize:'This image is too large to preview.'},
  zh:{cover:'\u5c01\u9762 +',title:'\u66f2\u540d',chooseCover:'\u9009\u62e9\u5c01\u9762',removeCover:'\u79fb\u9664\u5c01\u9762',imageError:'\u8bf7\u9009\u62e9 12 MB \u4ee5\u5185\u7684 PNG\u3001JPEG\u3001WebP\u3001GIF \u6216 AVIF \u56fe\u7247\u3002',imageSize:'\u56fe\u7247\u5c3a\u5bf8\u8fc7\u5927\uff0c\u65e0\u6cd5\u9884\u89c8\u3002'}
};
for(const key of Object.keys(COPY))Object.assign(COPY[key],METADATA_COPY[key]);
const worker=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'});
let request=0,lastResult=null,lastStatus=null,language=navigator.language.startsWith('zh')?'zh':'en';
let coverUrl=null,coverRequest=0;
try{const saved=localStorage.getItem('cc-meter-language');if(saved in COPY)language=saved;}catch{}

function status(key,error=false,detail=''){lastStatus=key?{key,error,detail}:null;$('status').textContent=key?(COPY[language][key] || key)+(detail?' '+detail:''):'';$('status').classList.toggle('error',error);}
function point(i,r){const angle=-Math.PI/2+i*2*Math.PI/5;return [200+r*Math.cos(angle),185+r*Math.sin(angle)];}
function polygon(r){return AXES.map((_,i)=>point(i,r).join(',')).join(' ');}
function radar(values){
  const limit=Math.max(2,Math.ceil(Math.max(...values)/2)*2),names=COPY[language].axes;
  const rings=[.25,.5,.75,1].map(f=>`<polygon points="${polygon(128*f)}" fill="none" stroke="#e4ebe8" stroke-width="1"/>`).join('');
  const lines=AXES.map((_,i)=>`<path d="M200 185L${point(i,128).join(' ')}" stroke="#e8eeeb"/>`).join('');
  const labels=names.map((name,i)=>{const [x,y]=point(i,160);return `<text x="${x}" y="${y+4}" text-anchor="middle" fill="#87958f" font-size="11">${name}</text>`;}).join('');
  const shape=values.map((v,i)=>point(i,128*v/limit));
  const dots=shape.map(([x,y])=>`<circle cx="${x}" cy="${y}" r="3" fill="#4f8c7d"/>`).join('');
  $('radar').innerHTML=`<svg viewBox="0 0 400 375" xmlns="http://www.w3.org/2000/svg">${rings}${lines}<polygon points="${shape.map(p=>p.join(',')).join(' ')}" fill="#6caa9726" stroke="#669a89" stroke-width="1.7" stroke-linejoin="round"/>${dots}${labels}</svg>`;
  $('radar').setAttribute('aria-label',names.map((a,i)=>`${a} ${values[i].toFixed(2)}`).join(', '));
}
function render(data){
  $('title').placeholder=data.filename.replace(/\.aff$/i,'') || COPY[language].title;$('cc').textContent=data.cc.toFixed(2);radar(data.axes);
  $('axes').replaceChildren(...COPY[language].axes.map((name,i)=>{const row=document.createElement('div'),term=document.createElement('dt'),value=document.createElement('dd');term.textContent=name;value.textContent=data.axes[i].toFixed(2);row.append(term,value);return row;}));
  $('result').hidden=false;$('drop').hidden=true;
}
function setLanguage(value){
  language=value;$('language').value=value;document.documentElement.lang=value==='zh'?'zh-CN':'en';
  $('choose-label').textContent=COPY[value].choose;$('change-label').textContent=COPY[value].change+' \u2197';
  $('file').setAttribute('aria-label',COPY[value].choose);
  $('cover-label').textContent=COPY[value].cover;$('cover-file').setAttribute('aria-label',COPY[value].chooseCover);
  $('remove-cover').setAttribute('aria-label',COPY[value].removeCover);$('title').setAttribute('aria-label',COPY[value].title);
  if(lastResult)render(lastResult);if(lastStatus){const s=lastStatus;status(s.key,s.error,s.detail);}
  try{localStorage.setItem('cc-meter-language',value);}catch{}
}
function removeCover(){
  coverRequest++;if(coverUrl)URL.revokeObjectURL(coverUrl);coverUrl=null;
  $('cover-preview').removeAttribute('src');$('cover-preview').hidden=true;$('cover-label').hidden=false;$('remove-cover').hidden=true;
}
async function chooseCover(file){
  if(!file)return;
  if(!['image/png','image/jpeg','image/webp','image/gif','image/avif'].includes(file.type) || file.size>12*1024*1024){status('imageError',true);return;}
  const id=++coverRequest,url=URL.createObjectURL(file),preview=new Image();preview.src=url;
  try{
    await preview.decode();if(id!==coverRequest){URL.revokeObjectURL(url);return;}
    if(preview.naturalWidth>8192 || preview.naturalHeight>8192){URL.revokeObjectURL(url);status('imageSize',true);return;}
    if(coverUrl)URL.revokeObjectURL(coverUrl);coverUrl=url;$('cover-preview').src=url;
    $('cover-preview').hidden=false;$('cover-label').hidden=true;$('remove-cover').hidden=false;status('');
  }catch{URL.revokeObjectURL(url);if(id===coverRequest)status('imageError',true);}
}
async function choose(file){
  if(!file || document.body.classList.contains('busy'))return;
  if(!file.name.toLowerCase().endsWith('.aff')){status('file',true);return;}
  if(file.size>20*1024*1024){status('large',true);return;}
  const id=++request;document.body.classList.add('busy');status('reading');
  try{const source=await file.text();worker.postMessage({id,source,filename:file.name});}
  catch{document.body.classList.remove('busy');status('readError',true);}
}
worker.onmessage=({data})=>{
  if(data.id!==request)return;
  if(data.status){status(data.status);return;}
  document.body.classList.remove('busy');
  if(data.error){status('invalid',true,data.error);return;}
  $('title').value='';removeCover();lastResult=data;render(data);status('');
};
worker.onerror=()=>{document.body.classList.remove('busy');status('workerError',true);};
$('file').addEventListener('change',e=>{choose(e.target.files[0]);e.target.value='';});
$('language').addEventListener('change',e=>setLanguage(e.target.value));
$('cover-file').addEventListener('change',e=>{chooseCover(e.target.files[0]);e.target.value='';});
$('remove-cover').addEventListener('click',removeCover);
document.addEventListener('dragover',e=>{e.preventDefault();$('drop').classList.add('dragging');});
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').classList.remove('dragging');});
document.addEventListener('drop',e=>{e.preventDefault();$('drop').classList.remove('dragging');const file=e.dataTransfer.files[0];if(lastResult && file?.type.startsWith('image/'))chooseCover(file);else choose(file);});
setLanguage(language);
