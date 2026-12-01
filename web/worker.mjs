import * as ort from 'onnxruntime-web/webgpu';
import wasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url';
import wasmModuleUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs?url';
import {parseAFF,tensorize} from './aff.mjs';

ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths={wasm:wasmUrl,mjs:wasmModuleUrl};
let session,backend,modelBytes,manifest;

async function load(cpuOnly=false){
  if(!modelBytes){
    const response=await fetch(new URL('./models/cc-meter.onnx',import.meta.url));
    if(!response.ok)throw Error('The model is not available yet. Please try again shortly.');
    modelBytes=await response.arrayBuffer();
    const metaResponse=await fetch(new URL('./models/manifest.json',import.meta.url));
    if(!metaResponse.ok)throw Error('The model manifest could not be loaded.');
    manifest=await metaResponse.json();
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',modelBytes)),b=>b.toString(16).padStart(2,'0')).join('');
    if(digest!==manifest.sha256)throw Error('The model version is inconsistent. Refresh and try again.');
  }
  if(!cpuOnly && navigator.gpu){
    try{session=await ort.InferenceSession.create(modelBytes,{executionProviders:['webgpu','wasm']});backend='WebGPU';return;}
    catch{session=null;}
  }
  session=await ort.InferenceSession.create(modelBytes,{executionProviders:['wasm']});backend='CPU';
}

self.onmessage=async({data:{id,source,filename}})=>{
  try{
    self.postMessage({id,status:'parsing'});
    const doc=parseAFF(source);
    const count=doc.events.length+doc.events.reduce((n,e)=>n+(e.arctaps?.length||0),0)+2;
    if(count>100000)throw Error('This chart exceeds the browser demo event limit.');
    const input=tensorize(doc);
    if(!session){self.postMessage({id,status:'loading'});await load();}
    self.postMessage({id,status:'predicting'});
    const feeds={numbers:new ort.Tensor('float32',input.numbers,[1,input.n,90]),categories:new ort.Tensor('int64',input.categories,[1,input.n,4]),positions:new ort.Tensor('float32',input.positions,[1,input.n,3]),mask:new ort.Tensor('bool',input.mask,[1,input.n])};
    const start=performance.now();let result;
    try{result=await session.run(feeds);}
    catch(error){if(backend!=='WebGPU')throw error;await session.release();await load(true);result=await session.run(feeds);}
    const axes=Array.from(result.axes.data),cc=Number(result.cc.data[0]);
    for(const tensor of Object.values(result))tensor.dispose();
    for(const tensor of Object.values(feeds))tensor.dispose();
    if(!axes.every(Number.isFinite)||!Number.isFinite(cc))throw Error('The model returned an invalid prediction.');
    const recombined=axes.reduce((sum,v,i)=>sum+v*manifest.weights[i],manifest.bias);
    if(Math.abs(recombined-cc)>0.001)throw Error('The model outputs did not pass the consistency check.');
    self.postMessage({id,filename,axes,cc,backend,seconds:(performance.now()-start)/1000,skipped:doc.skipped.length});
  }catch(error){self.postMessage({id,error:error.message||'Prediction failed.'});}
};
