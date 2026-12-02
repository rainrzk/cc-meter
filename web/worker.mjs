import weights from '../weights/whitebox.json';
import {predict} from './whitebox.mjs';

self.onmessage=({data:{id,source,filename}})=>{
  try{
    self.postMessage({id,status:'predicting'});
    const start=performance.now(),{axes,cc}=predict(source,weights);
    if(!axes.every(Number.isFinite)||!Number.isFinite(cc))throw Error('The model returned an invalid prediction.');
    self.postMessage({id,filename,axes,cc,seconds:(performance.now()-start)/1000});
  }catch(error){self.postMessage({id,error:error.message||'Prediction failed.'});}
};
