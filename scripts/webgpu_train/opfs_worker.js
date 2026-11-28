importScripts('/hit.js','/opfs.js');
onmessage=async event=>{
 const say=text=>postMessage({type:'line',text});
 const name='tern-mobile-qualification-'+crypto.randomUUID();
 let root,dir,mod;const opened=[],lines=[];
 let result={ok:false},lastPhase;
 // Persist a receipt before each large allocation stage. If the browser process
 // disappears, an ordinary catch/onerror handler cannot report the failure.
 const phase=async(stage,text)=>{
  lastPhase={stage,text,time:new Date().toISOString()};
  postMessage({type:'phase',...lastPhase});
  if(!event.data.diagnostics)return;
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),3000);
  try{
   const response=await fetch('/report',{method:'POST',headers:{'Content-Type':'application/json'},
    signal:controller.signal,body:JSON.stringify({kind:'progress',run:name,userAgent:navigator.userAgent,...lastPhase})});
   if(!response.ok)say('Progress receipt was not accepted ('+response.status+').');
  }catch(e){say('Could not send progress receipt: '+e)}finally{clearTimeout(timeout)}
 };
 try {
  const manifest=await(await fetch('/manifest.json')).json();
  if(!Object.keys(manifest.ref).length)throw Error('This qualification requires --ref with native checkpoint files.');
  root=await navigator.storage.getDirectory();dir=await root.getDirectoryHandle(name,{create:true});
  postMessage({type:'directory',name});
  const storage=await navigator.storage.estimate();
  if(manifest.inputBytes && storage.quota-storage.usage < manifest.inputBytes*2.2)
   throw Error('Not enough browser storage for the checkpoint and its saved update.');
  if(event.data.trace)say('Browser storage estimate: '+JSON.stringify(storage));
  await phase('downloading','Downloading checkpoint files to browser storage.');
  const stored=new Map();
  let downloaded=0,lastProgress=0;
  // Stream into browser storage before instantiating the large trainer heap.
  for(const [path,url] of manifest.files){
   const f=await dir.getFileHandle('input-'+stored.size,{create:true});
   const writable=await f.createWritable();
   const response=await fetch(url);if(!response.ok)throw Error('Download '+response.status+': '+url);
   await response.body.pipeThrough(new TransformStream({transform(chunk,controller){
    downloaded+=chunk.byteLength;
    if(downloaded-lastProgress>32*1048576){say('Downloaded '+Math.round(downloaded/1048576)+' MiB of '+Math.round(manifest.inputBytes/1048576)+' MiB.');lastProgress=downloaded;}
    controller.enqueue(chunk);
   }})).pipeTo(writable);stored.set(path,await f.getFile());
  }
  say('Checkpoint staged in browser storage ('+stored.size+' files).');
  if(event.data.trace)say('Browser storage after staging: '+JSON.stringify(await navigator.storage.estimate()));
  await phase('wasm-init','Download complete. Initializing the WebAssembly trainer.');
  mod=await TernProgram({noInitialRun:true,mainScriptUrlOrBlob:'/hit.js',locateFile:p=>'/'+p,
   tern_env:manifest.env,print:x=>{lines.push(x);say(x)},printErr:x=>{lines.push(x);say(x)}});
  await phase('gpu-init','WebAssembly initialized. Preparing the GPU.');
  mod.ternWGSL=await(await fetch('/hit.wgsl')).text();
  if(!await mod.ternGPU.init())throw Error(mod.ternGPU.reason);
  if(event.data.trace)mod.ternStorageTrace=(path,length,memory)=>say('Read '+path+' ('+length+' bytes; WASM '+memory+' bytes).');
  await phase('storage-mapping','GPU ready. Mapping model and checkpoint files.');
  for(const [path,file] of stored)TernStorageFile(mod,path,file);
  const outputs=new Map();
  for(const path of Object.keys(manifest.ref)){
   const f=await dir.getFileHandle('output-'+outputs.size,{create:true});
   const h=await f.createSyncAccessHandle();opened.push(h);outputs.set(path,f);
   TernStorageFile(mod,manifest.out+'/'+path,h,true);
  }
  say('Starting full trainer on '+mod.ternGPU.adapterInfo+'.');
  await phase('trainer','Loading model tensors, then running training and validation.');
  const before=mod.ternGPU.stats.launches,beforeMM=mod.ternGPU.calls,started=performance.now();
  const code=await mod.callMain([...manifest.args]);
  const secs=(performance.now()-started)/1000;
  for(const h of opened){h.flush();h.close();}opened.length=0;
  await phase('verifying','Trainer returned. Comparing saved checkpoint files.');
  let same=0;const different=[];
  for(const [path,f] of outputs){
   const bytes=await(await f.getFile()).arrayBuffer();
   const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
   if(hash===manifest.ref[path])same++;else different.push(path);
  }
  const trainingLaunches=mod.ternGPU.stats.launches-before,trainingMatmuls=mod.ternGPU.calls-beforeMM;
  result={ok:code===0&&different.length===0&&(trainingLaunches>0||trainingMatmuls>0),code,secs,
   trainingLaunches,trainingMatmuls,subgroups:mod.ternGPU.subgroupSizes,maxBinding:mod.ternGPU.maxBinding,
   matmulDevicePeakBytes:mod.ternGPU.matmulDevicePeakBytes,
   parity:{same,total:outputs.size,different},wasmMemoryBytes:mod.ternMemoryBytes(),stats:mod.ternGPU.stats,out:lines.join('\n')};
 }catch(e){result={ok:false,error:String(e),out:lines.join('\n'),wasmMemoryBytes:mod?.ternMemoryBytes()};say(result.error)}
 finally{
  for(const h of opened){try{h.close()}catch(e){}}
  mod?.ternGPU.device?.destroy();
  if(root&&dir){try{await root.removeEntry(name,{recursive:true})}catch(e){result.cleanupError=String(e)}}
 }
 postMessage({type:'result',result:{...result,run:name,lastPhase}});
};
