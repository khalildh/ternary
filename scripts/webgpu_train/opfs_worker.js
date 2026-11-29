importScripts('/hit.js','/opfs.js','/downloads.js');
onmessage=async event=>{
 const say=text=>postMessage({type:'line',text});
 const resume=event.data.resume;
 const name=typeof resume==='string'&&/^tern-mobile-qualification-[a-z0-9-]+$/.test(resume)?resume:'tern-mobile-qualification-'+crypto.randomUUID();
 let root,dir,mod;const opened=[],lines=[],outputNames=[];
 let result={ok:false},lastPhase;
 // Persist a receipt before each large allocation stage. If the browser process
 // disappears, an ordinary catch/onerror handler cannot report the failure.
 const phase=async(stage,text)=>{
  lastPhase={stage,text,time:new Date().toISOString(),wasmMemoryBytes:mod?.ternMemoryBytes()};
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
  // An interrupted run can leave outputs; only verified input chunks are reused.
  let retainedBytes=0;
  for await(const [entry,handle] of dir.entries()){
   if(entry.startsWith('output-'))await dir.removeEntry(entry);
   else if(entry.startsWith('input-')&&handle.kind==='file')retainedBytes+=(await handle.getFile()).size;
  }
  const storage=await navigator.storage.estimate();
  if(manifest.inputBytes && storage.quota-storage.usage < manifest.inputBytes*2.2+(manifest.scratchBytes||0)-Math.min(retainedBytes,manifest.inputBytes))
   throw Error('Not enough browser storage for the checkpoint and its saved update.');
  if(event.data.trace)say('Browser storage estimate: '+JSON.stringify(storage));
  await phase('downloading','Downloading checkpoint files to browser storage.');
  const stored=new Map();
  let downloaded=0,reused=0,lastProgress=0;
  // Each 4 MiB chunk is hashed before use; completed chunks survive interruption.
  for(const [path,url] of manifest.files){
   const f=await dir.getFileHandle('input-'+stored.size,{create:true});
   const file=await downloadCheckpointFile(f,url,manifest.fileInfo?.[path],{notify:say,progress:(n,cached)=>{
    downloaded+=n;if(cached)reused+=n;
    if(downloaded-lastProgress>=32*1048576||downloaded===manifest.inputBytes){
     say('Verified '+Math.round(downloaded/1048576)+' MiB of '+Math.round(manifest.inputBytes/1048576)+' MiB ('+Math.round(reused/1048576)+' MiB reused).');lastProgress=downloaded;
    }
   }});
   stored.set(path,file);
  }
  say('Checkpoint staged in browser storage ('+stored.size+' files).');
  if(event.data.trace)say('Browser storage after staging: '+JSON.stringify(await navigator.storage.estimate()));
  await phase('wasm-init','Download complete. Initializing the WebAssembly trainer.');
  const log=x=>{
   lines.push(x);say(x);
   if(event.data.diagnostics&&lastPhase?.stage==='trainer')void phase('trainer',x);
  };
  mod=await TernProgram({noInitialRun:true,mainScriptUrlOrBlob:'/hit.js',locateFile:p=>'/'+p,
   tern_env:manifest.env,print:log,printErr:log});
  await phase('gpu-init','WebAssembly initialized. Preparing the GPU.');
  mod.ternWGSL=await(await fetch('/hit.wgsl')).text();
  if(!await mod.ternGPU.init())throw Error(mod.ternGPU.reason);
  if(event.data.trace)mod.ternStorageTrace=(path,length,memory)=>say('Read '+path+' ('+length+' bytes; WASM '+memory+' bytes).');
  await phase('storage-mapping','GPU ready. Mapping model and checkpoint files.');
  for(const [path,file] of stored)TernStorageFile(mod,path,file);
  const outputs=new Map(),outputName='output-store.bin';outputNames.push(outputName);
  const outputFile=await dir.getFileHandle(outputName,{create:true});
  const outputHandle=await outputFile.createSyncAccessHandle();opened.push(outputHandle);outputHandle.truncate(0);
  let outputOffset=0;
  for(const path of Object.keys(manifest.ref)){
   const capacity=manifest.refSizes?.[path];
   if(!Number.isSafeInteger(capacity)||capacity<0)throw Error('Missing reference output size: '+path);
   const slice=TernStorageSlice(outputHandle,outputOffset,capacity);
   outputs.set(path,{offset:outputOffset,slice});outputOffset+=capacity;
   TernStorageFile(mod,manifest.out+'/'+path,slice,true);
  }
  // Scratch shares the single output handle, but occupies disjoint bounded
  // ranges. Reads/writes use the same 1 MiB staging buffer; no spill is MEMFS.
  for(const [path,capacity] of manifest.scratch||[]){
   if(!/^\/run\/pages\/[0-9]+(?:\.m|\.grad)?\.npy$/.test(path)||!Number.isSafeInteger(capacity)||capacity<0)
    throw Error('Invalid paged training scratch slot');
   const slice=TernStorageSlice(outputHandle,outputOffset,capacity);outputOffset+=capacity;
   TernStorageFile(mod,path,slice,true);
  }
  say('Starting full trainer on '+mod.ternGPU.adapterInfo+'.');
  await phase('trainer','Loading model tensors, then running training and validation.');
  const before=mod.ternGPU.stats.launches,beforeMM=mod.ternGPU.calls,started=performance.now();
  if(event.data.diagnostics){
   const mm=mod.ternGPU.mm;
   mod.ternGPU.mm=async(...args)=>{
    const next=mod.ternGPU.calls-beforeMM+1;
    if(next>=60&&next<=84)await phase('trainer','Starting GPU product '+next+' (batch,M,N,K4,limbs: '+args.slice(2,8).map(Number).join(',')+').');
    if(event.data.trace)say('GPU product '+(mod.ternGPU.calls-beforeMM+1)+' shape '+args.slice(2,8).map(Number).join(','));
    const value=await mm(...args),done=mod.ternGPU.calls-beforeMM;
    if(value===1&&(done%16===0||(done>=60&&done<=84)))await phase('trainer','Completed '+done+' GPU matrix multiplications.');
    return value;
   };
  }
  const code=await mod.callMain([...manifest.args]);
  const secs=(performance.now()-started)/1000;
  outputHandle.flush();
  mod.ternGPU.device.destroy();
  await phase('verifying','Trainer returned. Comparing saved checkpoint files.');
  let same=0;const different=[];
  const verifyBuffer=new Uint8Array(4*1048576);
  for(const [path,{slice}] of outputs){
   const matches=await TernVerifyStorage(slice,manifest.refInfo?.[path],verifyBuffer);
   if(matches)same++;else different.push(path);
  }
  outputHandle.close();opened.length=0;
  const trainingLaunches=mod.ternGPU.stats.launches-before,trainingMatmuls=mod.ternGPU.calls-beforeMM;
  result={ok:code===0&&different.length===0&&(trainingLaunches>0||trainingMatmuls>0),code,secs,
   trainingLaunches,trainingMatmuls,subgroups:mod.ternGPU.subgroupSizes,maxBinding:mod.ternGPU.maxBinding,
   matmulDevicePeakBytes:mod.ternGPU.matmulDevicePeakBytes,
   parity:{same,total:outputs.size,different,method:'size-and-chunk-sha256'},wasmMemoryBytes:mod.ternMemoryBytes(),stats:mod.ternGPU.stats,out:lines.join('\n')};
 }catch(e){result={ok:false,error:String(e),download:e.download,out:lines.join('\n'),wasmMemoryBytes:mod?.ternMemoryBytes()};say(result.error)}
 finally{
  for(const h of opened){try{h.close()}catch(e){}}
  mod?.ternGPU.device?.destroy();
  if(root&&dir){
   if(result.ok){try{await root.removeEntry(name,{recursive:true})}catch(e){result.cleanupError=String(e)}}
   else{
    result.retainedInputs=true;
    for(const outputName of outputNames){try{await dir.removeEntry(outputName)}catch(e){result.cleanupError=String(e)}}
   }
  }
 }
 postMessage({type:'result',result:{...result,run:name,lastPhase}});
};
