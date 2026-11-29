importScripts('/opfs.js','/downloads.js');
onmessage=async event=>{
 const say=text=>postMessage({type:'line',text});
 const resume=event.data.resume;
 const name=typeof resume==='string'&&/^tern-mobile-qualification-[a-z0-9-]+$/.test(resume)?resume:'tern-mobile-qualification-'+crypto.randomUUID();
 let root,dir,trainer,wasmMemoryBytes;const opened=[],lines=[],outputNames=[];
 let result={ok:false},lastPhase;
 // Persist a receipt before each large allocation stage. If the browser process
 // disappears, an ordinary catch/onerror handler cannot report the failure.
 let lastCheckpointReceipt=0,checkpointStarted=false;
 const phase=async(stage,text,detail={})=>{
  lastPhase={stage,text,time:new Date().toISOString(),wasmMemoryBytes,...detail};
  postMessage({type:'phase',...lastPhase});
  if(!event.data.diagnostics)return;
  if(stage==='checkpoint'){if(Date.now()-lastCheckpointReceipt<1000)return;lastCheckpointReceipt=Date.now()}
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
   if(entry.startsWith('output-')||entry.startsWith('result-'))await dir.removeEntry(entry);
   else if(entry.startsWith('input-')&&handle.kind==='file')retainedBytes+=(await handle.getFile()).size;
  }
  const storage=await navigator.storage.estimate();
  if(manifest.inputBytes && storage.quota-storage.usage < manifest.inputBytes*2.2+(manifest.scratchBytes||0)-Math.min(retainedBytes,manifest.inputBytes))
   throw Error('Not enough browser storage for the checkpoint and its saved update.');
  if(event.data.trace)say('Browser storage estimate: '+JSON.stringify(storage));
  await phase('downloading','Downloading checkpoint files to browser storage.');
  const stored=new Map();
  let downloaded=0,reused=0,lastProgress=0,transferBytes=0,lastDownloadReceipt=Date.now();
  const downloadStarted=Date.now();
  // Each 4 MiB chunk is hashed before use; completed chunks survive interruption.
  for(const [path,url] of manifest.files){
   const f=await dir.getFileHandle('input-'+stored.size,{create:true});
   const file=await downloadCheckpointFile(f,url,manifest.fileInfo?.[path],{compression:manifest.chunkCompression,notify:say,progress:(n,cached,detail)=>{
    downloaded+=n;if(cached)reused+=n;transferBytes+=detail?.transferBytes||0;
    const progress={type:'download-progress',verifiedBytes:downloaded,totalBytes:manifest.inputBytes,reusedBytes:reused,transferBytes};
    postMessage(progress);
    if(Date.now()-lastDownloadReceipt>=5000||downloaded===manifest.inputBytes){
     lastDownloadReceipt=Date.now();
     void phase('downloading','Verified '+Math.round(downloaded/1048576)+' MiB of '+Math.round(manifest.inputBytes/1048576)+' MiB ('+Math.round(reused/1048576)+' MiB reused).',{download:progress});
    }
    if(downloaded-lastProgress>=32*1048576||downloaded===manifest.inputBytes){
     say('Verified '+Math.round(downloaded/1048576)+' MiB of '+Math.round(manifest.inputBytes/1048576)+' MiB ('+Math.round(reused/1048576)+' MiB reused).');lastProgress=downloaded;
    }
   }});
   stored.set(path,file);
  }
  const downloadStats={verifiedBytes:downloaded,reusedBytes:reused,transferBytes,seconds:(Date.now()-downloadStarted)/1000};
  say('Checkpoint staged in browser storage ('+stored.size+' files).');
  if(event.data.trace)say('Browser storage after staging: '+JSON.stringify(await navigator.storage.estimate()));
  await phase('wasm-init','Download complete. Initializing the WebAssembly trainer.');
  // The training worker owns the WASM heap and GPU. It closes its OPFS
  // backing handle before returning file slices; terminate it BEFORE hashing.
  // Verification therefore cannot overlap the model's peak memory residency.
  const wgsl=await(await fetch('/hit.wgsl')).text();
  await phase('trainer','Running the full model in the paged training worker.');
  const resultRun=await new Promise((resolve,reject)=>{
   trainer=new Worker('/static/llm_trainer.js');
   trainer.onmessage=e=>{
    const m=e.data;
    if(m.type==='line'){lines.push(m.text);say(m.text);void phase('trainer',m.text);return}
    if(m.type==='memory'){
     if(m.wasmMemoryBytes)wasmMemoryBytes=m.wasmMemoryBytes;
     if(m.stage==='checkpoint'){
      checkpointStarted=true;
      void phase('checkpoint','Saving checkpoint: '+m.file.split('/').pop());
     } else if(m.matmuls&&!checkpointStarted)void phase('trainer','Completed '+m.matmuls+' GPU matrix multiplications.');
     return;
    }
    trainer.terminate();trainer=null;resolve(m);
   };
   trainer.onerror=e=>{trainer.terminate();trainer=null;reject(Error('Training worker failed: '+e.message))};
   const fileRefs=[...stored].map(([path,file],index)=>[path,'input-'+index,0,file.size]);
   trainer.postMessage({env:manifest.env,wgsl,fileRefs,args:manifest.args,probe:false,
    storage:true,directoryName:name,job:{steps:manifest.steps,allowed_files:Object.keys(manifest.ref)}});
  });
  if(resultRun.code!==0)throw Error('Trainer exited with '+resultRun.code+': '+resultRun.lines.slice(-5).join(' | '));
  await phase('assembling','Trainer released. Assembling checkpoint file copies.');
  await TernFinishCheckpoint(dir,resultRun);
  const outputName=resultRun.backing;outputNames.push(outputName);
  const outputFile=await dir.getFileHandle(outputName);
  const outputHandle=await outputFile.createSyncAccessHandle();opened.push(outputHandle);
  const outputs=new Map(resultRun.records.filter(([p])=>p.startsWith(manifest.out+'/'))
    .map(([p,offset,size])=>[p.slice(manifest.out.length+1),{offset,size}]));
  await phase('verifying','Trainer released. Comparing saved checkpoint files.');
  let same=0;const different=[],verifyBuffer=new Uint8Array(4*1048576);
  for(const path of Object.keys(manifest.ref)){
   const item=outputs.get(path);
   const source=item&&{getSize:()=>item.size,read:(bytes,{at})=>outputHandle.read(bytes,{at:item.offset+at})};
   const matches=source&&await TernVerifyStorage(source,manifest.refInfo?.[path],verifyBuffer);
   if(matches)same++;else different.push(path);
  }
  outputHandle.close();opened.length=0;
  const trainingLaunches=resultRun.stats?.launches||0,trainingMatmuls=resultRun.stats?.matmuls||0;
  result={ok:different.length===0&&(trainingLaunches>0||trainingMatmuls>0),code:resultRun.code,secs:resultRun.ms/1000,
   trainingLaunches,trainingMatmuls,subgroups:resultRun.gpu.subgroups,
   parity:{same,total:Object.keys(manifest.ref).length,different,method:'size-and-chunk-sha256'},
   wasmMemoryBytes,stats:resultRun.stats,download:downloadStats,trainerReleasedBeforeVerification:true,out:lines.join('\n')};
 }catch(e){result={ok:false,error:String(e),download:e.download,out:lines.join('\n'),wasmMemoryBytes};say(result.error)}
 finally{
  for(const h of opened){try{h.close()}catch(e){}}
  trainer?.terminate();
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
