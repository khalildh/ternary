importScripts('/hit.js','/opfs.js');
onmessage=async()=>{
 const say=text=>postMessage({type:'line',text});
 const name='tern-mobile-qualification-'+crypto.randomUUID();
 let root,dir,mod;const opened=[],lines=[];
 let result={ok:false};
 try {
  const manifest=await(await fetch('/manifest.json')).json();
  if(!Object.keys(manifest.ref).length)throw Error('This qualification requires --ref with native checkpoint files.');
  root=await navigator.storage.getDirectory();dir=await root.getDirectoryHandle(name,{create:true});
  say('Browser storage estimate: '+JSON.stringify(await navigator.storage.estimate()));
  const stored=new Map();
  // Stream into browser storage before instantiating the large trainer heap.
  for(const [path,url] of manifest.files){
   const f=await dir.getFileHandle('input-'+stored.size,{create:true});
   const writable=await f.createWritable();
   const response=await fetch(url);if(!response.ok)throw Error('Download '+response.status+': '+url);
   await response.body.pipeTo(writable);stored.set(path,await f.getFile());
  }
  say('Checkpoint staged in browser storage ('+stored.size+' files).');
  say('Browser storage after staging: '+JSON.stringify(await navigator.storage.estimate()));
  mod=await TernProgram({noInitialRun:true,mainScriptUrlOrBlob:'/hit.js',locateFile:p=>'/'+p,
   tern_env:manifest.env,print:x=>{lines.push(x);say(x)},printErr:x=>{lines.push(x);say(x)}});
  mod.ternWGSL=await(await fetch('/hit.wgsl')).text();
  if(!await mod.ternGPU.init())throw Error(mod.ternGPU.reason);
  mod.ternStorageTrace=(path,length,memory)=>say('Read '+path+' ('+length+' bytes; WASM '+memory+' bytes).');
  for(const [path,file] of stored)TernStorageFile(mod,path,file);
  const outputs=new Map();
  for(const path of Object.keys(manifest.ref)){
   const f=await dir.getFileHandle('output-'+outputs.size,{create:true});
   const h=await f.createSyncAccessHandle();opened.push(h);outputs.set(path,f);
   TernStorageFile(mod,manifest.out+'/'+path,h,true);
  }
  say('Starting full trainer on '+mod.ternGPU.adapterInfo+'.');
  const before=mod.ternGPU.stats.launches,started=performance.now();
  const code=await mod.callMain([...manifest.args]);
  const secs=(performance.now()-started)/1000;
  for(const h of opened){h.flush();h.close();}opened.length=0;
  let same=0;const different=[];
  for(const [path,f] of outputs){
   const bytes=await(await f.getFile()).arrayBuffer();
   const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
   if(hash===manifest.ref[path])same++;else different.push(path);
  }
  result={ok:code===0&&different.length===0&&mod.ternGPU.stats.launches>before,code,secs,
   parity:{same,total:outputs.size,different},wasmMemoryBytes:mod.ternMemoryBytes(),stats:mod.ternGPU.stats,out:lines.join('\n')};
 }catch(e){result={ok:false,error:String(e),out:lines.join('\n'),wasmMemoryBytes:mod?.ternMemoryBytes()};say(result.error)}
 finally{
  for(const h of opened){try{h.close()}catch(e){}}
  mod?.ternGPU.device?.destroy();
  if(root&&dir){try{await root.removeEntry(name,{recursive:true})}catch(e){result.cleanupError=String(e)}}
 }
 postMessage({type:'result',result});
};
