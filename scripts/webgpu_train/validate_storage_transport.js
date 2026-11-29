// Full-size transport qualification without training. Import an existing
// coordinator bundle, stream an exact update delta, reconstruct and hash it.
// node validate_storage_transport.js PACKAGE BUNDLE UPDATE OUTPUT_DIRECTORY
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const A=require('../../crowd/static/agent_package.js'),B=require('../../crowd/static/byte_sources.js');
const T=require('../../crowd/static/storage_transport.js');
(async()=>{
  const [root,bundle,updated,dest]=process.argv.slice(2).map(p=>path.resolve(p));
  fs.mkdirSync(dest); // never reuse another run's files
  const manifest=JSON.parse(fs.readFileSync(path.join(root,'agent-package.json'),'utf8'));
  let peakRSS=process.memoryUsage().rss,largestRead=0,largestWrite=0;
  const timer=setInterval(()=>{peakRSS=Math.max(peakRSS,process.memoryUsage().rss)},20),start=performance.now();
  async function file(p){
    const b=await fs.openAsBlob(p),slice=b.slice.bind(b);
    b.arrayBuffer=()=>{throw Error('whole-file read prohibited: '+p)};
    b.slice=(a,z)=>{largestRead=Math.max(largestRead,z-a);return slice(a,z)};return b;
  }
  async function write(relative,chunks){
    const p=path.join(dest,relative);await fs.promises.mkdir(path.dirname(p),{recursive:true});
    const handle=await fs.promises.open(p,'wx');let position=0;
    try{for await(const b of chunks){largestWrite=Math.max(largestWrite,b.length);let offset=0;
      while(offset<b.length){const r=await handle.write(b,offset,b.length-offset,position);
        assert.ok(r.bytesWritten);position+=r.bytesWritten;offset+=r.bytesWritten;}}}
    finally{await handle.close()}
    return file(p);
  }
  try{
    const state=await T.importState((await file(bundle)).stream(),null,(n,chunks)=>write('state/'+n,chunks));
    const imported=state.size;
    for(const n of A.trainingFiles(manifest))if(!state.has(n))state.set(n,await file(path.join(root,n)));
    await A.checkPackage(manifest,state,manifest.package_id,{forTraining:true});
    const allowed=Object.keys(manifest.files).filter(n=>manifest.files[n].role!=='protected').sort(),update=new Map();
    for(const n of allowed)update.set(n,await file(path.join(updated,n)));
    const expected=await A.validateUpdate({allowed_files:allowed},state,update);
    async function* delta(){for(const [n,b] of update)yield* T.delta(n,b,state.get(n))}
    const compressed=await write('update.gz',T.chunksOf(T.readable(delta()).pipeThrough(new CompressionStream('gzip'))));
    const restored=await T.importState(compressed.stream(),state,(n,chunks)=>write('restored/'+n,chunks));
    const actual=await A.validateUpdate({allowed_files:allowed},state,restored);assert.deepEqual(actual,expected);
    peakRSS=Math.max(peakRSS,process.memoryUsage().rss);
    console.log(JSON.stringify({ok:true,packageId:manifest.package_id,importedFiles:imported,
      trainingFiles:state.size,trainingBytes:[...state.values()].reduce((n,b)=>n+b.size,0),
      updateFiles:allowed.length,updateSha256:actual.updateSha256,compressedBytes:compressed.size,
      largestRead,largestWrite,peakRSS,seconds:(performance.now()-start)/1000,
      scope:'Full M5c stored transport, Node; no browser training or promotion'},null,2));
  }finally{clearInterval(timer)}
})().catch(e=>{console.error(e.stack);process.exitCode=1});
