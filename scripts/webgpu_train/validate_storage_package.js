// Node qualification of the browser validator against real disk-backed File
// snapshots. No trainer or network: this checks storage-backed admission only.
// node validate_storage_package.js PACKAGE [UPDATE_DIRECTORY]
const fs = require('node:fs'), path = require('node:path');
const A = require('../../crowd/static/agent_package.js');
const B = require('../../crowd/static/byte_sources.js');
(async () => {
  const root = path.resolve(process.argv[2]);
  const m = JSON.parse(fs.readFileSync(path.join(root,'agent-package.json'),'utf8'));
  const names = A.trainingFiles(m), assets = new Map();
  let peakRSS = process.memoryUsage().rss, largestRead = 0;
  const read = B.read;
  B.read = async (...args) => {largestRead=Math.max(largestRead,args[2]-args[1]);return read(...args)};
  const timer = setInterval(()=>{peakRSS=Math.max(peakRSS,process.memoryUsage().rss)},20);
  const start = performance.now();
  try {
    // Override only each file snapshot's whole-file reader: any accidental
    // materialization in the verifier fails this run instead of hiding a peak.
    async function file(p) {
      const b = await fs.openAsBlob(p), slice = b.slice.bind(b);
      b.arrayBuffer = () => {throw Error('whole-file read prohibited: '+p)};
      b.slice = (start,end) => {largestRead=Math.max(largestRead,end-start);return slice(start,end)};
      return b;
    }
    for (const n of names) assets.set(n,await file(path.join(root,n)));
    await A.checkPackage(m,assets,m.package_id,{forTraining:true});
    let update = null;
    if (process.argv[3]) {
      const allowed = Object.keys(m.files).filter(n=>m.files[n].role!=='protected').sort(), files=new Map();
      for (const n of allowed) files.set(n,await file(path.join(process.argv[3],n)));
      update = await A.validateUpdate({allowed_files:allowed},assets,files);
    }
    peakRSS=Math.max(peakRSS,process.memoryUsage().rss);
    console.log(JSON.stringify({ok:true,packageId:m.package_id,files:assets.size,
      bytes:[...assets.values()].reduce((n,b)=>n+b.size,0),update,
      seconds:(performance.now()-start)/1000,peakRSS,largestRead,
      scope:'Node disk-backed Blob validation; no browser training or donor promotion'},null,2));
  } finally {clearInterval(timer)}
})().catch(e=>{console.error(e.stack);process.exitCode=1});
