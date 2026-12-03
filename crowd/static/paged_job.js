// Storage layout for the existing gathered-head, paged full-weight trainer.
// No numerical work: derive bounded file slots from authenticated checkpoint
// headers. The compiled trainer validates supported architecture/options too.
self.AgentOpenTrainingFiles = async (name, references) => {
  if (typeof name !== 'string' || !/^tern-(donor|mobile-qualification)-[a-f0-9-]+$/.test(name) ||
      !Array.isArray(references) || references.length > 4096) throw Error('invalid training storage inventory');
  const directory=await(await navigator.storage.getDirectory()).getDirectoryHandle(name),files=[],seen=new Set();
  for(const [path,id,offset,size] of references) {
    if (typeof path !== 'string' || !/^\/(state|data|job)\//.test(path) || /[\\\x00-\x1f]/.test(path) ||
        path.slice(1).split('/').some(x=>!x||x==='.'||x==='..') || seen.has(path) ||
        typeof id !== 'string' || !/^(file-[a-f0-9-]+|result-[a-f0-9-]+|input-[0-9]+)$/.test(id) ||
        !Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(size) || size < 0)
      throw Error('invalid training storage reference');
    seen.add(path);
    const file=await(await directory.getFileHandle(id)).getFile();
    if (offset+size > file.size) throw Error('training storage reference exceeds file');
    files.push([path,file.slice(offset,offset+size)]);
  }
  return {directory,files};
};

self.AgentPagedJob = async (files, args, job) => {
  const need = (ok, text) => {if (!ok) throw Error(text)};
  const state = args.find(x => x.startsWith('from='))?.slice(5);
  const run = args[1];
  need(args[0] === 'train' && run === '/run' && state === '/state', 'invalid paged training paths');
  need(Number.isSafeInteger(job.steps) && job.steps > 0 && Array.isArray(job.allowed_files), 'missing paged job inventory');
  const source = new Map(files), cfgFile = source.get(state+'/cfg.npy');
  const header = await AgentPackage.tensorFormat(cfgFile);
  need(header.dtype === '<i8' && header.shape.length === 1 && header.shape[0] >= 8 && header.shape[0] <= 16,
    'unsupported paged cfg');
  const bytes = await AgentBytes.small(cfgFile), view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const cfg = Array.from({length:header.shape[0]},(_,i)=>Number(view.getBigInt64(header.start+8*i,true)));
  need(cfg.every(Number.isSafeInteger) && cfg[2] > 0 && cfg[2] <= 31 && (cfg[12]||0) <= 1 && cfg[11] > 0,
    'paged donor requires gathered head and no expert matrices');
  const names = ['E'];
  for(let l=0;l<cfg[2];l++) for(const suffix of ['qkv','o','xy','C']) names.push(l+'.'+suffix);
  if(cfg[9]) names.push('proj');
  if(cfg[11]) names.push('grp');
  if(cfg[13]) for(let l=0;l<cfg[2];l++) names.push(l+'.g');
  const scratch = [];
  // Spill the compact embedding gradient while transformer layers run backward.
  // Reserve bounded slots for the worst-case vocabulary, plus its zero row;
  // only touched blocks are written. Each block preserves its exact int32 data.
  for(let start=0,block=0;start<=cfg[0];start+=256,block++)
    scratch.push([run+'/pages/E.'+block+'.grad.npy',128+Math.min(256,cfg[0]+1-start)*cfg[1]*4]);
  for(let i=1;i<names.length;i++) {
    const tensor = await AgentPackage.tensorFormat(source.get(state+'/'+names[i]+'.npy'));
    const momentum = await AgentPackage.tensorFormat(source.get(state+'/'+names[i]+'.m.npy'));
    need(tensor.dtype === '<i2' && momentum.dtype === '<i2' && tensor.shape.length === 2 &&
      JSON.stringify(tensor.shape) === JSON.stringify(momentum.shape), 'paged matrix/optimizer format mismatch');
    const count = tensor.shape.reduce((a,b)=>a*b,1);
    for(const [suffix,width] of [['.npy',2],['.m.npy',2],['.grad.npy',4]])
      scratch.push([run+'/pages/'+i+suffix,128+count*width]);
  }
  const out = run+'/step_'+String(job.steps).padStart(5,'0'), outputs = [];
  // Also map immutable flat checkpoint files, so a copied tokenizer or layout
  // never becomes a second complete in-memory file. Extra small run logs are
  // collected separately under a strict metadata budget.
  for(const [path,file] of files) if(path.startsWith(state+'/') && !path.slice(state.length+1).includes('/')) {
    const name=path.slice(state.length+1);
    if(name.endsWith('.npy') || name === 'tokenizer.json') outputs.push([out+'/'+name,AgentBytes.size(file)+1024]);
  }
  const mapped = new Set(outputs.map(([p])=>p.slice(out.length+1)));
  need(job.allowed_files.every(n=>mapped.has(n)), 'unmapped allowed output');
  need(outputs.concat(scratch).every(([,n])=>Number.isSafeInteger(n)&&n>0&&n<=1073741824), 'invalid paged slot size');
  return {outputs,scratch,out};
};
