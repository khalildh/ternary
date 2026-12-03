// One job of the browser's LLM crowd worker (crowd/static/llm_worker.js starts this Web Worker for each job and ends
// it after): an instance of the trainer's web build (examples/hybrid_int_train.tern, /web/hybrid_int_train.{js,wasm})
// that gets the job's files (transferred: the round's state, the job's data), runs `hybrid_int_train ARGS` once on
// WebGPU or the CPU, and sends back the files it was given and the files it wrote under /run (transferred).
//
// A fresh instance per job, because a full-weight job of next6-l8 needs most of the 12 GB WebAssembly heap: in one
// instance that runs main again, the last job's tensors that held device copies, and the heap's fragments, are still
// there when the next job loads E (out of memory on the third job, measured). Ending the worker frees its heap and its
// GPU device at once. What it costs per job: instantiating the compiled module and a GPU self-test.
//
// Message in: {module (a compiled WebAssembly.Module), env (tern_env), wgsl (or ""), files [[path, u8]], args,
// probe (only start the GPU and report)}. Messages out: {type: "line", text} per line the trainer prints, then
// {type: "done", code, lines, files, gpu, stats}.
importScripts("/web/hybrid_int_train.js");      // TernProgram (Emscripten MODULARIZE)

function mkdirs(FS, p) {
  let cur = "";
  for (const part of p.split("/").filter(Boolean)) {
    cur += "/" + part;
    try { FS.mkdir(cur); } catch (e) { /* exists */ }
  }
}

// a file's bytes in the in-memory file system, without a copy (MEMFS keeps them in one typed array)
function view(FS, p) {
  const node = FS.lookupPath(p).node;
  if (node.contents && node.contents.subarray && typeof node.usedBytes === "number")
    return node.contents.subarray(0, node.usedBytes);
  return FS.readFile(p);
}

function walk(FS, d, out) {
  let names;
  try { names = FS.readdir(d); } catch (e) { return out; }
  for (const n of names) {
    if (n === "." || n === "..") continue;
    const p = `${d}/${n}`;
    if (FS.isDir(FS.stat(p).mode)) walk(FS, p, out); else out.push(p);
  }
  return out;
}

onmessage = async e => {
  const {module, env, wgsl, args, probe, job = {}, storage = false, directoryName, fileRefs} = e.data;
  let files=e.data.files, directory;
  const lines = [], out = {type: "done", code: 1, lines, files: [], gpu: null, stats: null};
  const say = t => { lines.push(t); postMessage({type: "line", text: t}); };
  let mod = null, written = false, backingHandle = null;
  const mappedOutputs = new Map(), copySources = new Map();
  let layout, outputEnd = 0, scratchEnd = 0;
  try {
    if (storage) {
      importScripts('/static/byte_sources.js','/static/agent_package.js','/static/storage_fs.js','/static/paged_job.js');
      if (!probe) {
        const opened=await AgentOpenTrainingFiles(directoryName,fileRefs);
        directory=opened.directory;files=opened.files;
        layout = await AgentPagedJob(files,args,job);
      }
    }
    mod = await TernProgram({
      noInitialRun: true, mainScriptUrlOrBlob: "/web/hybrid_int_train.js", locateFile: f => "/web/" + f,
      ...(module ? {instantiateWasm: (imports, done) => {
        WebAssembly.instantiate(module, imports).then(inst => done(inst, module));
        return {};
      }} : {}),
      tern_env: storage ? {...env, TERN_H2_DEFER_COPY:'1'} : env, print: say, printErr: say,
    });
    if (env.TERN_DEVICE === "gpu" || storage) {
      if (wgsl) mod.ternWGSL = wgsl;
      if (!(await mod.ternGPU.init())) throw new Error("WebGPU: " + mod.ternGPU.reason);
      out.gpu = {adapter: mod.ternGPU.adapterInfo, subgroups: mod.ternGPU.subgroupSizes};
    }
    if (probe) {
      out.code = 0;
    } else {
      if (storage) {
        mod.ternStorageWriteTrace=(path,memory)=>{
          if (!path.startsWith('/run/pages/')) postMessage({type:'memory',stage:'checkpoint',file:path,wasmMemoryBytes:memory});
        };
        for (const [path,file] of files) TernStorageFile(mod,path,file);
        for (const [path,id,offset,size] of fileRefs) copySources.set(path,{id,offset,size});
        out.backing='result-'+crypto.randomUUID();
        const f=await directory.getFileHandle(out.backing,{create:true});
        backingHandle=await f.createSyncAccessHandle();
        let offset=0;
        for (const [path,capacity] of layout.outputs) {
          const slice=TernStorageSlice(backingHandle,offset,capacity);
          mappedOutputs.set(path,{offset,slice});offset+=capacity;
          TernStorageFile(mod,path,slice,true);
        }
        outputEnd=offset;
        for (const [path,capacity] of layout.scratch) {
          const slice=TernStorageSlice(backingHandle,offset,capacity);
          TernStorageFile(mod,path,slice,true);
          copySources.set(path,{id:out.backing,offset,slice});offset+=capacity;
        }
        scratchEnd=offset;
      } else {
        for (const [p, b] of files) {
          mkdirs(mod.FS, p.slice(0, p.lastIndexOf("/")));
          mod.FS.writeFile(p, b, {canOwn: true});      // (no copy: the file system keeps b)
          written = true;
        }
      }
      const t0 = performance.now();
      // Snapshot after device initialization/self-tests, immediately before the
      // actual job. Adapter availability and startup dispatches are not learning.
      const beforeGPU = mod.ternGPU.device ? {...mod.ternGPU.stats} : null;
      const beforeMM = mod.ternGPU.calls || 0;
      const memoryTimer = setInterval(() => postMessage({type:"memory",
        launches:mod.ternGPU.stats.launches, matmuls:mod.ternGPU.calls || 0, wasmMemoryBytes:mod.ternMemoryBytes?.(),
        memory_flushes:mod.ternGPU.stats.memoryFlushes || 0,
        device_working_peak_bytes:mod.ternGPU.stats.deviceWorkingPeakBytes || 0}), 2000);
      try { out.code = (await mod.callMain(args)) || 0; }   // (JSPI: a promise)
      finally { clearInterval(memoryTimer); }
      out.ms = performance.now() - t0;
      if (mod.ternGPU.device) {
        const s = mod.ternGPU.stats;
        out.stats = {launches: s.launches - beforeGPU.launches, up: s.up - beforeGPU.up, down: s.down - beforeGPU.down,
          readback_peak_bytes: s.readbackPeakBytes || 0, readback_waves: (s.readbackWaves || 0) - (beforeGPU.readbackWaves || 0),
          memory_flushes: (s.memoryFlushes || 0) - (beforeGPU.memoryFlushes || 0), device_working_peak_bytes: s.deviceWorkingPeakBytes || 0,
          matmuls:(mod.ternGPU.calls || 0)-beforeMM,
          phase: "training", job_sha256: job.job_sha256, package_id: job.package_id};
      }
      if (storage && out.code === 0) {
        out.records=[];
        for (const [path,{offset,slice}] of mappedOutputs)
          if(slice.getSize()) out.records.push([path,offset,slice.getSize()]);
        // Resolve exact copy descriptors, but keep scratch alive until the
        // parent has released this worker and materialized the checkpoint.
        out.copies=[];
        const paths=walk(mod.FS,'/run',[]), copyMarkers=new Set();
        for (const marker of paths.filter(p=>p.endsWith('.tern-copy'))) {
          const path=marker.slice(0,-10), target=mappedOutputs.get(path);
          if (!target || target.slice.getSize() || mod.FS.stat(marker).size>4096)
            throw Error('invalid deferred checkpoint target');
          const from=mod.FS.readFile(marker,{encoding:'utf8'}), source=copySources.get(from);
          const size=source?.slice ? source.slice.getSize() : source?.size;
          if (!source || !Number.isSafeInteger(size) || size<0 || size>layout.outputs.find(([p])=>p===path)[1])
            throw Error('invalid deferred checkpoint source');
          out.copies.push({id:source.id,offset:source.offset,size,target:target.offset});
          out.records.push([path,target.offset,size]);copyMarkers.add(marker);
        }
        // Append metadata above scratch. The parent compacts it after copies.
        let metadataEnd=scratchEnd;
        out.compact={from:scratchEnd,to:outputEnd};
        let smallBytes=0;
        for (const path of paths) {
          if (mappedOutputs.has(path) || copyMarkers.has(path) || path.startsWith('/run/pages/')) continue;
          const size=mod.FS.stat(path).size;smallBytes+=size;
          if(smallBytes>16*1048576) throw Error('unmapped trainer output exceeds metadata budget');
          const bytes=view(mod.FS,path);let n=0;
          while(n<bytes.length){const wrote=backingHandle.write(bytes.subarray(n),{at:metadataEnd+n});
            if(wrote<=0)throw Error('short metadata write');n+=wrote;}
          out.records.push([path,metadataEnd,bytes.length]);metadataEnd+=bytes.length;
        }
        out.records.sort((a,b)=>a[1]-b[1]);
        backingHandle.flush();
      }
    }
  } catch (err) {
    say(String(err && err.message || err));
    out.code = out.code || 1;
  }
  finally {
    try {backingHandle?.close()} catch(err) {say('Output handle close failed: '+err);out.code=1}
    if (storage) {try {mod?.ternGPU.device?.destroy()} catch(err) {say('GPU cleanup failed: '+err);out.code=1}}
  }
  if (storage) {postMessage(out); return}
  // back: the files we were given (their bytes, as the file system holds them) and what the job wrote under /run
  const seen = new Set(), transfer = [];
  const give = (p, b) => {
    try {
      if (written) { try { b = view(mod.FS, p); } catch (err) { /* (not written: b itself) */ } }
      if (!b || (b.buffer.detached)) return;     // (lost: the caller downloads it again)
      out.files.push([p, b]);
      if (!seen.has(b.buffer)) { seen.add(b.buffer); transfer.push(b.buffer); }
    } catch (err) { /* (lost: the caller downloads it again) */ }
  };
  for (const [p, b] of files || []) give(p, b);
  if (written) for (const p of walk(mod.FS, "/run", [])) give(p);
  postMessage(out, transfer);
};
