// Worker-local virtual paths backed by immutable OPFS files. Replacing a path
// writes a fresh physical file: previous-round snapshots remain readable until
// the caller commits the new state and calls collect(). Never removes another
// worker's directory or the separate mobile qualification download cache.
self.AgentOPFS = {
  // Also callable from the page. Only donor-owned, unlocked directories are
  // eligible; qualification caches and unrelated site files are left alone.
  async savedRuns(remove = false) {
    if (!navigator.storage?.getDirectory || !navigator.locks)
      throw Error('Saved-file cleanup requires browser storage and Web Locks');
    const root = await navigator.storage.getDirectory();
    const result = {runs:0, bytes:0, active:0, entries:[]};
    const size = async directory => {
      const info = {bytes:0, files:0, lastModified:0};
      for await (const handle of directory.values()) {
        const file = handle.kind === 'directory' ? await size(handle) : await handle.getFile();
        info.bytes += handle.kind === 'directory' ? file.bytes : file.size;
        info.files += handle.kind === 'directory' ? file.files : 1;
        info.lastModified = Math.max(info.lastModified, file.lastModified);
      }
      return info;
    };
    for await (const [name, directory] of root.entries()) {
      if (directory.kind !== 'directory' || !/^tern-donor-[a-f0-9-]+$/.test(name)) continue;
      await navigator.locks.request(name, {ifAvailable:true}, async lock => {
        if (!lock) {result.active++; result.entries.push({name, active:true}); return}
        try {
          const info = await size(directory);
          if (remove) await root.removeEntry(name, {recursive:true});
          result.runs++; result.bytes += info.bytes;
          result.entries.push({name, active:false, ...info});
        } catch (error) {if (error.name !== 'NotFoundError') throw error}
      });
    }
    return result;
  },
  async create() {
    const root = await navigator.storage.getDirectory();
    if (!navigator.locks) throw Error('Browser storage requires Web Locks');
    // A closed/reloaded tab cannot run finally. Reclaim only donor directories
    // whose owning worker no longer holds its origin-scoped lock.
    for await (const [old,handle] of root.entries()) if (handle.kind === 'directory' && /^tern-donor-[a-f0-9-]+$/.test(old))
      await navigator.locks.request(old,{ifAvailable:true},async lock=>{
        if (lock) try {await root.removeEntry(old,{recursive:true})}
        catch (error) {if (error.name !== 'NotFoundError') throw error}
      });
    const name = 'tern-donor-' + crypto.randomUUID();
    let unlock, ready, failed;
    const held=new Promise(resolve=>{unlock=resolve}), acquired=new Promise((resolve,reject)=>{ready=resolve;failed=reject});
    const lease=navigator.locks.request(name,()=>{ready();return held});lease.catch(failed);
    await acquired;
    let directory;
    try {directory=await root.getDirectoryHandle(name,{create:true})} catch(e) {unlock();await lease;throw e}
    const files = new Map(), physical = new Set();
    const under = (p,d) => p === d || p.startsWith(d + '/');
    const valid = p => typeof p === 'string' && p.startsWith('/') &&
      p.slice(1).split('/').every(x => x && x !== '.' && x !== '..') && !/[\\\x00-\x1f]/.test(p);
    const check = p => {if (!valid(p)) throw Error('invalid virtual storage path')};
    const store = {
      storage:true, directory, directoryName:name,
      async writeChunks(path, chunks) {
        check(path);
        const id = 'file-' + crypto.randomUUID();
        const f = await directory.getFileHandle(id, {create:true});
        let h, offset = 0;
        try {
          h = await f.createSyncAccessHandle();
          for await (const chunk of chunks) {
            if (!(chunk instanceof Uint8Array) || chunk.length > AgentBytes.CHUNK_BYTES)
              throw Error('storage write exceeds chunk budget');
            for (let n = 0; n < chunk.length;) {
              const written = h.write(chunk.subarray(n), {at:offset+n});
              if (written <= 0) throw Error('short storage write');
              n += written;
            }
            offset += chunk.length;
          }
          h.flush(); h.close(); h = null;
          const file = await f.getFile();
          if (file.size !== offset) throw Error('stored file size mismatch');
          physical.add(id); files.set(path, {id,file,offset:0,size:file.size});
          return file;
        } catch (e) {
          h?.close(); await directory.removeEntry(id); throw e;
        }
      },
      async writeFile(path, bytes) {return store.writeChunks(path, AgentBytes.chunks(bytes))},
      async readFile(path) {
        check(path); const entry=files.get(path);
        if (!entry) throw Error('no file ' + path);
        return entry.file;
      },
      async mkdir(path) {check(path)},
      async listDir(path) {
        check(path);
        return [...files.keys()].filter(p => under(p,path) && !p.slice(path.length+1).includes('/'))
          .map(p => p.slice(path.length+1));
      },
      async rmrf(path) {check(path); for (const p of files.keys()) if (under(p,path)) files.delete(p)},
      entries() {return [...files].map(([p,e]) => [p,e.file])},
      references() {return [...files].map(([p,e]) => [p,e.id,e.offset,e.size])},
      // A trainer writes one backing file, closes its handle, then returns a
      // disjoint inventory of slices. No output checkpoint passes through JS RAM.
      async adopt(id, records) {
        if (!/^result-[a-f0-9-]+$/.test(id)) throw Error('invalid result backing file');
        const file = await (await directory.getFileHandle(id)).getFile();
        const next = [], seen = new Set(); let end = 0;
        for (const [path,offset,size] of records) {
          check(path);
          if (!under(path,'/run') || seen.has(path) || !Number.isSafeInteger(offset) ||
              !Number.isSafeInteger(size) || offset < end || size < 0 || offset+size > file.size)
            throw Error('invalid result slice');
          seen.add(path); end=offset+size;
          next.push([path,{id,file:file.slice(offset,end),offset,size}]);
        }
        physical.add(id); for (const [path,entry] of next) files.set(path,entry);
      },
      async collect() {
        const live = new Set([...files.values()].map(e => e.id));
        for (const id of physical) if (!live.has(id)) {await directory.removeEntry(id); physical.delete(id)}
      },
      async close() {
        files.clear(); physical.clear();
        try {await root.removeEntry(name,{recursive:true})} finally {unlock();await lease}
      },
    };
    return store;
  },
};
