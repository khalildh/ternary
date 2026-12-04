// The LLM crowd worker's logic (docs/crowd_training.md "Training the LLM"), shared by the browser's Web Worker
// (llm_worker.js: the trainer compiled to WebAssembly, on WebGPU or the CPU, in-memory files) and the Node worker
// (crowd/llm_node_worker.js: the same WebAssembly trainer, or a native one, on the real file system). The coordinator
// is crowd/llm.py; its formats are crowd/llm_jobs.py (bundle, manifest) and crowd/llm.py (delta_bundle, apply_delta).
//
// A state (a round's checkpoint, a job's result) is identified by the SHA-256 of its manifest: per file
// `NAME SIZE SHA256\n`, in name order. Downloads and uploads are gzip'd delta bundles, read and written as streams
// (one file in memory at a time beside the state: the full-weight state is ~1 GB).
//
// A host gives: fetch (global), crypto.subtle, CompressionStream (global), and an `io` object:
//   io.writeFile(path, u8) (may keep u8: don't change it after), io.readFile(path) -> u8 (io.view(path), when given:
//   the file's bytes without a copy), io.listDir(path) -> [names], io.mkdir(path), io.rmrf(path),
//   io.train(args) -> Promise<{code, lines}>   (runs `hybrid_int_train ARGS`), io.say(type, extra) (progress),
//   io.device: {device, adapter} (what this worker trains on: reported to the coordinator)
(function (g) {
  "use strict";
  const enc = new TextEncoder(), dec = new TextDecoder();
  function storedBytes() {
    if (!g.AgentBytes && typeof module !== 'undefined' && module.exports) g.AgentBytes=require('./byte_sources.js');
    if (!g.AgentBytes && typeof importScripts === 'function') importScripts('/static/byte_sources.js');
    if (!g.AgentBytes) throw Error('storage byte source support unavailable');
    return g.AgentBytes;
  }
  function transport() {
    storedBytes();
    if (!g.AgentTransport && typeof module !== 'undefined' && module.exports) g.AgentTransport=require('./storage_transport.js');
    if (!g.AgentTransport && typeof importScripts === 'function') importScripts('/static/storage_transport.js');
    if (!g.AgentTransport) throw Error('storage transport unavailable');
    return g.AgentTransport;
  }
  const byteSize = b => b instanceof Uint8Array ? b.length : storedBytes().size(b);

  function field(text, key) {
    for (const line of text.split("\n")) {
      const i = line.indexOf(" ");
      if (i > 0 && line.slice(0, i) === key) return line.slice(i + 1);
    }
    return "";
  }

  function concat(parts) {
    let n = 0;
    for (const p of parts) n += p.length;
    const out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  // a bundle: per file `NAME SIZE\n` + its bytes, in name order (a job's data, the LoRA base: small)
  function bundle(files) {
    const parts = [];
    for (const name of [...files.keys()].sort()) {
      const b = files.get(name);
      parts.push(enc.encode(`${name} ${b.length}\n`), b);
    }
    return concat(parts);
  }

  function checkName(name) {
    if (!name || name.includes("/") || name.startsWith(".")) throw new Error(`bad file name ${name}`);
  }

  function* entries(u8) {
    let i = 0;
    while (i < u8.length) {
      let j = i;
      while (u8[j] !== 10) { j++; if (j >= u8.length) throw new Error("a truncated bundle"); }
      const head = dec.decode(u8.subarray(i, j)).split(" ");
      const name = head[0], size = Number(head[1]), kind = head[2] || "raw";
      checkName(name);
      if (j + 1 + size > u8.length) throw new Error("a truncated bundle");
      yield {name, kind, body: u8.subarray(j + 1, j + 1 + size)};
      i = j + 1 + size;
    }
  }

  function unbundle(u8) {
    const files = new Map();
    for (const e of entries(u8)) files.set(e.name, e.body.slice());
    return files;
  }

  // a (decompressed) byte stream read as lines and runs of bytes
  function reader(readable) {
    const r = readable.getReader();
    let cur = new Uint8Array(0), pos = 0;
    async function more() {
      const x = await r.read();
      if (x.done) return false;
      cur = pos < cur.length ? concat([cur.subarray(pos), x.value]) : x.value;
      pos = 0;
      return true;
    }
    return {
      async line() {     // the next line, or null at the end
        for (;;) {
          const i = cur.indexOf(10, pos);
          if (i >= 0) { const s = dec.decode(cur.subarray(pos, i)); pos = i + 1; return s; }
          if (!(await more())) { if (pos < cur.length) throw new Error("a truncated bundle"); return null; }
        }
      },
      async bytes(n) {
        const out = new Uint8Array(n);
        let o = 0;
        while (o < n) {
          if (pos >= cur.length && !(await more())) throw new Error("a truncated bundle");
          const k = Math.min(n - o, cur.length - pos);
          out.set(cur.subarray(pos, pos + k), o);
          o += k, pos += k;
        }
        return out;
      },
    };
  }

  // the entries of a gzip'd bundle or delta bundle as they arrive: {name, kind, body}
  async function* streamEntries(readable) {
    const rd = reader(readable.pipeThrough(new DecompressionStream("gzip")));
    for (;;) {
      const line = await rd.line();
      if (line === null) return;
      const head = line.split(" ");
      const name = head[0], size = Number(head[1]), kind = head[2] || "raw";
      if (kind !== "manifest") checkName(name);
      if (!(size >= 0)) throw new Error(`bad entry ${line}`);
      yield {name, kind, body: await rd.bytes(size)};
    }
  }

  // an .npy file's header length and integer element type, or null
  function npy(u8) {
    if (u8.length < 10 || u8[0] !== 0x93 || dec.decode(u8.subarray(1, 6)) !== "NUMPY") return null;
    const major = u8[6];
    const hl = major === 1 ? u8[8] | (u8[9] << 8) : u8[8] | (u8[9] << 8) | (u8[10] << 16) | (u8[11] << 24);
    const start = (major === 1 ? 10 : 12) + hl;
    const h = dec.decode(u8.subarray(0, start));
    const m = /'descr':\s*'([<>|=])([iu])(\d+)'/.exec(h);
    if (!m || m[1] === ">") return null;
    return {start, bits: Number(m[3]) * 8, signed: m[2] === "i"};
  }

  function view(u8, bits) {   // (u8: a fresh, aligned copy)
    const b = u8.buffer, o = u8.byteOffset, n = u8.length;
    if (bits === 8) return new Int8Array(b, o, n);
    if (bits === 16) return new Int16Array(b, o, n / 2);
    if (bits === 32) return new Int32Array(b, o, n / 4);
    return new BigInt64Array(b, o, n / 8);
  }

  function sameBytes(a, b) {
    if (a.length !== b.length) return false;
    if (a.byteOffset % 4 === 0 && b.byteOffset % 4 === 0) {          // (a word at a time)
      const n = a.length >> 2, x = new Uint32Array(a.buffer, a.byteOffset, n), y = new Uint32Array(b.buffer, b.byteOffset, n);
      for (let i = 0; i < n; i++) if (x[i] !== y[i]) return false;
      for (let i = n << 2; i < a.length; i++) if (a[i] !== b[i]) return false;
      return true;
    }
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  // one file of a delta bundle: [header line, payload]: same (no payload), raw (the file), or dN (an .npy whose
  // header is old's: the body as new - old, wrapping in its element type)
  function deltaEntry(name, nb, ob) {
    if (ob && sameBytes(nb, ob)) return [enc.encode(`${name} 0 same\n`), null];
    const a = ob && npy(nb), b = ob && npy(ob);
    if (a && b && a.start === b.start && a.bits === b.bits && nb.length === ob.length &&
        sameBytes(nb.subarray(0, a.start), ob.subarray(0, b.start))) {
      const x = view(nb.slice(a.start), a.bits), y = view(ob.slice(b.start), b.bits);
      const d = new x.constructor(x.length);
      for (let i = 0; i < x.length; i++) d[i] = x[i] - y[i];     // (typed arrays wrap)
      const body = new Uint8Array(d.buffer);
      return [enc.encode(`${name} ${body.length} d${a.bits}\n`), body];
    }
    return [enc.encode(`${name} ${nb.length} raw\n`), nb];
  }

  // the files of nw as a delta bundle from old's (in memory: tests and small states)
  function deltaBundle(nw, old) {
    const parts = [];
    for (const name of [...nw.keys()].sort()) {
      const [h, b] = deltaEntry(name, nw.get(name), old.get(name));
      parts.push(h);
      if (b) parts.push(b);
    }
    return concat(parts);
  }

  // a delta entry applied to the old file's bytes (undefined: none)
  function applyEntry(e, ob) {
    if (e.kind === "same") {
      if (!ob) throw new Error(`${e.name}: same as a file we don't have`);
      return ob;
    }
    if (e.kind === "raw") return e.body;
    const h = ob && npy(ob);
    if (!h || `d${h.bits}` !== e.kind || ob.length - h.start !== e.body.length) throw new Error(`${e.name}: bad delta`);
    const out = ob.slice();
    const x = view(out.subarray(h.start).slice(), h.bits), d = view(e.body.slice(), h.bits);
    for (let i = 0; i < x.length; i++) x[i] = x[i] + d[i];
    out.set(new Uint8Array(x.buffer), h.start);
    return out;
  }

  function applyDelta(u8, old) {
    const files = new Map();
    for (const e of entries(u8)) files.set(e.name, applyEntry(e, old.get(e.name)).slice());
    return files;
  }

  async function sha256hex(u8) {
    if (!(u8 instanceof Uint8Array)) return storedBytes().sha256(u8);
    const d = await crypto.subtle.digest("SHA-256", u8);
    return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, "0")).join("");
  }

  // a state's manifest (per file `NAME SIZE SHA256\n`, in name order) from its files' hashes: {name: [size, hex]}
  function manifestText(hashes) {
    return Object.keys(hashes).sort().map(n => `${n} ${hashes[n][0]} ${hashes[n][1]}\n`).join("");
  }
  async function manifest(files) {
    const h = {};
    for (const [n, b] of files) h[n] = [byteSize(b), await sha256hex(b)];
    return manifestText(h);
  }
  const manifestSha = async files => sha256hex(enc.encode(await manifest(files)));

  async function pipe(u8, stream) {
    return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(stream)).arrayBuffer());
  }
  const gzip = u8 => pipe(u8, new CompressionStream("gzip"));
  const gunzip = u8 => pipe(u8, new DecompressionStream("gzip"));

  async function fetchOk(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${url}`);
    return r;
  }
  const bytes = async url => new Uint8Array(await (await fetchOk(url)).arrayBuffer());
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // a gzip stream written entry by entry; finish() -> the compressed bytes (a Blob)
  function gzipWriter() {
    const cs = new CompressionStream("gzip"), w = cs.writable.getWriter();
    const out = new Response(cs.readable).blob();
    return {write: async u8 => w.write(u8), finish: async () => { await w.close(); return out; }};
  }

  // The worker loop. root: the coordinator's URL ("" in a page); dirs: {base, state, data, run} on io's file system.
  async function run(root, name, io, dirs, opts = {}) {
    if (io.storage && typeof io.writeChunks !== 'function') throw Error('storage worker requires streaming writes');
    const dv = io.device || {device: "unknown", adapter: ""};
    const who = "worker=" + encodeURIComponent(name);
    const devq = `&device=${encodeURIComponent(dv.device)}&adapter=${encodeURIComponent((dv.adapter || "").slice(0, 120))}` +
      (opts.token ? `&token=${encodeURIComponent(opts.token)}` : "") + (opts.optedIn === true ? "&opt_in=1" : "");
    const look = io.view || io.readFile;
    // (a state is the round's number and its SHA-256: a coordinator that rebuilt a round after a ban, crowd/llm.py
    // rollback, publishes another state under the same number)
    let state = null, stateRound = null, stateSha = null, base = null, jobs = 0, down = 0;
    const writeDir = async (dir, files) => {
      await io.mkdir(dir);
      for (const [n, b] of files) {
        if (n.includes("/")) await io.mkdir(`${dir}/${n.slice(0, n.lastIndexOf("/"))}`);
        await io.writeFile(`${dir}/${n}`, b);
      }
    };
    // round R's state, as a delta from the one we have (from=Q) or whole: written into dirs.state file by file
    // (a changed file replaces the old one there at once), checked against the job's state_sha
    // url: the coordinator's /llm/state/R[?from=Q], or the job's state_url (a static host / CDN with the coordinator's
    // files round_R.bundle.gz, round_R.from_Q.gz): either way checked against state_sha
    const stateUrl = (job, round, from) => {
      const s = field(job, "state_url");
      return s ? `${s}/round_${round}${from !== null ? `.from_${from}` : ".bundle"}.gz`
               : `${root}/llm/state/${round}` + (from !== null ? `?from=${from}` : "");
    };
    const fetchState = async (round, from, want, url) => {
      const r = await fetchOk(url);
      // Observe the existing stream without buffering a second checkpoint.
      // HTTP content decoding can make Content-Length differ from body bytes.
      const length = Number(r.headers.get("Content-Length"));
      // Reverse proxies can remove Content-Length or apply HTTP compression.
      // This optional origin header describes the bytes after HTTP decoding.
      const declared = Number(r.headers.get("X-Tern-Body-Bytes"));
      const coding = (r.headers.get("Content-Encoding") || "identity").toLowerCase();
      const total = Number.isSafeInteger(declared) && declared > 0 ? declared :
        coding === "identity" && Number.isSafeInteger(length) && length > 0 ? length : null;
      const started = Date.now();
      let received = 0, lastProgress = -Infinity;
      const progress = force => {
        const now = Date.now();
        if (!force && now - lastProgress < 1000) return;
        lastProgress = now;
        const elapsedMs = Math.max(0, now - started);
        const knownTotal = total && received <= total ? total : null;
        const percent = knownTotal ? received / knownTotal * 100 : null;
        // Average transfer rate avoids a jumpy estimate from individual chunks.
        // Wait for a short sample before estimating; this covers download only.
        const remainingSeconds = knownTotal && received === knownTotal ? 0 :
          knownTotal && received > 0 && elapsedMs >= 2000 ?
            Math.ceil((knownTotal - received) * elapsedMs / received / 1000) : null;
        const duration = seconds => seconds < 60 ? `${seconds}s` :
          seconds < 3600 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` :
            `${Math.floor(seconds / 3600)}h ${Math.ceil(seconds % 3600 / 60)}m`;
        const amount = (received / 1048576).toFixed(1) +
          (knownTotal ? ` / ${(knownTotal / 1048576).toFixed(1)} MiB (${percent.toFixed(1)}%)` : " MiB received");
        const eta = remainingSeconds === 0 ? "download complete" : remainingSeconds !== null ?
          `about ${duration(remainingSeconds)} left to download` :
          knownTotal ? "estimating time left…" : "time left unavailable (total size unknown)";
        io.say("status", {text: `round ${round}: downloading state: ${amount} — ${eta} (${Math.round(elapsedMs / 1000)}s elapsed)`,
          download: {receivedBytes: received, totalBytes: knownTotal, elapsedMs, percent, remainingSeconds}});
      };
      progress(true);
      const body = r.body.pipeThrough(new TransformStream({
        transform(chunk, controller) { received += chunk.byteLength; down += chunk.byteLength; progress(false); controller.enqueue(chunk); },
        flush() { progress(true); },
      }));
      let next = new Map();const h = {};
      await io.mkdir(dirs.state);
      if (io.storage) {
        next = await transport().importState(body, from !== null ? state : null,
          (n,chunks)=>io.writeChunks(`${dirs.state}/${n}`,chunks),io.storageLimits);
        let checked = 0, lastChecked = -Infinity;
        io.say("status", {text: `round ${round}: checking downloaded checkpoint: 0 / ${next.size} files`});
        for (const [n,b] of next) {
          h[n]=[byteSize(b),await sha256hex(b)];checked++;
          if (checked === next.size || Date.now() - lastChecked >= 1000) {
            lastChecked = Date.now();
            io.say("status", {text: `round ${round}: checking downloaded checkpoint: ${checked} / ${next.size} files`});
          }
        }
      } else {
        for await (const e of streamEntries(body)) {
          const ob = from !== null ? state.get(e.name) : undefined;
          const nb = applyEntry(e, ob);
          if (nb !== ob) await io.writeFile(`${dirs.state}/${e.name}`, nb);
          next.set(e.name, nb);
          h[e.name] = [nb.length, await sha256hex(nb)];
        }
      }
      if (from !== null)
        for (const n of state.keys()) if (!next.has(n)) await io.rmrf(`${dirs.state}/${n}`);
      if (await sha256hex(enc.encode(manifestText(h))) !== want) throw new Error(`round ${round}: the state fails its SHA-256`);
      return next;
    };
    let waitStarted = null, lastWaitStatus = -Infinity;
    while (!opts.stopped || !opts.stopped()) {
      if (waitStarted === null) io.say('status', {text:'Requesting a training job from the server…'});
      const job = await (await fetchOk(`${root}/api/llm/job?${who}${devq}`)).text();
      if (field(job, "done")) { io.say("done", {text: field(job, "reason")}); return jobs; }
      const wait = field(job, "wait");
      if (wait) {
        const now = Date.now();
        if (waitStarted === null) waitStarted = now;
        if (now - lastWaitStatus >= 10000) {
          io.say('status', {text:field(job,"reason") || `Waiting for an available training round. The server has not assigned work to this device yet (${Math.floor((now - waitStarted) / 1000)}s waiting; checking every ${Number(wait) / 1000}s).`,
            waitingForJob:true, elapsedMs:now - waitStarted});
          lastWaitStatus = now;
        }
        await sleep(Number(wait)); continue;
      }
      waitStarted = null; lastWaitStatus = -Infinity;
      io.say('status', {text:'Training job assigned; checking its instructions…'});
      const id = field(job, "job"), round = field(job, "state"), mode = field(job, "mode");
      if (io.storage && mode !== 'full') throw Error('storage donor currently requires full-weight jobs');
      if (opts.requireProtectedAgent === true && !field(job, "agent_contract"))
        throw new Error("protected job contract is required before state, data or trainer use");
      let agent = null, agentManifest = null;
      if (field(job, "agent_contract")) {
        if (opts.optedIn !== true) throw new Error("protected jobs require explicit compute donation consent");
        if (!g.AgentPackage) throw new Error("protected package validator is unavailable");
        agent = await (await fetchOk(root + field(job, "agent_contract"))).json();
        agentManifest = await (await fetchOk(root + field(job, "agent_assets") + "agent-package.json")).json();
        await g.AgentPackage.checkManifest(agentManifest, field(job, "agent_package_id"), {forTraining:true});
        const {job_sha256, ...jobBody} = agent;
        if (job_sha256 !== field(job, "agent_contract_sha") || await g.AgentPackage.digest(jobBody) !== job_sha256)
          throw new Error("protected manifest/contract identity differs before asset resolution");
        if (opts.expectedPackageId && opts.expectedPackageId !== field(job, "agent_package_id"))
          throw new Error("protected package differs from the donor's external pin");
      }
      // Protected browser setup is deferred until the required contract is
      // present/pinned, before any model state or data is downloaded.
      if (io.setJob) io.setJob({id, ticket:field(job,'upload_ticket'), progressUrl:field(job,'progress_url')});
      if (io.prepare) await io.prepare(agentManifest);
      if (mode === "lora" && !base) {
        io.say("status", {text: "downloading the base checkpoint (once)"});
        const b = await gunzip(await bytes(`${root}/llm/base`));
        if (await sha256hex(b) !== field(job, "base_sha")) throw new Error("the base fails its SHA-256");
        base = unbundle(b);
        await writeDir(dirs.base, base);
      }
      const want = field(job, "state_sha");
      if (round !== stateRound || want !== stateSha) {
        const d0 = down, t0 = Date.now();
        let next = null;
        if (state && stateRound !== null && stateRound !== round) {
          try {
            io.say("status", {text: `round ${round}: the state as a delta from round ${stateRound}`});
            next = await fetchState(round, stateRound, want, stateUrl(job, round, stateRound));
          } catch (e) { next = null; io.say("status", {text: `round ${round}: the delta failed (${e.message})`}); }
        }
        // (whole: from the state_url first, then from the coordinator)
        for (const url of [...new Set([stateUrl(job, round, null), `${root}/llm/state/${round}`])]) {
          if (next) break;
          io.say("status", {text: `round ${round}: downloading the state`});
          state = null;
          await io.rmrf(dirs.state);
          try { next = await fetchState(round, null, want, url); } catch (e) {
            if (url === `${root}/llm/state/${round}`) throw e;
            io.say("status", {text: `round ${round}: ${url} failed (${e.message}): from the coordinator`});
          }
        }
        state = next, stateRound = round, stateSha = want;
        if (io.collect) await io.collect();
        io.say("status", {text: `round ${round}: the state, ${((down - d0) / 1e6).toFixed(1)} MB in ${((Date.now() - t0) / 1000).toFixed(1)} s`});
      }
      const data = await bytes(`${root}${field(job, "data")}`);
      if (await sha256hex(data) !== field(job, "data_sha")) throw new Error(`job ${id}: its data fails its SHA-256`);
      await io.rmrf(dirs.data);
      const jobData = unbundle(data);
      await writeDir(dirs.data, jobData);
      if (agent) {
        for (const n of g.AgentPackage.trainingFiles(agentManifest)) if (!state.has(n)) {
          const b = await bytes(root + field(job, "agent_assets") + n.split("/").map(encodeURIComponent).join("/"));
          down += b.length;
          await writeDir(dirs.state, new Map([[n, b]]));
          state.set(n, io.storage ? await look(`${dirs.state}/${n}`) : b);
        }
        await g.AgentPackage.validateJob(agent, agentManifest, state, jobData, {
          optedIn: opts.optedIn, expectedJobSha256: field(job, "agent_contract_sha"),
          currentPackageId: field(job, "agent_package_id"),
        });
        const checked = agentManifest.format === "tern-agent-session2-package-v1" ?
          "protected training files, runtime declarations, curriculum and mutable allowlist verified" :
          "protected package, curriculum and mutable allowlist verified";
        io.say("status", {text: `job ${id}: ${checked}`});
      }
      await io.rmrf(dirs.run);
      const args = agent ? g.AgentPackage.trainingArgs(agent, dirs) :
        field(job, "args").split(" ").map(x => x.replace("{run}", dirs.run).replace("{state}", dirs.state)
        .replace("{data}", dirs.data).replace("{base}", dirs.base));
      io.say("job", {id, round, job_sha256: agent ? agent.job_sha256 : null,
        steps: Number(field(job, "steps")),
        package_id: agent ? agent.package_id : null, text: `job ${id}: training ${field(job, "steps")} steps`});
      const t0 = Date.now();
      const r = await io.train(args, agent ? {job_sha256: agent.job_sha256, package_id: agent.package_id,
        steps:agent.steps, allowed_files:agent.allowed_files} : undefined);
      const ms = Date.now() - t0;
      // (a host that moved the state's bytes to the trainer and back, llm_worker.js: the bytes as they came back; a
      // file that didn't come back means downloading the state again next round)
      try {
        for (const n of [...state.keys()]) if (state.get(n) instanceof Uint8Array && state.get(n).buffer.detached)
          state.set(n, await look(`${dirs.state}/${n}`));
      } catch (e) {
        state = new Map(), stateRound = null;
      }
      if (r.code) throw new Error(`the trainer exited with ${r.code}: ${r.lines.slice(-5).join(" | ")}`);
      io.say('status', {text:'Checking the trained checkpoint and preparing the upload…'});
      // the result: its manifest (every file's hash), then the files the job asks for, as a delta from the round's
      const out = `${dirs.run}/step_${String(field(job, "steps")).padStart(5, "0")}`;
      const skip = field(job, "skip").split(" ").filter(Boolean);
      const produced = (await io.listDir(out)).sort();
      const names = agent ? agent.allowed_files : produced, h = {};
      if (agent && names.some(n => !produced.includes(n))) {
        const missing = names.filter(n => !produced.includes(n));
        throw new Error(`trainer omitted ${missing.length} allowed optimizer/learned state files (${missing.slice(0,5).join(', ')}); ${r.lines.slice(-8).join(' | ')}`);
      }
      for (const n of names) { const b = await look(`${out}/${n}`); h[n] = [byteSize(b), await sha256hex(b)]; }
      let provenance = null;
      if (agent) {
        await g.AgentPackage.checkPackage(agentManifest, state, agent.package_id, {forTraining:true});
        const update = new Map();
        for (const n of names) update.set(n, await look(`${out}/${n}`));
        const receipt = await g.AgentPackage.validateUpdate(agent, state, update);
        provenance = {job_sha256: agent.job_sha256, package_id: agent.package_id, dataset_sha256: agent.dataset_sha256,
          worker_id: name, opted_in: true, evidence_class: "fixture", update_sha256: receipt.updateSha256, device_claim: dv};
      }
      const man = enc.encode(manifestText(h));
      async function* uploadChunks() {
        yield enc.encode(`MANIFEST ${man.length} manifest\n`);yield man;
        if (provenance) {
          const pb=enc.encode(g.AgentPackage.canonical(provenance));
          yield enc.encode(`PROVENANCE ${pb.length} agent-provenance\n`);yield pb;
        }
        for (const n of names) {
          if (skip.some(s=>n.endsWith(s))) continue;
          if (io.storage) yield* transport().delta(n,await look(`${out}/${n}`),state.get(n),h[n][1]);
          else {
            const [hd,b]=deltaEntry(n,await look(`${out}/${n}`),state.get(n));
            yield hd;if(b)yield b;
          }
        }
      }
      let body;
      if (io.storage) {
        body=await io.writeChunks(`${dirs.run}/donation.gz`,
          transport().chunksOf(transport().readable(uploadChunks()).pipeThrough(new CompressionStream('gzip'))));
      } else {
        const gz=gzipWriter();for await(const chunk of uploadChunks())await gz.write(chunk);body=await gz.finish();
      }
      const tps = r.lines.map(l => /\| (\d+) tok\/s/.exec(l)).filter(Boolean).map(m => Number(m[1])).pop() || 0;
      let reply;
      if (agent && agent.upload_chunk_bytes) {
        const ticket = field(job, "upload_ticket");
        if (!ticket) throw new Error("chunked job omitted its upload ticket");
        const query = `${who}&job=${encodeURIComponent(id)}&ticket=${encodeURIComponent(ticket)}`;
        for (let offset = 0; offset < body.size; offset += agent.upload_chunk_bytes) {
          if (opts.stopped && opts.stopped()) throw new Error("upload stopped");
          const part = body.slice(offset, offset + agent.upload_chunk_bytes);
          const hash = await sha256hex(new Uint8Array(await part.arrayBuffer()));
          const url = `${root}/api/llm/agent/chunk?${query}&offset=${offset}&total=${body.size}&sha256=${hash}`;
          let answer;
          for (let attempt = 0; ; attempt++) {
            try {
              answer = await (await fetchOk(url, {method:"POST", body:part})).text();
              break;
            } catch (error) {
              if (attempt >= 2 || opts.stopped && opts.stopped()) throw error;
              await sleep(500 * (attempt + 1));
            }
          }
          if (!answer.startsWith("stored ")) throw new Error(answer.trim());
          io.say("status", {text:`job ${id}: uploaded ${Math.min(offset + part.size, body.size)} / ${body.size} bytes`});
        }
        const hash = await sha256hex(body);
        for (let attempt = 0; ; attempt++) {
          try {
            reply = await (await fetchOk(`${root}/api/llm/agent/finish?${query}&sha256=${hash}`,
              {method:"POST", body:"finish"})).text();
            break;
          } catch (error) {
            if (attempt >= 2) throw error;
            await sleep(500 * (attempt + 1));
          }
        }
      } else {
        reply = await (await fetchOk(`${root}/api/llm/result?${who}&job=${encodeURIComponent(id)}&ms=${ms}&tok_s=${tps}`,
          {method: "POST", body, headers: {"Content-Type": "application/octet-stream"}})).text();
      }
      jobs++;
      await io.rmrf(dirs.run);
      if (io.collect) await io.collect();
      const val = r.lines.filter(l => l.startsWith("val ")).pop() || "";
      io.say("result", {id, round, ms, upload: body.size, reply: reply.trim(), val, tok_s: tps, down,
        job_sha256: agent ? agent.job_sha256 : null, update_sha256: provenance ? provenance.update_sha256 : null});
    }
    return jobs;
  }

  const api = {field, bundle, unbundle, deltaBundle, applyDelta, manifest, manifestSha, sha256hex, gzip, gunzip,
               streamEntries, run};
  g.CrowdLLM = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
