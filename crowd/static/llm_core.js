// The LLM crowd worker's logic (docs/crowd_training.md "Training the LLM"), shared by the browser's Web Worker
// (llm_worker.js: the trainer compiled to WebAssembly, in-memory files) and the Node worker (crowd/llm_node_worker.js:
// the same WebAssembly trainer on the real file system). The coordinator is crowd/llm.py; its bundle and delta formats
// are crowd/llm_jobs.py bundle() and crowd/llm.py delta_bundle() / apply_delta().
//
// A host gives: fetch (global), crypto.subtle, CompressionStream (global), and an `io` object:
//   io.writeFile(path, u8), io.readFile(path) -> u8, io.listDir(path) -> [names], io.mkdir(path), io.rmrf(path),
//   io.train(args) -> Promise<{code, lines}>   (runs `hybrid_int_train ARGS`), io.say(type, extra) (progress)
(function (g) {
  "use strict";
  const enc = new TextEncoder(), dec = new TextDecoder();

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

  // a bundle: per file `NAME SIZE\n` + its bytes, in name order (the coordinator hashes this)
  function bundle(files) {
    const parts = [];
    for (const name of [...files.keys()].sort()) {
      const b = files.get(name);
      parts.push(enc.encode(`${name} ${b.length}\n`), b);
    }
    return concat(parts);
  }

  function* entries(u8) {
    let i = 0;
    while (i < u8.length) {
      let j = i;
      while (u8[j] !== 10) { j++; if (j >= u8.length) throw new Error("a truncated bundle"); }
      const head = dec.decode(u8.subarray(i, j)).split(" ");
      const name = head[0], size = Number(head[1]), kind = head[2] || "raw";
      if (!name || name.includes("/") || name.startsWith(".")) throw new Error(`bad file name ${name}`);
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
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  // the files of nw as a delta from old's: `NAME SIZE KIND\n` + payload, KIND same / raw / dN (body new - old,
  // wrapping in the element type)
  function deltaBundle(nw, old) {
    const parts = [];
    for (const name of [...nw.keys()].sort()) {
      const nb = nw.get(name), ob = old.get(name);
      if (ob && sameBytes(nb, ob)) { parts.push(enc.encode(`${name} 0 same\n`)); continue; }
      const a = ob && npy(nb), b = ob && npy(ob);
      if (a && b && a.start === b.start && a.bits === b.bits && nb.length === ob.length &&
          sameBytes(nb.subarray(0, a.start), ob.subarray(0, b.start))) {
        const x = view(nb.slice(a.start), a.bits), y = view(ob.slice(b.start), b.bits);
        const d = new x.constructor(x.length);
        for (let i = 0; i < x.length; i++) d[i] = x[i] - y[i];     // (typed arrays wrap)
        const body = new Uint8Array(d.buffer);
        parts.push(enc.encode(`${name} ${body.length} d${a.bits}\n`), body);
      } else {
        parts.push(enc.encode(`${name} ${nb.length} raw\n`), nb);
      }
    }
    return concat(parts);
  }

  function applyDelta(u8, old) {
    const files = new Map();
    for (const e of entries(u8)) {
      if (e.kind === "same") {
        if (!old.has(e.name)) throw new Error(`${e.name}: same as a file we don't have`);
        files.set(e.name, old.get(e.name));
      } else if (e.kind === "raw") {
        files.set(e.name, e.body.slice());
      } else {
        const ob = old.get(e.name), h = ob && npy(ob);
        if (!h || `d${h.bits}` !== e.kind || ob.length - h.start !== e.body.length) throw new Error(`${e.name}: bad delta`);
        const out = ob.slice();
        const x = view(out.subarray(h.start).slice(), h.bits), d = view(e.body.slice(), h.bits);
        for (let i = 0; i < x.length; i++) x[i] = x[i] + d[i];
        out.set(new Uint8Array(x.buffer), h.start);
        files.set(e.name, out);
      }
    }
    return files;
  }

  async function sha256hex(u8) {
    const d = await crypto.subtle.digest("SHA-256", u8);
    return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, "0")).join("");
  }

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

  // The worker loop. root: the coordinator's URL ("" in a page); dirs: {base, state, data, run} on io's file system.
  async function run(root, name, io, dirs, opts = {}) {
    const who = "worker=" + encodeURIComponent(name);
    let state = null, stateRound = null, base = null, jobs = 0;
    const writeDir = async (dir, files, changedOnly) => {
      await io.mkdir(dir);
      for (const [n, b] of files) if (!changedOnly || changedOnly.get(n) !== b) await io.writeFile(`${dir}/${n}`, b);
    };
    while (!opts.stopped || !opts.stopped()) {
      const job = await (await fetchOk(`${root}/api/llm/job?${who}`)).text();
      if (field(job, "done")) { io.say("done", {}); return jobs; }
      const wait = field(job, "wait");
      if (wait) { await sleep(Number(wait)); continue; }
      const id = field(job, "job"), round = field(job, "state"), mode = field(job, "mode");
      if (mode === "lora" && !base) {
        io.say("status", {text: "downloading the base checkpoint (once)"});
        const b = await gunzip(await bytes(`${root}/llm/base`));
        if (await sha256hex(b) !== field(job, "base_sha")) throw new Error("the base fails its SHA-256");
        base = unbundle(b);
        await writeDir(dirs.base, base);
      }
      if (round !== stateRound) {
        let next = null;
        if (state && stateRound !== null) {
          try {
            io.say("status", {text: `round ${round}: the state as a delta from round ${stateRound}`});
            next = applyDelta(await gunzip(await bytes(`${root}/llm/state/${round}?from=${stateRound}`)), state);
          } catch (e) { next = null; }
        }
        if (!next) {
          io.say("status", {text: `round ${round}: downloading the state`});
          next = unbundle(await gunzip(await bytes(`${root}/llm/state/${round}`)));
        }
        if (await sha256hex(bundle(next)) !== field(job, "state_sha")) throw new Error(`round ${round}: the state fails its SHA-256`);
        await writeDir(dirs.state, next, state);
        state = next, stateRound = round;
      }
      const data = await bytes(`${root}${field(job, "data")}`);
      if (await sha256hex(data) !== field(job, "data_sha")) throw new Error(`job ${id}: its data fails its SHA-256`);
      await io.rmrf(dirs.data);
      await writeDir(dirs.data, unbundle(data));
      await io.rmrf(dirs.run);
      const args = field(job, "args").split(" ").map(x => x.replace("{run}", dirs.run).replace("{state}", dirs.state)
        .replace("{data}", dirs.data).replace("{base}", dirs.base));
      io.say("job", {id, round, text: `job ${id}: training ${field(job, "steps")} steps`});
      const t0 = Date.now();
      const r = await io.train(args);
      if (r.code) throw new Error(`the trainer exited with ${r.code}: ${r.lines.slice(-5).join(" | ")}`);
      const out = `${dirs.run}/step_${String(field(job, "steps")).padStart(5, "0")}`;
      const res = new Map();
      for (const n of await io.listDir(out)) res.set(n, await io.readFile(`${out}/${n}`));
      const body = await gzip(deltaBundle(res, state));
      const reply = await (await fetchOk(`${root}/api/llm/result?${who}&job=${encodeURIComponent(id)}`,
        {method: "POST", body, headers: {"Content-Type": "application/octet-stream"}})).text();
      jobs++;
      const val = r.lines.filter(l => l.startsWith("val ")).pop() || "";
      io.say("result", {id, round, ms: Date.now() - t0, upload: body.length, reply: reply.trim(), val});
    }
    return jobs;
  }

  const api = {field, bundle, unbundle, deltaBundle, applyDelta, sha256hex, gzip, gunzip, run};
  g.CrowdLLM = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
