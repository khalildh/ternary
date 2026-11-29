// Provisional v1 preflight for an explicitly opted-in browser donor. The caller
// obtains expected IDs from the trusted coordinator, not from the downloaded job.
// This module does not start a trainer, grant consent, or certify WebGPU execution.
(function (g) {
  "use strict";
  const enc = new TextEncoder(), dec = new TextDecoder();
  const interfaceFiles = new Set(["cfg.npy", "sched.npy", "padding.npy", "rot.npy", "descriptor_tokens.npy",
    "descriptor_spans.npy", "rope.npy", "qlevels.npy", "window.npy", "diffusion.npy", "ropeint.npy",
    "rope_glob.npy", "codegate.npy", "groups.npy"]);
  const need = (ok, why) => { if (!ok) throw new Error(why); };
  // Preserve the in-memory API while allowing the mobile donor to retain
  // immutable File snapshots instead of a second complete checkpoint in JS.
  function sources() {
    if (!g.AgentBytes && typeof module !== "undefined" && module.exports)
      g.AgentBytes = require("./byte_sources.js");
    if (!g.AgentBytes && typeof importScripts === "function") importScripts("/static/byte_sources.js");
    need(g.AgentBytes, "storage byte source support unavailable");
    return g.AgentBytes;
  }
  const bytes = async b => b instanceof Uint8Array ? b : sources().small(b);
  const byteSize = b => b instanceof Uint8Array ? b.length : sources().size(b);
  const fileSha = b => b instanceof Uint8Array ? sha(b) : sources().sha256(b);
  const sessionFormat = "tern-agent-session2-package-v1", sessionABI = "integer-hybrid-session2-full-v1";
  const runtimePaths = {session:"native_session",calls:"native_calls",binding:"native_binding_adapter",
    filesystem:"native_fs_profile",actors:"actor_runtime"};
  const runtimeManifests = Object.fromEntries(Object.entries(runtimePaths).map(([k,p]) =>
    [k,p + (k === "actors" ? "/actor_stage1.json" : "/manifest.json")]));
  const sourceTools = "runtime_sources/tools.json", sourceExport = "runtime_sources/export-manifest.json";
  function trainingFiles(m) {
    // Fixed circuits are verified and retained by the coordinator. The donor
    // needs their authenticated declarations, not duplicate executable buffers.
    if (m.format !== sessionFormat) return Object.keys(m.files).sort();
    return [...new Set([...Object.keys(m.files).filter(n => !n.includes("/")),
      sourceTools, sourceExport, ...Object.values(runtimeManifests)])].sort();
  }
  const cpOrder = (a, b) => {
    const x = Array.from(a, c => c.codePointAt(0)), y = Array.from(b, c => c.codePointAt(0));
    for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return x[i] - y[i];
    return x.length - y.length;
  };
  function ordered(v) {
    if (Array.isArray(v)) return v.map(ordered);
    if (v !== null && typeof v === "object") {
      const out = {};
      for (const k of Object.keys(v).sort(cpOrder)) out[k] = ordered(v[k]);
      return out;
    }
    need(v === null || typeof v === "string" || typeof v === "boolean" || Number.isSafeInteger(v),
         "contract JSON requires browser-safe integers (no floats)");
    return v;
  }
  // Sorting the serialized entries directly also handles integer-like object keys,
  // whose enumeration order JSON.stringify would otherwise change.
  function canonical(v) {
    ordered(v); // validate scalar types
    if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
    if (v !== null && typeof v === "object")
      return "{" + Object.keys(v).sort(cpOrder).map(k => JSON.stringify(k) + ":" + canonical(v[k])).join(",") + "}";
    return JSON.stringify(v);
  }
  async function sha(bytes) {
    const b = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return [...b].map(x => x.toString(16).padStart(2, "0")).join("");
  }
  const digest = v => sha(enc.encode(canonical(v)));
  const equal = (a, b) => canonical(a) === canonical(b);
  function name(n) {
    need(typeof n === "string" && n && !n.includes("\\") && !n.startsWith("/") &&
         !/[\x00-\x20]/.test(n) && n.split("/").every(x => x && x !== "." && x !== ".."), "bad asset name");
  }
  async function files(map, packageFiles = false) {
    const out = Object.create(null);
    for (const [n, b] of map) {
      name(n);
      if (!packageFiles || n !== "agent-package.json") out[n] = {size: byteSize(b), sha256: await fileSha(b)};
    }
    return out;
  }
  function npy(b, size = b.length) {
    need(b && b.length >= 12 && b[0] === 147 && dec.decode(b.subarray(1, 6)) === "NUMPY", "invalid numpy file");
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), v = b[6];
    need([1, 2, 3].includes(v), "unsupported numpy format");
    const start = v === 1 ? 10 : 12, len = v === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
    need(start + len <= b.length, "truncated numpy header");
    const h = dec.decode(b.subarray(start, start + len));
    const dt = /'descr':\s*'([<|])([iu])([1248])'/.exec(h), sh = /'shape':\s*\(([^)]*)\)/.exec(h);
    need(dt && sh && /'fortran_order':\s*False/.test(h), "unsupported mutable numpy format");
    const shape = sh[1].split(",").map(s => s.trim()).filter(Boolean).map(Number);
    need(shape.every(x => Number.isSafeInteger(x) && x >= 0), "invalid numpy shape");
    const count = shape.reduce((a, x) => a * x, 1);
    need(Number.isSafeInteger(count) && Number.isSafeInteger(count * Number(dt[3])) &&
      count * Number(dt[3]) === size - start - len, "numpy size mismatch");
    return {dtype: dt[1] + dt[2] + dt[3], shape, start: start + len};
  }
  async function npySource(source) {
    if (source instanceof Uint8Array) return npy(source);
    const s = sources(), n = s.size(source);
    need(n >= 12, "invalid numpy file");
    const prefix = await s.read(source, 0, 12), dv = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
    const start = prefix[6] === 1 ? 10 : 12;
    const len = prefix[6] === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
    need(start + len <= n && start + len <= 65536, "invalid numpy header budget");
    return npy(await s.read(source, 0, start + len), n);
  }
  async function checkDataset(job, m, data) {
    need(Number.isSafeInteger(job.steps) && job.steps > 0 && Number.isSafeInteger(job.seq) && job.seq > 0 &&
         job.steps * (job.seq + 1) <= 1048576, "invalid job data budget");
    const meta = JSON.parse(dec.decode(await bytes(data.get("meta.json"))));
    need(meta.dtype === "uint32", "job data requires uint32 tokens");
    const starts = await bytes(data.get("starts.npy")), ns = npy(starts);
    need(ns.dtype === "<i8" && equal(ns.shape, [job.steps]), "invalid job starts format");
    const view = new DataView(starts.buffer, starts.byteOffset, starts.byteLength);
    for (let i = 0; i < job.steps; i++)
      need(view.getBigInt64(ns.start + i * 8, true) === BigInt(i * (job.seq + 1)), "invalid job starts");
    for (const [split, count] of [["train", job.steps * (job.seq + 1)], ["valid", job.seq + 1]]) {
      const b = await bytes(data.get(split + ".bin")), mask = await bytes(data.get(split + ".mask.bin"));
      need(b && mask && b.length === 4 * count && mask.length === count, "token/mask data size mismatch");
      const ids = new DataView(b.buffer, b.byteOffset, b.byteLength);
      for (let i = 0; i < count; i++)
        need(ids.getUint32(i * 4, true) < m.vocab_size && (mask[i] === 0 || mask[i] === 1), "invalid token ID/force mask");
    }
    const curriculum = JSON.parse(dec.decode(await bytes(data.get("curriculum.json"))));
    need(await digest(curriculum) === job.curriculum_sha256 && curriculum.package_id === m.package_id,
         "curriculum hash/base mismatch");
  }
  async function checkManifest(m, expectedId, {forTraining = false} = {}) {
    const {package_id, ...body} = m;
    const bound = m.format === sessionFormat;
    need(["tern-agent-package-v1", sessionFormat].includes(m.format) && package_id === expectedId && await digest(body) === package_id,
         "package hash/format mismatch");
    need(m.training_state_abi === (bound ? sessionABI : "integer-hybrid-full-v1"), "unsupported training-state ABI");
    need(m.capabilities.abi_version, "versioned ABI required");
    for (const p of m.capabilities.asset_paths || []) name(p);
    for (const pins of [m.replay_pins, m.evaluation_pins])
      need(Object.keys(pins).length && Object.values(pins).every(v => /^[a-f0-9]{64}$/.test(v)), "invalid pins");
    for (const [n, e] of Object.entries(m.files)) {
      name(n);
      need(n !== "agent-package.json" && ["learned", "optimizer", "protected"].includes(e.role) &&
           Number.isSafeInteger(e.size) && e.size >= 0 && /^[a-f0-9]{64}$/.test(e.sha256),
           "package file metadata/role mismatch: " + n);
      if (e.role !== "protected")
        need(!n.includes("/") && n.endsWith(".npy") && !interfaceFiles.has(n), "mutable interface/circuit metadata");
    }
    for (const n of ["tokenizer.json", "cfg.npy", "tools.json"])
      if (m.files[n]) need(m.files[n].role === "protected", n + " must be protected");
    need(m.files["tokenizer.json"] && m.files["cfg.npy"], "missing tokenizer/cfg");
    need(!m.files["native_bundle.json"], "portable package retains borrowed native bundle pointer");
    need(!m.files["BOUND.sha256"] && !m.files["native_binding.json"], "old native seal requires a bound archive migration");
    if (bound) {
      for (const p of ["runtime-binding.json", sourceTools, sourceExport, "actor_v2.json", ...Object.values(runtimeManifests)])
        need(m.files[p] && m.files[p].role === "protected", "missing protected Session2 declaration: " + p);
      for (const p of Object.values(runtimePaths)) {
        const ns = Object.keys(m.files).filter(n => n.startsWith(p + "/"));
        need(ns.length && ns.every(n => m.files[n].role === "protected"), "runtime operands must be protected");
      }
      need(!m.files["operator_profile.json"], "old serving profile cannot authorize new training state");
    }
    for (const p of m.capabilities.asset_paths || []) {
      const ns = Object.keys(m.files).filter(n => n === p || n.startsWith(p + "/"));
      need(ns.length && ns.every(n => m.files[n].role === "protected"), "capability asset missing or mutable");
    }
    for (const [p, pin] of Object.entries(m.capabilities.asset_pins || {})) {
      name(p);
      need(/^[0-9a-f]{64}$/.test(pin) && m.files[p] && m.files[p].role === "protected" &&
           m.files[p].sha256 === pin, "capability asset pin mismatch");
    }
    if (forTraining) {
      need(!Object.keys(m.files).some(n => n.startsWith("latent/")), "latent state requires a separately versioned donor serializer");
      need(!m.files["lora.npy"], "LoRA state requires a separately versioned donor serializer");
    }
    return m;
  }
  async function checkPackage(m, assets, expectedId, options = {}) {
    await checkManifest(m, expectedId, options);
    if (assets.has("agent-package.json"))
      need(equal(JSON.parse(dec.decode(await bytes(assets.get("agent-package.json")))), m), "downloaded manifest differs");
    const actual = await files(assets, true);
    const expected = options.forTraining && m.format === sessionFormat ? trainingFiles(m) : Object.keys(m.files).sort();
    need(equal(Object.keys(actual).sort(), expected), "package inventory changed");
    for (const n of expected) {
      const e = m.files[n];
      need(equal(actual[n], {size: e.size, sha256: e.sha256}), "package file hash/role mismatch: " + n);
    }
    const cfgBytes = await bytes(assets.get("cfg.npy")), cfg = npy(cfgBytes);
    need(cfg.dtype === "<i8" && Number(new DataView(cfgBytes.buffer,
         cfgBytes.byteOffset).getBigInt64(cfg.start, true)) === m.vocab_size, "vocabulary mismatch");
    if (assets.has("tools.json")) for (const t of JSON.parse(dec.decode(await bytes(assets.get("tools.json")))).tools) {
      name(t.dir);
      const ns = Object.keys(m.files).filter(n => n.startsWith(t.dir + "/"));
      need(ns.length && ns.every(n => m.files[n].role === "protected"), "missing/protected circuit assets");
    }
    if (m.format === sessionFormat) await checkSessionMetadata(m, assets);
    else if (assets.has("tools.json"))
      need(!JSON.parse(dec.decode(await bytes(assets.get("tools.json")))).native_runtime, "Session2 requires a versioned bound package");
    return m;
  }
  async function checkSessionMetadata(m, assets) {
    const read = async p => { need(assets.has(p), "missing runtime declaration: " + p); return JSON.parse(dec.decode(await bytes(assets.get(p)))); };
    const ref = (p, pin) => { name(p); need(m.files[p] && m.files[p].role === "protected" &&
      m.files[p].sha256 === pin, "runtime declaration/operand pin differs: " + p); };
    const b = await read("runtime-binding.json");
    need(equal(Object.keys(b).sort(), ["version","kind","paths","pins","source_tools_sha256","tokenizer_sha256",
      "actor_namespace_sha256","export_manifest_sha256","training","serving_qualified"].sort()) &&
      b.version === 1 && b.kind === "session2-actor-full-training-binding" && equal(b.paths,runtimePaths) &&
      b.training === "ordinary-autoregressive-policy; fixed-runtime-outputs-masked" && b.serving_qualified === false,
      "unsupported Session2 training binding");
    need(equal(Object.keys(b.pins).sort(), Object.keys(runtimePaths).sort()), "incomplete runtime pins");
    ref(sourceTools,b.source_tools_sha256); ref(sourceExport,b.export_manifest_sha256);
    ref("tokenizer.json",b.tokenizer_sha256); ref("actor_v2.json",b.actor_namespace_sha256);
    const profiles = {};
    for (const [k,p] of Object.entries(runtimeManifests)) {
      ref(p,b.pins[k]); profiles[k]=await read(p);
      for (const [n,pin] of Object.entries(k === "actors" ? profiles[k].files : profiles[k].artifacts || {})) {
        name(n); ref(runtimePaths[k]+"/"+n,pin);
      }
    }
    const {session:s,calls:c,binding:d,filesystem:f,actors:a} = profiles;
    need(s.version === 2 && s.source_tools_sha256 === b.source_tools_sha256 && s.vocabulary === m.vocab_size &&
      s.source_native_manifest_sha256 === b.export_manifest_sha256 &&
      s.canonical_fs_profile_sha256 === b.pins.filesystem && c.session2_manifest_sha256 === b.pins.session &&
      d.session2_manifest_sha256 === b.pins.session && f.tokenizer_sha256 === b.tokenizer_sha256 &&
      f.vocabulary === m.vocab_size, "runtime dependency identities differ");
    const fsFiles = {...Object.fromEntries(Object.entries(f.graphs).map(([n,p]) => [n+".npy",p])),
      "config.npy":f.config_sha256,"codec/manifest.json":f.codec_manifest_sha256};
    for (const [n,pin] of Object.entries(fsFiles)) {
      ref(runtimePaths.filesystem+"/"+n,pin); ref(runtimePaths.session+"/canonical_fs/"+n,pin);
    }
    const ns=await read("actor_v2.json"), {sha256,...actorBody}=a;
    need(a.version === 3 && a.kind === "actor-native-stage1-control" && a.actor_lo === ns.v0 &&
      a.namespace_actors === ns.actors && a.namespace_counts === ns.count_values &&
      a.config.actors === c.actors && a.config.calls === c.max_calls && a.latent.capable === false &&
      await digest(actorBody) === sha256, "actor namespace/ledger binding differs");
    const tools=await read("tools.json"), source=await read(sourceTools), exported=await read(sourceExport);
    const schema = x => {const {native_runtime,...r}=x; return {...r,tools:r.tools.map(({dir,...t})=>t)};};
    need(equal(schema(tools),schema(source)), "runtime rebuild changed tool schema or token IDs");
    need(exported.source_tools_sha256 === b.source_tools_sha256 && exported.vocabulary === m.vocab_size &&
      equal(exported.circuits.map(x=>x.kind),tools.tools.map(x=>x.kind)), "compiled export schema differs");
    exported.circuits.forEach((r,i)=>{
      need(Object.keys(r.source_files).length, "compiled export lacks provenance");
      for (const [n,pin] of Object.entries(r.source_files)) {name(n);ref(tools.tools[i].dir+"/"+n,pin);}
    });
    const metadata={version:3,required:"skill-session-v2",profile:"session2-actor-full-training-v1",
      bundle_dir:runtimePaths.session,bundle_manifest_sha256:b.pins.session,
      call_profile_dir:runtimePaths.calls,call_manifest_sha256:b.pins.calls,
      binding_adapter_dir:runtimePaths.binding,binding_adapter_sha256:b.pins.binding,
      canonical_fs_profile_dir:runtimePaths.filesystem,canonical_fs_profile_sha256:b.pins.filesystem,
      actor_profile_dir:runtimePaths.actors,actor_profile_sha256:b.pins.actors,
      tokenizer_sha256:b.tokenizer_sha256,training_state_abi:sessionABI,binding_file:"runtime-binding.json",serving_qualified:false};
    need(equal(tools.native_runtime,metadata), "current runtime metadata differs");
  }
  async function validateJob(job, m, assets, data, options) {
    need(options.optedIn === true, "donor must explicitly opt in");
    const {job_sha256, ...body} = job;
    need(["inline", "staged"].includes(job.verification_schedule === undefined ? "inline" : job.verification_schedule),
      "unsupported verification schedule");
    need(["cpu", "gpu"].includes(job.replay_device === undefined ? "cpu" : job.replay_device),
      "unsupported native replay device");
    const chunk = job.upload_chunk_bytes === undefined ? 0 : job.upload_chunk_bytes;
    need(Number.isSafeInteger(chunk) && chunk >= 0 && chunk <= 16 * 1024 * 1024, "invalid upload chunk budget");
    need(job.format === "tern-agent-job-v1" && job_sha256 === options.expectedJobSha256 &&
         await digest(body) === job_sha256, "job hash/format mismatch");
    await checkPackage(m, assets, options.currentPackageId, {forTraining:true});
    need(job.training_state_abi === m.training_state_abi, "training-state ABI mismatch");
    if (m.format === sessionFormat) need(job.opts.split(" ").includes("mixed=0"), "Session2 tapes require mixed=0");
    need(job.package_id === options.currentPackageId, "stale package/base");
    need((options.now === undefined ? Date.now() / 1000 : options.now) < job.expires_at, "expired job");
    need(equal(await files(data), job.dataset) && await digest(job.dataset) === job.dataset_sha256, "dataset hash mismatch");
    await checkDataset(job, m, data);
    need(await digest(m.capabilities) === job.capabilities_sha256 && equal(m.replay_pins, job.replay_pins) &&
         equal(m.evaluation_pins, job.evaluation_pins), "protected pins changed");
    const allowed = Object.keys(m.files).filter(n => m.files[n].role !== "protected").sort();
    need(equal(allowed, job.allowed_files), "mutable allowlist changed");
    return {jobSha256: job_sha256, packageId: m.package_id, validated: true, webgpuCertified: false};
  }
  async function validateUpdate(job, original, update) {
    need(equal([...update.keys()].sort(), job.allowed_files), "upload must contain exactly allowed state");
    for (const [n, b] of update) {
      if (n.endsWith(".npy")) {
        const a = await npySource(original.get(n)), u = await npySource(b);
        need(a.dtype === u.dtype && equal(a.shape, u.shape), "mutable numpy format changed");
      } else need(await fileSha(b) === await fileSha(original.get(n)), "nonnumeric learned state changed");
    }
    return {updateSha256: await digest(await files(update)), webgpuCertified: false};
  }
  function trainingArgs(job, dirs) {
    // Serialization of crowd.llm_jobs.job_args, covered by cross-language parity.
    const allowed = new Set(["etrit", "mixed", "dlen", "dblock", "mask_id", "lr", "egamma", "gamma",
      "attn", "attn_chunk", "layer_recompute"]);
    const seen = new Set(), opts = job.opts.split(" ").filter(Boolean);
    for (const option of opts) {
      const [key, value, extra] = option.split("=");
      const valid = key === "attn" ? ["stored", "recompute"].includes(value) : /^\d+$/.test(value);
      need(allowed.has(key) && valid && extra === undefined && !seen.has(key), "unsafe trainer option");
      if (key === "etrit") need(value === "0" || value === "1", "unsupported embedding optimizer mode");
      if (key === "layer_recompute") need(value === "0" || value === "1", "unsupported layer recomputation mode");
      if (key === "attn_chunk") need(Number(value) <= 32768, "attention chunk exceeds trainer bound");
      seen.add(key);
    }
    return ["train", dirs.run, `from=${dirs.state}`, "from_opt=1", `data=${dirs.data}`,
      `starts=${dirs.data}/starts.npy`, "batch=1", `seq=${job.seq}`, `tokens=${job.steps * job.seq}`,
      "sched=wsd", "warmup_tokens=0", `ckpt_every=${job.steps}`, `eval_tokens=${job.seq}`, "resume_dir=0",
      `seed=${job.seed}`, ...opts];
  }
  const api = {canonical, digest, files, checkManifest, checkPackage, validateJob, validateUpdate, trainingArgs, trainingFiles,
    tensorFormat:npySource};
  g.AgentPackage = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
