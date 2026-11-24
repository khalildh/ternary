// Prepare a mixed WASM64 job from already supplied bytes. The public worker
// route remains closed until a protected native replay qualifies the profile.
(function (g) {
  "use strict";
  const Package = typeof module !== "undefined" && module.exports ? require("./agent_package.js") : g.AgentPackage;
  const Args = typeof module !== "undefined" && module.exports ? require("./agent_mixed_job_args.js") : g.AgentMixedJobArgs;
  const ABI = "integer-hybrid-joint-mixed-buckets-v1";
  const GRADIENT = "phase_stride65_global_v1";
  const FORMAT = "tern-agent-mixed-browser-mechanics-job-v1";
  const ARTIFACTS = ["kernels.wgsl", "latent_mixed_train.js", "latent_mixed_train.wasm"];
  const DIRS = Object.freeze({state: "/mixed/source", inputs: "/mixed/inputs", out: "/run/mixed"});
  const need = (ok, message) => { if (!ok) throw new Error(message); };
  const equal = (a, b) => Package.canonical(a) === Package.canonical(b);
  const shaPin = value => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);

  async function inventory(files, byteLimit) {
    need(files instanceof Map && Number.isSafeInteger(byteLimit) && byteLimit > 0, "bounded mixed browser inventory required");
    let size = 0;
    for (const bytes of files.values()) {
      need(bytes instanceof Uint8Array, "mixed browser member must be bytes");
      size += bytes.byteLength;
      need(size <= byteLimit, "mixed browser byte budget exceeded");
    }
    return Package.files(files);
  }

  async function prepare(job, sourceFiles, inputFiles, artifacts, trusted) {
    need(Package && Args, "mixed browser validators must be loaded first");
    need(trusted.optedIn === true, "explicit mixed browser opt-in required");
    const {browser_job_sha256, ...body} = job;
    need(job.format === FORMAT && job.executor_profile === "wasm64-webgpu-mixed-v4-experimental-v1" &&
         job.training_state_abi === ABI && job.gradient_counter_profile === GRADIENT &&
         job.qualification === "unqualified-browser-mechanics" && job.browser_execution_enabled === false &&
         job.donor_admission === false && shaPin(trusted.expectedBrowserJobSha256) &&
         browser_job_sha256 === trusted.expectedBrowserJobSha256 && await Package.digest(body) === browser_job_sha256,
         "mixed browser job pin or profile differs");
    const native = job.native_job;
    const {job_sha256, ...nativeBody} = native;
    need(shaPin(trusted.expectedNativeJobSha256) && job_sha256 === trusted.expectedNativeJobSha256 &&
         await Package.digest(nativeBody) === job_sha256 && native.source_package_id === trusted.currentPackageId,
         "mixed native replay identity differs");
    const args = Args.trainingArgs(native, DIRS);

    const sourceInventory = await inventory(sourceFiles, native.max_package_bytes);
    need(await Package.digest(sourceInventory) === native.source_state_inventory_sha256,
         "mixed source inventory differs");
    const manifestBytes = sourceFiles.get("agent-package.json");
    need(manifestBytes && manifestBytes.length <= 1 << 20, "mixed source manifest required");
    const manifest = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(manifestBytes));
    const {package_id, ...packageBody} = manifest;
    need(manifest.format === "tern-agent-mixed-source-package-v1" && manifest.kind === "unqualified-mixed-v4-source" &&
         manifest.qualification === "unqualified-source-snapshot" && manifest.training_state_abi === ABI &&
         manifest.gradient_counter_profile === GRADIENT && package_id === trusted.currentPackageId &&
         await Package.digest(packageBody) === package_id && equal(manifest.profile, native.source_profile) &&
         equal(manifest.continuation, native.source_continuation) &&
         manifest.replay_pins.mixed_trainer_sha256 === native.trainer_sha256,
         "mixed source manifest or continuation differs");
    const expectedSource = Object.fromEntries(Object.entries(manifest.files).map(([name, item]) =>
      [name, {size: item.size, sha256: item.sha256}]));
    const {"agent-package.json": manifestEntry, ...mountedSource} = sourceInventory;
    need(equal(mountedSource, expectedSource), "mixed source manifest member bytes differ");

    const inputInventory = await inventory(inputFiles, native.max_input_bytes);
    need(equal(inputInventory, native.inputs.files) && await Package.digest(inputInventory) === native.inputs.inventory_sha256,
         "mixed input inventory differs");
    const artifactInventory = await inventory(artifacts, job.max_artifact_bytes);
    need(equal(Object.keys(artifactInventory).sort(), ARTIFACTS) && equal(artifactInventory, job.artifact_files) &&
         shaPin(trusted.expectedArtifactInventorySha256) &&
         job.artifact_inventory_sha256 === trusted.expectedArtifactInventorySha256 &&
         await Package.digest(artifactInventory) === job.artifact_inventory_sha256,
         "mixed browser artifact inventory differs");

    // Stage data for the existing trainer worker message shape. The pinned
    // program files stay separate because that worker has a fixed legacy glue
    // entry point. Consumers own these byte buffers until they are transferred.
    const files = [];
    for (const [name, bytes] of sourceFiles) files.push([`${DIRS.state}/${name}`, bytes]);
    for (const [name, bytes] of inputFiles) files.push([`${DIRS.inputs}/${name}`, bytes]);
    return {
      qualification: job.qualification,
      browserExecutionEnabled: false,
      donorAdmission: false,
      artifactInventory,
      program: {glue: artifacts.get("latent_mixed_train.js"), wasm: artifacts.get("latent_mixed_train.wasm")},
      artifactInventorySha256: job.artifact_inventory_sha256,
      sourceInventory, inputInventory,
      limits: {package: native.max_package_bytes, input: native.max_input_bytes},
      trainerMessage: {
        env: {TERN_DEVICE: "gpu", TERN_NO_GPU: "0", TERN_GPU_RESIDENT: "1", TERN_THREADS: "1"},
        wgsl: new TextDecoder("utf-8", {fatal: true}).decode(artifacts.get("kernels.wgsl")),
        files, args, probe: false,
        job: {job_sha256: browser_job_sha256, native_job_sha256: job_sha256, package_id},
      },
      finalCheckpoint: `${DIRS.out}/step_${native.source_continuation.global_steps + native.steps}`,
    };
  }

  async function collectUpdate(prepared, workerResult) {
    const identity = prepared.trainerMessage.job;
    const stats = workerResult.stats;
    need(workerResult.code === 0 && workerResult.gpu && stats && stats.phase === "training" &&
         Number.isSafeInteger(stats.launches) && stats.launches > 0 && stats.job_sha256 === identity.job_sha256 &&
         stats.package_id === identity.package_id, "mixed worker result lacks bound training telemetry");
    need(Array.isArray(workerResult.files), "mixed worker files required");
    const source = new Map(), inputs = new Map(), final = new Map(), seen = new Set();
    const finalPrefix = prepared.finalCheckpoint + "/";
    for (const [path, bytes] of workerResult.files) {
      need(typeof path === "string" && !seen.has(path), "duplicate or malformed mixed worker path");
      seen.add(path);
      if (path.startsWith(DIRS.state + "/")) source.set(path.slice(DIRS.state.length + 1), bytes);
      else if (path.startsWith(DIRS.inputs + "/")) inputs.set(path.slice(DIRS.inputs.length + 1), bytes);
      else if (path.startsWith(finalPrefix)) final.set(path.slice(finalPrefix.length), bytes);
      else need(path.startsWith(DIRS.out + "/"), "mixed worker returned a foreign path");
    }
    need(equal(await inventory(source, prepared.limits.package), prepared.sourceInventory),
         "mixed worker changed source bytes");
    need(equal(await inventory(inputs, prepared.limits.input), prepared.inputInventory),
         "mixed worker changed input bytes");
    need(final.has("bucket.meta.npy") && final.has("bucket.cursors.npy") && final.has("policy.json"),
         "mixed worker omitted the cumulative final checkpoint");
    const finalInventory = await inventory(final, prepared.limits.package);
    return {
      files: final,
      submission: {
        format: "tern-agent-mixed-browser-update-v1",
        browser_job_sha256: identity.job_sha256, native_job_sha256: identity.native_job_sha256,
        source_package_id: identity.package_id, artifact_inventory_sha256: prepared.artifactInventorySha256,
        submitted_inventory_sha256: await Package.digest(finalInventory),
        browser_profile_verified: false, donor_admission: false,
      },
    };
  }

  const api = {prepare, collectUpdate};
  g.AgentMixedBrowser = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
