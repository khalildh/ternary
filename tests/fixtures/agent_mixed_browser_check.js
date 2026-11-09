"use strict";
const assert = require("node:assert/strict");
if (!globalThis.crypto) globalThis.crypto = require("node:crypto").webcrypto;
const Browser = require("../../crowd/static/agent_mixed_browser.js");
const input = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const bytes = value => new Map(Object.entries(value).map(([name, hex]) => [name, Buffer.from(hex, "hex")]));

(async () => {
  const source = bytes(input.source), data = bytes(input.data), artifacts = bytes(input.artifacts);
  const staged = await Browser.prepare(input.job, source, data, artifacts, input.trusted);
  assert.equal(staged.trainerMessage.files.length, source.size + data.size);
  assert(staged.trainerMessage.files.every(([name]) => name.startsWith("/mixed/source/") || name.startsWith("/mixed/inputs/")));
  assert.equal(staged.trainerMessage.wgsl, artifacts.get("kernels.wgsl").toString("utf8"));
  assert.equal(staged.program.wasm, artifacts.get("latent_mixed_train.wasm"));
  assert.equal(staged.trainerMessage.env.TERN_DEVICE, "gpu");
  assert.equal(staged.trainerMessage.env.TERN_NO_GPU, "0");
  assert.equal(staged.trainerMessage.job.native_job_sha256, input.trusted.expectedNativeJobSha256);
  await assert.rejects(Browser.prepare(input.job, source, data, artifacts, {...input.trusted, optedIn: false}), /opt-in/);
  artifacts.set("kernels.wgsl", Buffer.from("tampered shader"));
  await assert.rejects(Browser.prepare(input.job, source, data, artifacts, input.trusted), /artifact inventory/);
  // Synthetic worker reply exercises packet assembly only.
  const files = [...staged.trainerMessage.files, ...[...bytes(input.donor)].map(([name, data]) =>
    [`${staged.finalCheckpoint}/${name}`, data])];
  const result = {code: 0, files, gpu: {adapter: "synthetic fixture"}, stats: {phase: "training", launches: 1,
    job_sha256: staged.trainerMessage.job.job_sha256, package_id: staged.trainerMessage.job.package_id}};
  const update = await Browser.collectUpdate(staged, result);
  assert.equal(update.files.size, Object.keys(input.donor).length);
  const changed = files.map(([name, data], i) => [name, i === 0 ? Buffer.from("tampered source") : data]);
  await assert.rejects(Browser.collectUpdate(staged, {...result, files: changed}), /changed source bytes/);
  await assert.rejects(Browser.collectUpdate(staged, {...result, stats: {...result.stats, phase: "startup"}}), /telemetry/);
  console.log(JSON.stringify({args: staged.trainerMessage.args, finalCheckpoint: staged.finalCheckpoint,
    closed: !staged.browserExecutionEnabled && !staged.donorAdmission, tamperRejected: true, optOutRejected: true,
    submission: update.submission}));
})().catch(error => { console.error(error); process.exitCode = 1; });
