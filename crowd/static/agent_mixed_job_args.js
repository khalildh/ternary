// Serialization only. Native job validation and browser execution admission
// are separate; this module does not load a trainer or grant donor consent.
(function (g) {
  "use strict";
  const need = (ok, why) => { if (!ok) throw new Error(why); };
  function trainingArgs(job, dirs) {
    need(job.format === "tern-agent-mixed-native-mechanics-job-v1" &&
         job.executor_profile === "native-exact-mixed-v4-continuation-v1" &&
         job.training_state_abi === "integer-hybrid-joint-mixed-buckets-v1" &&
         job.gradient_counter_profile === "phase_stride65_global_v1" &&
         job.browser_profile_verified === false && job.quality_promotion === false,
         "unsupported mixed argument profile");
    need(Number.isSafeInteger(job.steps) && job.steps > 0 && job.steps <= 100 &&
         Number.isSafeInteger(job.ckpt_every) && job.ckpt_every >= 0 && job.ckpt_every <= 10000,
         "bounded mixed job steps/cadence required");
    for (const name of ["state", "inputs", "out"])
      need(typeof dirs[name] === "string" && dirs[name].length > 0 && !dirs[name].includes("\0"), "invalid mixed job path");
    need(typeof job.source_state_inventory_sha256 === "string" &&
         /^[a-f0-9]{64}$/.test(job.source_state_inventory_sha256), "invalid mixed source byte pin");
    const profile = job.source_profile, seeds = profile.seeds_i64_decimal, lr = profile.learning_rate_i64_decimal;
    need(Array.isArray(seeds) && seeds.length === 2 && seeds.every(x =>
      typeof x === "string" && /^(0|-?[1-9][0-9]*)$/.test(x) && BigInt(x) >= -6078832729528464400n &&
      BigInt(x) <= 6078832729528464400n), "mixed native seed range/encoding");
    need(typeof lr === "string" && /^(0|[1-9][0-9]*)$/.test(lr) && BigInt(lr) < 2147483648n,
         "mixed native learning-rate range");
    const input = dirs.inputs.replace(/\/+$/, "");
    return ["latent-mixed-experimental", dirs.state, `${input}/schedule.logical.json`,
      `${input}/schedule.mapping.json`, dirs.out, String(job.steps), "enable_mixed=1", "from_opt=1",
      `profile=${input}/dataset.profile.json`, `source_inventory_sha256=${job.source_state_inventory_sha256}`,
      "etrit=1", `base_seed=${seeds[0]}`, `seed=${seeds[1]}`, `lr=${lr}`,
      `ckpt_every=${job.ckpt_every}`, "attn=recompute", "attn_chunk=128", "layer_recompute=1"];
  }
  const api = {trainingArgs};
  g.AgentMixedJobArgs = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
