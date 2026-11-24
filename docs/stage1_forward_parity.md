# Full raw896 training-forward versus incremental decoder diagnostic

This frozen diagnostic compares the actual D768/L12/V179334/NG246 model on
identical held-out prefixes using one shared frozen parameter object. It calls
HM.forward (with only the last target supervised), saves every layer's final
residual row, then recomputes its ordinary head on the unchanged tape because
CE overwrites LOG/GL with gradients. The incremental path feeds one identical
token at a time, with prefill disabled, and saves all12 layer rows plus embedding,
all179334 token logits and all246 group scores. No runtime/model/trainer changes,
optimizer, latent module, Q circuit, forced policy target or weight update occurs.

Source RUN metadata remains B4/T512, qlevels4, integer RoPE1, trained T01024,
YaRN8192, KVQ4. Decoder probabilities use pbits15 and actual padding. The HM
context is B1/exact prefix N; context length is not substituted for trained T0.
Direct inference-only metadata configuration loads window/rot/codegate/rope-global
settings from the actual STEP/RUN hierarchy without importing the trainer. Inference contexts share derived
weight buffers without modifying the frozen parameters.

Gold prefixes are reconstructed from the original verified VALID records,
including BOS/user/assistant framing and the actual native argument opener.
The source document hash, split span, body/index agreement and gold call bytes
are checked. Four positions are pinned:

- spell31 after opener: N16, target177341 (d), observed177342 (e).
- VM factorial42 after opener: N18, target/observed177437.
- VM factorial42 at the first instruction divergence: N23, target177460,
  observed177452. The earlier actual/gold prefixes agree exactly.
- SHA55 after opener: N121, target178302 (dc), actual raw896 prediction178338
  (another opener). The earlier raw512 GO178339 remains a separate historical
  score comparator; it is not relabeled as raw896 behavior.

The complete paired token/group scores determine the entire grouped joint
readout. A separate reference check computes both full Q30 probability vectors
with the existing independent integer softmax specification, excluding actual
padding within each group while keeping group probabilities unchanged. It
compares their argmax to the existing native grouped GPU sampler and records
both group and token scores/probabilities for the gold and observed wrong token.
Raw token-logit maxima alone do not determine the grouped argmax. This proves
numerical equivalence only at the pinned positions; it does not infer learned
skill quality or equivalence across all contexts/masks.

The metadata stage never hashes model payloads. It copies the previously
verified raw896443-file inventory (ebe6bde4...) as inherited evidence. The
leased native phase reauthenticates all original source bytes in its monitored
child before execing the native binary in that same process group. Source
size/mtime/inode snapshots cover every STEP file and every present FIXED RUN
metadata member before/after. No checkpoint output is written. The guard reuses
the hardened pilot observer/cleanup implementation, explicitly sets NO_GPU0,
DEVICEgpu and both trace controls, and requires readiness plus named Metal
kernel-dispatch records. Compile is separately capped60s/1GiB, native run
60s/4GiB with25%free floor/heap512/four threads, and offline check30s/1GiB.
Every attempt requires fresh log/evidence/output names and never retries itself.

Source is provisional raw896; no source selection, quality promotion or serving
binding is changed. The four prefixes total 178 tokens, with largest full-context row count 121.
The 4 GiB bound applies to sampled process-group RSS. Metal shares memory with
the host, so system-wide free memory is recorded separately.


The first v2 native attempt stopped after the spell decoder capture, before any
HM.forward layer ran: rt_metal refused a no-copy mapping while binding the first
w2h call. No parity conclusion follows. Source authentication and stat checks
passed;4.699s/min38%free, no surviving process. The saved spell decoder argmax
177342 matches the earlier raw896 trace. The next diagnostic adds failure-only
mapping metadata (exact kernel argument/shape/base/end/bytes/heap-window status
and device limits), plus tensor dimensions before first sync. It changes no
allocation, kernel, mathematical operation, model setting or execution order.
The first compiled binary/output remain preserved; v3 has a fresh binary path
and evidence directory.

The v3 failure-only trace identified an invalid `w2h.WH` tensor descriptor,
with a corrupted length before mapping. The v4 shape checkpoints proved the
first mutation occurred during the first incremental feed. Source inspection
found the harness accidentally imported `latent_phase_io` and thus the trainer,
whose top-level setup enables the gathered training head. This allocated a
729-column decoder LOG buffer for a 179334-token write. Those failed attempts
were invalid diagnostics, not evidence about the trained weights or an
allocator capacity/GC defect. The corrected probe configures the profile directly,
asserts complete token/group buffer widths, and retains the descriptor checks.
Decoder construction also refuses a gathered-head context before allocation;
ordinary correctly configured inference behavior is unchanged.


## Raw896 result on Metal

The corrected v5 probe ran on Apple M4 Pro with `TERN_NO_GPU=0`. Native execution
completed in 5.423 seconds with 27,114 named kernel dispatches, sampled peak
process-group RSS of 452,336 KiB, and minimum system-wide free memory of 34%.
The run authenticated all 443 checkpoint members and verified source file stats
before and after. All 51 pairs of derived half-weight descriptors remained valid
across the four probes. No checkpoint was written.

For all four prefixes, the independent reference confirmed bit-exact agreement
of the embedding and all 12 final-position layer residuals, all 179,334 token
logits, all 246 group scores, and the complete padding-adjusted Q30 joint
readout. Native greedy matched the reference. Gold and observed tokens in each
row belong to the same group.

| Frozen VALID position | Gold token | Native greedy | Gold joint Q30 | Greedy joint Q30 | Greedy minus gold token score, Q16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spell `dz`, after opener | 177341 `d` | 177342 `e` | 32,912,348 | 245,106,559 | 131,595 |
| VM factorial, after opener | 177437 | 177437 | 1,058,074,174 | 1,058,074,174 | 0 |
| VM factorial, first divergence | 177460 | 177452 | 16,150,489 | 585,875,840 | 235,357 |
| SHA `dc…`, after opener | 178302 `dc` | 178338 opener | 1,837,587 | 94,241,861 | 258,045 |

At the SHA position the earlier GO comparator 178339 has joint Q30 probability
56,934,747 and token score 267,562. For spelling, VM divergence and SHA, the
wrong next-token ranking is already present in the training forward on the
same prefix. The measurements localize those decisions to model scoring and
leave later generation steps and other contexts outside the comparison.

The first independent checker invocation failed to import the checkout's
`tern` package. The corrected invocation supplied the checkout on `PYTHONPATH`,
reused the saved arrays, and passed in 0.337 seconds. The guard now records that
path for the check stage. The [evidence manifest](verification/stage1_forward_parity_896_20261108/manifest.json)
pins the saved arrays, compressed Metal log, source authentication, plan, and
both checker receipts. It also records all three earlier failed harness runs.
