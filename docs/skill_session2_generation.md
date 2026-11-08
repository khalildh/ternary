# Free generation through the native Session2 package

`examples/skill_session2_generate.tern` runs the actual full D768/L12 transformer
and compiled Session2 runtime on Metal. The checkpoint must first pass
`scripts/stage1_native_binding.py --verify CHECKPOINT`. The program then uses
that package's relative `native_session/` and `native_calls/` directories.

```sh
TERN_DEVICE=gpu ./skill_session2_generate CHECKPOINT PREFIXES.npy LENGTHS.npy CASE OUTPUT.npy BUDGET
```

The prefix starts with one explicit MODEL BOS0. Remaining prompt tokens are
opaque, so user-supplied native/control marker IDs cannot execute a skill. After
the prefix every consumed token comes from the previous GPU decoder sample;
the compiled force bit determines its MODEL/forced source. The host does not
select an opener, operation, argument or return value. The call ledger admits
at most four native calls, and the exact ten-capability profile keeps actor,
provider and latent namespaces blocked.

Each raw token advances the language decoder exactly once. A generated
conversation END stops only when it is MODEL-written and outside a native
owner. Forced END-like bytes and literal base END tokens inside an owned field
cannot terminate generation. A GPU assertion checks every unforced sample
against the selected deny mask, and every forced sample against the circuit's
forced token. The trace records consumed token/source, sample/control, events,
ownership, admissions, call ledger and actual model position. Outputs preserve
their fixed allocation; `.progress` declares the valid prefix of trace rows.

The sealed package
`4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6`
passed the eight previously frozen held-out calculator/sort questions in genuine
free generation: **8/8 correct answers, 6/8 exact native call sequences**. One
answer was produced without calling a tool; another used a different call
sequence. Thus answer success is not identical to executing the target graph.
All cases ended normally under a192 generated-position budget. Total49.74s,
minimum35% free memory, peak process-group RSS2.13GiB. This preserves the
previous narrow trained baseline; it is not evidence that all ten local
capabilities have been learned or that language quality improved.

Separately, supplied-action caller conformance through the newly packaged
assets reproduced all32 trace columns at93 positions and the complete call
ledger exactly. That run took14.81s with minimum36% free memory. It checks
packaging/runtime equivalence, not learned invocation.

Raw local proofs remain at `build/stage1/local_native_generation_v1/` and
`build/stage1/bound_native_conformance_v1/`. A small interpreter control probe
covers MODEL BOS, opaque prompt roles, actual sampled versus forced sources,
and END handling. The full native eight-case evaluation exercises those same
kernels in the GPU model/runtime path. The full pre-merge suite was skipped at
the user's instruction.
