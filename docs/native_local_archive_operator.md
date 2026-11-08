# Local checkpoint 32 archive operator

The adapter implementation is separate from main's trusted local raw-checkpoint
GPU evaluation. Neither must wait for the other. This operator does not execute
the model, compile a binary, train, replay data, evaluate quality or enable serving.

The fixed request is `verification/native_local_archive_request_20261108.json`,
raw SHA256 `be47e900f47f97a31d5c349995da459e5fb4c456a862ecf655f4e0f4ce30053a`.
It selects checkpoint 32 from the completed 128-update run, initial raw binding
`4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6`,
and the separately pinned configuration, native execution and corrected completion
receipts. The selected update count is 32; it does not label checkpoint 128 as
the selected state. Trainer bytes are verified against the supplied raw pin.
Dataset identities come from those pinned execution receipts; this operation
does not rehash the training corpora or independently repeat numerical training.

The unused earlier preflight grant was revoked before it started. A fresh grant
then authorized one actual preflight: it passed in 3.863 seconds, peak group RSS
392704 KiB and minimum free memory 61%, with no stop or owned leftovers. Its
readiness raw SHA is `72e2e7df11e451f8624547b8f33dc89e333d1d5fdfc6a3b386bc9a0410f93b38`.
Exact small evidence is in `verification/native_step32_preflight_20261108/`.
The first separately granted materialization stopped at the RSS cap after
11.378 seconds: 534896 KiB peak against the 524288 KiB limit, minimum free memory
56%, terminated child and no owned leftovers. It wrote a partial manifest but
did not complete final verification. The preserved `step32_current_v1` is **not
a trusted current package**. Small stop evidence is in
`verification/native_step32_materialize_stop_20261108/`.
Each invocation needs a fresh explicit lease from the
main resource owner; `--lease` records that authorization and cannot obtain it.
The guard enforces CPU-only execution, group RSS at most 512 MiB and at least 25%
free memory. It caps preflight at 45 seconds and materialization at 90 seconds,
records terminal state and cleans only its owned session. A stop does not
authorize a retry. Preserve the incomplete output and request a new window.

From the adapter worktree, the completed preflight command was:

```sh
/Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/local_native_archive_guard.py preflight docs/verification/native_local_archive_request_20261108.json be47e900f47f97a31d5c349995da459e5fb4c456a862ecf655f4e0f4ce30053a build/native_training_archive/step32_preflight_v1 build/native_training_archive/step32_preflight_guard_v1 --lease MAIN_GRANTED_PREFLIGHT_WINDOW
```

Preflight validates full source/candidate inventories, typed native arrays and
explicit RUN metadata; it writes only small inventory/plan/observation/ready
receipts. The 8 GiB input budget permits bounded streaming of the actual model;
it does not allocate that much memory. The source and candidate are read-only.
The ready JSON's raw SHA is printed to stdout and must be reported alongside the
terminal guard receipt before requesting materialization. No current archive is
created by preflight.

The validator now streams every embedding master value in reads of at most
1 MiB instead of memory-mapping the full embedding. All typed-value checks are
retained. Because that changes a validator code hash, the old ready receipt must
not be edited or reused for materialization. The separately granted preflight_v2
passed in 3.814 seconds, peak RSS295152 KiB and minimum free memory59%, with no
stop or owned leftovers. Its candidate inventory, plan and observation are
byte-identical to the earlier preflight; the ready file captures the updated
validator code pins. Its raw SHA is
`02b9401233a616b52ddd072a14d75d07a6ce566ba3bcf9e787773c9a2568edf2`.
Exact small evidence is in `verification/native_step32_preflight_v2_20261108/`.
The separately granted materialization_v2 also passed in14.668 seconds, peak
522864 KiB group RSS,55% minimum free memory, no stop or owned leftovers. Its
verified current package ID is
`f58fd0371deea93e62b8d5a64d264319fecc69ffa2d59f37fc9a5e81fa90e363`;
evidence is in `verification/native_step32_archive_20261108/`. This command is
preserved as the completed operation, not authorization to retry or overwrite:

```sh
/Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/local_native_archive_guard.py materialize build/native_training_archive/step32_preflight_v2/ready.json 02b9401233a616b52ddd072a14d75d07a6ce566ba3bcf9e787773c9a2568edf2 build/native_training_archive/step32_current_v2 build/native_training_archive/step32_materialize_guard_v2 --lease MAIN_GRANTED_MATERIALIZATION_V2_WINDOW
```

Materialization checks the ready files and operator/validator code pins, rechecks
the local observation, preserves actual learned/optimizer state byte-for-byte,
copies fixed relative runtime assets and the original seal as provenance, then
verifies the complete current archive and unchanged input plan. It does not
reuse the old BOUND as current authority. Numerical replay, quality promotion,
serving, actors, latent execution, common adapters and live I/O remain false.

The local observer and guard have 13 passing CPU fixture cases (0.10 seconds),
covering selected/full-run counts, receipt and trainer tampering, source/clock
linkage, and simulated time/RSS/free-memory/observation failure termination.
These tests use a fake process and injected receipts; they do not claim actual
guarded model processing. The archive/launcher has its separate 49-case CPU
fixture result. Following the streaming change, all 63 combined CPU cases passed
in 18.09 seconds, including a last-chunk bad-trit refusal and an instrumented
assertion that reads stay at most 1 MiB and no whole-array loader is used.
Actual source processing now has the separately preserved
read-only preflight and materialization receipts. Subsequent native compilation
and one Metal inference through the current-marker entry point also passed,
including exact effective trace parity against a trusted raw run. Their scope
and separately guarded commands are in `native_current_qualification.md`.
