# Packed recurrent ReGLU weights

**The archives are not in git.** `inline.npz`, `token.npz` and `zero.npz` (39.4 MB each) live in the public Hugging
Face model repo [loveofdoing/ternary-recurrent-reglu](https://huggingface.co/loveofdoing/ternary-recurrent-reglu).
`uv run python -m tfs.reglu_weights` fetches them here and checks each against `manifest.json`'s SHA-256; the tests,
evaluators and `space/reglu` scripts call it themselves, and the tests skip when the archives can't be fetched.


The archives (fetched as above) are actual runnable weights. They contain
the bounded actor/transformer toy from
[PR #382](https://github.com/khalildh/ternary/pull/382), with 63-bit rounding and lossless encoding for
`tfs.packed_reglu.PackedNetwork`:

| File | Purpose | Bytes on disk |
| --- | --- | ---: |
| `inline.npz` | Addition skill between transformer layers | 39,393,871 |
| `token.npz` | Token-boundary skill baseline | 39,380,321 |
| `zero.npz` | Disabled-skill control | 39,383,902 |

The toy has four width-128 blocks, bounded actors, a 160-token cache and one
addition skill. These files are not the full production language model or its
complete skill collection. There is no new training or checkpoint change.
`manifest.json` pins the immutable Hugging Face revision and versioned remote
paths, archive and decoded program hashes, regenerated provenance files,
build-source hashes, checkpoint, storage counts and successful lossless round trips.
The inline program has 6,017,537 gates (1.85% more than the historical version).
The rounding contract is `0 <= a <= INT64_MAX - 2**31`, including its rounding offset.

Fetch current provenance with `python -m tfs.reglu_weights --provenance`.
`python -m tfs.reglu_weights --legacy40` fetches the original three programs to
`build/reglu_round40`, using the separate revision-pinned `manifest-round40.json`.
Use those historical programs for the paper's original performance and proof
measurements. Old source-assignment addresses do not apply to the new program;
use the regenerated provenance. See [the 63-bit report](../../../docs/round63_interventions.md).

## Run from a checkout

Use Python 3.11+, NumPy and clang. The executor builds its small generic C kernel
on first use. Run these commands from the repository root:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.packed_reglu run examples/weights/recurrent_reglu/inline.npz
python -m tfs.packed_reglu run examples/weights/recurrent_reglu/inline.npz --delta 1
```

The default dependent chain returns answer token ID 72 (encoded result 9).
Changing the targeted actor's skill result by one changes the final answer to token ID 59
(encoded result 10). The command reports the entire generated token stream,
microtick count, and halted state.

Each ZIP archive expands once into about **139 MB of packed arrays**. Execution
reads uint32 connections and one-bit signs directly. It does not rebuild the
451 MB int64 program. Integer constants remain int64, and the activation
workspace is about 49.6 MB. A 39.4 MB file therefore does not mean a 39.4 MB
running process.

## Reproduce the comparison

The explicit `unpack` command reconstructs the old program for reference testing;
packed inference never calls it. The committed weights suffice to reconstruct
the comparison without another checkpoint or dataset download (the numerical
comparison applies to these regenerated programs; historical timings do not):

```sh
python -m tfs.packed_reglu unpack examples/weights/recurrent_reglu/inline.npz build/packed_reference/inline
python -m tfs.packed_reglu unpack examples/weights/recurrent_reglu/token.npz build/packed_reference/token
python -m tfs.packed_reglu unpack examples/weights/recurrent_reglu/zero.npz build/packed_reference/zero
python -m tfs.packed_reglu_eval --reference build/packed_reference --out build/packed_comparison
python -m pytest -n0 -q -rs tests/test_packed_reglu.py
```

Tests also accept `TERN_PACKED_REFERENCE` pointing to the original PR #382 export
directory. That independent original-artifact path was used for the recorded
comparison. See [format, measurements and limitations](../../../docs/tfs_packed_reglu_toy.md).

## Metal GPU executor

The same archives also run directly through `MetalPackedNetwork` on Apple GPUs:

```sh
unset TERN_NO_GPU
python -m tfs.packed_reglu_gpu examples/weights/recurrent_reglu/inline.npz
python -m tfs.packed_reglu_gpu_eval --out build/packed_gpu_comparison
```

The runner prints the Metal device and completed command-buffer count. It raises
an error if GPU execution is unavailable; it does not fall back to CPU. See the
[GPU implementation and CPU comparison](../../../docs/tfs_packed_reglu_gpu_toy.md)
for exactness tests, measured speed, memory overhead and synchronization details.

## Standalone C export

`python -m tfs.reglu_export examples/weights/recurrent_reglu/inline.npz build/exact-inline`
emits the full inline toy as direct checked C instructions. Build it with
`python build/exact-inline/build.py`; the resulting program runs without the
archive or repository's graph executor. See the [exact exporter and CPU
comparison](../../../docs/tfs_reglu_export.md) for standalone execution,
per-tick equivalence tests, speed and memory measurements.
