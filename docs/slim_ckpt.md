# Slim inference-only checkpoints

An integer hybrid checkpoint (`examples/hybrid_int_train.tern`'s `RUN/step_NNNNN`) holds the training state next to
the weights: the rule's `.m`, `.ct`, `.r2hi` / `.r2lo` per tensor, and a trit E's `.tacc` / `.tst` / `.tr2*`
(about 1 GB for the 225.6M-parameter next6 model). Inference reads only, per matrix, the int8 copy
W8 = rshr(P, 8) of the int16 master P (`tern/intref_hybrid.py` `w8`), the int64 Q32 row scale `NAME.e.npy`, and the
int64 Q16 gains. The slim export keeps exactly these:

| file | content |
|---|---|
| `cfg.npy`, `groups.npy`, `qlevels.npy`, `rope.npy`, `window.npy`, `diffusion.npy` (a `mixed=` run's mask id and sampler settings), `tokenizer.json` | the run's, byte for byte (those that exist) |
| `step_NNNNN/NAME.t5` | W8 as packed trits (5 per byte, `.t5` of `tern/storage.py`) when every W8 is -1, 0 or +1: trit E |
| `step_NNNNN/NAME.w8.npy` | W8 as int8 otherwise (`pack` checks \|W8\| <= 127, so nothing saturates) |
| `step_NNNNN/NAME.e.npy`, the gains | byte for byte |

```sh
uv run python scripts/slim_ckpt.py pack RUN/step_NNNNN build/NAME-slim        # + NAME-slim.tar.zst / .tar.xz
uv run python scripts/slim_ckpt.py unpack build/NAME-slim.tar.zst build/NAME-full
uv run python scripts/slim_ckpt.py verify RUN/step_NNNNN build/NAME-full       # W8, e, gains, run files equal
uv run python scripts/slim_ckpt.py logits RUN/step_NNNNN orig.npy --tokens 300 # the spec decoder's logits
```

`unpack` writes int16 masters P = W8 << 8: rshr(P, 8) = (256 W8 + 128) >> 8 = W8 exactly (not the original P, whose
low 8 bits only the training rule reads), so the unpacked directory is a checkpoint every inference path loads
as it is (chat, `hybrid_int_gen`, `intref_hybrid_decode`, modelbench, lens); none of them reads the training state.
It cannot resume training.

The tensor work is `examples/slim_ckpt.tern` (pack / unpack / verify; compiled and interpreted give the same bytes,
including its `.t5` writer: the compiled runtime reads `.t5` but has no `save_trits`). `scripts/slim_ckpt.py` makes
the directories, writes the README, runs tar / zstd / xz and the numpy spec decoder, and uploads (process spawning
and huggingface_hub: Python). Tests: `tests/test_slim_ckpt.py`.

next6 step 47616: 126.1 MB raw (E.t5 27.2 MB, int8 W8 89.6 MB, scales 1.8 MB, tokenizer 5.9 MB, groups 1.4 MB),
compressed sizes in the PR / the export's README.
