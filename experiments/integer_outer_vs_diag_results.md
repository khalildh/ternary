# Small integer FFN comparison: full outer, elementwise, and hybrid

The Python integer reference trains three FFNs with the same attention, corpus
windows, update rule, and parameter count. All use two separately normalized,
integer-quantized code branches:

| Mode | Code width per branch | Active products | FFN weights per layer |
| --- | ---: | ---: | ---: |
| Full outer | 12 | 12×12 = 144 | 10,752 |
| Elementwise | 56 | 56 matching pairs | 10,752 |
| Hybrid | 32 | 9×9 cross block + 23 matching pairs = 104 | 10,752 |

Each complete model has 70,976 parameters. The structured modes use the same
integer cube scaling, rounding, backward rule, and optimizer as the full mode.
Initialization uses float weights, as the existing integer trainer does; all
training steps are integer. The C initialization is scaled for the different
number of active products (elementwise `sqrt(56)`, hybrid `32/sqrt(104)`).

The data is the 21 MB `data/TinyStoriesV2-GPT4-valid.txt` file interpreted as
UTF-8 bytes (256-token vocabulary). The first 90% is a training source; the
last 10% is held out. Each run trains for 1,000 steps of four 64-byte windows
(256,000 byte tokens); validation is the first 32,768 bytes of the held-out
portion. The model has two 64-wide layers and four attention heads. Within a
seed, the attention and embedding start from identical weights and the three
runs see identical sampled windows. The full and elementwise FFN output RMS at
initialization was 0.075–0.083 across modes and seeds.

| Seed | Full outer loss | Elementwise loss | Hybrid loss |
| ---: | ---: | ---: | ---: |
| 0 | 1.73292 | 1.75733 | 1.73095 |
| 1 | 1.65916 | 1.73521 | 1.77360 |
| 2 | 1.65956 | 1.67949 | 1.67041 |
| 3 | 1.68015 | 1.68181 | 1.72766 |
| **Mean** | **1.68295** | **1.71346** | **1.72565** |

The full outer FFN has the lowest four-seed mean. The hybrid wins one seed
against full outer but has the highest mean. This is evidence
for this small integer setup, not a result for the 768-wide, 80×80 checkpoint.
The dataset is small, validation is one fixed byte span, and the reference CPU
runtime is not a hardware performance benchmark. A larger matched run is
needed before claiming a general quality advantage.

The [parity test](../tests/test_hybrid_diag_reference.py) verifies bit-for-bit
equality of logits, loss, and every integer gradient between each structured
mode and a full cube with unused pair columns zero.

The first three hybrid seeds were run concurrently. Training state and random
streams are separate per seed, so validation losses can be compared, but
wall-clock timings are excluded from the comparison. Seed 3 ran one mode at a
time, in the order full outer, elementwise, hybrid.

## Four-times-token run

Seed 0 was also trained for 4,000 steps (1,024,000 byte tokens) per mode, one
mode at a time in the order full outer, elementwise, hybrid. All other model,
data, batch, context, and validation settings are unchanged. The longer run
uses 400 warmup steps because the benchmark sets warmup to 10% of training,
versus 100 warmup steps in the 1,000-step runs. Thus its final loss should not
be interpreted as a continuation of the shorter run's exact trajectory.

| Steps | Full outer loss | Elementwise loss | Hybrid loss |
| ---: | ---: | ---: | ---: |
| 4,000 | **1.50692** | 1.53376 | 1.51050 |

The hybrid trails full outer by 0.00359 nats per byte and beats elementwise
by 0.02325. This is a single seed on one held-out byte span.

To reproduce a run, use the same `--text-path` for all modes and repeat for
seeds 0, 1, 2, and 3:

```sh
uv run python experiments/integer_outer_vs_diag.py --mode outer \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 1000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode diag \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 1000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode hybrid \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 1000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
```
