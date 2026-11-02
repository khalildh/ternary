# Crowd training: volunteers train the model over the internet

Can other people help train the model by running a worker that a website coordinates? Yes, and integer ternary
training suits it better than float training does. This page has three parts: the design, a simulation that
measures what distributing the training costs, and a working prototype (a coordinator with a status page, a
volunteer worker, and the coordinator's checks).

**Short answer.**

- **Results can be checked exactly.** Training is integer and deterministic, so a job's result is a pure function of
  (checkpoint, job). The coordinator can replay any job and compare SHA-256 hashes. A lazy or malicious volunteer is
  caught the first time a replay hits one of their results, and nothing is lost to float tolerances.
- **The volunteers can't exchange gradients every step over home internet.** They train locally for a number of
  steps, and the coordinator merges their copies once per round (local SGD / DiLoCo). The merge is done in the
  trit update's own continuous coordinate (λ below), and merging one copy alone returns it bit for bit.
- **What it costs** (simulation, all-trit MNIST net, [Results](#results)): with 4 workers syncing every 16 steps,
  accuracy at an equal number of examples is within about 0.3 points of exchanging gradients every step, with 16 times
  less communication. With 16 workers the gap is larger. The finer accumulator (F = 5) is required: with whole-level
  accumulators every method is worse ([Q6](research_q6_ternary_merging.md)).
- **The prototype runs:** `crowd/server.py` (coordinator, status page) and `examples/crowd_worker.tern` (volunteer).
  In a test run three volunteers trained the model over HTTP for four rounds while the coordinator caught and
  banned a fourth that sent back untrained checkpoints.

## Design

### Roles

```
           ┌──────────── coordinator (crowd/server.py + examples/crowd_tool.tern) ────────────┐
           │  round r: checkpoint C_r, K jobs (shard seed, update seed, local steps H)         │
           │  checks each result (format; replay with probability p) → merge → C_{r+1} → eval  │
           └─────▲───────────────┬───────────────────────────────────────▲───────────────────┘
     GET /api/job│      GET /ckpt/r                             POST /api/result
           ┌─────┴───────────────▼───────┐                 ┌───────────┴─────────────┐
           │ volunteer 1 (crowd_worker)  │       ...       │ volunteer N             │
           │ C_r → H local steps → C_r^k │                 │                         │
           └─────────────────────────────┘                 └─────────────────────────┘
```

- **Coordinator.** Holds the current checkpoint and the round's K jobs. It hands jobs to whoever asks, collects
  results, verifies them, merges the accepted ones into the next checkpoint and evaluates it. The website is its
  status page: rounds, test accuracy by round, volunteers and their verified and rejected jobs, the round's jobs,
  how to join, and an event log.
- **Volunteer.** A compiled tern program. It loops: ask for a job, download the round's checkpoint (once per round),
  train H local steps on batches drawn from the job's data seed, upload the trained checkpoint.
- **Jobs.** A job is `(round, steps, dseed, useed, t0, total)`. `dseed` picks the batches, `useed` seeds the
  update's stochastic rounding, and `t0 / total` give the position in the learning-rate schedule. Everything the
  result depends on is in the job and the checkpoint, so anyone can replay it.

### Why exactness matters here

Every operation in a training step is integer, and the trit update's randomness is a counter-based PRNG keyed by the
job's seeds. The interpreter defines the semantics, and both compilers (ARM64, and x86-64 by translation) and the
GPU kernels produce the same bits ([data_parallel.md](data_parallel.md): bit-identical for any worker count, with or
without the GPU). So:

- **Verification is a hash compare.** The coordinator replays a job and checks that the SHA-256 of its text equals
  the uploaded one. Float training can only check "close enough", and an attacker can hide a lot inside a tolerance.
- **The checkpoint text is canonical.** One state gives one text, so equal hashes mean equal states.
- **Heterogeneous hardware is fine.** A Mac, a Linux x86 laptop and a Raspberry Pi produce the same bytes.

### Merging

Each weight has a trit w and an accumulator A (in levels, −4…4, at F fractional bits). The update moves a trit only
when the accumulated pressure crosses level 2, and then resets the accumulator. So λ = w − A/2 is a continuous
coordinate that the flip leaves unchanged. Between decays, the trit update is SGD on λ, with hysteresis rounding to
get w ([Q6](research_q6_ternary_merging.md)). In integers, with A in units of 2⁻ᶠ levels,
Λ = w·2^(F+1) − A.

The coordinator's merge (`crowd_net.tern` `merge`, mode `lam`):

1. Λ' = Λ_base + (outer/100) · mean_k(Λ_k − Λ_base). With outer = 100 this is the plain average of the copies.
2. Trits by hysteresis from the trit-space merge w_t (the rounded mean trit). A trit moves away from w_t only when
   Λ' is a whole unit away from it, as the update itself would move it.
3. Accumulators get the remainder, A' = w'·2^(F+1) − Λ', clipped. The normalizer (r2) is averaged.

Merging one copy alone returns it exactly (tested). Mode `trit` takes the rounded mean trit and the mean accumulator.

### Communication

The model in the simulation and prototype has 118k weights (784 → 128 → 128 → 10). Per worker per round, the
download is the checkpoint and the upload the trained copy. Dense, that is the trits (1.58 bits each) plus the
accumulators (8 bits at F = 5), about 9.6 bits per weight. The prototype's text format is simpler and takes 3 bytes
per weight. Exchanging gradients every step (synchronous data parallelism) sends an int32 gradient per weight per
step, about 32 bits, and in practice twice that with a ring all-reduce.

| scheme | bits per weight per worker | per step (H = local steps) |
|---|---|---|
| synchronous data parallel | 32 up + 32 down, every step | 64 |
| local steps, dense checkpoint (F = 5) | 9.6 up + 9.6 down, every H steps | 19.2 / H |
| local steps, sparse upload | trits moved (2–20%, measured below) plus the changed accumulators | less |

At H = 16 that is about 50 times less traffic than per-step gradient exchange. The accumulators dominate, and nearly
all of them change every round (stochastic rounding at 1/32 of a level). Sending only the trits and keeping
accumulators local would cut the upload five-fold. It needs workers that stay for many rounds, which is a later
experiment.

### Trust

What a volunteer could do, and what catches it:

| attack | defence in the prototype |
|---|---|
| send garbage bytes | `crowd_tool check`: the text must parse, with the base's shapes and value ranges |
| return the checkpoint untrained, or train fewer steps | replay. A new worker's first `--probation` (2) results are always replayed, then a fraction `--verify` (25%). One mismatch bans the worker (`--strikes 1`) and drops its unverified results in the open round |
| poison (a valid-looking but harmful update) | the same replay: a poisoned result isn't the job's result |
| Sybil identities agreeing on a fake hash | agreement between workers doesn't count as verification unless `--trust-agreement` is on (for known workers only) |
| two workers disagree on one job | the coordinator always replays, and the one that differs from the replay gets a strike |

A worker who cheats on a fraction q of jobs after probation is caught within about 1/(p·q) jobs. Their
contributions in earlier rounds are already merged; with p = 25% a single bad job has a 75% chance of landing in one
round's merge. At K workers a round, one bad copy moves the merge by 1/K of its delta, and the merge is checked on
the test set every round. A production version should also be able to roll back to the last checkpoint built only
from verified results.

Replay costs the coordinator a fraction p of all volunteer compute. That is cheap for this model and expensive for an
LLM. Alternatives at scale: trusted volunteers as verifiers (replay by a second, independently chosen worker), or
replaying only a random slice of a job (one step from a checkpoint at a random step, which needs intermediate
checkpoints).

### Data

In the prototype every volunteer has the whole training set locally (MNIST, 43 MB) and the job's `dseed` picks
batches from it. For a language model the job would name content-addressed shards (a hash per shard, served from a
CDN or Hugging Face), so the coordinator never ships data itself and a replay uses the same bytes.

### The language model

The integer hybrid LLM trainer doesn't use the trit update for its matrices. It keeps int16 masters, int8 momentum and
Q32 row scales ([integer_hybrid.md](integer_hybrid.md)). The merge is then the plain integer average of the masters
(DiLoCo's inner/outer loop with an integer outer step), and the rest of this design carries over. What changes:

- **Sizes.** At 100M parameters a dense checkpoint is about 300 MB (masters, momentum, scales). Volunteers would
  download it once per round and upload the delta, which compresses well (small integer changes). Rounds would be
  minutes to hours of local training, not 16 steps.
- **Hardware.** The trainer runs on Apple GPUs (Metal) and CPUs. A browser worker would need WebGPU versions of the
  kernels (`gpuk_msl.py` emits Metal from tern `gpu kernel`s; a WGSL emitter would be the same kind of work) or a
  WebAssembly CPU path. A native worker program is far less work and is what the prototype uses.
- **Verification cost.** Replaying a fraction of LLM jobs is expensive (see Trust).

## Results

RESULTS_PLACEHOLDER

## Prototype

```sh
uv run python evo/int_es.py export --n 55000 --nt 10000 --data data/evo_full     # MNIST as int8 (data/mnist/*.gz)
uv run python -m crowd.server --workers-per-round 4 --local 16 --rounds 40       # http://127.0.0.1:8765/
uv run python -m tern.compiler examples/crowd_worker.tern -o build/crowd_worker
build/crowd_worker http://127.0.0.1:8765 alice                                    # one per volunteer
```

| file | what |
|---|---|
| `examples/crowd_net.tern` | the model as a value: init, clone, `train` (a job), `merge` (`LAM` / `TRIT`), `correct`, the text format |
| `examples/crowd_worker.tern` | the volunteer: job → checkpoint → train → upload, over `tern/std/http.tern` |
| `examples/crowd_tool.tern` | the coordinator's model work: `init`, `replay`, `merge`, `eval`, `check` |
| `crowd/server.py` | the coordinator: HTTP, jobs, verification, rounds (Python: tern has no socket listen / accept and no process spawning) |
| `crowd/static/index.html` | the status page |
| `examples/crowd_sim.tern`, `scripts/research_crowd/` | the simulation and its sweeps |
| `tests/test_crowd.py` | simulation interpreted = compiled; replay compiled = interpreted; text round trip; one-fork merge is the identity; end to end over HTTP with a lazy worker |

**Protocol** (text bodies):

- `GET /api/job?worker=NAME` returns `job ID / round R / ckpt /ckpt/R / steps / dseed / useed / t0 / total` lines,
  or `wait MS`, or `done 1`.
- `GET /ckpt/R` returns round R's checkpoint.
- `POST /api/result?worker=NAME&job=ID` with the trained checkpoint returns `accepted [(verified)]` or
  `rejected: REASON`.
- `GET /api/status` returns JSON. `GET /` is the status page.

**Checkpoint text.** A header `crowd 1 L H B F`. Then per matrix: `m rows cols`, the trits (one byte each),
the accumulators (two bytes each), the normalizer and the update's state ints. It is plain text because the tern HTTP
client handles text bodies.

**Rounds and stragglers.** A round closes when all K jobs have an accepted result. Idle workers are given duplicates
of running jobs (`--duplicate`), so one slow volunteer doesn't hold the round. After `--round-timeout` the round
merges what it has, if that is at least half the jobs. An assignment expires after `--job-timeout`.

## Limitations and next steps

- **Scale.** The simulation is a 118k-weight MNIST net. Whether local steps cost as little on the integer hybrid LLM
  needs the same experiment there: `hybrid_int_train` forks averaged every H steps, in int16 master space.
- **Accumulators dominate the traffic.** Keeping them on the worker (persistent volunteers) or sending them sparse
  would cut it.
- **Verification cost** grows with the model (see Trust).
- **No browser worker.** It needs a WebGPU or WebAssembly back end for tern.
- **Prototype gaps.** Rounds close only when a result arrives (no timer). There is no authentication beyond names,
  and the coordinator is a single process holding all state in memory. Data is local to each worker.
