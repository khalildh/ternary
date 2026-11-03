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
- **What it costs** (simulation, all-trit MNIST net, [Results](#results)). At **equal wall-clock** (each volunteer
  trains as long as one machine would alone), 16 volunteers merging every 16 steps reach 96.5%, the same as 16
  machines exchanging gradients every step (96.5%) with about 50 times less traffic, and a point above one machine
  (95.6%). At an **equal number of examples**, 4 workers syncing every 16 steps are 0.5 points below per-step
  gradient exchange. Merging in λ space beats merging trits, and the finer accumulator (F = 5) is required, as in
  [Q6](research_q6_ternary_merging.md).
- **Volunteers can train in the browser: send them a link.** The coordinator's `/train` page runs the same tern
  program compiled to WebAssembly, with its big integer matmuls on WebGPU when the browser has a GPU
  ([wasm.md](wasm.md)). Its results are the native tool's bytes: headless Chromium trained runs (also on WebGPU), and
  the coordinator verified its jobs by native replay. To put it online, see
  [Putting it online](#putting-it-online-a-link-anyone-can-open).
- **The prototype runs:** `crowd/server.py` (coordinator, status page) and `examples/crowd_worker.tern` (volunteer).
  In a test run three volunteers trained the model over HTTP for four rounds while the coordinator caught and
  banned a fourth that sent back untrained checkpoints.
- **Scaling to hundreds of volunteers** ([Scaling](#scaling-to-hundreds-of-volunteers)): checkpoints go out by
  BitTorrent, from native clients and from the status page itself (WebTorrent; tested browser to browser), with the
  coordinator as the HTTP web seed. Results come in through sub-coordinators that each add up a group's integer
  sums, which gives the same bytes as one central merge (tested).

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
- **Hardware.** The trainer runs on Apple GPUs (Metal) and CPUs. In a browser, tern runs on WebAssembly on the CPU
  ([wasm.md](wasm.md): about 1.6× native for the MNIST jobs, on the same cores). The LLM trainer would also want
  WebGPU versions of the kernels, which don't exist yet ([wasm.md](wasm.md) "GPUs in the browser").
- **Verification cost.** Replaying a fraction of LLM jobs is expensive (see Trust).

### Scaling to hundreds of volunteers

With hundreds of people, the prototype's one coordinator would run out of three things: download bandwidth, upload
bandwidth and verification compute.

**Downloads: checkpoints by torrent.** Every volunteer downloads the same checkpoint each round, the case
BitTorrent is made for. For the LLM: 300 volunteers × ~300 MB is about 90 GB per round from one server, but about
one copy's worth from it once peers pass the file on.

- Each round's checkpoint is a single-file torrent (`crowd/torrent.py`, 64 KiB pieces). Its web seed (BEP 19) is the
  coordinator's own `/ckpt/R`, served with HTTP byte ranges, so the first downloaders get the pieces over HTTP and later
  ones mostly from peers. The status page lists each round's SHA-256, `.torrent` and magnet link, and every job names
  them.
- **In the browser.** "Share the current checkpoint" on the status page loads WebTorrent, downloads the newest round
  (web seed and peers), checks it against the published SHA-256 and seeds it while the page is open: people can give
  bandwidth without running the worker. Tested with two headless Chromium pages and a local WebSocket tracker: the
  second page, with HTTP to the checkpoint blocked, got all of it from the first over WebRTC and verified it.
- **Native volunteers.** `crowd/torrent_fetch.sh` (aria2c) fetches each round into a folder and keeps seeding the last
  two. `crowd_worker` reads `crowd_ckpt_R.txt` from that folder when its SHA-256 matches the coordinator's (in tern:
  `tern/std/sha256.tern`), and falls back to HTTP otherwise. Tested end to end with aria2c on the web seed.
- **Peers can't plant a checkpoint.** Clients check every piece against the torrent's SHA-1 piece hashes, and the
  worker and the page check the whole file against the coordinator's SHA-256. The torrent and the SHA-256 come from
  the coordinator, which must be reached over HTTPS in a real deployment.
- **Trackers.** `--trackers` lists them (by default two public WebSocket trackers for browsers and a UDP one for
  native clients). Browser and native peers only meet through hybrid clients, so the two swarms are separate. Both
  share the HTTP web seed.

**Uploads: merging by groups.** A volunteer's result is unique, so torrents don't help with uploads: 300 × 25–50 MB
of deltas still reaches one coordinator. The λ merge is an average of integers, so it splits.

- A sub-coordinator adds up its group's trits, λ values, accumulators and normalizers (`crowd_tool sums`). Sums
  add (`addsums`), and the top coordinator turns the total into the merged net (`finish`). Integer addition is
  associative, so the result is the same bytes as one merge of all copies, whatever the grouping (tested, both merge
  modes).
- `--group-size G` makes the coordinator merge this way itself (groups in parallel threads), as sub-coordinators
  would on other machines. Each node then receives only its group's uploads, and the top receives one sum per group.
- A sub-coordinator can lie about a sum, so it must be trusted, or checked like a worker. Its sum is a pure function
  of the results it was given, so the top can recompute it from them.
- The sums text is about three times the size of a checkpoint (decimal integers). A binary or delta format would
  shrink it.

**Verification: still open.** At 25% replay the coordinator does a quarter of all the volunteers' work. At hundreds
of volunteers that has to move to volunteers too: workers that have passed many replays check others' jobs, chosen
at random so a cheater can't pick their checker, and the coordinator replays only a sample of those checks. Not
built yet.

## Results

Setup: the all-trit net of `crowd_net.tern` (2 trit layers of 128, integer straight-through backprop with the scale
term, the trit update at η = 10,000, γ = 10, warmdown over the last 30%), batch 128 per worker, MNIST (55k train,
10k test), compiled tern on one x86 core per run. Test accuracy in %, mean ± sd over seeds 1–3 unless marked.
`scripts/research_crowd/sweep.sh` and `sweep2.sh`; outputs in `runs/crowd/` (not committed).

### Equal wall-clock: what volunteers buy

Every worker takes 2,400 steps, as one machine alone would, so K workers see K times the examples. Seeds 1–2.

| setup | examples (× 128) | test |
|---|---|---|
| 1 machine (3 seeds) | 2,400 | 95.55 ± 0.16 |
| 4 machines, gradients exchanged every step | 9,600 | 96.53 ± 0.08 |
| 4 volunteers, λ merge every 16 steps | 9,600 | 96.42 ± 0.09 |
| 4 volunteers, every 64 steps | 9,600 | 96.37 ± 0.15 |
| 16 machines, gradients exchanged every step | 38,400 | 96.52 ± 0.04 |
| **16 volunteers, λ merge every 16 steps** | 38,400 | **96.53 ± 0.01** |
| 16 volunteers, every 64 steps | 38,400 | 96.45 ± 0.02 |

- **Volunteers buy what synchronous data parallelism buys,** at 1/16 to 1/64 of the synchronization: a point over
  one machine. Local steps cost 0–0.15 points against per-step exchange here.
- **Going from 4 to 16 helps little here** (96.4 → 96.5, for either method). At this batch and step
  count the MNIST net is close to its ceiling. A bigger model and harder data are needed to see how far more workers
  go.

### Equal examples: the cost of local steps

Total budget 2,400 batches of 128. With K workers each takes 2,400 / K steps. Columns: steps between merges.

| K | merge | F | 1 | 4 | 16 | 64 | once (end) |
|---|---|---|---|---|---|---|---|
| 4 | λ | 5 | 94.75 ± 0.25 | 94.91 ± 0.03 | **94.96 ± 0.34** | 94.74 ± 0.07 | 93.01 ± 0.55 |
| 4 | trit | 5 | 91.80 ± 0.09 | 93.12 ± 0.19 | 93.80 ± 0.12 | 94.36 ± 0.15 | 93.03 ± 0.63 |
| 4 | λ | 0 | 89.67 ± 0.38 | 92.75 ± 0.15 | 93.72 ± 0.31 | 93.46 ± 0.12 | 84.76 ± 2.91 |
| 4 | trit | 0 | 87.58 ± 0.46 | 90.97 ± 0.28 | 92.99 ± 0.31 | 93.17 ± 0.30 | 84.76 ± 3.09 |
| 16 | λ | 5 | 91.00 ± 0.09 | **91.76 ± 0.12** | 91.75 ± 0.24 | 91.57 ± 0.24 | 91.36 ± 0.37 |
| 16 | trit | 5 | 78.10 ± 0.44 | 85.55 ± 0.23 | 89.49 ± 0.11 | 91.22 ± 0.22 | 91.34 ± 0.44 |
| 16 | λ | 0 | 71.79 ± 2.36 | 87.22 ± 0.58 | 91.43 ± 0.20 | 91.21 ± 0.29 | 88.01 ± 1.03 |
| 16 | trit | 0 | 70.18 ± 0.68 | 84.42 ± 0.49 | 88.62 ± 0.15 | 90.79 ± 0.24 | 88.18 ± 1.02 |

Reference points at the same examples:

| | F = 5 | F = 0 |
|---|---|---|
| one worker, 2,400 steps | 95.55 ± 0.16 | 91.61 ± 0.27 |
| sync K = 4 (batch 512, 600 steps) | 95.47 ± 0.16 | 93.22 ± 0.07 |
| sync K = 16 (batch 2,048, 150 steps) | 93.56 ± 0.35 | 92.76 ± 0.18 |

- **K = 4: local steps cost about half a point** (94.96 at 16 steps against 95.47 for per-step exchange) for 16
  times fewer synchronizations. Merging only once, at the end, costs 2.5 points.
- **K = 16 is step-starved:** each worker takes 150 steps, and even per-step exchange (93.6) is 2 points under one
  worker. Local steps lose another 1.8 points (91.8). With few steps per worker, more workers don't replace steps.
  This is why the equal-wall-clock table, not this one, is the volunteer's case.
- **λ beats trit merging everywhere,** and most when merges are frequent (91.0 against 78.1 at K = 16 merging every
  step). Rounding each merge to trits throws away the accumulated sub-threshold pressure. Merging every step in trit
  space resets it every step.
- **F = 5 is needed.** At F = 0 the whole-level rounding's noise dominates frequent merges (71.8 at K = 16, every
  step), as [Q6](research_q6_ternary_merging.md) found for forks. Curiously, F = 0 with 4 workers every 16 steps
  (93.7) beats one F = 0 worker (91.6): averaging cancels part of that noise.
- **Traffic per round** (λ, F = 5): 2% of trits move in 16 steps and 6% in 64, but 68–75% of the accumulators
  change. A dense upload is the realistic size, about 9.6 bits per weight.

### A larger outer step hurts

Float DiLoCo often applies more than the mean delta per round (an outer learning rate above 1, or Nesterov). Here,
seed 1, merging every 16 steps:

| outer (% of the mean λ delta) | K = 4 | K = 16 | K = 16, equal wall-clock (38,400) |
|---|---|---|---|
| 100 (the average) | 95.19 | 91.82 | 96.52 |
| 200 | 85.12 | 61.42 | 90.07 |
| 400 | 42.94 | 11.78 | 76.50 |

The trit update's normalizer and threshold already set the step size, and a doubled λ delta pushes many weights
past a full unit at once. The plain average is the right merge. An outer momentum (Nesterov, as DiLoCo uses) is
untested.

## Prototype

```sh
uv run python evo/int_es.py export --n 55000 --nt 10000 --data data/evo_full     # MNIST as int8 (data/mnist/*.gz)
uv run python -m crowd.server --workers-per-round 4 --local 16 --rounds 40 \
    --public-url http://HOST:8765 [--group-size 2]                                # http://HOST:8765/
uv run python -m tern.compiler examples/crowd_worker.tern -o build/crowd_worker
build/crowd_worker http://HOST:8765 alice                                         # one per volunteer
# or open http://HOST:8765/train in a browser (the server builds it when Emscripten is set up: docs/wasm.md)
sh crowd/torrent_fetch.sh http://HOST:8765 runs/crowd_torrents &                  # optional: checkpoints by torrent
build/crowd_worker http://HOST:8765 bob data/evo_full 0 runs/crowd_torrents
```

| file | what |
|---|---|
| `examples/crowd_net.tern` | the model as a value: init, clone, `train` (a job), `merge` (`LAM` / `TRIT`), `correct`, the text format |
| `examples/crowd_worker.tern` | the volunteer: job → checkpoint → train → upload, over `tern/std/http.tern` |
| `examples/crowd_tool.tern` | the coordinator's model work: `init`, `replay`, `merge`, `sums` / `addsums` / `finish` (merging by groups), `eval`, `check` |
| `crowd/server.py` | the coordinator: HTTP (with byte ranges, for web seeds), jobs, verification, rounds, torrents, `--group-size` (Python: tern has no socket listen / accept and no process spawning) |
| `crowd/torrent.py` | bencode, the checkpoint torrents (web seed = `/ckpt/R`) and magnet links |
| `crowd/torrent_fetch.sh` | a native volunteer's torrent side: aria2c fetches and seeds each round into the worker's torrent folder |
| `tern/std/sha256.tern` | SHA-256 in tern (`import sha256`): the worker checks every checkpoint |
| `crowd/static/index.html` | the status page, with checkpoint links and in-browser sharing (WebTorrent) |
| `crowd/static/train.html`, `train_worker.js` | `/train`: training in the browser (a Web Worker running `crowd_tool replay` compiled to WebAssembly, `/web/crowd_tool.{js,wasm}`, with the data from `/data/*.npy`) |
| `examples/crowd_sim.tern`, `scripts/research_crowd/` | the simulation and its sweeps |
| `tests/test_crowd.py` | simulation interpreted = compiled; replay compiled = interpreted; text round trip; one-fork merge is the identity; grouped merge = central merge; SHA-256; torrents and byte ranges; end to end over HTTP with a lazy worker, merging in groups, and torrent folders (a correct and a corrupted file) |

**Protocol** (text bodies):

- `GET /api/job?worker=NAME` returns `job ID / round R / ckpt /ckpt/R / steps / dseed / useed / t0 / total` lines,
  or `wait MS`, or `done 1`.
- Jobs also carry `sha256 HEX / torrent /torrent/R / infohash HEX`.
- `GET /ckpt/R` returns round R's checkpoint (HTTP `Range` supported, CORS open: it is the torrent's web seed).
- `GET /torrent/R` returns round R's `.torrent`.
- `POST /api/result?worker=NAME&job=ID` with the trained checkpoint returns `accepted [(verified)]` or
  `rejected: REASON`.
- `GET /api/status` returns JSON (with the last five checkpoints' SHA-256, torrent and magnet). `GET /` is the
  status page.

**Checkpoint text.** A header `crowd 1 L H B F`. Then per matrix: `m rows cols`, the trits (one byte each),
the accumulators (two bytes each), the normalizer and the update's state ints. It is plain text because the tern HTTP
client handles text bodies.

**Rounds and stragglers.** A round closes when all K jobs have an accepted result. Idle workers are given duplicates
of running jobs (`--duplicate`), so one slow volunteer doesn't hold the round. After `--round-timeout` the round
merges what it has, if that is at least half the jobs. An assignment expires after `--job-timeout`.

## Putting it online: a link anyone can open

A volunteer only needs the coordinator's `/train` link and a current browser. Chrome, Edge, Firefox and Android
Chrome train with the 64-bit WebAssembly build, on WebGPU when there is one. Safari and every iPhone browser get the
32-bit build, on the CPU ([wasm.md](wasm.md) "The 32-bit build"). Browsers allow threads and WebGPU only on a secure page:
HTTPS, or `localhost` for testing. So the coordinator has to be reachable over HTTPS.

1. **On a machine with the toolchain** (Emscripten, SIMDe, Node 24: [wasm.md](wasm.md)), the coordinator builds the
   browser program at startup.
2. **Give it an HTTPS address**, one of:
   - **A tunnel, the quickest.** `cloudflared tunnel --url http://localhost:8765` prints a public
     `https://….trycloudflare.com` address that forwards to the coordinator. Nothing to configure, and the
     coordinator stays on localhost.
   - **A server with a domain.** Run with `--host 0.0.0.0 --tls-cert fullchain.pem --tls-key privkey.pem` (for
     example Let's Encrypt's), or put it behind a reverse proxy that does HTTPS (Caddy: `reverse_proxy
     localhost:8765`).
3. **Start it with its public address**, which goes into the torrents' web seeds and magnets:

   ```sh
   uv run python -m crowd.server --public-url https://THE-ADDRESS --workers-per-round 16 --local 16 --rounds 200
   ```

4. **Send people `https://THE-ADDRESS/train`.** The status page is at `https://THE-ADDRESS/`.

What to expect:
- **Downloads:** a volunteer downloads the program (about 1 MB) and the training data (43 MB, once per visit).
- **Jobs:** each job is a few seconds.
- **Checks:** results are checked by native replay on the coordinator (`--verify`, `--probation`).
- **Bad workers:** a worker that sends a wrong result is banned, so a broken browser or GPU can't damage the model.

What isn't covered yet:
- **No accounts:** a name is all a volunteer gives.
- **One process:** the coordinator keeps its state in memory, so a restart starts training over. Checkpoints are on
  disk, but rounds aren't resumed.
- **Tested only locally:** browsers in this cloud container, with SwiftShader standing in for the GPU. It hasn't
  run with many real browsers or real GPUs.

## Limitations and next steps

- **Scale.** The simulation is a 118k-weight MNIST net. Whether local steps cost as little on the integer hybrid LLM
  needs the same experiment there: `hybrid_int_train` forks averaged every H steps, in int16 master space.
- **Accumulators dominate the traffic.** Keeping them on the worker (persistent volunteers) or sending them sparse
  would cut it.
- **Verification cost** grows with the model (see Trust).
- **Browser workers** run on WebAssembly ([wasm.md](wasm.md)): about 1.6× slower than native on the same cores. Their
  big int8 / trit matmuls run on WebGPU when the browser has it, exactly; speed on real GPUs isn't measured yet. They
  download the whole training set (43 MB) once per visit.
- **Verification by volunteers** (see Scaling) isn't built. Sub-coordinators exist only as `--group-size` inside
  one coordinator, not as separate servers.
- **Torrents were tested locally only** (web seed, aria2c, two browsers with a local tracker), not over the
  internet with public trackers and NATs.
- **Prototype gaps.** Rounds close only when a result arrives (no timer). There is no authentication beyond names,
  and the coordinator is a single process holding all state in memory. Data is local to each worker.
