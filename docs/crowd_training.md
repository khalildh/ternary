# Crowd training: volunteers train the model over the internet

Can other people help train the model by running a worker that a website coordinates? Yes, and integer ternary
training suits it better than float training does. This page has three parts: the design, a simulation that
measures what distributing the training costs, and a working prototype (a coordinator with a status page, a
volunteer worker, and the coordinator's checks).

Prior work (browser training, DiLoCo-style volunteer training, verifiable training), how this differs, and what we
could adopt from it: [prior_art_crowd.md](prior_art_crowd.md).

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

Which results past probation get replayed is drawn from the operating system's generator (`secrets.SystemRandom`),
not from `--seed`: with a seeded generator the sequence of checked uploads follows from the code and the seed, and a
cheater who reconstructed it would cheat only on the unchecked uploads and never be caught. `--seed` still fixes what
must be reproducible: the jobs' data and update seeds (and in the LLM coordinator the jobs' windows, trainer seeds
and the LoRA init).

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

This is now built and measured on the d768 model: [Training the LLM](#training-the-llm).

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
- **One process:** this (MNIST) coordinator keeps its state in memory, so a restart starts training over. Checkpoints
  are on disk, but rounds aren't resumed (the LLM coordinator resumes: [Restarts](#restarts)).
- **Tested only locally:** browsers in this cloud container, with SwiftShader standing in for the GPU. It hasn't
  run with many real browsers or real GPUs.

## Training the LLM

Volunteers continue training the integer hybrid LLM (`runs/next6-l8/step_03973`: d768, 12 layers, 225M parameters,
the two-level head, trit E) in rounds, as the MNIST prototype does: local steps, an integer merge, and results checked
by exact native replay. **Full-weight continued pretraining is the default job;** LoRA adapters are an option
(`--mode lora`).

### Jobs

The round's **state** is a trainer checkpoint dir: for full weights everything `RUN/step_NNNNN` holds (int16 masters,
Q32 row scales, int16 momentum, the rule states, trit E's accumulators and update state, the gains) plus the run's
files (`cfg.npy`, `rope.npy`, `qlevels.npy`, `window.npy`, `diffusion.npy`), so a state dir is complete by itself.
With LoRA it is the adapters only (`lora.npy`, `L.SITE.la` / `.lb` with their `.e`, `.m` and rule files), over a fixed
base. A state is identified by the SHA-256 of its **manifest** (per file `NAME SIZE SHA256\n`, in name order): a
worker hashes the state file by file, with no copy of the whole of it, and an upload can leave files out while its
manifest still names the whole result.

A **job** is (round, the state's SHA-256, steps S, seq T, a seed, the job's windows). The coordinator cuts the S
windows of T + 1 tokens (and their loss-mask bytes) out of the corpus with `crowd_llm_tool jobdata` (the trainer's
Park-Miller generator, seeded per job) into a tiny **data dir**: `train.bin` / `train.mask.bin` (uint32, `meta.json`),
`starts.npy` (the windows in order: the trainer's `starts=`), a small `valid.bin` (the first T + 1 tokens of the
corpus's valid set: the job's own val line), and `windows.txt` (where the windows came from). At S = 16, T = 256 that
is 22 KB, so a volunteer never needs the 8 GB corpus. The job text names the trainer's whole command line with
placeholders for the worker's directories:

```
train {run} from={state} from_opt=1 data={data} starts={data}/starts.npy batch=1 seq=256 tokens=4096 sched=wsd
  warmup_tokens=0 ckpt_every=16 eval_tokens=256 resume_dir=0 seed=SEED etrit=1 mixed=4 dlen=128 dblock=16 mask_id=8 lr=26843
```

`from_opt=1` continues the round's momentum and rule states (and trit E's update state, with its kept settings);
`sched=wsd warmup_tokens=0` is a constant lr; `resume_dir=0` (new) writes only `RUN/step_00016`. These are next6's
continued-pretraining options (block diffusion every 4th step, trit E) at a short window. lr = 26843 is where next6-l8
ended its decay (0.1 x 268435). With LoRA the job is `from={base} lora_from={state} save_base=0 lr_lora=3` instead:
`lora_from=DIR` (new) loads the adapters with their momentum and rule states from DIR and the base from `from=` (fresh
optimizer: it is frozen), `save_base=0` (new) writes only the adapters, and `hybrid_int_train lora_init STATE OUT
lora=R seed=S` (new) makes round 0's adapters exactly as `lora=R seed=S` would start them (tested).

The **result** is the trained state after S steps. The worker uploads it as a gzip'd **delta bundle** over the round's
state (per file: `same`, `raw`, or `dN`: the .npy body as result − round, wrapping in its integer type), led by the
result's manifest (`MANIFEST SIZE manifest\n` and its lines). With `--momentum zero` the job text says `skip .m.npy`
and the upload leaves the momentum out ([Traffic](#traffic)). The coordinator checks that every file sent matches its
manifest line, rebuilds the result (a skipped file is the round's, which the merge doesn't read), and takes the
manifest's SHA-256 as the result's identity. Returning workers download the next round's state the same way, as a delta
from the previous round (a worker that missed a round downloads the whole state). Both directions are streams: the
worker holds one file beside the state at a time, not a second copy of the state.

### Verification, merging, the round's loss

- **Checks.** `crowd_llm_tool check`: every file of the state present, the round's shapes, masters within ±32512, row
  scales in 1 .. 2^40, rule step counts 0 .. S past the round's, normalizers r2 ≥ 0, trit E's masters in {−256, 0, 256}
  with its row scales and settings unchanged, every other file byte-identical to the round's. (The normalizer check
  used `tmin` of the int128 r2, which returns an int, wrapping: a gain's r2 past 2^63 read as negative and a correct
  browser result was rejected on round 2 of a real run. It counts the negative entries now.)
- **Replay.** The coordinator runs the job natively and compares SHA-256s: always for a worker's first `--probation`
  (2) results and when two results of a job differ, else with probability `--verify` (drawn by `secrets.SystemRandom`,
  so not predictable from the code and `--seed`: [Trust](#trust)). One mismatch bans the worker
  (`--strikes 1`) and drops its unverified results in the open round. The trainer is exact (the same bytes interpreted,
  compiled, on any thread count, in WebAssembly, on WebGPU), so there is no tolerance to hide in.
  `--replay-device gpu` replays on the coordinator's GPU: the trainer's GPU path gives the CPU's integers, and a
  native Metal replay of a d768 job takes 5–9 s and 4.4 GB against the CPU's 125–200 s and 12 GB. A browser's WebGPU
  result equals both (a round-2 job of the real run below: its manifest `f74b586ab9e5…` from Chrome on the Mac's GPU,
  a native Metal replay and a native CPU replay).
- **Merge** (`crowd_llm_tool merge`, tern), file by file:
  - int16 masters P with row scales e: per row the real values P e averaged exactly (int64) and requantized to the
    largest of the results' scales (the rule only doubles a scale when a row passes 32512; where the scales agree this
    is the rounded mean of the masters), clipped at ±32512;
  - momentum: the rounded mean. It is in units of the normalized gradient (Q11), not of e, so no rescaling. With
    `merge ... momentum=zero` (the coordinator's `--momentum zero`) it is zero, and `momentum=first` takes the first
    result's;
  - rule states: the normalizers r2 averaged; the bias weight and the step count must agree (every job takes S steps);
  - gains (int64 Q16): the rounded mean, with their momentum and rule as above;
  - trit E: λ = w 2^(F+1) − A averaged and turned back into trits by hysteresis from the rounded mean trit, as the
    MNIST merge does ([Merging](#merging)); its row scales are frozen (elr=0) and must agree;
  - anything else (`groups.npy`, `lora.npy`, `E.tset.txt`): the first result's.

  One result merged alone returns it bit for bit (tested on the tiny model, for full weights and for adapters, and
  on the d768 model: `merge` of one 16-step job's state is byte-identical to it, 437 files). The merge of 4 d768
  results takes 15 s and 6 GB; of 2, 9–10 s and 5.4 GB (4.6 GB with `momentum=zero`).
- **The round's loss.** After each merge the coordinator runs the trainer's `eval` on the first `--eval-tokens` of the
  corpus's valid set (with LoRA: `eval BASE lora_from=STATE`) and logs it (`val.txt`, the status page).

### The pieces

```sh
uv run python -m crowd.llm --base runs/next6-l8/step_03973 --data data/next-pile2c --port 8770 \
    [--mode full|lora] [--workers-per-round 4] [--steps 16] [--seq 256] [--rounds 10] [--verify 0.25] [--web DIR] \
    [--momentum mean|zero] [--replay-device cpu|gpu] [--eval-device cpu|gpu]
node crowd/llm_node_worker.js http://HOST:8770 NAME build/wasm/hybrid_int_train.js     # WebAssembly under Node
# browsers: http://HOST:8770/train-llm (needs --web DIR with the web build); status: http://HOST:8770/llm
NODE_PATH=.../node_modules node crowd/headless_worker.js http://HOST:8770 NAME [--jobs N]   # the page, headless Chrome
```

The web build for `--web DIR` (docs/wasm.md; seconds since the per-function translator):
`TERN_WASM_OPT=-O3 TERN_WASM_HEAP_MB=12288 python -m tern.wasm examples/hybrid_int_train.tern --web -o DIR/hybrid_int_train.js`.
`DIR/kernels.wgsl`, when there is one, is served to the page in place of the build's own kernels' WGSL
(`scripts/webgpu_train/serve.py`'s `wgsl()` writes today's).

| file | what |
|---|---|
| `crowd/llm.py` | the coordinator: HTTP, jobs, delta bundles, checks, replays, rounds, the status JSON (Python: sockets and processes) |
| `crowd/llm_jobs.py` | the job's command line, running a job / merge / eval natively, bundles (shared with the experiment script) |
| `examples/crowd_llm_tool.tern` | `jobdata`, `merge`, `check` |
| `examples/hybrid_int_train.tern` | `lora_from=`, `save_base=0`, `resume_dir=0`, `lora_init` (new) |
| `crowd/static/llm_core.js` | the worker's loop, manifests, streamed bundles and deltas, SHA-256, gzip: shared by the browser and Node workers |
| `crowd/static/llm_worker.js`, `llm_trainer.js`, `train_llm.html`, `llm.html` | `/train-llm`: a Web Worker holding the state across rounds, which runs each job in a fresh Web Worker with one instance of the trainer's web build (on WebGPU or the CPU), and the status page `/llm` |
| `crowd/llm_node_worker.js` | a volunteer under Node: the trainer's Node build (or, for tests, a native trainer) |
| `crowd/headless_worker.js` | `/train-llm` in headless Chrome (playwright): a GPU volunteer without a screen |
| `scripts/research_crowd/llm_dynamics.py`, `llm_payload.py` | the experiments below |
| `tests/test_crowd_llm.py` | a d32 model with trit E: job data = corpus windows; interpreted = compiled; one-result merge is the identity (full and LoRA); merge momentum=zero / first; `lora_init` + `lora_from=` = `lora=`; checks; the JS delta bundle and manifest = Python's; end to end over HTTP with Node workers (two rounds, a lazy worker banned; two rounds with `--momentum zero`, a browser's CPU refused in full mode; one LoRA round); the WebAssembly worker = native (with `TERN_CROWD_LLM_WASM`) |

Protocol: `GET /api/llm/job?worker=NAME&device=D&adapter=A` (job text, `wait MS`, or `done 1` with a `reason` line:
`device=wasm-cpu` gets no full-weight jobs), `GET /llm/state/R[?from=Q]` (the state, gzip'd bundle or delta),
`GET /llm/base` (LoRA: the base's files a job reads, once), `GET /llm/data/ID`,
`POST /api/llm/result?worker=NAME&job=ID&ms=MS&tok_s=N` (gzip'd delta bundle led by the manifest),
`GET /api/llm/status` (with each worker's device, adapter, last job's seconds and tokens/s, and the bytes served and
received).

### Training dynamics on the real model: does averaging every S steps hurt?

`scripts/research_crowd/llm_dynamics.py`: K = 4 workers × S = 16 steps per round (batch 1, seq 256), merged by
`crowd_llm_tool merge`, against one continuous run on the same windows in the crowd's order (**seq**: batch 1, 4× the
sequential steps) and synchronous data parallelism (**sync**: batch 4, step s of a round = the 4 jobs' s-th windows:
what exchanging gradients every step would give). Full weights with next6's options, CPU, 2 threads. Val: the
trainer's loss on the first 8192 tokens of `data/next-pile2c/valid.bin` after each round's worth of tokens (16,384).
The base is at 3.63061.

At the lr next6-l8 ended with (26843 = 0.1 × peak, the coordinator's default), 4 rounds:

| round (tokens) | crowd (K 4, S 16) | seq (batch 1) | sync (batch 4) |
|---|---|---|---|
| 1 (16k) | 3.63432 | 3.62949 | 3.62924 |
| 2 (33k) | 3.63439 | 3.62869 | 3.63215 |
| 3 (49k) | 3.63389 | 3.63070 | 3.62853 |
| 4 (66k) | 3.63007 | 3.62832 | 3.63109 |

At the pretraining's peak lr (268435), 2 rounds, and variants:

| round (tokens) | crowd (K 4, S 16) | crowd (K 4, S 4) | seq (batch 1) | sync (batch 4) |
|---|---|---|---|---|
| 1 (16k) | 3.65541 | 3.66111 | 3.64608 | 3.64664 |
| 2 (33k) | 3.65553 | 3.65662 | 3.63707 | 3.64096 |

and a crowd of one (K 1, S 4: the trainer restarted from the merged state every 4 steps, the merge being the identity)
against seq on the same windows: 3.65884 / 3.65756 after 16 steps, 3.65673 / 3.65736 after 32.

What it shows:

- **At the low lr nothing moves much:** every arm stays within 0.004 of the base over 65k tokens, and the crowd ends
  between seq and sync (+0.002 / −0.001). Its first three rounds sit about 0.004 above both: the merge does not
  obviously cost anything here, but this lr and this few tokens cannot resolve a cost below ~0.003 either.
- **At the peak lr averaging clearly hurts.** All arms first rise (the checkpoint ended a decay: rewarming at seq 256
  costs ~0.02), and seq and sync recover from it (3.637 / 3.641 after 2 rounds) while the crowd stays at 3.655. Per
  round the crowd advances about as far as one worker alone would (one worker alone after 16 steps, in the crowd-of-one run below: 3.6588), so the 4 copies'
  averaged updates add little beyond one copy's, where sync's averaged gradients do.
- **Merging more often doesn't fix it** (S = 4: 3.661 / 3.657 at the same tokens), and **restarting is not the
  problem:** the crowd of one tracks the continuous run within 0.002. The cost is in averaging diverged copies,
  not in the job mechanics (resumed momentum, rule states, trit E state are exact: `from_opt=1`).
- The summary first drawn from this (plain averaging of 4 × 16-step copies costs 0.009–0.015 nats per round against
  synchronous data parallelism at the peak lr) was wrong about the cause: it is the base checkpoint's momentum, not
  the averaging. Next section.

#### The base's momentum, not the averaging

The same harness on the Mac's GPU (`--device gpu`: native Metal, the CPU's integers: the mean arm reproduces the
tables above to the last digit, ~40 s a round instead of ~520 s), with the merged momentum varied
(`--momentum mean|first|zero-after|zero`, `crowd_llm_tool merge momentum=`) and every arm also started from the base
with its momentum zeroed (`--zero-base`). Peak lr (268435), K = 4, S = 16, 4 rounds; one seed:

| round (tokens) | crowd, mean | crowd, first job's | crowd, zero after round 0 | **crowd, zero** | crowd, mean, zeroed base | seq | sync | seq, zeroed base | sync, zeroed base |
|---|---|---|---|---|---|---|---|---|---|
| 1 (16k) | 3.65541 | 3.65541 | 3.65541 | **3.63091** | 3.63091 | 3.64608 | 3.64664 | 3.62765 | 3.62972 |
| 2 (33k) | 3.65553 | 3.65200 | 3.65143 | **3.63217** | 3.63292 | 3.63707 | 3.64096 | 3.62808 | 3.63092 |
| 3 (49k) | 3.65315 | 3.64845 | 3.64672 | **3.62809** | 3.62910 | 3.63582 | 3.63123 | 3.62922 | 3.62780 |
| 4 (66k) | 3.64474 | 3.64578 | 3.64599 | **3.62928** | 3.62746 | 3.63486 | 3.63408 | 3.62725 | 3.63275 |

At the low lr (26843), 4 rounds:

| round (tokens) | crowd, mean | **crowd, zero** | seq | sync | seq, zeroed base | sync, zeroed base |
|---|---|---|---|---|---|---|
| 1 (16k) | 3.63432 | **3.62896** | 3.62949 | 3.62924 | 3.62996 | 3.62842 |
| 2 (33k) | 3.63439 | **3.63185** | 3.62869 | 3.63215 | 3.62970 | 3.62983 |
| 3 (49k) | 3.63389 | **3.63116** | 3.63070 | 3.62853 | 3.63491 | 3.62977 |
| 4 (66k) | 3.63007 | **3.63023** | 3.62832 | 3.63109 | 3.63167 | 3.63035 |

- **The rise at the peak lr is the base's momentum.** next6-l8 ended its decay with momenta about 8× what a batch-1
  job builds (mean |m| ~400 in Q11 against ~50 after 16 steps), and at 10× its final lr they push the weights along
  for the ~8 steps the momentum (β = 7/8) remembers. Every arm that starts from them rises (seq and sync too, by
  0.016 in the first 16k tokens); from the zeroed base none does. The crowd paid more because every one of the 4
  copies takes the full push, and its first round keeps it (zero-after: 3.65541 as with the mean).
- **Without it the crowd is where synchronous data parallelism is.** Crowd (zero) against sync from the zeroed
  base: +0.0012, +0.0013, +0.0003, −0.0035; against seq: +0.0033, +0.0041, −0.0011, +0.0020. That is the noise of
  one seed (nearby evaluations differ by 0.002–0.004). Averaging the momentum after a zero start (3.62746 after 4
  rounds) or zeroing it every round (3.62928) is the same within it.
- **At the low lr** the same: the crowd with zero momentum is within the noise of seq and sync; the mean merge sits
  0.003–0.005 above in rounds 1–3 (the base's momentum again, at a tenth of the push).
- **Longer jobs:** S = 32 with zero momentum (K 4, 2 rounds: the same tokens as rounds 2 and 4) gives 3.62406 and
  3.62693, no worse than S = 16.
- So **the momentum need not travel at all**: `--momentum zero` starts every round's jobs with zero momentum, which
  costs nothing measurable here and takes ~85% of the bytes out of a round ([Traffic](#traffic)). An outer momentum
  on the round's averaged delta (DiLoCo's): next section.

#### The outer optimizer

DiLoCo and its successors don't average the copies: they treat the averaged change Δ̄ (the mean of the results minus
the round's state) as an outer gradient and step with Nesterov momentum on it. `--outer nesterov --outer-lr 0.7
--outer-momentum 0.9` (`crowd_llm_tool merge outer=nesterov outer_lr=7/10 outer_beta=9/10 om_in= om_out=`; default
`--outer none`: the plain average) does that on the master matrices, exactly in integers:

- Per entry, in real values P·e (int16 master × its row's Q32 scale, int64): S = Σᵢ (Pᵢeᵢ − P₀e₀) over the K results,
  P₀e₀ the round's state. The outer momentum m is an int64 tensor per matrix in the same real units, kept by the
  coordinator only (`DIR/outer/round_R/NAME.om.npy`, ~720 MB for d768's 90M masters; workers never see it).
- With lr = a/b and β = c/d: m′ = round((c·K·m + d·S) / (d·K)), stored rounded; the new real value is
  P₀e₀ + lr·(β·m′ + S/K), computed over the common denominator b·d·K as
  (b·d·K·P₀e₀ + a·(c·K·m′ + d·S)) / (b·d·K·e) and rounded once (to nearest, ties toward zero: tern's `/`) to the
  largest of the results' row scales e, then clipped at ±32512 like the plain merge. So lr 1, β 0 is the plain merge
  byte for byte (tested), and the numerator stays in int64 for row scales below 2^62 / (32512·K·f), f = b·d +
  2·a·c·d/(d − c) + 2·a·d (for lr 0.7, β 0.9 and K = 16: e < 2^32; d768's scales are below 2^27.4; the merge checks).
- Requantization: when a result doubled a row's scale (the rule does past 32512), the new value is rounded to the
  doubled scale like the plain merge's; the momentum is in real units, so a scale change needs no rescaling.
- Trit E keeps its λ vote (no outer step: its masters are trits), and the gains, normalizers and step counts are
  merged as before. The inner momentum is whatever `--momentum` says (zero here).
- Replay is unaffected: the outer step is the coordinator's merge. A rollback rebuilds the outer momentum with the
  round (`DIR/outer/round_R` per kept round).

Measured with the dynamics harness on the Mac's GPU (`--device gpu --momentum zero --zero-base`, the true peak lr
268435, K = 4, S = 16, 6 rounds, two window seeds; `runs/crowd_llm_outer{,_s2}/results.json`). The plain crowd's
first four rounds at seed 1 reproduce the table above to the last digit (3.63091, 3.63217, 3.62809, 3.62928).

| round (tokens) | crowd, plain | crowd, Nesterov 0.7 / 0.9 | crowd, Nesterov 0.4 / 0.9 | seq | sync | plain, seed 2 | Nesterov 0.7 / 0.9, seed 2 |
|---|---|---|---|---|---|---|---|
| 1 (16k) | 3.63091 | 3.62727 | 3.62920 | 3.62765 | 3.62972 | 3.63292 | 3.62985 |
| 2 (33k) | 3.63217 | 3.62760 | 3.62910 | 3.62808 | 3.63092 | 3.62600 | 3.62772 |
| 3 (49k) | 3.62809 | 3.62881 | 3.62938 | 3.62922 | 3.62780 | 3.62659 | 3.62819 |
| 4 (66k) | 3.62928 | 3.62504 | 3.62777 | 3.62725 | 3.63275 | 3.62565 | 3.62550 |
| 5 (82k) | 3.62704 | 3.62573 | 3.63017 | 3.63562 | 3.63398 | 3.62925 | 3.62763 |
| 6 (98k) | 3.62520 | 3.62351 | 3.62799 | 3.64676 | 3.64242 | 3.62742 | 3.62674 |

| the delta a returning worker downloads (gzip −1), MB | round 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| plain | 44.7 | 45.3 | 45.8 | 46.5 | 47.1 | 47.8 |
| Nesterov 0.7 / 0.9 | 48.4 | 51.2 | 53.4 | 55.2 | 56.7 | 58.0 |
| Nesterov 0.4 / 0.9 | 39.4 | 41.7 | 44.1 | 46.1 | 47.7 | 49.0 |

- **Nesterov 0.7 / 0.9 against the plain average:** −0.0036, −0.0046, +0.0007, −0.0042, −0.0013, −0.0017 at seed
  1 and −0.0031, +0.0017, +0.0016, −0.0002, −0.0016, −0.0007 at seed 2: a mean of −0.0014 over the 12 rounds, with
  the two seeds' plain runs themselves 0.0015–0.006 apart at the same round. A lean towards Nesterov, not beyond
  seed noise at this length, so the default stays `--outer none`. lr 0.4 is no better than plain.
- **It costs download:** the outer momentum moves entries no job touched this round, so the delta grows from +8%
  (round 1) to +21% (round 6, 58 vs 48 MB) and keeps growing as the momentum fills; lr 0.4 starts smaller (its first
  step is 0.4 × 1.9 = 0.76 of the average change) and catches up by round 5. The merge takes 14.8–15.0 s against
  13.4–13.9 s (4 results, the outer momentum read and written per matrix).
- **seq and sync rise after round 4** at this lr (3.6468 / 3.6424 at round 6) while every crowd arm keeps falling;
  one window order, so this may be those runs' windows rather than averaging helping. Worth a longer run before
  reading anything into it.
- The honest results' norms (the merge prints them, `clip=` or not): over these 42 rounds (168 results) the largest
  was 1.029× its round's lower median (mean 1.011), so a clip at 2× the median never touches an honest result here.

### Sizes

One 16-step full-weight job's result against its round's state (`scripts/research_crowd/llm_payload.py`, gzip -6;
zstd through its CLI):

| part | raw MB | files changed | entries changed | gzip of the file | gzip of the delta |
|---|---|---|---|---|---|
| momentum (int16) | 451 | 74 of 76 | 99.8% | 119 | 143 |
| E (trits as int16 masters) | 272 | 1 | 0.00% | 39 | 0.3 |
| masters (int16) | 179 | 50 | 63% | 166 | 48 |
| E's accumulators (int8) | 136 | 1 | 6.5% | 93 | 11 |
| rule states, row scales, gains, other | 7 | 176 of 234 | | 1.5 | 0.3 |
| **total** | **1046** | 302 of 437 | | **419** | **203** (zstd −19, byte planes split: 180) |

- **A round's state:** 1.05 GB raw, 465 MB as the coordinator serves it (gzip −1, once per volunteer); a returning
  volunteer gets the next round as a delta, 205 MB.
- **A job's upload:** the delta, 203 MB (measured in the round trip below). Momentum is 70% of it and is dense: nearly
  every entry changes every step, and its delta compresses worse than the file. Dropping it: [Traffic](#traffic).
- **A job's data:** 22 KB (16 windows). **The LoRA mode** (rank 16 on qkv, o, xy, C: 2.4M parameters): the base
  download is 221 MB (gzip; masters, row scales and gains only: no momentum or rule files), the adapters 12 MB raw /
  3.2 MB per round, an upload 7.2 MB.

### Traffic

`--momentum zero` (from the dynamics above: it costs nothing measurable) zeroes the momentum in every round's state,
round 0's too (the base merged alone with `momentum=zero`), and the jobs' uploads leave it out (`skip .m.npy`; the
manifest still names the result's momentum, so a replay checks it). An all-zero momentum file is `same` in every
delta and gzips to almost nothing in the first download. Measured in real rounds (the browser worker on the Mac's
GPU, 2 jobs a round; downloads gzip −1 by the coordinator, uploads CompressionStream's gzip):

| per worker | before (`--momentum mean`) | after (`--momentum zero`) |
|---|---|---|
| the first download (the whole state) | 465 MB | 319 MB |
| upload per job | 201 MB (round 0), 146 MB (round 1) | 24.8–25.8 MB |
| download per round (the delta from the last round) | 205 MB (round 1), 153 MB (round 2) | 27.5–28.3 MB |
| **a returning worker per round, up + down** | **300–350 MB** | **~53 MB** |

The rest is small already: from zero momentum a 16-step job changes 10.6% of the masters' entries (63% with the
base's momentum: it moved them) and 6.5% of E's accumulators; gzip of those deltas is 12.8 + 11.4 MB. Measured and
not worth it (one job's delta, `llm_payload.py`): zstd −3 is worse than gzip on the masters' delta (16.5 vs 12.8 MB);
zstd −19 with the int16 deltas' byte planes split saves ~10% overall and would need a zstd encoder in the page
(CompressionStream has gzip and deflate only). Longer jobs send less per step: S = 32 uploads 38.5 MB (1.2 MB a step
against 1.55 at S = 16), with no cost in the dynamics above.

The state stays in the worker's memory between rounds (only the delta comes down, applied file by file in place), but
not on its GPU: each job is a fresh trainer instance ([In a browser](#in-a-browser)), so the trainer's first step
uploads its 4.1 GB of device copies again (a second or less; the bytes never leave the machine).

### Time and memory per job (seq 256, batch 1, CPU, 2 threads)

| | native | WebAssembly under Node |
|---|---|---|
| full weights, 16 steps | 7.5–8.4 s / step, ~125 s per job; peak RSS 11.3–12.6 GB | out of memory (6 GB heap): the job cannot run |
| LoRA r16, 16 steps | 1.3 s / step, 23 s per job; 3.7 GB | 4.9–8.4 s / step (78–134 s per job, the machine shared); 2.7 GB; the same bytes |

On the GPU (the M4 Pro, shared with other jobs), full weights, 16 steps:

| | per job | memory |
|---|---|---|
| native, Metal (`TERN_DEVICE=gpu`: a replay) | 5–9 s with loading the state (~90 ms a step) | 4.4 GB peak |
| **WebGPU in headless Chrome 156** (the crowd's page) | **15–23 s**: the training loop ~9 s (~0.33 s a step, and the first step's 4.1 GB upload), the rest instantiating the trainer, loading the state in WebAssembly, the checkpoint (3.5 GB down from the GPU) | 7.8–8.4 GB resident for the browser's processes |

A `-O3` web build (seconds to build since the per-function translator) gives the same bytes (the same result
manifests) and about the same job time: the job is the GPU's and the loading's, not the translated tern code's.

Where the full-weight memory goes (`TERN_GC_STATS=1`, 4 steps): 137 GB allocated (34 GB per step), 2.3 GB live at
the end, a heap high-water mark of 15.4 GB, and `TERN_GC_GROWTH=2` changes nothing. So the peak is not the state (masters
453 MB, momentum 451 MB, E's accumulators 136 MB, the int8 copies ~226 MB and the int32 gradients ~905 MB: the
~2.3 GB live) and not the collector's headroom. It is transient tensors of E's shape, V × D = 136M entries, 1.1 GB
each in int64: E's dense gradient (`zeros("int64", [V, D])` in the CPU head's backward, `hybrid_int_model.tern`
line 2698, where the WebAssembly run stops) and the trit update's passes over all of E. The activations and the
other buffers are sized by the job's seq already (the trainer's cfg takes seq=), so (c) saves nothing.

Estimates for a volunteer's full-weight job (not built; none of them changes the integers of a job that keeps E
training):
- **(a) E's gradient on the touched rows only** (the GPU head's egrow path, on the CPU): at seq 256 the touched rows
  are the inputs' plus every row of the targets' groups (729 rows per group; 256 targets over 243 groups hit ~160 of them if spread evenly): ~70% of E, so
  ~30% of the E-sized traffic goes. Not enough alone.
- **(b) E frozen for crowd jobs** (volunteers train the layers; the coordinator, or a slower outer loop, trains E):
  removes E's gradient, its update and the E-sized temporaries. The job then looks like the LoRA run plus the layers'
  own gradients, momentum and copies (~0.8 GB more): **~4.5 GB native**, which fits a 6 GB WebAssembly heap. This is
  the change that makes a browser full-weight job possible.
- (c) as above: nothing.

### A round trip on the real model

- **LoRA, two Node volunteers running the WebAssembly trainer** (`--mode lora --workers-per-round 2 --verify 1`): the
  base once (221 MB), the round's adapters, both jobs trained by both workers (identical SHA-256s, `dd2afb10…` and
  `4cf58e49…`), all four results verified by native replay, merged; val 3.63061 → 3.63250 after one round at lr 26843
  × `lr_lora=3`.
- **Full weights, two Node volunteers running the native trainer** one after the other (the WebAssembly trainer runs
  out of memory, above): 465 MB state download, uploads of 203 MB each, both results verified by replay (`e55f3848…`,
  `674ea0c6…`), merged in 15 s; val 3.63061 → 3.63265; the next round's delta is 205 MB.
- The tiny model's tests run the same coordinator with the WebAssembly trainer in a Node worker for both modes.

### In a browser

`/train-llm` runs the trainer's web build (`--web DIR`: `hybrid_int_train.{js,wasm}` linked with env "web",
`TERN_WASM_HEAP_MB=12288`) with `llm_core.js` as the Node worker uses it. The page needs a cross-origin-isolated origin
(the coordinator sends the headers) on HTTPS or localhost.

- **The device.** A Web Worker (`llm_worker.js`) asks for a WebGPU adapter with subgroups of exactly 32 lanes (the
  kernels' simdgroups: Apple, NVIDIA, Intel Xe, AMD in wave32), starts the trainer once with `TERN_DEVICE=gpu
  TERN_GPU_RESIDENT=1` and lets it run its GPU self-test ([wasm.md](wasm.md) "Training on WebGPU"). Without one it
  trains on the CPU (WebAssembly threads), which runs LoRA jobs; in full mode the coordinator gives a worker that
  reports `device=wasm-cpu` no jobs, with the reason on the page (a full-weight job doesn't fit the CPU path: above).
  The page shows the device, the last job's time and tokens/s, and the MB down and up; the status page shows every
  worker's.
- **A fresh trainer per job.** Each job runs in a new Web Worker (`llm_trainer.js`) with one instance of the trainer:
  the compiled module is passed in, the state's and the job's files are transferred in (no copy) and come back with
  the result, and the worker is ended after, which frees its WebAssembly heap and its GPU device at once. One instance
  calling `main` again for every job (as the MNIST page does) ran out of the 12 GB heap on the third full-weight job,
  loading E: the last job's tensors that held device copies stay rooted until the next batch ends, and the heap
  fragments. Per job the fresh instance costs instantiating the module and the GPU self-test (~1 s).
- **The state across rounds** stays in the holding worker's memory: a new round's delta is applied file by file in
  place, checked against the round's manifest; a failure downloads the whole state.
- **Bit for bit.** Every browser result in the runs below was verified by native replay; one round-2 result was also
  replayed on the CPU (203 s): the same manifest as Chrome's WebGPU and native Metal.

Real rounds on next6-l8 (`--workers-per-round 2 --verify 1 --replay-device gpu --eval-device gpu`), one headless
Chrome on the Mac's GPU (`crowd/headless_worker.js`) doing both jobs of each round:

| | `--momentum mean` (2 rounds; round 3 hit the check bug above) | `--momentum zero` (3 rounds) |
|---|---|---|
| job (16 steps) in the page | 17–21 s | 15–19 s (the `-O3` build: 17–23 s) |
| the coordinator per job: unpack, hash, `check` / with the GPU replay | | 10–11 s / 18–19 s |
| a round, 2 jobs one after the other, merge, publish, eval | 128–152 s | 87–115 s (merge 6–10 s, publish 10–11 s) |
| val after rounds 1, 2, 3 (lr 26843; base 3.63061) | 3.63265, 3.62718 | 3.63084, 3.62746, 3.62674 |
| lowest free memory (the page, the coordinator's merge and replays) | 23% | 20% |

LoRA mode in the browser is as before (the tiny model's run: 3 rounds of 2 jobs, rounds 1 and 2 as deltas).

### Containing cheaters

Replay catches a bad result only when it is drawn (`--probation` 2, then `--verify`). A name that behaves through
probation and then cheats on unverified jobs gets its bad results merged until a replay catches it. What limits the
damage (`crowd/llm.py`, `examples/crowd_llm_tool.tern`; tests in `tests/test_crowd_llm.py`):

- **Every round's first accepted result is replayed**, and every later unverified result must have that result's
  rule step counts and bias weights (`crowd_llm_tool check ... REF`: all `.ct.npy`, `E.tst.npy`'s steps, bias weight
  and fraction bits; every job of a round takes S steps from one state, so they are the same in all of its results).
  Without it an untrained upload accepted unverified passed the format check (it allows 0..S steps) and stopped the
  merge (`differ in the rule's step counts`) for good: the round never closed. One extra replay a round (5–9 s on the
  GPU).
- **Rollback** (`--rollback 1`, the default). The coordinator records which results (job, name, verified or not) each
  round's state was merged from, and keeps the merged results of the last `--keep` rounds on disk. When a name is
  banned, the earliest published round merged from one of its unverified results is rebuilt from the round before
  with the other results (the merge is exact, so this is the state those results alone give: tested bit for bit),
  re-published and re-evaluated; the rounds after it trained from the bad state, so they are discarded and that
  round's jobs are handed out again under new ids (`R-Kg1`: an upload for a discarded job is stale, not mistaken for
  a new one). Workers notice by the state's SHA-256 (a rebuilt round has the same number and another hash:
  `llm_core.js` downloads it again). Verified results of the banned name stay: a replay showed they are the job's.
  - Rounds older than `--keep` can't be rebuilt here (their inputs are deleted): the coordinator logs them. What is
    possible: keep more rounds (`--keep N`: per round ~1 GB of state and ~0.4 GB per merged result, d768 at
    `--momentum zero`), or rebuild from the last clean state by replaying every later round's jobs natively (exact, so
    the honest results come out bit for bit), at the cost of a replay per job. Not built.
- **Clipping** (`--clip C`, default 2; 0 turns it off). Each result's change of the master matrices, in units of the
  round's row scales, has an integer norm (`isqrt` of the exact sum of squares); a result above C × the round's
  lower-median norm is scaled down to it before the average (a Q16 factor, rounded down; trit E's vote and the gains
  are not clipped: one result moves E's λ mean by at most 1/K of its own change). The merge prints every result's norm
  and its ratio to the median whether clipping is on or not. Honest d768 results came within 1.029× their round's
  median over 168 results ([The outer optimizer](#the-outer-optimizer)), so the default never touches one there; the
  lower median is the honest side when fewer than half the results are bad. A poisoned result in the tests is scaled
  down; replay still decides whether it is the job's.
- **Per-address limits** (`--rate-jobs` per minute, default 600; `--rate-uploads` per hour, default 600;
  `--new-names` per hour, default 30; 0 turns one off). Over the job limit a worker is told to wait; an upload over
  its limit gets HTTP 429 before its body is read (one upload costs ~10 s of checking). Behind a proxy or tunnel the
  socket's address is the proxy's: `--trust-proxy` reads `CF-Connecting-IP` / `X-Forwarded-For` (only behind a proxy
  that sets them: anyone can send them).
- **A new-name check** (`--name-check MODULE:FUNC`): `FUNC(name, address, token)` runs on a name's first job request
  and returns None to let it in or the reason to refuse it. The default, `crowd.name_check:allow`, lets every name in;
  `crowd.name_check:signed_names` takes only names with an invite token (HMAC-SHA256 of the name under
  `CROWD_NAME_SECRET`; `python -m crowd.name_check NAME` prints it). The page passes `?token=` (the Node worker
  `--token`). A Turnstile or ALTCHA check plugs in the same way (the hook would verify the token with the service);
  none is set up here (no third-party account).

### Restarts

The coordinator writes its state to `DIR/coord.json` after every change: the round, the open round's jobs and who
holds them, every result's manifest hash and path, the workers (strikes, bans), the history, the published rounds'
hashes, the rounds' merge records (rollback) and the traffic counters; atomically (a temporary file, fsync'd, then
renamed). Started again on the same `--dir` without `--fresh`, it resumes: it checks the round's state against the
manifest hash it published, re-hashes every recorded result (one that changed or went missing is dropped and its job
handed out again), and if the round's jobs were all in (the merge was cut short) merges the round again: the merge is
exact, so it gives the same state. Settings that change the run (`--base`, `--data`, `--steps`, `--opts`, `--seed`,
`--momentum`, ...) must match, else it stops and asks for `--fresh` or another `--dir`. Tested: the coordinator killed
with SIGKILL right after a round's last upload and again in the middle of the next round, restarted each time, ends
with the same rounds' manifest hashes and losses (`val.txt`) as a run never interrupted. A crash costs the jobs in
flight (their uploads fail; workers ask again), not the round.

### Overlapping rounds

A round is the slowest job, its upload and check, then the merge, publish and eval, and a volunteer whose job is in
waits for all of that. `--overlap 1` hands out the next round's jobs as soon as every job of the open round is out
(assigned, or in), on the newest published state: the open round's. So:

- **What each job trains from.** Round r's jobs train from round r's state when they are made after round r − 1 was
  merged (the first round, and any round whose jobs weren't all out early), else from round r − 1's: one round stale,
  never more (round r + 2's jobs can't open before round r is merged and published, because they need round r + 1's
  state as their base). The job's `state` line says which; its `round` line is the round it counts for. Replays use
  the job's own base.
- **How the merge takes them.** Each result is applied as its change from its base onto the round's state
  (`crowd_llm_tool merge from=BASE`): the masters' real values cur + Σᵢ (Pᵢeᵢ − P_b e_b) / K, requantized to the
  largest of the results' and cur's row scales; the gains, the rule's normalizers r2 (floored, kept ≥ 0) and its step
  counts and bias weights the same way (cur's plus the results' change); trit E's λ = cur's + the mean change, with the
  vote's trits each result's change applied to cur's trits; the inner momentum the results' mean or zero as before.
  With BASE = the round's own state this is the plain merge byte for byte (tested), and each formula is checked
  against numpy on the tiny model. The outer step (`--outer`) and clipping apply to the same changes.
- While a round merges, its next round's jobs are handed out and their uploads accepted; when the merge is done they
  become the open round (merged at once if they are all in).

**Quality** (the dynamics harness's `--stale 1`: round r ≥ 1's jobs train from round r − 1's state and merge from
there onto round r's, as the coordinator does in steady state; d768, the peak lr, K 4, S 16, zero momentum, Metal,
6 rounds, two seeds):

| round | plain, seed 1 | one round stale, seed 1 | plain, seed 2 | one round stale, seed 2 |
|---|---|---|---|---|
| 1 | 3.63091 | 3.63091 | 3.63292 | 3.63292 |
| 2 | 3.63217 | 3.62689 | 3.62600 | 3.62855 |
| 3 | 3.62809 | 3.62790 | 3.62659 | 3.62858 |
| 4 | 3.62928 | 3.62957 | 3.62565 | 3.62684 |
| 5 | 3.62704 | 3.62456 | 3.62925 | 3.62746 |
| 6 | 3.62520 | 3.62820 | 3.62742 | 3.63001 |

Stale − plain over rounds 2–6: −0.0053, −0.0002, +0.0003, −0.0025, +0.0030 and +0.0026, +0.0020, +0.0012, −0.0018,
+0.0026: +0.0002 on average, inside the seeds' own spread (0.0015–0.006). One round of staleness costs nothing
measurable here (round 1 is the same in both: its jobs are round 0's state either way). The delta a worker downloads
is the same size (44.7–47.5 MB against 44.7–47.8).

**Tokens per volunteer-hour** (an estimate from the measured stages, not an end-to-end run on the d768 model: the GPU
was shared). A volunteer's job is 4096 tokens (16 × 256). Without overlap a worker with one job per round waits for
the whole round: its job (15–23 s in Chrome on the M4 Pro), its upload and check (~10 s, with a replay ~20 s), then
the merge (13.4–15.6 s for 4 results, measured here), publish (~10 s) and eval (~5–10 s), and the delta download:
~65–80 s a job, ~180–230k tokens an hour. With `--overlap 1` it takes the next round's job as soon as its upload is
answered: ~30–40 s a job, ~370–490k tokens an hour (~2×), as long as the coordinator's merge, publish and eval
(~30–35 s a round) keep up with the slowest worker; past that the rounds are the coordinator's pace, and the jobs
still never wait more than one round (the next round opens only when the open one's jobs are all out). The
mechanics are tested on the tiny model over HTTP (`test_overlap_hands_out_the_next_round_early`).

### Serving the state from a static host

Every worker downloads the same files each round (the round's delta, ~28 MB at `--momentum zero`, or the whole state
once). `--state-base-url URL` tells workers to fetch them from `URL/round_R.bundle.gz` and `URL/round_R.from_Q.gz`
(a bucket or CDN: Cloudflare R2, a Hugging Face repo, any static server), and `--publish-hook CMD` copies each round's
new files there before its jobs go out (`{files}`: the new files, `{dir}`, `{round}`; e.g. `rclone copy {files}
r2:bucket/run1` or `cp {files} /srv/mirror`). The coordinator then only hands out jobs, receives uploads and serves
the small job data. Integrity needs no trust in the host: the job names the state's manifest SHA-256 (`state_sha`),
and the worker checks what it assembled against it. On a mismatch or an error it tries the host's whole state, then
the coordinator's `/llm/state` (tested: with a host serving round 1's files altered, the worker falls back and the
run finishes with no rejected result; with a correct host the coordinator serves no state at all). For browsers the
host must allow CORS (`Access-Control-Allow-Origin` for the page's origin); the page is cross-origin isolated
(COEP `require-corp`), and a CORS fetch satisfies that without a `Cross-Origin-Resource-Policy` header. Nothing is
deployed: the owner picks the host.

### Hosting it online: what it needs

Nothing here is deployed (the coordinator binds 127.0.0.1 unless told otherwise); these are the requirements, measured
where they could be on this Mac.

- **HTTPS.** WebGPU, SharedArrayBuffer and WebAssembly threads work only on a secure page (HTTPS, or `localhost`);
  the coordinator already sends COOP / COEP / CORP for `/train-llm`, its scripts, `/web/` and `/llm/`. The ways in
  are [Putting it online](#putting-it-online-a-link-anyone-can-open)'s: a tunnel (`cloudflared`), or a server with a
  certificate or behind a reverse proxy (`crowd/llm.py` has no `--tls-cert` yet: a proxy does it).
- **Volunteers.** Chrome or Edge 137+ (JSPI), a GPU whose WebGPU adapter has 32-lane subgroups (Apple M-series,
  NVIDIA, Intel Xe, AMD in wave32; Firefox and Safari untested), 6 GB+ of GPU memory (4.1 GB of device copies), and
  ~8–10 GB of free RAM for the page.
- **Bandwidth per volunteer.** The first visit: 15 MB of program and 319 MB of state. Then per round ~28 MB down and
  ~25 MB up (`--momentum zero`). A round takes the slowest worker's job (~20 s on the M4 Pro), its upload and check
  (~20 s with a replay), and the merge, publish and eval (~25–35 s), so ~1.5 min: ~40 rounds and ~2 GB (half of it
  up) per volunteer-hour at S = 16; S = 32 sends ~60% of that for the same tokens.
- **Bandwidth at the coordinator.** N volunteers × 28 MB out and × 25 MB in per round: 16 volunteers at 40 rounds an
  hour are ~18 GB out and ~16 GB in an hour (~5 MB/s each way). The download is the same file for everyone (the
  round's delta), so a CDN ([Serving the state from a static host](#serving-the-state-from-a-static-host):
  `--state-base-url`, `--publish-hook`) or the torrents of [Scaling](#scaling-to-hundreds-of-volunteers) can carry
  it; the uploads can't be shared.
- **Coordinator compute per job:** unpacking, hashing and `check`: ~10 s (one thread per upload). A replay: 5–9 s
  and 4.4 GB on the Mac's GPU (`--replay-device gpu`), or 125–200 s and 12 GB on 2 CPU threads. So the GPU replays
  ~400–700 jobs an hour (the CPU 20–30), which at `--verify 0.25` (plus every new worker's probation job) checks
  ~1600 jobs an hour; the unpack-and-check, ~360 an hour per core, is the next limit. **Per round:** the merge (6–10 s
  and 5.4 GB for 2 results, 15 s and 6 GB for 4; trit E's merge holds every result's E and accumulators, ~0.4 GB each,
  so 16 results need ~11 GB: it would want a streamed merge), publishing (~10 s: gzip of the 1 GB state and the
  delta) and the eval (~5–10 s on the GPU).
- **Storage.** Per kept round (`--keep`, default 2): the state 1.05 GB, its gzip 319 MB, the delta 28 MB. Per open
  round: each unverified or verified result unpacked (~0.8 GB with the momentum linked from the round) and each replay
  (~1 GB), deleted after the merge. Keep every Nth round's state elsewhere for the record (the coordinator doesn't).
- **Abuse.** What exists: names only (no accounts), a ban at the first mismatch with a replay (`--strikes 1`),
  replays of every new worker's first `--probation` (2) jobs and of a `--verify` share drawn unpredictably
  (`secrets.SystemRandom`), duplicate jobs compared, jobs only
  from assigned workers, an upload cap (`--max-upload`, 4 GB by default: ~100 MB is plenty with `--momentum zero`),
  and since [Containing cheaters](#containing-cheaters): each round's first result replayed and the others' rule state
  checked against it, a rollback of the kept rounds merged from a banned name's unverified results, a clip of each
  result's change at 2× the median's, per-address limits on job requests, uploads and new names, and a new-name hook
  (no CAPTCHA service is set up). A restart resumes the round ([Restarts](#restarts)). What doesn't: rounds older
  than `--keep` can't be rolled back, and a worker who behaves through probation still gets about 1 − verify of its
  bad results merged until a replay catches it (each one capped by the clip, and undone by the rollback if kept).

## Limitations and next steps

- **Scale.** The simulation is a 118k-weight MNIST net. On the d768 LLM ([Training the LLM](#training-the-llm)) plain
  averaging of 4 × 16-step copies, with the momentum zeroed each round, tracks synchronous data parallelism within
  one seed's noise over 4 rounds at both lrs; at the peak lr an outer Nesterov step leans better over 6 rounds and
  two seeds but not beyond their noise ([The outer optimizer](#the-outer-optimizer)), and longer runs are untested.
- **Traffic.** On the LLM `--momentum zero` takes a round to ~53 MB per worker ([Traffic](#traffic)); what's left is
  the masters' and E's accumulators' deltas, gzip'd.
- **Verification cost** grows with the model (see Trust).
- **Browser workers** run on WebAssembly ([wasm.md](wasm.md)): about 1.6× slower than native on the same cores. Their
  big int8 / trit matmuls run on WebGPU when the browser has it, exactly; speed on real GPUs isn't measured yet. They
  download the whole training set (43 MB) once per visit.
- **Verification by volunteers** (see Scaling) isn't built. Sub-coordinators exist only as `--group-size` inside
  one coordinator, not as separate servers.
- **Torrents were tested locally only** (web seed, aria2c, two browsers with a local tracker), not over the
  internet with public trackers and NATs.
- **Prototype gaps.** Rounds close only when a result arrives (no timer). There is no authentication beyond names
  (the LLM coordinator has a new-name hook), and the MNIST coordinator is a single process holding all state in memory
  (the LLM coordinator persists its state and resumes). Data is local to each worker.
