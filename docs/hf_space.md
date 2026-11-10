# A Hugging Face Space for the integer hybrid (2026-10-29)

A chat with next6-l8 (step 03973) on Hugging Face, in two versions:

- **In the browser** (deployed): a static Space, <https://huggingface.co/spaces/loveofdoing/ternary-chat>, public since 2026-11-03 (the owner's decision; its weights
  are downloadable, see [Before making it public](#before-making-it-public)).
  The decoder is WebAssembly, written in C as a port of the numpy spec. It gives the tern decoder's tokens.
- **On a Linux x86-64 CPU in Docker** (built and tested, not deployed): the chat harness (docs/chat.md) over
  `hybrid_int_gen`, compiled by tern's x86-64 target (docs/linux.md).

Why two versions: Hugging Face no longer hosts Docker or Gradio Spaces on the free `cpu-basic` hardware without a PRO
subscription. `create_repo(..., space_sdk="docker")` answered `402 Payment Required: hosting Gradio and Docker Spaces on
free cpu-basic requires a PRO subscription`, with the note "Static Spaces are free for everyone". The free version has
to run the model in the visitor's browser.

## In the browser (the static Space)

| file | role |
|---|---|
| `space/web/decoder.c` | the decoder: one token at a time with the 9-level K / V cache, the two-level head and its sampler. It is a port of `tern/intref_hybrid_decode.py` `Decoder.step` and `tern/intref_head2.py` `sample` / `greedy` (the PRNG of intref_bwd), integers only. Each step names the spec function it follows. WebAssembly SIMD128 dot products (int8 × int8, and int16 × int8 for the cube), int32 sums. C, not tern: tern has no WebAssembly target |
| `space/web/build_wasm.sh` | `decoder.c` to `static/decoder.js` + `static/decoder.wasm` (24 KB) with emscripten (`emcc` on the PATH, or the `emscripten/emsdk` Docker image). `-O3 -msimd128 -fwrapv` |
| `space/web/export_web.py` | a checkpoint as one blob for `decoder.c`: E as trits packed 4 per byte (34 MB, not 136 MB of int8), the int8 W8 of every other matrix, the Q32 row scales, Q16 gains, the group members, and the RoPE tables of the spec's Decoder for tmax 2048. It is gzipped in 24 MB parts: 127 MB raw, 94.3 MB gzipped. The tokenizer is gzipped too (`model/tokenizer.json.gz`, 5.9 to 2.2 MB). No float anywhere in the decoder |
| `space/web/static/worker.js` | the Web Worker. It fetches the parts into the Cache Storage and streams them through `DecompressionStream("gzip")` straight into the WebAssembly memory. It renders the chat template exactly as `ternary/tokens.py` `render_template` does, keeps one conversation's K / V cache (only the tokens after the common prefix are fed), streams the reply, and stops at `<|end|>` or another chat marker, or on Stop between tokens |
| `space/web/static/index.html` | the page (no dependencies): chat or complete mode, temperature, top-k, max tokens, seed, system text. `?bench=1` runs a fixed greedy, seeded and long reply and leaves the results in `window.__ternBench` |
| `space/web/static/tokenizers.js` | `@huggingface/tokenizers` 0.2.0 (Apache-2.0), vendored |
| `space/web/check_exact.py`, `test_native.c`, `wasm_cli.mjs` | the exactness checks (below) |

```sh
sh space/web/build_wasm.sh                                       # only after a decoder.c change (the outputs are committed)
uv run python space/make_space.py OUT --static runs/next6-l8/step_03973                  # OUT: the Space's files
(cd OUT && python3 -m http.server 8765)                          # then http://127.0.0.1:8765/
uv run python space/make_space.py OUT --static runs/next6-l8/step_03973 --push loveofdoing/ternary-chat
```

`--push` creates the Space private (`space_sdk="static"`) when it is missing, refuses to upload to a public one, and
replaces its files. **The weights are in the private Space repository itself** (`model/`, 94 MB in LFS). A browser
can't fetch a private model repo anonymously. A private static Space is served only to signed-in members of the
account: the huggingface.co page loads `*.static.hf.space` with a short-lived signed token. A bearer token doesn't work
there.

### Exactness

The same tokens as `examples/hybrid_int_gen.tern` on the Mac (build/hybrid_int_gen, ternc, `TERN_DEVICE=cpu`,
`tmax=2048`, `stop=-1`). `check_exact.py` runs five cases of 200 new tokens each:

| case | prompt | settings |
|---|---|---|
| short greedy | the chat template around "What is the capital of France?" (11 tokens) | greedy |
| short sampled | the same | temperature 0.8, top-k 40, seed 7 |
| short top-k 5 | the same | temperature 0.5, top-k 5, seed 99 |
| long greedy | 900 tokens of docs/linux.md | greedy |
| long sampled | the same | temperature 1.0, all tokens, seed 12345 |

The long cases run to position 1100, past the local heads' 512-token window, so the window and its sink are checked.

- `test_native`: decoder.c built natively (clang -O2). All 1000 tokens equal.
- `wasm_cli.mjs`: the same `decoder.wasm` the page loads, under node 25. All 1000 tokens equal.
- **In Chrome** (headless Chrome 156 via puppeteer-core, `?bench=1`, on the deployed Space and locally): the greedy reply
  `538,4318,304,5680,334,7532,30` ("The capital of France is Paris.") and the seeded reply
  `538,4318,304,5680,334,27876,…,61896,30`. Both are the Mac's tokens up to the `<|end|>` where the page stops. The
  seeded reply ran on the cache the greedy one left, rolled back to the common prefix.
- The tokenizer: `@huggingface/tokenizers` gives the Python `tokenizers` ids on 11 test texts. They include the chat
  template, digits, CJK, emoji, accents, code, contractions and 60 KB of docs/LANGUAGE.md. Its decoding matches too,
  with `clean_up_tokenization_spaces: false`.

### Speed and load

| | |
|---|---|
| download | 94.3 MB of weights (6 gzip parts) + 2.2 MB tokenizer + 86 KB of page and code |
| first visit (deployed Space, headless Chrome, this Mac's connection) | 12.5 s to ready |
| later visits (from the Cache Storage) | 0.9 s to ready (gunzip of 127 MB into the WebAssembly memory) |
| decoding, Chrome, M4 Pro, one thread | 170–200 tokens/s (a 256-token reply: 187 tokens/s) |
| prefill (node 25, the same wasm) | 6.4 ms per prompt token over a 900-token prompt |
| node 25, the same wasm | 185 tokens/s short context, 130 tokens/s at positions 900–1100 |
| memory | 127 MB of weights + 38 MB K / V cache (2048 positions) + working buffers: ~180 MB |

Decoding is single-threaded. WebAssembly threads need SharedArrayBuffer, so cross-origin isolation (COOP / COEP
headers), which a static Space can't set. Expect a fraction of the M4 Pro's speed on slower laptops and phones; that
hasn't been measured. Per token, the work is ~89M multiply-adds in the layers plus the head's 243 group rows and one
group's 729 token rows. The flat 177,147-row head is never computed, as in hybrid_int_gen's GPU path.

### Why this approach

- **Pyodide + numpy (the spec)** would be exact by construction, but slow. The numpy spec decodes at 8 tokens/s
  natively on the M4 Pro (`HybridRefBackend`'s loop, which also computes the full 177,147-row head), and Pyodide's
  numpy is a slower build of it. It would also need a ~10 MB runtime plus int16 masters in memory.
- **A C / WebAssembly port of the spec** (chosen): exact once checked, 24 KB of code, 20 times faster than the spec.
  The spec's integer semantics (floor division, round-half-up shifts, the integer exp, the clamps) port one to one.
- **ONNX Runtime Web**: its integer ops (MatMulInteger, …) don't cover the rounding shifts, the integer exp or the
  two-level sampler. Making it bit-exact would mean writing those as custom ops anyway.

## Which model

The default is **next6-l8 step_03973**. It is the newest pretrain (8K context through long-context training, YaRN
tables, a trit E, a two-level head over 3^11 = 177,147 tokens), with 225M parameters, 136M of them the tied
embedding. The pretraining mix includes chat data in the chat template (`<|user|>…<|end|><|assistant|>`), so the base
model answers in that template without fine-tuning. Greedy, on the Mac:

- "What is the capital of France?" gives "The capital of France is Paris."
- "How do I reverse a list in Python?" gives steps that start sensibly and then go wrong.
- "Write a short poem about the sea." loops.

The only chat SFT in the repo is `sft-v3-chat/step_19532` (HF `chat-v3/`). It is an older family: v3, vocabulary
32768, context 1024. On the same three questions it answered worse: it didn't say Paris, and it rambled. No newer SFT
of next6 exists, so both Spaces serve the base model in chat mode. Complete mode continues plain text.

## The Docker Space (built, not deployed)

The same chat on a server, if a PRO account or another host is ever used. Its sources:

| file | role |
|---|---|
| `space/Dockerfile` | ubuntu:24.04 + clang 18 + libsimde-dev + a venv with numpy, tokenizers and huggingface_hub; compiles `examples/hybrid_int_gen.tern` and `examples/slim_ckpt.tern` with compiler.py (x86-64 through tern/x86.py) into `bin/` |
| `space/app.py` | at start: fetches the slim export (`next6-l8-final-slim/next6-l8-final.tar.xz` from the private model repo, using the `HF_TOKEN` secret) and unpacks it with `bin/slim_ckpt`, then serves chat/server.py over chat/engine.py's `HybridBackend` (one persistent `hybrid_int_gen serve=1` decoder with its K / V cache) |
| `space/make_space.py` | assembles the Space repository: only the sources it needs (tern/, the decoder's 7 tern programs, chat/, the 4 lens/ modules chat/server.py imports, ternary/, space/): 202 files, 6 MB, no weights. `--push USER/NAME` creates the Space **private** if it is missing, refuses to upload to a public one, and uploads |
| `space/README.md` | the Space card (`sdk: docker`, `app_port: 7860`) |

```sh
uv run python space/make_space.py OUT
docker build --platform linux/amd64 -t tern-chat OUT
docker run -p 7860:7860 -e MODEL_ARCHIVE=/x/next6-l8-final.tar.xz -v DIR:/x:ro tern-chat   # a local copy of the archive
# or, on HF: create it private, set the secret, push
uv run python -c "from huggingface_hub import HfApi, get_token; a = HfApi(); r = 'loveofdoing/ternary-chat'; \
  a.create_repo(r, repo_type='space', space_sdk='docker', private=True); a.add_space_secret(r, 'HF_TOKEN', get_token())"
uv run python space/make_space.py OUT --push loveofdoing/ternary-chat
```

The secret is better as a fine-grained token that can only read `loveofdoing/tern-int-hybrid-114m-mix`, not the
login token.

The page is chat/static/index.html with these edits, made by `app.py` `lite_page`, which stops at startup if the file
no longer matches them: no inspector links, no steering panel, no top-p or penalty sliders (the hybrid's sampler
ignores them), the max-tokens slider capped, and a one-line notice that this is a base model. The server answers only
`/`, `/api/info`, `/api/generate`, `/v1/models` and `/v1/chat/completions`. The lens/ endpoints run numpy reference
forwards, which 2 vCPUs can't handle.

### Limits (environment variables of the image)

| | default | |
|---|---|---|
| `TMAX` | 2048 | the decoder's context (`TERN_HYBRID_ARGS=tmax=...`). Longer conversations are cut in blocks (docs/chat.md "Long conversations") |
| `MAX_NEW` | 256 | the most new tokens per reply (any request is clamped). The default per reply is 160, at temperature 0.7 and top-k 40 (`chat_defaults.json`) |
| `QUEUE` | 4 | requests waiting behind the running one. More get a 503. Replies run one at a time (chat/server.py's lock) |
| `TERN_THREADS` | 2 | the free tier's vCPUs |
| `TERN_DEVICE` | cpu | |

### Exactness of the Docker build

The prompt was the chat template around "What is the capital of France?" (ids `0,2,1715,334,281,4318,304,5680,47,4,3`),
48 new tokens, `stop=-1`, `tmax=2048`. Results:

- Container (linux/amd64, `--cpus=2`, the slim export unpacked by `bin/slim_ckpt`) against the Mac (ternc build,
  original training checkpoint `runs/next6-l8/step_03973`, both `TERN_DEVICE=cpu` and `gpu`): the same 48 ids, greedy
  (`temp=0`) and sampled (`temp=0.8 topk=40 seed=7`).
- Greedy starts `538,4318,304,5680,334,7532,30,4` ("The capital of France is Paris.<|end|>").
- Seeded sampling starts `538,4318,304,5680,334,27876,...`.

The container ran under Docker Desktop's amd64 emulation (Rosetta), whose CPU reports AVX2. So this checked the AVX2
kernels (docs/linux.md "x86 kernels"), not VNNI. tests/test_x86_kernels.py checks that every level gives the same
integers.

### Speed of the Docker build

Local container (Rosetta x86-64 emulation on an M4 Pro, `--cpus=2`, AVX2 kernels; not an HF machine):

| | |
|---|---|
| unpacking the slim export at start (94 MB .tar.xz into int16 tensors) | ~10 s |
| a short reply (8 tokens) | 86 tokens/s |
| a 256-token reply | 52 tokens/s (4.9 s) |

Not measured on HF's own CPUs: the Space couldn't be created (above). For reference, docs/linux.md measured
`hybrid_int_gen` on next6-l8 at 33 tokens/s on a 4-core AVX-512 VNNI Xeon (shared, greedy, 64 tokens), and 6 tokens/s
on the SIMDe path. On 2 vCPUs, expect somewhat less than that: on the order of 15–30 tokens/s.

### Other server options

- **numpy reference backend** (`--backend ref`, tern/intref_hybrid_decode.py). It is exact too, but it is the spec,
  not a fast path: each token runs the full 177,147-row head in numpy. The compiled decoder is the one to use.
- **A GPU Space (NVIDIA T4, sm_75, paid).** tern's CUDA backend (docs/cuda.md) ran hybrid_int_train bit for bit on an
  RTX 2080 SUPER, which is also sm_75. Whether hybrid_int_gen's decode path runs on PTX is being checked on that
  machine. It is not verified here. Decoding one token at a time is small work per launch, and docs/cuda.md shows
  that host-device copies dominate. So the CPU path may stay competitive at this size.
- **A static Space (free).** Done: [In the browser](#in-the-browser-the-static-space).

## Before making it public

The static Space was made public on 2026-11-03, by the owner's decision; the model repo stays private. The
checklist below still applies to the release: the items it lists are not done yet. **Making the static Space public
publishes the weights**: they are files of the Space repository (`model/`), downloadable by anyone who opens the page.
Equivalently, the weights could move to a public model repo and the page fetch them from there (`resolve/main/...`).
Either way it is a release of the model. It needs:

- **A model card** for the model repo, with next6-l8's section: architecture, the training (next6 pretraining, then
  the long-context stage, docs/long_context_phase.md), evaluations (modelbench), and limitations (a base model: wrong
  facts, loops, no safety tuning).
- **A license** for the weights and the code. The model repo says `license: other`, and the GitHub repository's
  license must cover the tern sources the Space ships.
- **Data licenses** of next6's mix, all to be checked and attributed:
  - FineWeb-Edu and FineMath: ODC-By (attribution).
  - Project Gutenberg: public domain in the US, but the Gutenberg trademark and license terms apply to redistributed
    texts.
  - Wikipedia, including the es / fr / de / pt / it editions: CC BY-SA.
  - Python code from SmolLM-Corpus python-edu: under each source repository's license, and The Stack v2 terms.
  - Chat data: SmolTalk is Apache-2.0. Any OASST / Dolly / LLaVA in the mix brings its own terms (OASST Apache-2.0,
    Dolly CC BY-SA 3.0, LLaVA generated with GPT-4: OpenAI's terms).
  - Cosmopedia: Apache-2.0. TinyStories: CDLA-Sharing.
  - The synthetic sets (passkey, mqar, bookqa, injected errors) are derived from the above.

  docs/long_context_phase.md lists the sources by token count.
- **The page's notice** (a base model, often wrong, not for advice) stays. A static Space has no server and so no
  abuse to limit: each visitor runs the model on their own machine.
- For the Docker Space only: **abuse limits** (the queue limit is the only one now: add a rate limit per IP, and
  possibly remove `/v1/chat/completions`), and **the token** (a public Space can't use the owner's login token as its
  secret: use a fine-grained read-only token, or make the weights public and drop the secret).

## The ReGLU toy (a second static Space, `loveofdoing/ternary-reglu`)

This Space runs the packed recurrent ReGLU toy in the visitor's browser
([docs/tfs_packed_reglu_fast.md](tfs_packed_reglu_fast.md)). The whole model step is one program of 5.9 M scalar ReGLU
gates with ±1 coefficients: the d128/L4 integer hybrid with an 85-token vocabulary, its compiled actor controller and
the compiled addition skill. Visitors build a task, or edit the root token stream, and watch the actor trace.

| file | role |
|---|---|
| `space/reglu/host.c` | `tfs/packed_reglu_fast.c` (included unchanged) plus the state feedback of the `Run` shell: the first `nf` outputs become the next state, each port narrowed to its dtype as numpy's `astype` does |
| `space/reglu/build_wasm.sh` | builds `static/reglu_wasm.js` + `.wasm` (12 KB) with emscripten. It sets 320 MB of initial memory and allows growth to 2 GB |
| `space/reglu/static/toy.js` | reads the `.npz` archives in the browser (ZIP64 + `DecompressionStream`), ports `Run.run` / `Run.tick` / `public_answer`, and ports the task builder (`actor_mid_data.prompt` / `teacher`, `flat_teacher`) |
| `space/reglu/static/worker.js`, `index.html` | the Web Worker (it checks the archive's SHA-256 against the manifest and yields between tokens so that Stop works) and the page: the task builder, the advanced token-stream panel with the Δ counterfactual, the actor trace and the gate statistics |
| `space/reglu/check.mjs`, `check_exact.py` | the exactness check (below) |
| `space/reglu/make_space.py` | assembles the Space: the page, `toy_data.json` (codebooks and train / held-out splits), and `weights/{inline,token}.npz` copied unchanged with the manifest |

```sh
sh space/reglu/build_wasm.sh                                # only after a host.c / packed_reglu_fast.c change
uv run python space/reglu/make_space.py build/ternary-reglu-space
(cd build/ternary-reglu-space && python3 -m http.server 8791)
uv run python space/reglu/check_exact.py                    # wasm vs the native executors
uv run python space/reglu/make_space.py build/ternary-reglu-space --push loveofdoing/ternary-reglu --public
```

**Exactness.** The cases are the evaluator's held-out cases, the last of each of the 7 families, in both delivery
modes, plus the README's counterfactual (the chain `2 3 0 4` with Δ = 1). Each was run by:
- `PackedNetwork` (`packed_reglu_cpu.c`);
- `IncrementalPackedNetwork` (`packed_reglu_fast.c`, native);
- the wasm executor under node with the page's own JS shell.

All **16 of 16 conversations are equal**, both under `compare_runs` (every record, skill event and counter, and every
final state tensor with its dtype) and in the per-microtick phase trace. Headless Chrome 
(puppeteer-core, driving the task builder) gave the same microtick counts and answers on the same 14 cases:
- 12 of 14 correct;
- the out-of-range `nested 28 2` is wrong in both modes, as natively.

Two edited streams also ran in Chrome:
- `BOS CHAIN BOOK_A n2 + n6 THEN n4 QEND` gives `L26` (12 in codebook A);
- the counterfactual gives `L5` (10), the README's answer token 59.
`tests/test_reglu_space.py` runs the leaf cases and the task builder's port of the teacher.

**Speed** (M4 Pro, shared machine):

| | node 26 (wasm) | Chrome, page (wasm) | native incremental |
|---|---:|---:|---:|
| leaf (55–61 microticks) | 1.2–1.4 s | 1.2–1.3 s | 0.7 s |
| nested / chain (313–325 microticks) | 6.8–7.4 s | 7.0–7.4 s | 3.9 s |
| deep (385 microticks) | 8.6 s | 8.6 s | 4.9 s |

That is about 22 ms per microtick in the browser, single-threaded, with 28–30 % of the gates recomputed per microtick.
The native timings include the Python `Run` shell. Loading takes 0.5 s to decode a 38.7 MB archive into about 273 MB
of WebAssembly memory, plus the download. The Space is 77.4 MB, almost all of it the two archives.
