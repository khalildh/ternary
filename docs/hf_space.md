# A Hugging Face Space for the integer hybrid (2026-10-29)

A browser chat with next6-l8 (step 03973) on a Linux x86-64 CPU. It uses the chat harness's client and server
(docs/chat.md) and tern's x86-64 target (docs/linux.md). The sources are in `space/`.

**Status: built and tested locally, not deployed.** Hugging Face no longer hosts Docker or Gradio Spaces on the free
`cpu-basic` hardware without a PRO subscription. `create_repo(..., repo_type="space", space_sdk="docker")` answers
`402 Payment Required: hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription`. Only static
Spaces are free. Deploying needs PRO, or a paid hardware tier, or another host for the same image. That choice is the
user's to make.

## Pieces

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

## Limits (environment variables of the image)

| | default | |
|---|---|---|
| `TMAX` | 2048 | the decoder's context (`TERN_HYBRID_ARGS=tmax=...`). Longer conversations are cut in blocks (docs/chat.md "Long conversations") |
| `MAX_NEW` | 256 | the most new tokens per reply (any request is clamped). The default per reply is 160, at temperature 0.7 and top-k 40 (`chat_defaults.json`) |
| `QUEUE` | 4 | requests waiting behind the running one. More get a 503. Replies run one at a time (chat/server.py's lock) |
| `TERN_THREADS` | 2 | the free tier's vCPUs |
| `TERN_DEVICE` | cpu | |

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
of next6 exists, so the Space serves the base model in chat mode. Complete mode continues plain text.

## Exactness: the same tokens as the Mac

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

## Speed

Local container (Rosetta x86-64 emulation on an M4 Pro, `--cpus=2`, AVX2 kernels; not an HF machine):

| | |
|---|---|
| unpacking the slim export at start (94 MB .tar.xz into int16 tensors) | ~10 s |
| a short reply (8 tokens) | 86 tokens/s |
| a 256-token reply | 52 tokens/s (4.9 s) |

Not measured on HF's own CPUs: the Space couldn't be created (above). For reference, docs/linux.md measured
`hybrid_int_gen` on next6-l8 at 33 tokens/s on a 4-core AVX-512 VNNI Xeon (shared, greedy, 64 tokens), and 6 tokens/s
on the SIMDe path. On 2 vCPUs, expect somewhat less than that: on the order of 15–30 tokens/s.

## Alternatives

- **numpy reference backend** (`--backend ref`, tern/intref_hybrid_decode.py). It is exact too, but it is the spec,
  not a fast path: each token runs the full 177,147-row head in numpy. The compiled decoder is the one to use.
- **A GPU Space (NVIDIA T4, sm_75, paid).** tern's CUDA backend (docs/cuda.md) ran hybrid_int_train bit for bit on an
  RTX 2080 SUPER, which is also sm_75. Whether hybrid_int_gen's decode path runs on PTX is being checked on that
  machine. It is not verified here. Decoding one token at a time is small work per launch, and docs/cuda.md shows
  that host-device copies dominate. So the CPU path may stay competitive at this size.
- **A static Space (free).** This would need the decoder to run in the browser (WASM). tern has no WASM target.

## Before making it public

The Space and the model repo are private. Going public is the user's decision. It needs:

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
- **Abuse limits** for a public endpoint: the queue limit is the only one now. Add a rate limit per IP, and possibly
  remove `/v1/chat/completions`.
- **The token.** A public Space can't use the owner's login token as its secret. Use a fine-grained read-only token,
  or make the model repo (or just the slim export) public along with the Space, and drop the secret.
