# 10 — recursive_next_token: the recursive updater on real next-character cross-entropy (hybrid boundary; negative)

Stage 10 of the `experiments/slow_weights` series. It is a standalone study and touches no repository code.
CPU float64 NumPy/SciPy-sparse. **Not ternary, not a transformer, not tern.** There is no claim of novelty or general improvement.

## Data (public domain; not committed, fetched by `fetch_data.py`; see `CORPUS_PROVENANCE.md`)
Two Project Gutenberg texts, under the Project Gutenberg License and public domain in the USA:
- `pg1342` *Pride and Prejudice*, https://www.gutenberg.org/cache/epub/1342/pg1342.txt, sha256 `3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75`
- `pg1661` *The Adventures of Sherlock Holmes*, https://www.gutenberg.org/cache/epub/1661/pg1661.txt, sha256 `922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0`

These are the hashes of the downloads made on 2026-11-07. Gutenberg may revise files; `fetch_data.py` refuses a mismatch.

**Preprocessing** (`prepare_data.py`): keep only the text between the `*** START OF` and `*** END OF` lines, lowercase it, map a–z→0..25, any whitespace run→26, and anything else→27 (V=28).

**Splits** (contiguous, disjoint; token hashes in `data_meta.json`):
- Austen train [0,.80): outer pretraining only.
- Austen pilot [.80,.85): pilot and baseline tuning.
- Austen test [.85,1).
- Doyle test [.80,1): unseen author.

## Model and step order
**Model:** character-level log-linear softmax LM, logits = [onehot(prev), onehot(prev2), 1]·W, with W 57×28 = 1596 weights. This is an additive bigram + skip-bigram model, labelled as such.

**Episode:** 50 steps × (32 train + 32 validation tokens) = 3200 observed tokens.

Each step:
1. G = ∇CE_train(W). **External, fixed NumPy softmax gradient.**
2. W' = clip(W+U_φ(G,W),±30). U-circuit, applied column-batched over 1596 coordinates.
3. Gv = ∇CE_val(W'). **External.**
4. H = Σₑ Gvₑ ∂U/∂φ, the exact one-step hypergradient. Per-coordinate terms come from the U-circuit, and the sum from the reduce circuit.
5. Δφ = U_φ(H,φ), using the **same U-circuit arrays** on the 20 φ columns.
6. φ' = clip(φ+clip(Δφ,±dmax),±5), committed by `np.copyto` into the array the next call reads.

**Not compiled:** softmax, log, exp and the CE gradients are outside the ReGLU circuit, and no approximation is used or claimed. Layout copies between calls do no arithmetic, and `deploy.py` has no arithmetic operators.
**Box-only torch:** pretraining of the initial φ0 (150 iters × 8 episodes per arm).

## Official Mac results
Mean over 5 seeds × 6 disjoint episodes. CE is in nats; uniform = ln 28 = 3.332.
**Causal CE:** every token is scored before it influenced any parameter.
**Held-out:** the final W on the last 2048 test tokens, which no update ever used.

| arm | Austen causal | Austen held-out CE / ppl / acc | Doyle causal | Doyle held-out |
|---|---|---|---|---|
| recursion on | 2.603±.019 | 2.483 / 11.98 / 27.7% | 2.579 | 2.456 |
| frozen φ0 (= no writes, bitwise) | 2.605 | 2.481 / 11.96 / 27.8% | 2.581 | 2.456 |
| frozen φ0, all 64 tokens as training | 2.564 | 2.422 | 2.543 | 2.399 |
| feedback cut | 2.603 | 2.483 | 2.579 | 2.456 |
| external Adam on φ (control) | 2.603 | 2.479 | 2.578 | 2.451 |
| pretrained without recursion, frozen, 64 tokens | 2.543 | 2.398 | 2.522 | 2.376 |
| untrained initial φ, recursion / frozen | 2.873 / 2.890 | 2.676 / 2.727 | 2.852 / 2.870 | 2.674 / 2.725 |
| SGD / Adam tuned | 2.523 / 2.497 | 2.428 / 2.418 | 2.503 / 2.497 | 2.416 / 2.424 |
| character-trigram count model (joint context, more expressive) | **2.362** | **2.248 / 9.47 / 35.6%** | **2.359** | **2.291** |

**Recursion is causal in the proposal but nearly inert in the commit:**
- ≥99.8% of Δφ entries hit ±dmax.
- So the committed φ equalled the feedback-cut counterfactual in every tested generation, even though the proposals differ by up to about 0.006.

**Negatives:**
- **Recursion vs frozen:** within the episode spread (per-seed differences within ±0.006 nats). The feedback cut matches recursion to within 1e-4.
- **Labels:** using the validation tokens for training is clearly better.
- **Ordinary baselines:** SGD, Adam and the count model beat every learned-updater arm.
- **Persistent φ** (10 episodes, 500 generations; φ drifts the clip-saturated maximum 0.15) degrades held-out CE from 2.46 to 3.33 (uniform level). External Adam carried stays stable.

## Budgets
- **Tokens:** 3200 observed per test episode for every arm.
- **Outer exposure** per arm per seed: 3.84M episode tokens, 614k held-out training-split tokens and 60k unrolled steps. Pilot tuning used 48k–154k tokens per grid.
- **Compute per step:** 1.56M circuit MACs with recursion and 758k frozen, plus about 19k external gradient flops; SGD needs about 19k per step. The SGD compute reference is capped at 50 passes.

## Pilot and protocol
- **Pilot:** seeds 900/901 with a pre-stated grid. The dmax grid was set after one untrained-init sanity run on the train split.
- **Selected:** rec lr 1e-2 (top of the grid), dmax 3e-4 (bottom); frz lr 1e-2.
- **Grid edges:** count α=4 is the top of its grid, and external Adam picked the bottom of its grid on 3 of 5 seeds.
- **Debug run:** the evaluator was debugged once on test episodes with an untrained φ, and nothing was selected from it.

## Validation
- **Tests:** 6/6 pass, including an FD check of H against the real CE (< 1e-7).
- **Errors:** circuit vs reference ≤ 3.4e-14 per step and ≤ 4e-12 over 50 steps; reduce ≤ 1.5e-13; torch fixtures ≤ 3e-9.
- **Audit:** all checks true.

## Layout
- **Sources:** `*.py` and `run.sh`, byte-identical to the official Mac run except one `run.sh` line (a Linux `python3` fallback for `PY`).
- **Inputs used by evaluation:** `trained/seed*.json` (outer-trained parameters, about 13–29 KB each) and `pilot_out/pilot.json` (pre-registered pilot selection).
- **`official_mac/`:** the official Mac outputs (Python 3.11.13, numpy 2.4.3, scipy 1.17.1, arm64, 1 thread) (copied unchanged except the redactions below).
  - It also holds `REDACTIONS.txt`, `MAC_ORIGINAL_SHA256.txt` and `prior_checksums_before/after.txt`.
  - Earlier experiments' `results.json` hashes were identical before and after this run.
- **`linux_trial/`:** a separate pre-official box trial of the same code. See `COMPARISON.md`.
- **`train_log.txt`:** the outer-training log from the box (CPU torch). The Mac never trained.
- **`README_original_run.md`:** the README written with the run.
- **Not committed:** `out/`, `*.npz` (evaluator circuit dumps and the tokenized corpus), raw corpus text and caches.

## Reproduce
Evaluation, tests and validation need only NumPy/SciPy. **torch is not required.**
```sh
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python fetch_data.py           # downloads the two Gutenberg texts, verifies sha256, rebuilds tokens.npz, checks data_meta.json
python -m unittest -v test_rnt   # unit tests only
sh run.sh                       # official evaluation: tests, evaluate, validate, summarize -> out/
```
- **Mac run time:** `sh run.sh` took 83 s single-threaded on the Mac. The Linux trial time is in `linux_trial/run_wall_time.txt`.
- **Re-creating `trained/`:** this is the outer training. It uses ordinary PyTorch autograd and is separate from the deployed NumPy evaluator.
  - Install: `pip install -r requirements-train.txt`. The CPU torch 2.15.0 build was used on a Linux box; the Mac never ran torch.
  - Commands: `python pilot_train.py` then `python train_all.py`. See `README_original_run.md`.
  - This was not re-run for this PR.

Metric: CE nats (lower is better).
