# Learning the rolling state and recent-token roles

The [factorized reader](tinystories_factorized_report.md) made higher-order interactions affordable, but its rolling state was fixed. This experiment trains the state update itself and gives each recent token position a separate learned reader. It tests whether preserving and learning from more context improves prediction on new TinyStories stories. The model makes one prediction from one jointly trained score; it never combines rankings from separate readers.

## Model

Each GPT-2 token has a fixed width-256 code with five nonzero ternary entries, derived only from training text. The model reads those sparse codes as float32 vectors. For token code `c_t`, state `s_t`, and `R` recent positions:

```text
a = sigmoid(d)                                      learned 256-value decay
s_t = tanh(a * s_(t-1) + c_t B)                    B: 256 × 256
z_t = s_t W_state + sum_(j=0 to R-1) c_(t-j) W_j   each W: 256 × 256
logit(v | t) = z_t · c_v / sqrt(5)
```

The full-vocabulary softmax cross-entropy trains `d`, `B`, `W_state`, and every `W_j` jointly by backpropagation through the 64-token sequence. The output token codes are fixed. The frozen-update control keeps `B = 0.5 I` and `a = 0.9`, while training the same reader matrices. This is a compact recurrent neural predictor **over sparse token codes**, not an exact sparse-tensor lookup. It does not preserve the original return-all association semantics.

The float32 parameter payload is **1.001 MiB** for two recent roles, **1.501 MiB** for four, and **2.501 MiB** for eight. These figures include the state update, decay, state reader, and recent-role readers; they exclude the tokenizer, fixed codebook, optimizer, and runtime allocations. The two saved checkpoints compress to about 1.0 MB each. The codebook itself has 4,891 tokens with five nonzero trits each and can be stored sparsely; the checkpoint currently writes it as a dense int8 array inside the compressed file.

## Protocol

Training uses the first 48, 192, 768, or 3,072 TinyStories train stories and only their first 64 GPT-2 tokens. Targets at positions 8–63 are learned causally from preceding tokens. The development set is validation rows 24–47, with 480 fixed query positions. The reported tests are two separate 80-story validation slices, rows 48–127 (“near”) and 10,000–10,079 (“far”), with 20 fixed positions per story and 1,600 predictions per slice. Checkpoints maximize development top-one correct, with development cross-entropy breaking ties. Adam uses story batches of 16 and learning rate 0.003. The main two-role load sweep uses up to 30 epochs; the exact epoch budgets and selected checkpoints are in each JSON result. A second code/train seed repeats the 3,072-story two-role run.

The model and controls use the same tokenization, training samples, and query positions as earlier probes. The trigram is an independent, separately counted baseline; the explicit two-factor reader is a separately trained comparison. Neither supplies scores to this model. The result files retain dataset/tokenizer revisions, sample hashes, seeds, epoch histories, accuracy, parameter shapes, and per-query predictions. The saved `.npz` files contain both selected two-role models.

## Results

Top-one correct out of **1,600**; code/train seed 20261109:

| Training stories | Learned two-role near | Trigram near | Learned two-role far | Trigram far |
|---:|---:|---:|---:|---:|
| 48 | 421 | 449 | 336 | 404 |
| 192 | 492 | 521 | 400 | 458 |
| 768 | 595 | 590 | 554 | 529 |
| 3,072 | **744** | 667 | **656** | 618 |

![Held-out accuracy across training loads](tinystories_learned_state_graph.png)

At 3,072 stories, the first-seed learned update beats the frozen-update control **744 versus 681** near and **656 versus 608** far. A paired bootstrap resampling the 80 stories (10,000 replicates) estimates differences of **+3.94 percentage points** (95% interval **+2.19 to +5.69**) near and **+3.00** (**+1.56 to +4.38**) far. Against trigram, differences are **+4.81** (**+2.75 to +6.81**) near and **+2.38** (**+0.63 to +4.13**) far. Against the explicit pair reader's 649/559, the learned state is ahead by **+5.94** (**+4.25 to +7.63**) near and **+6.06** (**+4.31 to +7.94**) far. These intervals quantify variation over the 80 tested stories, not over possible training corpora or model seeds.

With a second code/train seed (20261110), the two-role model gets **731/645** near/far. It again exceeds trigram's 667/618 and the explicit pair's 621/560. The paired far-slice difference versus trigram is **+1.69 percentage points**, with a 95% interval **−0.13 to +3.44** that includes zero. This is a useful replication of the point estimate, with uncertainty still material on the distant slice.

Increasing the number of recent roles does not consistently help at this load. In the first seed, four roles reach **721/665** and eight reach **704/653** near/far, compared with the two-role model's **744/656**. Four roles improve the far point estimate by only 9/1,600; its paired interval versus two roles spans zero (**−0.50 to +1.69 percentage points**). Eight roles provide no clear gain and use 2.5 times the weights. At 192 stories, the frozen-update two-role control reaches **470/424**, while the learned update reaches **492/400**; learning the recurrence is not uniformly helpful with little data.

## What this establishes

The saved selected checkpoints reproduce all 3,200 per-query predictions in each seed. A causality check changes tokens after a cue and confirms that all earlier representations stay exactly the same. Numerical finite-difference checks on the recurrence, decay, state reader, and recent-role gradients agree with backpropagation. The per-query comparison script verifies matched ordering and bootstraps at story level.

On this controlled next-token task, learning a rolling update makes the previously compressed context more useful. The two-role model passes the trigram baseline at 768 and 3,072 training stories in the first seed, and its 3,072-story advantage persists as a point estimate in the second. The 256-value state carries older context; the last two tokens have explicit position-sensitive roles. This is evidence for a trainable context memory, not evidence that the original sparse tensor has learned those updates.

The test slices have been reused throughout this research series, so comparisons are exploratory. Only 64-token prefixes were trained or tested, and a top-one next-token score is not a generation or dialogue benchmark. The model has dense learned matrices and scans the fixed target vocabulary at every prediction. It has not established constant work per generated token as vocabulary or context grows, useful 4,096-token recall, exact return-all retrieval, or superiority to current attention models. A longer-context test and a genuinely sparse/quantized learned update are the next meaningful checks.

## Reproduce

From this directory, after installing `requirements.txt` into `work/venv`:

```sh
work/venv/bin/python tinystories_learned_state_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --recent 2 --epochs 30 --seed 20261109 \
  --output work/learned_state_results.json --model-output work/learned_state_model.npz
work/venv/bin/python summarize_tinystories_learned_state.py
work/venv/bin/python plot_tinystories_learned_state.py
work/venv/bin/python verify_tinystories_learned_state.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json
```

The summary and plot commands read the committed snapshots. Change `--seed` to 20261110 for the second checkpoint, `--recent` to 4 or 8 for role-count probes, or add `--update fixed` for the frozen control. Training settings and all outputs are recorded in the corresponding result JSON files.
