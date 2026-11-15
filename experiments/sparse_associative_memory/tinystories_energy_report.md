# Energy-based training of the learned rolling-state reader

Yes, the [learned rolling-state reader](tinystories_learned_state_report.md) can be trained with an energy-based objective. A token's energy is the negative compatibility between the current cue and that token's fixed sparse code:

```text
E(context, token) = -z(context) · sparse_code(token) / sqrt(5)
```

Prediction chooses the vocabulary token with **lowest energy**. This score is already present in the softmax-trained model; softmax treats negative energies as logits and normalizes them into probabilities. The experiment here changes the **training loss**, leaving the rolling state, sparse token codes, vocabulary, cue, model size, and evaluation protocol the same. No separately ranked predictions are combined.

## Losses tested

For the correct token `y`, a competing wrong token `v`, and margin 1, both alternatives minimize:

```text
softplus(E(context, y) - E(context, v) + 1)
```

- **Hardest negative:** choose the single lowest-energy wrong token and train against it.
- **Top 16 negatives:** choose the 16 lowest-energy wrong tokens and average their pairwise losses.

Neither loss computes a partition function or requires token probabilities. The implementation still scores the **entire fixed vocabulary** to find the hardest negatives. Thus these runs test learning behavior, **not** lower asymptotic prediction or training cost. The fixed output codebook contains 4,891 tokens; model weights are 1.001 MiB float32 for two recent-token roles, as in the softmax run.

The same 3,072 TinyStories training stories, first-64-token prefixes, 480-query development set, and two disjoint 1,600-query held-out slices are used. Adam uses learning rate 0.003, story batches of 16, and up to 30 epochs. Checkpoint selection maximizes development top-one accuracy, breaking ties with development cross-entropy. The second seed repeats the stronger top-16 objective. The results retain exact data and tokenizer revisions, seed, epoch history, and compressed per-query predictions; selected `.npz` checkpoints are also saved.

## Results

Top-one correct out of **1,600** at training/code seed 20261109:

| Training objective | Nearby | Distant |
|---|---:|---:|
| Hardest-negative energy | 597 | 538 |
| Top-16-negative energy | **635** | **584** |
| Full-vocabulary softmax | 744 | 656 |
| Independent trigram backoff | 667 | 618 |

![Energy training compared with softmax and trigram](tinystories_energy_graph.png)

Top-16 energy improves over hardest-negative energy by **38 nearby** and **46 distant** correct predictions. A paired bootstrap over the 80 stories gives **+2.38 percentage points** (95% interval **+0.88 to +3.94**) nearby and **+2.88** (**+1.13 to +4.63**) distant. Against softmax, top-16 is **−6.81 points** (**−8.63 to −5.13**) nearby and **−4.50** (**−6.06 to −2.94**) distant. Against trigram, it is **−2.00** (**−3.75 to −0.25**) and **−2.13** (**−3.88 to −0.38**). Intervals represent variation across the 80 tested stories, not training seeds or possible corpora.

With code/train seed 20261110, top-16 energy reaches **655/591**, versus **731/645** for softmax and **667/618** for trigram. Its paired differences versus softmax are **−4.75 percentage points** (95% interval **−6.44 to −3.06**) nearby and **−3.38** (**−5.19 to −1.63**) distant. The energy-versus-trigram intervals include zero in this seed, though both point estimates remain below trigram. Thus the energy objective trains in both seeds, and softmax leads in both.

## Interpretation and limits

This is evidence that an unnormalized energy loss **can train** the sparse-code recurrent reader. Expanding from one to 16 difficult alternatives gives a measurable gain, but under these settings it does not match full-vocabulary softmax or trigram on the held-out next-token test. The softmax objective gives every vocabulary token a gradient, while the tested energy objectives update against only one or 16 selected competitors. That difference may account for some of the gap, but these runs do not isolate the cause. Other energy objectives, negative sampling methods, margins, longer training, and learned token codes remain untested.

The story slices have been reused in this research series, so this is exploratory. It measures top-one next-token prediction in 64-token prefixes, not generation, dialogue, or 4,096-token recall. The scoring step still scans the vocabulary. The saved checkpoints are checked by re-evaluating their exact per-query predictions and by changing future tokens to confirm causal output.

## Reproduce

From this directory, after installing `requirements.txt` into `work/venv`:

```sh
work/venv/bin/python tinystories_learned_state_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --recent 2 --epochs 30 --seed 20261109 \
  --objective energy_topk --negatives 16 --margin 1 \
  --output work/energy_results.json --model-output work/energy_model.npz
work/venv/bin/python summarize_tinystories_energy.py
work/venv/bin/python plot_tinystories_energy.py
work/venv/bin/python verify_tinystories_learned_state.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json
```

Use `--objective energy_hard` for the one-competitor run. The summary, plot, and verification commands read the committed snapshots; rerun the first command with the matching output filename to reproduce any individual snapshot.
