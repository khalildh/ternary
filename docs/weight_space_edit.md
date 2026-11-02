# Weight-space programming on next6-l8: the follow-up-turn repeat

Status: in progress (findings are checkpointed here as they come).

The idea (Rikiya Takehi, "weight-space programming", https://rikiyat.github.io/blog/weight-space-programming/): an
agent reads a model's circuits and edits its weights directly, no gradient descent. On Qwen3.5-0.8B it traced
repetition loops to one direction written by the MLPs of two layers and subtracted it from 64 output columns each
(0.016% of the weights) within ~50 forward passes. Here the same is tried on the integer hybrid next6-l8
(`runs/next6-l8/step_03973`: d768, L12, H8, int8 weights from int16 masters, ternary embedding of 177147 tokens,
triadic FFNs F80, 9-level K/V, trit queries, a two-level head).

## The failure

On a follow-up turn the model repeats its previous answer:

    U: What is the capital of France?      A: The capital of France is Paris.
    U: What is its population?             A: The capital of France is Paris.

## Tools (scripts/research_wsp/)

- `convs.jsonl`: 60 conversations (40 dev, 20 held-out test) whose turn 2 (or 3) needs a new answer.
- `multiturn.py`: plays them greedily with the compiled decoder (each turn on the model's own earlier replies) and scores
  the repeat rate (more than half of the reply's word 4-grams in an earlier reply, or the same first 8 words), a
  within-reply loop rate and a cheap hint match.
- `wsp.py`: the exact integer forward (lens/patching.py HybridRef's op for op) instrumented: attention probabilities,
  per-head residual writes, FFN codes; `save_ckpt` writes an edited checkpoint the decoders read.
- `edits.py` (+ `try.sh`): integer weight edits (a head's OV scaled; a direction projected out of columns) into the
  int16 masters, as a checkpoint under `runs/wsp/ckpt/`.
- `heads.py`, `ovcopy.py`, `direction.py`, `mkproj.py`, `proxy.py`, `headscreen.py`: the mechanism search (below).
- `valloss.py`: NLL on a fixed slice of `data/next-pile` valid files.
