# Sparse associative memory experiments

This directory preserves the Python experiments from the 2026-11-09 exploration of sparse ternary associative memories. It starts with 4- and 5-way recall, moves to variable arity and sparse tensor writes, then tests letter spans, context-derived codes, bounded composition, Hugging Face tokenization, sparse context weighting, rolling-context prediction, and a small held-out TinyStories probe. The original text corpus is deliberately patterned. These are research probes, not a trained language model or a claim of large-scale capacity.

The scripts are kept together because later experiments import helpers from earlier ones. `requirements.txt` pins the measured NumPy, Matplotlib, Transformers, and Requests versions. Historical CSV, JSON, PNG, and `.npz` results are retained; duplicate ZIP delivery bundles and Python bytecode caches are omitted. Paths in copied JSON were made relative to this directory and CSV line endings were normalized for portability; numeric results were not changed.

## Stages

| Stage | Main scripts | Results and notes |
|---|---|---|
| 4- and 5-way binary memory | `tetradic_experiment.py`, `three_cue_probe.py`, `multi_answer_retrieval.py`, `large_multi_answer_probe.py` | `results/`, `five_way/`, `three_cue_results/`, `multi_answer_*.json`, `large_multi_answer_results.json` |
| Sparse ternary and arbitrary arity | `trit_experiment.py`, `trit_three_cue.py`, `nway_sweep.py` | `trit_results/`, `trit_three_cue_results/`, `nway_results/` |
| Sparse writes and materialized cells | `sparse_write_coverage.py`, `sparse_write_load_probe.py`, `sparse_tensor_cells.py`, `n12_sparse_tensor.py` | `sparse_write_results/`, `sparse_write_load_results/`, `sparse_tensor_cell_results/`, `n12_sparse_tensor_results/` |
| Token and character recall | `tokenized_sparse_memory.py`, `variable_length_token_memory.py`, `concept_space_memory.py`, `letter_concept_memory.py`, `relative_letter_memory.py` | Corresponding `*_results.json` and reports |
| All overlapping spans and context | `span5_memory.py`, `span5_memory_sweep.py`, `all_span_token_context.py`, `all_span_sparse_tensor.py` | Corresponding results, reports, and saved sparse memories |
| Nested spans and complete-sequence lookup | `nested_span_memory.py` | `nested_span_results.json`, `nested_span_memory.npz`, `nested_span_report.md` |
| Bounded spans and sentence generation | `bounded_span_composition.py`, `fox_sentence_recovery.py` | Corresponding results, reports, timing, and graph |
| Learned and external tokenization | `recursive_context_tokenizer.py`, `huggingface_tokenizer_probe.py`, `huggingface_token_memory.py`, `huggingface_variable_arity_memory.py` | Corresponding results and reports |
| Context weighting and rolling state | `sparse_polynomial_context.py`, `rolling_signed_context_memory.py`, `rolling_narity_token_memory.py` | Width-64/256 results, reports, and graphs |
| Held-out TinyStories probe | `tinystories_probe.py`, `plot_tinystories_probe.py` | `tinystories_probe_report.md`, seeded JSON results, and graph |
| TinyStories learning and state representation | `tinystories_error_learning.py`, `tinystories_dense_state_probe.py`, `tinystories_residual_mixture.py` | `tinystories_learning_followup_report.md`, seeded JSON results, and graph |
| TinyStories 259-way state-role probe | `tinystories_259way_probe.py`, `plot_tinystories_259way.py` | `tinystories_259way_report.md`, seeded JSON results, and graph |
| TinyStories generalization stress test | `tinystories_generalization_probe.py`, `plot_tinystories_generalization.py`, `summarize_tinystories_generalization.py` | `tinystories_generalization_report.md`, two held-out test slices, seeded JSON results, graph, and story-bootstrap intervals |
| Error-trained associative roles | `tinystories_error_trained_probe.py`, `plot_tinystories_error_trained.py`, `summarize_tinystories_error_trained.py` | `tinystories_error_trained_report.md`, held-out predictions, feature ablations, graph, and paired story-bootstrap intervals |
| Signed polynomial attention | `tinystories_polynomial_attention.py`, `verify_tinystories_polynomial_attention.py`, `summarize_tinystories_polynomial_attention.py` | `tinystories_polynomial_attention_report.md`, two-seed causal softmax/cubic comparisons, selected checkpoints, predictions, graph, and paired story-bootstrap intervals |
| Softmax-trained associative roles | `tinystories_softmax_probe.py`, `plot_tinystories_softmax.py`, `summarize_tinystories_softmax.py` | `tinystories_softmax_report.md`, linear and signed-cubic cue results, graph, predictions, and paired story-bootstrap intervals |
| Learned bilinear pair roles | `tinystories_bilinear_probe.py`, `plot_tinystories_bilinear.py`, `summarize_tinystories_bilinear.py` | `tinystories_bilinear_report.md`, matched softmax comparisons, pair-path ablations, graph, and seed checks |
| Learned three-factor roles | `tinystories_bilinear_probe.py --arity 3`, `summarize_tinystories_trilinear.py` | `tinystories_trilinear_report.md`, width-6/8 and two-seed comparisons with the two-factor reader |
| Factorized higher-order roles | `tinystories_factorized_probe.py`, `plot_tinystories_factorized.py`, `summarize_tinystories_factorized.py` | `tinystories_factorized_report.md`, rank-32 orders 2/3/4/8, storage costs, matched predictions, graph, and second-seed check |
| Learned rolling state and recent roles | `tinystories_learned_state_probe.py`, `plot_tinystories_learned_state.py`, `summarize_tinystories_learned_state.py`, `verify_tinystories_learned_state.py` | `tinystories_learned_state_report.md`, load sweep, frozen-update controls, two seed checkpoints, predictions, graph, and paired story-bootstrap intervals |
| Energy-based rolling-state training | `tinystories_learned_state_probe.py --objective energy_hard/energy_topk`, `summarize_tinystories_energy.py`, `plot_tinystories_energy.py` | `tinystories_energy_report.md`, one- and 16-negative objectives, two-seed check, saved checkpoints, predictions, graph, and paired comparisons |
| E-means prototype memory | `setup_faiss_emeans.py`, `tinystories_emeans_prototypes.py`, `summarize_tinystories_emeans.py`, `plot_tinystories_emeans.py`, `verify_tinystories_emeans.py` | `tinystories_emeans_report.md`, pinned official reference implementation, classwise prototypes, fixed/learned cue controls, two seeds, saved memories, graph, and paired comparisons |
| S-means prototype memory | `tinystories_smeans_prototypes.py`, `summarize_tinystories_smeans.py`, `plot_tinystories_smeans.py`, `verify_tinystories_smeans.py` | `tinystories_smeans_report.md`, pinned official CPU implementation, one- and five-epoch runs in two seeds, saved memories, graph, and paired comparisons |
| Polynomial-margin energy training | `tinystories_learned_state_probe.py --objective energy_poly*`, `summarize_tinystories_polynomial_energy.py`, `plot_tinystories_polynomial_energy.py` | `tinystories_polynomial_energy_report.md`, quadratic/cubic all-vocabulary and top-16 losses, second-seed check, checkpoints, predictions, graph, and paired comparisons |

The corpus for the span experiments is `concept_space_corpus.txt`. `token_memory_corpus.txt` is a separate text input for the earlier tokenized-memory probe. The report for each stage describes its query and storage semantics. In particular, exact return-all retrieval uses an association or span index; tensor contraction produces a scored candidate. The nested-span experiment keeps both mechanisms: reverse composition links enumerate all complete sequences containing `fox`, while the sparse tensor recovers a parent from two child codes.

## Reproduce a focused run

Run these commands from this directory. They write into ignored `work/`, leaving the committed snapshots untouched.

```sh
python -m venv work/venv
work/venv/bin/python -m pip install -r requirements.txt
work/venv/bin/python nested_span_memory.py \
  --corpus concept_space_corpus.txt \
  --output work/nested_span_results.json \
  --memory-file work/nested_span_memory.npz
work/venv/bin/python all_span_sparse_tensor.py \
  --corpus concept_space_corpus.txt \
  --output work/all_span_sparse_tensor_width256_results.json \
  --memory-file work/all_span_sparse_tensor_width256_memory.npz \
  --width 256 --repetitions 5
work/venv/bin/python rolling_narity_token_memory.py \
  --corpus concept_space_corpus.txt \
  --output work/rolling_narity_token_memory_results.json \
  --cache-dir work/hf_cache --width 64
```

The original 12-way experiment is more resource-intensive. See `n12_sparse_tensor_report.txt` for its settings and limits. The original plots and raw tables are historical results; moving them here did not rerun those sweeps.

## Current limits

- The corpus is tiny and intentionally repetitive. Perfect or near-perfect stored-cue recovery is not evidence of open-ended text generation.
- All character spans are retained in the nested-span graph, so span counts grow roughly quadratically with sequence length. The toy storage figures do not establish large-corpus efficiency.
- The width-64 all-span tensor is overloaded by 21,428 overlapping relationships; wider codes improve sampled retrieval at a storage cost. `all_span_sparse_tensor_report.md` gives the measured tradeoff.
- The reported noisy tensor cues erase or flip active **code trits**. Missing raw letters are handled by the separate relative-letter probe; an end-to-end noisy-text system was not benchmarked.
- The rolling-context benchmark measures bounded prediction work at a fixed trained memory size. Its 4,096-token input is synthetic; it does not establish useful long-range language modeling. See `rolling_narity_token_memory_report.md` for held-out results and timing limits.
- The TinyStories probe uses real held-out stories and shows a large gap between stored-prompt recall and held-out prediction. See `tinystories_probe_report.md`; the public text sample is fetched when rerunning and cached under ignored `work/`.
- The follow-up shows that reading all 256 rolling values improves held-out prediction over selecting five trits in the tested runs, while reducing stored-prompt recall. Error-driven cell updates and residual mixing have mixed results. See `tinystories_learning_followup_report.md`.
- The 259-way probe gives every ternary-quantized rolling value its own role. Exact full-state keys recall stored prompts but rarely match held-out contexts past the story opening. A follow-up with four and eight exact recent-token roles shows the same stored-versus-held-out tradeoff. See `tinystories_259way_report.md`.
- The generalization stress test grows training from 48 to 3,072 stories and checks 3,200 new-story token positions across two validation slices. Factorized role evidence predicts on unseen exact keys, but it trails trigram backoff on fixed late-story prompts at every load. See `tinystories_generalization_report.md`.
- Fitting role weights to next-token errors substantially improves the sparse-code reader at larger loads and gives the rolling-state interaction a measurable contribution. It still trails trigram backoff on both held-out slices. See `tinystories_error_trained_report.md`.
- Full-vocabulary softmax cross-entropy improves the same sparse-code reader further; a signed cubic cue map does not help consistently. Both still trail the independent trigram baseline at 3,072 stories. The integer hybrid model and polynomial attention are not implemented by this probe. See `tinystories_softmax_report.md`.
- A learned bilinear pair layer improves the softmax-trained reader at 3,072 stories in the first code seed and on the distant validation slice in a second seed. It hurts with very little training data and still trails trigram; this is a float analogue of the hybrid model's pair layer, not the integer model. See `tinystories_bilinear_report.md`.
- A three-factor extension can be trained, but width 8 does not beat the two-factor reader on either 3,072-story test slice in either code seed; width 6 is also weaker in the first seed. Direct interaction storage grows as code width to the number of factors. See `tinystories_trilinear_report.md`.
- CP-style factorization stores a fixed number of product channels, making learned weight count linear in factor number at fixed rank. Rank-32 order 4 and 8 models run at 1.16 and 1.53 MiB of learned weights, but do not consistently beat the explicit two-factor reader on held-out TinyStories. See `tinystories_factorized_report.md`.
- Training the 256-value rolling-state update and distinct recent-token roles improves held-out next-token prediction at 3,072 stories in two seeds. This is now a recurrent neural predictor over fixed sparse token codes, with about 1 MiB of dense float32 weights; it is not a sparse-tensor lookup or a long-context generation result. See `tinystories_learned_state_report.md`.
- Unnormalized energy losses train the same recurrent reader, but a 16-hard-negative softplus loss trails full-vocabulary softmax on both held-out slices in two seeds. These runs still scan the vocabulary to find competitors and do not establish faster generation. See `tinystories_energy_report.md`.
- Class-conditional e-means yields better training clustering MSE than equal-pass Lloyd for normalized learned cues, but nearest-prototype prediction trails the softmax reader and trigram on held-out TinyStories. The learned-cue prototype payload is 5.43 MiB plus labels and still needs the 1.00 MiB learned reader; fixed-cue prototypes use 16.29 MiB. See `tinystories_emeans_report.md`.
- Class-conditional S-means at five epochs slightly lowers training context MSE relative to the prior e-means prototype memory in two seeds, but next-token accuracy changes direction between seeds and the paired intervals span zero. One-epoch S-means does not beat five-epoch e-means here. This small per-token clustering task does not test the article's large global clustering or GPU speed claims. See `tinystories_smeans_report.md`.
- Quadratic and cubic polynomial-margin energy losses can train the rolling-state reader without probability normalization. Training against all wrong tokens underperforms; focusing on the top 16 raises the quadratic result to 652/586 and 650/584 across two seeds, still below the softmax reader. This changes the output training loss, not attention over context positions. See `tinystories_polynomial_energy_report.md`.
- In a separate small causal attention block, the paper-style signed cubic activation trains but trails matched softmax attention on held-out TinyStories with cross-entropy in both seeds. A follow-up `s³+s²` mixture improves on cubic in one seed and has mixed effects in the other; it remains below softmax. Adding `s⁴` or `s⁴+s⁵` with coefficients one lowers accuracy in both fixed-scale seeds. Removing `s²` from powers 2–5 restores signed weights but gives mixed held-out effects across seeds; keeping only `s⁴+s⁵` also gives no consistent gain and produces large attention norms. An explicit attention-norm penalty helps a cubic attention model trained with a quadratic energy loss; this is an extension beyond the paper's attention activation. The block uses dense attention over at most 64 tokens, so it does not establish long-context cost. See `tinystories_polynomial_attention_report.md`.
