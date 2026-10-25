# Biological sequence models: prior art, and whether the next pretraining should include them

A literature check (2026-10-24) on protein and DNA language models, done to decide two things:

1. whether the next pretraining ([next_pretraining.md](next_pretraining.md)) should include protein / genomic
   sequence data, and in what form;
2. where a small, integer-only, bit-exact ternary model (this repo's kind: exact arithmetic, exact attribution,
   cheap STARK proofs of inference — [wire_stark.md](wire_stark.md)) could be competitive or uniquely useful.

Citation convention is [prior_art.md](prior_art.md)'s. **[V]** = the page was opened (arXiv abstract or HTML,
publisher page, Europe PMC record, repo, benchmark file) and title, authors and date were checked. **[S]** = seen
only in search results or cited secondhand, not opened. Every number below was read off an opened page; where a
claim is a judgement rather than a measurement it says so. "We found nothing" means the listed queries turned up
nothing, not that nothing exists.

**Scope note.** This document is about *reading* biological sequences: variant interpretation, annotation,
classification, and the interpretability and auditability of those predictions. It deliberately does **not**
recommend generative or design work (de novo sequence generation, function optimization). That part of the field is
dual-use, the repo has no wet-lab validation loop and no biosecurity review, and none of the recommendations below
need it.

## Summary of the answers

| question | short answer |
|---|---|
| 1. Does protein-LM quality scale with size? | **It depends on the task.** Structure / contact prediction scales monotonically and strongly (ESM-2 8M → 15B: CASP14 top-L,LR contact precision 9.8 → 37.0). **Mutation-effect prediction does not**: on ProteinGym substitutions, ESM-2 peaks at 650M (0.414) and *falls* at 3B (0.406) and 15B (0.400); xTrimoPGLM's causal heads collapse with size (1B 0.343 → 3B 0.233 → 7B 0.102). |
| 1b. Top ProteinGym methods | Retrieval / MSA / structure hybrids, not bigger single-sequence LMs: AIDO Protein-RAG 16B and VenusREM 0.518, ProSST 0.507; **PoET at 200M parameters reaches 0.470 (rank 12)**, above ESM-2 15B by 0.07. On the clinical set, MSA models (PoET 200M, TranceptEVE, GEMME, EVE: 0.914-0.920 AUC) lead every pLM and every legacy clinical predictor. |
| 1c. Competitive small models | PoET 200M, ESM-C 300M (≈ ESM2 650M), AMPLIFY 350M (≈/> ESM2 15B on sequence-only tasks at 43× fewer parameters), SaProt 35M (0.407 = ESM-1v ensemble), Caduceus 1.9M on long-range DNA, DNABERT-2 117M (= NT 2.5B on GUE). |
| 2. DNA tokenization | Task-dependent and contested. Character / single-base wins on nucleotide-resolution tasks (splice sites, promoters) and is what every variant-effect model uses (HyenaDNA, Caduceus, Evo, Evo 2, GPN). BPE wins on sequence-level classification at equal compute (DNABERT-2: 65.33 vs 60.92 for 6-mer). **For variant effect, per-base is the only defensible choice** — subword merges make the tokenization of a point mutation unstable. |
| 3. Protein tokenization | Per-residue is the default and the safe choice. Subword helps *efficiency* and sometimes accuracy at **small vocabularies (50-200 tokens)**; large BPE vocabularies break domain boundaries, and the one big BPE AR model on the leaderboard (ProtGPT2, 50,256 tokens, 738M) is last at 0.188. |
| 3b. Text + sequence together | Helps the text→annotation direction; the evidence that it hurts is **capacity-dependent**: NatureLM's own ablation shows a 1B model is *better without* general text instruction data on 5/8 scientific tasks, while its 8B model is unaffected. Galactica deliberately used 0.5M of 227M available sequences "to ensure the model is not overly biased towards learning natural sequences over natural language". At d256-d384 we are far below 1B. |
| 4. Diffusion for proteins | Well established (EvoDiff, DPLM, DPLM-2); order-agnostic / masked objectives are what make infilling possible at all, and a left-to-right AR baseline "cannot be used to perform conditional generation" (EvoDiff). DPLM's best model is literally **MLM first, then diffusion**. We found no protein model trained jointly as AR + block diffusion in one model the way this repo's `mixed=` does; xTrimoPGLM's joint autoencoding + autoregressive objective is the closest. |
| 5. Low precision | 8-bit post-training quantization of ESMFold needs care (naive uniform int8 drops TM-score; piecewise linear gets <0.4%); 4-bit ESM preserves missense variant-effect accuracy. **We found no ternary, binary or 1.58-bit protein or DNA model at all**, and no bit-exact / reproducible-inference work in biology. |
| 6. Interpretability | Active and mature-ish: SAEs on ESM-2 (InterPLM: up to 2,548 interpretable features per layer vs 46 interpretable neurons), attention→contacts (Rao 2020, Vig 2021), and the finding that ESM-2 stores Potts-like coevolution statistics (categorical Jacobian). All of it is approximate; **exact** attribution is not done. |
| 7. Verifiable inference | Real and recent: Icefish (USENIX Security 2026) does zk-SNARK verifiable genomics, including proving trial eligibility without revealing a genome. Regulatory pull exists (FDA Jan 2025 draft AI lifecycle guidance, AMP/CAP NGS pipeline validation standards, ACMG/AMP + ClinGen calibration of predictors, EU AI Act Art. 12 logging) but **no regulator asks for cryptographic proofs today**; the demand is for documented, versioned, reproducible pipelines. |
| 8. Licensing | Clean: UniProt CC BY 4.0, PDB CC0, GenBank unrestricted-with-caveat, ProteinGym MIT, TAPE/BEND BSD-3, PEER/DNABERT-2 Apache-2.0, FLIP AFL-3.0. PMC needs care: only the `oa_comm` group is commercial-use-safe, and bulk retrieval is restricted to named services. |

**Bottom line for the next pretraining**: do **not** put raw protein or DNA sequence into the mixed corpus. Keep
sequences for a separate, small domain model with its own per-residue vocabulary. Reserve a few token ids for
sequence tags so interleaving stays possible later. Details in [§10](#10-recommended-data-for-the-next-pretraining).

## 1. Scaling of protein language models

### 1.1 What scales: structure

ESM-2 (Lin et al., 8M → 15B, trained on UniRef50/D 2021_04 with UniRef90 sampling) **[V]** (bioRxiv 2022-07-21
**[V]**; Science 2023-03-16 **[V]**) is the clean scaling result. From the repo's own table **[V]**
(top-L, long-range contact precision; structure numbers are an AlphaFold2 structure module on frozen embeddings):

| model | params | contacts CASP14 | contacts CAMEO | structure CASP14 | structure CAMEO |
|---|---:|---:|---:|---:|---:|
| ESM-2 | 8M | 9.8 | 15.7 | 36.7 | 48.1 |
| ESM-2 | 35M | 16.4 | 28.4 | 41.4 | 56.4 |
| ESM-2 | 150M | 26.8 | 40.1 | 49.0 | 64.9 |
| ESM-2 | 700M | 32.5 | 47.6 | 51.3 | 70.1 |
| ESM-2 | 3B | 34.0 | 49.9 | 52.5 | 71.8 |
| ESM-2 | 15B | 37.0 | 51.7 | 55.4 | 72.1 |

Monotone, but with sharply diminishing returns: 8M → 150M buys 17 points of CASP14 contact precision, 150M → 15B
buys 10 more for 100× the parameters. ESM3 (Hayes et al., bioRxiv 2024-07-02 **[V]**) extends this to a multimodal
sequence/structure/function generative model; ESM Cambrian (ESM-C, 2024-12-04, MIT **[V]**) reports that its
**300M model matches ESM2 650M** and its 600M approaches ESM2 3B — i.e. the frontier at fixed quality moved *down*
in size by roughly 2×.

### 1.2 What does not scale: mutation effect (the ProteinGym answer)

ProteinGym (Notin et al., bioRxiv 2023-12-08 **[V]**; repo MIT **[V]**) is the standard: ~2.7M missense variants
across 217 substitution DMS assays, ~300k mutants across 74 indel assays, plus clinical sets (2,525 proteins
substitutions / 1,555 indels). Numbers below are from the repository's own leaderboard CSVs, fetched 2026-10-24
(the substitutions summary was last updated 2025-06-13, "Added Protriever") **[V]** — 97 models, average Spearman
over the substitution DMS assays.

**Within-family scaling, same architecture, same data:**

| family | smallest → largest (average Spearman) |
|---|---|
| ESM-2 | 8M 0.226 → 35M 0.321 → 150M 0.387 → **650M 0.414 (peak)** → 3B 0.406 → 15B 0.400 |
| ESM-C | 300M 0.406, 600M 0.405 (flat) |
| xTrimoPGLM MLM | 1B 0.379 → 3B 0.399 → 10B 0.396; 100B-int4 0.364 |
| xTrimoPGLM CLM | 1B 0.343 → 3B 0.233 → 7B 0.102 (collapse) |
| ProGen2 | S 0.336 → M 0.380 → base 0.378 → L 0.380 → XL 0.391 (nearly flat from M on) |
| ProGen3 | 112m 0.282 → 219m 0.318 → 339m 0.347 → 762m 0.364 → 1B 0.389 → 3B 0.392 |
| CARP | 600K 0.106 → 38M 0.280 → 76M 0.328 → 640M 0.369 |
| RITA | S 0.305 → M 0.350 → L 0.366 → XL 0.373 |
| SaProt | 35M 0.407 → 650M 0.457 |

So: **yes, it saturates, and for the masked ESM family it degrades.** ESM-2 15B is 0.014 Spearman *worse* than
ESM-2 650M, and ESM-2 150M (0.387) is within 0.013 of ESM-2 15B. The 100B int4 xTrimoPGLM is worse than its own 1B
MLM. The degradation is not noise-level given the bootstrap standard errors in the file (0.005-0.015 for most
entries), though it is not large either.

Three papers explain it, and they agree:

- **Gordon, Lu, Abbeel 2024**, "Protein Language Model Fitness Is a Matter of Preference" (bioRxiv 2024-10-03
  **[V]**): the model's likelihood of the *wild type* predicts whether zero-shot fitness estimation will work.
  "Both over-preferred and under-preferred wild type sequences harm performance"; influence functions trace the
  likelihood to a power-law tail of homologous training sequences.
- **Hou, Liu, Zafar, Shen 2026**, "Understanding Language Model Scaling on Protein Fitness Prediction" (bioRxiv
  2025-04-29 **[V]**): "for fitness prediction, language model performance declines beyond a certain size".
  Performance is best at *moderate* p(sequence); at extreme wild-type likelihoods the model predicts nearly uniform
  likelihoods for all mutations. "Larger models tend to predict proteins with higher p(sequence), which may exceed
  the moderate range and thus reduce performance."
- **Weinstein, Amin, Frazer, Marks 2022**, "Non-identifiability and the Blessings of Misspecification in Models of
  Molecular Fitness" (bioRxiv 2022-01-30 **[V]**): they *prove* fitness is not identifiable from observational
  sequence data alone, and show that "perfect density estimation in the limit of infinite data would, with high
  confidence, result in poor fitness estimation; current models perform accurate fitness estimation because of,
  not despite, misspecification."

That last one is the important one for this repo: the ProteinGym plateau is not an engineering gap waiting for a
better optimizer. Density estimation and fitness estimation come apart, so the usual "scale fixes it" reflex is
wrong here, and a small model is not automatically at a disadvantage.

**Current top of the ProteinGym substitution leaderboard** (same CSV **[V]**):

| rank | model | type | avg Spearman | stability | activity | low-MSA | human |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | AIDO Protein-RAG (16B) | structure & MSA | 0.518 | 0.635 | 0.517 | 0.498 | 0.531 |
| 2 | VenusREM | structure & MSA | 0.518 | 0.650 | 0.495 | 0.495 | 0.529 |
| 3 | ProSST (K=2048) | sequence & structure | 0.507 | 0.653 | 0.476 | 0.465 | 0.516 |
| 5 | S3F-MSA | structure & MSA | 0.496 | 0.581 | 0.502 | 0.469 | 0.502 |
| 8 | Protriever | MSA | 0.479 | 0.537 | 0.487 | 0.464 | 0.480 |
| 12 | **PoET (200M)** | MSA | **0.470** | 0.519 | 0.494 | 0.478 | 0.482 |
| 14 | ESM3 open (1.4B) | seq, struct & function | 0.466 | 0.641 | 0.430 | 0.397 | 0.480 |
| 20 | GEMME | MSA | 0.455 | 0.519 | 0.482 | 0.446 | 0.469 |
| 45 | ESM2 (650M) | single sequence | 0.414 | 0.523 | 0.425 | 0.338 | 0.457 |
| 52 | ESM2 (15B) | single sequence | 0.400 | 0.488 | 0.405 | 0.341 | 0.432 |
| 76 | Site-Independent | MSA | 0.359 | 0.358 | 0.369 | **0.427** | 0.380 |
| 95 | ProtGPT2 | single sequence | 0.188 | 0.257 | 0.176 | 0.188 | 0.244 |

Two facts worth keeping: every model at the top uses **retrieval, an alignment, or structure**; and the trivial
**site-independent** model (a per-position frequency from the MSA — no neural network at all) gets 0.359 overall
and **beats every single-sequence pLM of any size on the low-MSA-depth slice** (0.427 vs ESM-2 650M's 0.338).
Any claim about a new small model has to clear site-independent before it means anything.

Clinical substitutions (AUC, 2,525 proteins) **[V]**: PoET 200M 0.920, TranceptEVE L 0.920, GEMME 0.919, EVE 0.914,
ESM-1b 0.892, then the legacy clinical predictors (Provean 0.886, SIFT 0.878, MutationAssessor 0.877, MutPred 0.875,
PrimateAI 0.855, LIST-S2 0.842, LRT 0.805). Supervised DMS (Spearman) **[V]**: Kermut 0.657, ProteinNPT 0.619,
MSA-Transformer embeddings 0.581, one-hot 0.221. Indels (zero-shot Spearman) **[V]**: PoET 200M 0.517, then
ProGen2 M 0.465 > ProGen2 XL 0.431 (again non-monotone), HMM 0.389, ProtGPT2 0.191.

### 1.3 The small-model / efficiency literature

- **AMPLIFY** (Fournier et al., "Protein Language Models: Is Scaling Necessary?", bioRxiv 2024-09-23 **[V]**;
  full text **[V]**; repo MIT **[V]**): 120M and 350M encoders (RMSNorm, SwiGLU, FlashAttention) trained on
  UniRef100 + OAS + SCOP, explicitly arguing *against* clustering ("clustering has shifted UniRef50 significantly
  towards a space that may not represent real proteins"). AMPLIFY 350M "outperforms the best sequence-only pLM,
  ESM2 15B, yet has 43× fewer parameters", 17× fewer training FLOPs (4.6e21 vs 8.1e22) and 24-29× inference
  throughput.
- **Serrano, Ciudad, Molina 2024**, "Are Protein Language Models Compute Optimal?" (arXiv 2406.07249 **[V]**):
  pLM sizes scale sublinearly with compute; a **35M** model on a reduced token set attains perplexity comparable
  to ESM-2 15B and xTrimoPGLM 100B with a single dataset pass.
- **Cheng et al. 2024**, "Training Compute-Optimal Protein Language Models" (bioRxiv 2024-06-09 **[V]**): 300+
  models, 3.5M → 10.7B parameters, 5-200B tokens, 939M sequences. Diminishing returns for CLM and **overfitting
  for MLM when repeating UniRef**; metagenomic sequences fix the plateau. Also a CLM→MLM transfer scaling law.
- **Li, Amini, Yue, Yang, Lu 2024**, "Feature Reuse and Scaling: Understanding Transfer Learning with Protein
  Language Models" (bioRxiv 2024-02-08 **[V]**): 370 experiments; "for the majority of tasks performance does not
  scale with pretraining, and instead relies on low-level features learned early in pretraining".
- **Vieira, Handojo, Wilke 2024/2025** (bioRxiv 2024-11-24 **[V]**): on realistic transfer-learning datasets,
  "larger models do not necessarily outperform smaller ones, in particular when data is limited"; ESM-C 600M with
  mean embeddings is the recommended default.
- **Spinner, DeBenedictis, Hudson 2025**, "Scaling and Data Saturation in Protein Language Models" (arXiv
  2507.22210 **[V]**): pLMs trained on yearly UniRef100 snapshots 2011-2024 show **no saturation but
  non-monotonic** function-prediction improvement with added data.
- **Ankh** (Elnaggar et al., arXiv 2301.06568 **[V]**): protein-specific optimization instead of scale; SOTA with
  <10% of the pre-training compute and <30% of the embedding dimension of the models it beats.
- **ProtModernBERT** (arXiv 2610.19738, 2026-10-14 **[V]**): modern encoder refinements match AMPLIFY-120M and
  ProtBert with 80-90% fewer pre-training FLOPs; "modern components provide stronger inductive biases that are
  more consequential than parameter count in low-compute regimes".
- **Proust** (arXiv 2602.01845, 2026-02-02 **[V]**): a **309M causal** pLM, 33B tokens, 40 B200 GPU-hours, reaching
  ProteinGym substitutions ρ = 0.390 "competitive with MLMs requiring 50-200× the compute", and **state of the art
  on indels**, beating models up to 20× larger. Directly relevant: a decoder-only model of our kind of size, scored
  on the benchmark we would use.
- **E1** (Jain et al., bioRxiv 2025-11-13 **[V]**; repo, Apache-2.0 code + permissive weights **[V]**):
  retrieval-augmented encoders at 150M / 300M / 600M on 4T tokens; SOTA zero-shot fitness and contacts among
  sequence-only models; "performance scales with model size from 150M to 600M". Note that *this* family scales —
  because the retrieval, not the parameters, carries the family-specific constraint.
- **PoET-2** (Truong & Bepler, arXiv 2508.04724 **[V]**) states the field's consensus plainly: "scaling these
  models improves structure prediction, but does not seem to improve mutation understanding and representation
  quality for protein function prediction".
- **AIDO.Protein** (Sun et al., bioRxiv 2024-12-03 **[V]**): 16B MoE (8 experts, 2 active), 1.2T amino acids;
  reaches "nearly 99% of the overall performance of the best MSA-based model" on 280+ ProteinGym DMS assays.
- **Co-distillation** (Dinh, Jang, Zaitlen, Ntranos, *Nature Methods* 2026-03-30 **[V]**): sequence-only ESM models
  distilling each other's confident predictions reach state-of-the-art variant-effect prediction without MSAs,
  structures or population data — evidence that the ceiling for sequence-only models is a *training-signal*
  problem, not a capacity problem.
- **Depth**: "From Words to Amino Acids: Does the Curse of Depth Persist?" (arXiv 2602.21750 **[V]**) finds across
  seven pLM families (AR, masked, diffusion) that "a large fraction of task-relevant computation is concentrated in
  a subset of layers". Relevant to this repo's exact-growth and layer-ablation tooling.

## 2. DNA and genomic models

| model | size | tokenization | pretraining data | notable result |
|---|---:|---|---|---|
| Nucleotide Transformer (Dalla-Torre et al., bioRxiv 2023-01-15 **[V]**) | 50M - 2.5B | 6-mer (k-mer) | 3,202 human genomes + 850 species | transferable representations, low-data fine-tuning; attention focuses on enhancers |
| DNABERT-2 (Zhou et al., arXiv 2306.15006 **[V]**, HTML **[V]**; Apache-2.0 **[V]**) | 117M | **BPE, vocab 4,096** | 32.49B bases, 135 species | GUE average 66.80 vs NT-2500M-multi 66.93 at **21× fewer parameters, 19.44× less compute**; BPE beats 6-mer 65.33 vs 60.92 on 28 GUE datasets; vocabulary size "does not consistently improve" with growth (tested 2^8-2^15) |
| HyenaDNA (Nguyen et al., arXiv 2306.15794 **[V]**; Apache-2.0 **[V]**) | 0.4M - 6.6M | **single nucleotide** | human reference genome | up to 1M-token context; explicitly rejects k-mers because "subtle genetic variations can completely alter protein function via SNPs" |
| Caduceus (Schiff et al., arXiv 2403.03234 **[V]**, HTML **[V]**; Apache-2.0 **[V]**) | **1.9M** | character / base pair | hg38, ~35B tokens | "on long-range tasks, Caduceus outperforms models that are up to 10× larger"; on >100kb-from-TSS eQTL variant effect it exceeds NT-v2 500M and Enformer 252M. Character tokenization chosen because "minor changes to an input sequence can lead to drastically different tokenization outputs" |
| Evo (Nguyen et al., bioRxiv 2024-02-27 **[V]**) | 7B | single-nucleotide byte | prokaryotic genomes | 131kb context; zero-shot function prediction across DNA/RNA/protein |
| Evo 2 (Brixi et al., bioRxiv 2025-02-21 **[V]**; Apache-2.0 **[V]**) | 7B, 40B | single-nucleotide | **9.3T bp**, all domains of life | 1M-token context; zero-shot functional impact of genetic variation including BRCA1; mechanistic-interpretability analyses recover exon-intron boundaries, TF binding sites |
| GPN / GPN-MSA (Benegas, Batra, Song, *PNAS* 2023-10-26 **[V]**; GPN-MSA bioRxiv 2023-10-11 **[V]**; MIT **[V]**) | small | single nucleotide | *A. thaliana* + Brassicales / whole-genome alignments | GPN beats phyloP/phastCons on variant effect; GPN-MSA trains **in a few hours** and does well genome-wide on ClinVar/COSMIC/OMIM/gnomAD |
| Porcine MutBERT (*Brief. Bioinform.* 2026-05-01 **[V]**) | 86M | single-nucleotide, SNP-targeted masking | pig genomes | "compact gLMs can expand accessibility … in resource-constrained settings" — competitive with substantially larger models on species-specific functional genomics |

**Tokenization evidence, DNA.** The literature is genuinely split, and the split is along task resolution:

- **Lindsey et al.**, "The impact of tokenizer selection in genomic language models" (bioRxiv 2024-09-14 **[V]**;
  *Bioinformatics* 2025-09 **[V]**): 44 classification fine-tuning tasks plus a controlled BPE-vs-character
  comparison inside Mamba. "Character tokenization outperforms subword tokenization methods on tasks that rely on
  nucleotide-level resolution, such as splice site prediction and promoter detection"; BPE won on SARS-CoV-2
  variant classification; "limited statistically significant differences" elsewhere.
- **Gong et al.**, "Evaluation of Coding Schemes for Transformer-based Gene Sequence Modeling" (arXiv 2507.15087
  **[V]**): k = 1,3,4,5,6 vs 4,096-token BPE, three positional encodings, 3/6/12/24 layers, on GUE. "BPE delivers
  higher and more stable performance across tasks"; among k-mers, 6-mer is best; depth gains saturate past 12
  layers. (Opposite headline to Lindsey — different task mix, which is the point.)
- **DNAChunker** (arXiv 2601.03019 **[V]**): learnable context-dependent segmentation; "DNAChunker remains more
  stable than BPE across nearly all variant types and length scales" — the robustness argument for *not* using
  fixed merges when variants matter.
- **Macala & Simecek 2026** (bioRxiv 2026-06-12 **[V]**): ten GPT-2-small DNA models differing only in BPE
  vocabulary size; best reaches 1.47 bits/base on T2T human; "a 32-token BPE vocabulary compresses better than
  larger vocabularies", and "NLP-style tokenization choices may be suboptimal for DNA".
- **Guided Tokenization** (bioRxiv 2026-02-18 **[V]**): importance-score-driven tokenization helps "effective small
  and mid-sized" gLMs on read classification, promoter detection, AMR classification.

**And the sobering benchmark papers.** Anyone entering this field should read these first:

- **BEND** (Marin et al., arXiv 2311.12570 **[V]**; BSD-3 **[V]**): on realistic human-genome annotation tasks,
  "embeddings from current DNA LMs can approach performance of expert methods on some tasks, but only capture
  limited information about long-range features".
- **Tang, Somia, Yu, Koo**, *Genome Biology* 2025-07-14 **[V]**: "probing the representations of current
  pre-trained gLMs do not offer substantial advantages over conventional machine learning approaches that use
  one-hot encoded sequences", and tuned supervised CNNs from scratch match or beat them.
- **TraitGym** (Benegas, Eraslan, Song, bioRxiv 2025-02-12 **[V]**): causal regulatory variants across 113
  Mendelian and 83 complex traits. "Alignment-based models CADD and GPN-MSA compare favorably for Mendelian traits
  and complex disease traits", functional-genomics-supervised models (Enformer, Borzoi) win on complex non-disease
  traits, and "Evo2 shows substantial performance gains with scale, but still lags somewhat behind alignment-based
  models, struggling particularly with enhancer variants".
- **GENEB** (arXiv 2606.04525 **[V]**): 40 genomic foundation models, 100 tasks, unified probing. "Aggregate
  leaderboards are unstable: model rankings vary sharply across task categories, scale provides only modest and
  inconsistent gains, and architectural and pretraining alignment frequently outweigh parameter count."
- Review: **Benegas et al.**, "Genomic Language Models: Opportunities and Challenges" (arXiv 2407.11435 **[V]**).

Take-away for us: **DNA is the sub-field where small models are *least* disadvantaged** (Caduceus at 1.9M
parameters, DNABERT-2 at 117M, GPN trained in hours), and also the one where the whole model class is under the
most doubt relative to conservation scores and one-hot CNNs. That is an opportunity for an exact, auditable small
model and a trap for a "we beat the foundation models" claim.

## 3. Tokenization evidence for proteins, and text + sequence models

### 3.1 Per-residue vs subword

- **Dotan, Jaschek, Pupko, Belinkov**, "Effect of tokenization on transformers for biological sequences" (bioRxiv
  2023-08-17 **[V]**; *Bioinformatics* 2024-03 **[V]**): eight tasks across proteins and DNA. "Applying alternative
  tokenization algorithms can increase accuracy and at the same time, substantially reduce the input length
  compared to the trivial tokenizer in which each character is a token."
- **PETA** (Tan et al., *J. Cheminformatics* 2024-08-02 **[V]**): BPE and unigram vocabularies for pLMs across a
  systematic benchmark. The key number: **"vocabularies comprising 50 and 200 elements achieve optimal
  performance"** — i.e. barely above the 20-letter alphabet. Bigger vocabularies hurt.
- **Suyunu, Taylan, Özgür 2024**, "Linguistic Laws Meet Protein Sequences" (arXiv 2411.17669 **[V]**): BPE,
  WordPiece, SentencePiece at vocab 400-6400. "All tokenizers show limitations in maintaining protein domain
  integrity, particularly as vocabulary size increases"; proteins deviate from Menzerath's law.
- **Rannon & Burstein 2026**, "Optimizing protein tokenization: reduced amino acid alphabets" (*Bioinformatics*
  2026-07 **[V]**): reduced physicochemical alphabets + BPE give "substantially shorter input sequences and faster
  training and inference … with marginal impact on predictive performance, and for specific tasks even improving
  accuracy".
- **LEMON-ZEST** (arXiv 2609.37675, 2026-09-29 **[V]**): a vocabulary derived from conserved MSA regions, ~4
  residues per token; a **200M** model trained for one week on one H100 beats 600M-3B models on remote homology.
  "Evolution-informed tokenization can substitute for massive parameter scaling."
- **PUMA** (arXiv 2503.08838 **[V]**): mutation-aware merging, unit families, smaller embedding table, faster
  training, competitive downstream.
- The cautionary data point: **ProtGPT2** (Ferruz, Schmidt, Höcker, *Nat. Commun.* 2022-07-27 **[V]**, full text
  **[V]**) uses a GPT-2-style BPE with **50,256 tokens, average four amino acids per token**, 738M parameters,
  UniRef50 (44.9M training sequences) — and sits **95th of 97 on ProteinGym substitutions (0.188)** and 23rd of 24
  on indels (0.191). That is confounded (objective, data, era), but it is the only large-vocabulary BPE protein AR
  model on the leaderboard and it is at the bottom. A merged token also makes per-residue scoring awkward: a point
  mutation changes the segmentation, which is exactly the failure mode DNAChunker documents for DNA.

**Verdict for this repo: one token per residue.** It costs nothing we care about (sequences are short — Swiss-Prot
median a few hundred residues), it keeps "one token per residue" exactness that the lens tooling and exact
attribution need, it is what every variant-effect model does, and the measured gains from subword are efficiency
gains plus accuracy at vocabularies of 50-200, which is not worth the loss of positional exactness. Reduced
alphabets are a cheap later ablation (they are literally a trit-friendly idea: a 3-way or 9-way physicochemical
grouping).

### 3.2 Joint text + sequence models

| model | approach | sequence tokenization | evidence on interference |
|---|---|---|---|
| Galactica (Taylor et al., arXiv 2211.09085 **[V]**, PDF read **[V]**) | one decoder, sequences inline in documents wrapped in `[START_AMINO]`/`[END_AMINO]`, `[START_DNA]`/`[END_DNA]` | **character-level**, one token per residue / base | Used **0.5M reviewed Swiss-Prot of 227M available** "to ensure the model is not overly biased towards learning natural sequences over natural language". CASPSeq perplexity *levels off* with scale (125M 20.62 → 120B 17.26) while the leaky UniProtSeq set keeps improving (19.05 → 5.54); keyword-prediction F1 saturates on CASPSimSeq (10.5% → 21.9%) while rising on UniProtSeq (15.2% → 48.7%). Overfitting starts at the fourth epoch. And: "We attempted to visualize attention in the protein sequence, but we did not observe anything with biological interpretation." |
| NatureLM (Xia et al., arXiv 2502.07527 **[V]**, PDF read **[V]**) | one decoder over text + molecules + protein + DNA + RNA + materials; 143B tokens: **protein 65.2B (45.3%), RNA 27.5B, DNA 19.8B, text 14.4B (10%), cross-domain 12.7B, molecules 4.2B** | FASTA, "proteins broken down into their constituent amino acids and DNA/RNA into their respective nucleotides" | The **cleanest interference result in the literature**: in their own ablation (Fig. 21), "for the 1B parameter models, post-training without general text-based instruction data leads to better performance on scientific tasks … on 5 out of 8 tasks. This suggests that at smaller scales, including text-based instruction data may not provide benefits and could potentially dilute the model's focus … due to limited model capacity." For the 8B model, including text "does not adversely affect performance". |
| BioT5 / BioT5+ (arXiv 2310.07276 **[V]**, HTML **[V]**; 2402.17810 **[V]**) | T5 over text + SELFIES + protein | **separate vocabularies**; a `<p>` prefix per amino acid (`<p>M<p>K<p>R`) because "C" means a text character, a carbon atom and cysteine in three modalities | design rationale, no shared-vs-separate ablation reported |
| ProtST (Xu et al., arXiv 2301.12040 **[V]**, HTML **[V]**) | align a pLM with property text (ProtDescribe) | per-residue (inherits ESM) | "ProtST-ESM-2 outperforms the vanilla ESM-2 on all 24 benchmark metrics", but the gains are small: localization 92.52% vs 91.72%, β-lactamase Spearman 0.879 vs 0.867, EC AUPR 0.898 vs 0.888. Text helps and does not hurt — at 650M. |
| ProtLLM (arXiv 2403.07920 **[V]**) | interleaved protein-text LLM, "protein-as-word", dynamic protein mounting, InterPT corpus | proteins as single mounted entities, not residues | beats protein-specialized baselines on protein-centric tasks |
| Evolla (bioRxiv 2025-01-06 **[V]**) | protein-language chat model, 546M protein-text pairs, DPO | per-residue encoder + LLM decoder | zero-shot parity with the supervised SOTA on functional inference |
| ProLLaMA (arXiv 2402.16445 **[V]**), Protein-as-Second-Language (arXiv 2510.11188 **[V]**) | instruction-tuned LLMs over sequences | per-residue / in-context | the latter gets +7% average ROUGE-L with **no training**, by giving a generic LLM sequence-QA exemplars |

**Does joint training help or hurt?** The honest reading: it helps the *text side* of the task (annotation,
description, retrieval-style function inference) and it does not hurt the sequence side **once the model is big
enough**. Below ~1B parameters the only direct ablation we found (NatureLM) says mixing hurts, Galactica's authors
pre-emptively subsampled sequences 450× to avoid the same effect, and Galactica's own interpretability attempt on
sequences failed. **At d256-d384 we are an order of magnitude below the capacity where mixing was shown to be
free.** That is the main argument of [§10](#10-recommended-data-for-the-next-pretraining).

## 4. Diffusion for proteins, and joint AR + diffusion

- **EvoDiff** (Alamdari et al., bioRxiv 2023-09-12 **[V]**, full text **[V]**; MIT **[V]**): 38M and 640M sequence
  models on UniRef50 (42M sequences), plus 100M MSA models on 382,296 OpenFold MSAs. Compares **order-agnostic
  autoregressive diffusion (OADM)**, **D3PM**, and a **left-to-right autoregressive (LRAR)** baseline. OADM
  reconstructs the test set better than D3PM and scales with size. Crucially, the LRAR baseline produced "slightly
  more structurally-plausible sequences" but "the fixed decoding order of traditional left-to-right autoregression
  cannot be used to perform conditional generation" — i.e. AR wins marginally on unconditional quality and loses
  the infilling capability entirely. That is the cleanest published statement of the AR-vs-diffusion trade for
  proteins, and it matches the repo's own finding in [diffusion.md](diffusion.md) that the AR mode costs a bit of
  loss while the diffusion mode buys sharing.
- **DPLM** (Wang et al., arXiv 2402.18567 **[V]**, HTML **[V]**; Apache-2.0 **[V]**): 150M / 650M / 3B discrete
  diffusion pLMs on UniRef50 (~45M sequences, 14B amino-acid tokens), ESM-2 architecture. The 3B uses a **two-stage
  objective: masked language modelling first, then diffusion** — which is a *sequential* version of what this
  repo's `mixed=` does simultaneously. DPLM beats ESM2-650M as a representation learner (thermostability 0.704 vs
  0.691, HumanPPI 90.00% vs 84.78%, EC F_max 0.883 vs 0.866) and solves more motif-scaffolding problems than
  EvoDiff.
- **DPLM-2** (arXiv 2410.13782 **[V]**): multimodal sequence + structure discrete diffusion with a lookup-free
  quantized structure tokenizer.
- **DiMA** (arXiv 2403.03726 **[V]**): continuous latent diffusion over pLM encodings, 8M-3B encoders.
- **NOS** (Gruver et al., arXiv 2305.20009 **[V]**): guided discrete diffusion in sequence space, with the
  iterative-refinement argument for why diffusion is the natural fit for conditional design.
- **Joint AR + diffusion in one protein model**: we found none trained the way the repo trains (alternating AR and
  block-diffusion steps in one parameter set from the start of pretraining). The nearest relatives are
  **xTrimoPGLM** (Chen et al., arXiv 2401.06199 **[V]**), whose 100B/1T-token pre-training jointly optimizes
  autoencoding and autoregressive objectives — "an unprecedented scale of joint optimization combining both" — and
  **Proust** (arXiv 2602.01845 **[V]**), a causal model engineered to also be a good representation learner. On
  the text side the joint objective is now established (Dual-objective LMs, ICLR 2026; TiDAR; Esoteric LMs — all
  already cited in [prior_art.md](prior_art.md)). So: **"one integer model, AR + block diffusion, on protein
  sequences" appears to be unoccupied**, and the fact that DPLM's best recipe is MLM→diffusion is indirect
  evidence that it would work. This is a genuine (if small) novelty hook, and it is a *modelling* claim that needs
  no generative-design work to support: the evaluation is likelihood-based scoring and infilling accuracy.

Queries run for §4: "joint autoregressive diffusion protein language model", "AR + masked diffusion single protein
model", "block diffusion protein sequence", "dual objective protein language model".

## 5. Low precision, quantization and determinism in biology

- **Peng et al. 2023**, "Exploring Post-Training Quantization of Protein Language Models" (arXiv 2310.19624
  **[V]**): the first attempt to quantize all weights *and* activations of a pLM (ESMFold). "The typical uniform
  quantization method performs poorly on ESMFold, causing a significant drop in TM-Score when using 8-bit
  quantization", traced to "highly asymmetric activation ranges before Layer Normalization". Their piecewise linear
  scheme recovers it: **<0.4% loss on CASP14 and <0.1% on CAMEO at 8-bit** (search snippet names it PTQ4Protein
  **[S]**).
- **Çelik & Xie 2025**, "Efficient inference, training, and fine-tuning of protein language models" (*iScience*
  2025-09 **[V]**): "Four-bit quantization of billion-parameter models further reduces memory by 2-3× while
  preserving accuracy for missense variant effect prediction." So int4 is already known to be free for the
  variant-effect task specifically — which both helps us (the task tolerates coarse weights) and warns us (int4 is
  not a differentiator; ternary training from scratch has to buy something else).
- **xTrimoPGLM-100B-int4** is on the ProteinGym leaderboard at 0.364 **[V]**, below its own 1B MLM at 0.379 — the
  only published int-quantized pLM score on that benchmark, and not a flattering one (confounded by the CLM/MLM
  head difference).
- 3-bit KV-cache quantization for pLMs: "TurboESM" (arXiv 2603.26110) appeared in search results only **[S]**.
- **Ternary / binary / 1.58-bit protein or DNA models: we found none.** Queries: "BitNet protein language model",
  "1.58-bit ternary protein", "ternary weights DNA language model", "binary neural network protein sequence",
  "quantization aware training protein language model from scratch". The 1.58-bit literature (BitNet b1.58,
  BitNet b1.58 2B4T **[S]** — already covered in [prior_art.md](prior_art.md)) has no biological-sequence entry.
- **Deterministic / reproducible inference in biology: we found none.** The reproducibility literature we already
  track ([prior_art.md](prior_art.md) §12: RepOps/Verde, RepDL, DASH, OPEN-1B, floating-point non-associativity
  work) is generic ML and HPC. In biology the reproducibility standards are at the *pipeline* level, not the
  arithmetic level: **Roy et al. 2018**, "Standards and Guidelines for Validating Next-Generation Sequencing
  Bioinformatics Pipelines" (AMP + CAP, *J. Mol. Diagn.* 2017-11-21 **[V]**) gives 17 consensus recommendations for
  validating clinical NGS pipelines and warns that "improperly developed, validated, and/or monitored pipelines
  may generate inaccurate results that may have negative consequences for patient care" — but nothing in it
  assumes bit-exactness is achievable, because with float GPU kernels it is not.

**This is the clearest open space in the whole survey**: there is no ternary biological sequence model, and no
bit-exact one. Whether that space is *worth* occupying is §9.

## 6. Interpretability of protein LMs

- **Rao et al. 2020**, "Transformer protein language models are unsupervised structure learners" (bioRxiv
  2020-12-15 **[V]**): attention maps contain contacts; a sparse logistic regression over attention heads fitted on
  20 structures recovers them (this is the method behind the ESM-2 table in §1.1).
- **Vig et al. 2021**, "BERTology Meets Biology" (arXiv 2006.15222 **[V]**): attention captures folding structure,
  targets binding sites, and "focuses on progressively more complex biophysical properties with increasing layer
  depth", consistently across BERT/ALBERT/XLNet.
- **Zhang et al. 2024**, *PNAS* **[V]**: a "categorical Jacobian" shows ESM-2 "stores statistics of coevolving
  residues, analogously to simpler modeling approaches like Markov Random Fields and Multivariate Gaussian models",
  and predicts contacts "by storing motifs of pairwise contacts". A Potts model in disguise — which is also why
  the site-independent and MSA baselines are so hard to beat.
- **InterPLM** (Simon & Zou, arXiv 2412.12101 **[V]**; MIT **[V]**): SAEs on ESM-2 embeddings find "up to 2,548
  human-interpretable latent features per layer that strongly correlate with up to 143 known biological concepts",
  versus "up to 46 neurons per layer with clear conceptual alignment across 15 known concepts" — i.e. proteins are
  in superposition in pLMs, same as text. They use the features to fill missing database annotations and to steer
  generation.
- **Gujral, Bafna, Alm, Berger**, *PNAS* 2025-08-19 **[V]**: SAEs *and transcoders* on ESM-2 at protein and
  amino-acid level; features map onto Gene Ontology terms across the hierarchy, with automated interpretation;
  "sparse features are more interpretable than ESM2 neurons across all our trained SAEs and transcoders".
- **Adams et al. 2025**, "From Mechanistic Interpretability to Mechanistic Biology" (bioRxiv 2025-02-08 **[V]**):
  SAEs on the ESM-2 residual stream; pLMs use "a combination of generic features and family-specific features";
  linear probes on SAE features recover known determinants of thermostability and localization.

**What exact attribution would add.** Everything above is approximate twice over: the SAE is a lossy dictionary
fitted to a float model, and the float model's own arithmetic is not reproducible across devices. In this repo the
model's output is an integer sum of integer contributions, and the bilinear/triadic FFN already supports **pair
attribution that sums to the output bit for bit** ([prior_art.md](prior_art.md) §3, [bilinear.md](bilinear.md)).
On a protein model that becomes: *this residue, through this pair of codes, contributed exactly this much to the
score of this substitution* — a decomposition with no reconstruction error, no SAE to validate, and no
device-dependence. For a clinical-adjacent use, "the explanation is an identity, not a fit" is a real and checkable
property. It is not a *quality* claim; a conservative framing is in §9.

## 7. Verifiable inference, and what regulation actually asks for

**Verifiable inference in genomics / healthcare exists and is recent:**

- **Icefish: Practical zk-SNARKs for Verifiable Genomics** (Frolov, Shih, Patro, Miers; USENIX Security 2026,
  IACR ePrint 2026/463 **[V]**): "the first systematic study of zero-knowledge proofs for verifiable genomics",
  with zk proofs of sequence alignment **30× faster than prior state of the art**, verifiable GWAS "honestly
  computed over an authenticated, untampered database" with **proving times under 40 minutes** at literature
  scale, and a nice primitive: proving eligibility for a therapy or trial "without having to reveal their own DNA
  sequence".
- **South et al. 2024**, "Verifiable evaluations of machine learning models using zkSNARKs" (arXiv 2402.02675
  **[V]**): verifiable attestations that a model with fixed private weights achieves stated performance, motivated
  partly by "using FDA-approved models in medical settings" where "model performance needs to remain auditable
  over time".
- **Peng et al. 2025**, ZKML survey (arXiv 2502.18535 **[V]**): verifiable training / testing / inference,
  June 2017 - August 2025.
- **zkFL-Health** (arXiv 2512.21048 **[V]**): ZK + TEE federated learning for medical AI, with an on-chain audit
  trail.

**What regulators and clinical standards actually require today** (and it is not proofs):

- **FDA**, "Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marketing
  Submission Recommendations", **January 2025, draft** (docket FDA-2024-D-4488) **[V]**, plus the **final**
  "Marketing Submissions for a Predetermined Change Control Plan for AI-Enabled Device Software Functions"
  (December 2024) **[S]**: risk management across the total product lifecycle, and pre-authorized modification
  plans with stated methodology and validation. The pressure is on *documented, versioned, revalidatable*
  behaviour.
- **ACMG/AMP** variant interpretation standards (Richards et al., *Genet. Med.* 2015 **[V]**) place computational
  predictors as *supporting* evidence (PP3/BP4). **ClinGen calibration**: Pejaver et al., *AJHG* 2022-11-21
  **[V]** calibrated 13 missense predictors to evidence strengths; **Bergquist et al.**, *Genet. Med.* 2025-03-10
  **[V]** added AlphaMissense, ESM1b and VARITY — "all 3 tools reached the Strong level of evidence for variant
  pathogenicity and Moderate for benignity, although sometimes for few variants", with "at best only modest
  improvements in the trade-offs between evidence strength and false-positive predictions" over the previously
  recommended tools. Note what this implies: a clinical lab cares about **calibration and stability of a score
  threshold**, not about the last 0.02 of Spearman.
- **AMP/CAP NGS pipeline validation** (Roy et al. 2018 **[V]**): 17 recommendations, pipeline versioning,
  monitoring.
- **EU AI Act Article 12** **[V]**: high-risk systems "shall technically allow for the automatic recording of
  events (logs) over the lifetime of the system", applying 2027-12-02 (Annex III) / 2028-08-02 (Annex I).
- Reference predictors for context: **AlphaMissense** (Cheng et al., *Science* 2023-09-22 **[V]**) classifies 89%
  of human missense variants as likely benign or likely pathogenic; **ESM1b** genome-wide (Brandes et al.,
  *Nat. Genet.* 2023-08-10 **[V]**) scores ~450M possible missense variants with a 650M-parameter model; **EVE**
  (Frazer et al., *Nature* 2021-10-27 **[V]**) predicts 36M variants across 3,219 disease genes.

**Is there demand for auditable predictors?** Honest answer: there is clear demand for *reproducible and
documented* predictors, and no evidence of demand for *cryptographically proven* ones. A clinical lab revalidating
a pipeline, a regulator reviewing a PCCP, and a reviewer reproducing a published score all want the same thing:
run it again, get the same number, on different hardware, years later. Float GPU inference does not give that
(see the non-determinism literature in [prior_art.md](prior_art.md) §12); an integer model does, for free, with no
cryptography at all. **That is the sellable property.** STARK proofs are a second, speculative layer on top
(Icefish shows the genomics community is beginning to care), and the one concretely attractive shape is
Icefish-like: prove a score was computed by the registered model on the patient's variant **without the variant
leaving the clinic and without the weights leaving the vendor**.

## 8. Datasets, benchmarks and licences

| resource | content | licence / terms |
|---|---|---|
| UniProtKB / Swiss-Prot / UniRef / UniParc | ~0.57M reviewed (Swiss-Prot) and ~250M unreviewed sequences; UniRef50/90 clustered | **CC BY 4.0** on "all copyrightable parts of our databases" **[V]** (rest.uniprot.org/help/license, last modified 2024-12-18), with the disclaimer that "some data may be covered by patents or other rights" |
| PDB (RCSB) | experimental structures | **CC0 1.0** public domain dedication **[V]** |
| GenBank / RefSeq | nucleotide sequences | "NCBI places no restrictions on the use or distribution of the GenBank data", but "some submitters may claim patent, copyright, or other intellectual property rights" and NCBI "cannot provide comment or unrestricted permission" **[V]** |
| GRCh38 | human reference genome | distributed via NCBI/GRC, same terms as above **[V]** (the GRC human page lists GRCh38.p14 patches) |
| ProteinGym | 217 substitution DMS assays (~2.7M variants), 74 indel assays (~300k), clinical sets (2,525 / 1,555 proteins), MSAs, structures, 70+ model predictions, leaderboard CSVs | **MIT** **[V]** |
| TAPE (Rao et al., NeurIPS 2019 **[V]**) | 5 semi-supervised protein tasks | **BSD-3-Clause** **[V]** |
| PEER (Xu et al., arXiv 2206.02096 **[V]**) | multi-task protein understanding benchmark | **Apache-2.0** **[V]** |
| FLIP (Dallago et al., bioRxiv 2021-11-11 **[V]**) | fitness-landscape tasks (AAV, GB1, thermostability) | **AFL-3.0** **[V]** |
| GUE (inside DNABERT-2) | 36 genomic classification datasets, 9 tasks (+GUE+ long) | **Apache-2.0** **[V]** |
| BEND (arXiv 2311.12570 **[V]**) | realistic human-genome annotation tasks | **BSD-3-Clause** **[V]** |
| TraitGym (bioRxiv 2025-02-12 **[V]**) | causal regulatory variants, 113 Mendelian + 83 complex traits, HuggingFace | benchmark + Colab evaluator **[V]** |
| PubMed / PMC OA | full-text literature | three groups: **commercial use allowed** (CC0, CC BY, CC BY-SA, CC BY-ND), **non-commercial only** (CC BY-NC*), **other** (no machine-readable licence) **[V]**; and "systematic retrieval (or bulk retrieval) of articles through any other automated process is prohibited" outside the PMC Cloud / OAI-PMH / E-Utilities / BioC services **[V]** |
| Model weights | ESM-2 **MIT** **[V]**, ESM-C / ESM3 **MIT** (Chan Zuckerberg Biohub) **[V]**, AMPLIFY **MIT** **[V]**, EvoDiff **MIT** **[V]**, DPLM **Apache-2.0** **[V]**, Caduceus / HyenaDNA / Evo 2 / DNABERT-2 **Apache-2.0** **[V]**, Nucleotide Transformer custom **[V]**, E1 permissive-with-attribution **[V]**, InterPLM **MIT** **[V]**, GPN **MIT** **[V]** |

Practical note: **UniProt's CC BY 4.0 and ProteinGym's MIT make a protein experiment here licence-clean**, with
attribution. PMC is the one to be careful with — if literature text is ever wanted, use `oa_comm` only and the
sanctioned bulk services.

## 9. Where a small, exact ternary model could matter — conservatively

### 9.1 Where small models are genuinely competitive

Measured, not hoped:

1. **Zero-shot variant-effect scoring on proteins.** The task where scale saturates and degrades (§1.2). ESM-2
   150M is within 0.013 Spearman of ESM-2 15B; PoET 200M beats every single-sequence model of any size; Proust at
   309M matches MLMs with 50-200× the compute; SaProt 35M ties the ESM-1v ensemble. A d256-d384 model has no
   structural disadvantage here — it just has to clear the *right* baselines (ESM-2 35M/150M and
   **site-independent**), not ESM-2 15B.
2. **Species- or family-specific genomic classification.** Caduceus at 1.9M parameters beats 10× larger models on
   long-range eQTL; DNABERT-2 at 117M matches NT 2.5B on GUE; Porcine MutBERT at 86M is competitive on
   species-specific functional genomics; GPN-MSA trains in hours. This is a small-model-friendly field by
   measurement.
3. **Supervised property prediction from a frozen small encoder.** "Medium-sized models perform well at transfer
   learning on realistic datasets" (§1.3), and "performance does not scale with pretraining, and instead relies on
   low-level features learned early" (Li et al.). Mean embeddings from a small exact encoder are a plausible
   feature extractor for the low-data regime that real labs are in.
4. **Infilling / masked prediction.** EvoDiff's result that LRAR cannot do conditional generation at all, and
   DPLM's MLM→diffusion recipe, say that the repo's existing AR + block-diffusion machinery is the *right shape*
   for sequence tasks, not a handicap.

### 9.2 Where exactness and provability add real value

- **Reproducibility as a product feature.** A score that is bit-identical across CPU, GPU, thread counts and years
  ([reproducibility.md](reproducibility.md)) is exactly what clinical pipeline validation (AMP/CAP), FDA lifecycle
  documentation and EU AI Act logging want, and exactly what float GPU inference cannot provide. No published
  biological model has this property (§5). This is the strongest claim available to us, it needs no accuracy win,
  and it is checkable.
- **Exact attribution instead of a fitted dictionary.** §6: all pLM interpretability today is approximate on top of
  non-reproducible arithmetic. An integer model gives per-residue, per-pair contributions that *sum to the output*.
  For a predictor used as ACMG PP3/BP4 supporting evidence, "which residues and which learned interactions produced
  this score, exactly" is a meaningful artifact — and a falsifiable one (ablate the named pair, the score must
  change by the attributed amount, bit for bit).
- **Score-threshold stability.** ClinGen calibration (§7) converts a score into an evidence strength via
  thresholds. A model whose score cannot drift with a library upgrade or a GPU swap removes a whole class of
  recalibration risk. This is a *small* but genuine argument, and it is the one a clinical-lab reader would
  recognize.
- **Proof of correct inference, Icefish-shaped.** Proving "this score came from registered model M on the
  patient's variant" without revealing the variant or the weights. Icefish shows the genomics community has
  started on the adjacent problem (verifiable alignment, GWAS, trial eligibility), and ternary integer arithmetic
  is dramatically cheaper to arithmetize than float. Speculative, but the one place where a cryptographic story is
  not a solution in search of a problem.

### 9.3 Where it is hopeless

Be blunt about these, in this order:

- **Structure and contact prediction.** Monotone in scale (§1.1), and ESM-2 8M's 9.8 CASP14 precision shows how
  far below the usable threshold small models sit. Do not touch.
- **State of the art on ProteinGym.** The top is retrieval + MSA + structure (§1.2). Without an MSA pipeline or
  structure tokens we are competing for ~0.40, and 0.52 is taken. A claim of "competitive at size" is defensible;
  "state of the art" is not.
- **Genome-scale or long-range regulatory modelling.** Evo 2 is 9.3T bp and a 1M-token context, and still "lags
  somewhat behind alignment-based models, struggling particularly with enhancer variants" (TraitGym). The data and
  context are out of reach on one Mac.
- **Generation and design.** Out of scope by choice (see the scope note): no wet lab, no validation, dual-use.
- **Beating conservation scores on non-coding variants.** phyloP/phastCons/CADD/GPN-MSA use whole-genome
  alignments; a single-sequence model does not have that information.
- **Anything clinical in fact.** Nothing from this repo goes near a patient. The deliverable of the work below is
  a *method and measurement*, and at most a reference implementation that a clinical group could evaluate.

## 10. Recommended first experiment (M4 Pro, 24 GB, after the current run)

**Shape**: a protein-only, integer-only, ternary model, per-residue tokens, scored zero-shot on ProteinGym
substitutions. Small enough to finish, honest enough to lose.

| item | recommendation | why |
|---|---|---|
| Data | **Swiss-Prot (reviewed UniProtKB, ~0.57M sequences, ~200M residues)**, plus a UniRef50 slice to reach ~500M-800M residues if needed; hold out any sequence with ≥50% identity to a ProteinGym assay's wild type (Galactica's CASPSimilarSeq protocol, §3.2) | CC BY 4.0, small, high-quality, downloadable once (~90 MB gzipped FASTA for Swiss-Prot); the identity holdout is what makes the result mean anything |
| Tokenization | **one token per residue**: 20 standard + B/J/O/U/X/Z + `<bos>`/`<eos>`/`<mask>`/`<pad>` ≈ 30 ids. Keep the 3^11 integer-head machinery; a 30-token vocabulary makes the factored head trivial (or just use a dense head) | §3.1; required for exact per-residue attribution and for stable point-mutation scoring |
| Model | **d256, L8-L12, the existing integer hybrid** (ternary/2-trit attention + triadic FFN), ~10-25M non-embedding parameters; context 512 (covers the Swiss-Prot median comfortably), long sequences truncated or windowed | next6 is 90M on 2.3B tokens; this is ~1/5 the parameters and ~1/4 the tokens, so days not weeks. Memory: well inside 24 GB at batch 8-16 × 512 |
| Objective | **`mixed=2`: AR steps alternating with masked block-diffusion steps, from the start** | The novelty hook (§4); and masked scoring is what ProteinGym substitutions want, while the AR mode keeps the repo's decoder and lens tooling working unchanged |
| Metric | **Average Spearman over the 217 ProteinGym substitution DMS assays**, scored masked-marginal (the ESM-1v protocol) and, separately, wild-type-marginal; report the per-category splits the leaderboard uses (stability / activity / binding / expression / organismal fitness; MSA-depth buckets) | directly comparable to 97 published models with no reimplementation of a benchmark |
| Baselines to beat | **(a) Site-Independent 0.359** — the real bar, a model with no neural network; **(b) ESM-2 35M 0.321**; **(c) stretch: ESM-2 150M 0.387**. Also report ESM-2 8M 0.226 as the floor | If we cannot beat site-independent we have learned something cheap and should say so. Beating ESM-2 35M at d256 would be a clean, modest, true result |
| Secondary metrics | perplexity on the held-out Swiss-Prot split; **bit-identity** of the scores across interpreter / compiled CPU / Metal GPU and across thread counts (the repo's existing differential harness); exact pair attribution for one or two well-studied assays | the reproducibility claim (§9.2) is measured here, not asserted |
| Cost | one training run of a few days, capped; evaluation is 217 assays × ~12k variants of forward passes at d256 — minutes to a couple of hours. ProteinGym's DMS substitution CSVs are a few GB; **download to `data/`, never commit** | fits the machine and the no-heavy-compute constraint |
| Kill criteria | if the model does not clear **0.30** average Spearman after the planned tokens, stop and write it up as a negative result; if it clears 0.359 (site-independent), continue to a d384 run and to the exact-attribution study | the field has enough unfalsifiable small-model claims |

Explicitly **not** in the first experiment: MSA or retrieval conditioning (that is where the leaderboard top lives,
and adding it would make the size claim meaningless), structure tokens, generation, any DNA work, and any
clinical-set evaluation (the clinical AUC set is dominated by MSA models at 0.92 and there is no story at 0.80).

A cheaper alternative if the protein run is still too big: **a DNA classification experiment** — a small
character-tokenized integer model on a few GUE tasks (splice site, promoter), where Lindsey et al. show character
tokenization wins and where DNABERT-2 117M and Caduceus 1.9M define a reachable bar. It is a weaker result
(supervised fine-tuning, less standard reporting) but it is a fraction of the compute.

## 11. Recommended data for the next pretraining

**Recommendation: no raw biological sequence in the next pretraining corpus.** Reasons, in order of weight:

1. **Capacity.** The only direct ablation in the literature (NatureLM, §3.2) finds that at 1B parameters general
   text *hurts* scientific tasks on 5/8 benchmarks and that the effect disappears only at 8B. Galactica's authors
   subsampled sequences 450× for the mirror-image reason. next6 is 90M non-embedding. Mixing is a capacity bet we
   would be making an order of magnitude below where it was shown to be free.
2. **Tokenization mismatch.** A 3^11 BPE trained on text will shred `MKTAYIAKQRQISFVK...` into arbitrary merges
   (ProtGPT2-style merges are what the protein-tokenization literature warns about, §3.1), destroying the
   one-token-per-residue property that every variant-effect method and all of our exact-attribution tooling needs.
   Fixing that means either a second vocabulary (BioT5's answer) or per-character tokens with terrible
   compression — neither belongs in a general corpus mid-design.
3. **No measured benefit at this scale.** Nothing we found shows sequences improving a general model's text
   ability, and Galactica's own attempt at interpreting sequence attention found nothing.
4. **Dual-use hygiene.** A general chat model that has memorized protein sequences is a worse artifact than a
   separate, documented, scoring-only domain model.

**What to do instead** (cheap, reversible, and it keeps the door open):

| item | share | form | licence |
|---|---:|---|---|
| **Reserved token ids for sequence tags** | 0 tokens | Reserve 4 of the free ids (9-16 are free per [next_pretraining.md](next_pretraining.md); 8 is the diffusion mask, 9 is `<\|back\|>`) for `<\|prot\|>` / `<\|/prot\|>` / `<\|dna\|>` / `<\|/dna\|>`, unused in this run | — |
| *Optional* **biology-as-text literacy slice** | ≤0.3-0.5% (~4-6M tokens) | Swiss-Prot **annotation records rendered as text** (name, organism, function, keywords, EC, GO — **no sequence**), plus a small set of molecular-biology articles | UniProt CC BY 4.0; articles from PMC `oa_comm` only, via the sanctioned bulk services |
| *Optional* **sequence-shaped format examples** | ≤0.05% | A few thousand examples that *show the tag format* with short (<60 residue) sequences, so a later domain model or tool-use mode has the convention in-distribution | UniProt CC BY 4.0 |
| Raw UniRef / Swiss-Prot sequences | **0%** | keep for the separate domain model of §10, with its own per-residue vocabulary | — |
| Genomic sequence | **0%** | ditto; and DNA in a text vocabulary is even worse (low character variability, §2) | — |

If a future model is ≥1B non-embedding parameters, revisit: at that scale NatureLM's evidence flips to neutral, and
the interleaved-text-and-sequence designs (ProtLLM, Evolla, NatureLM) become the right reference points.

## 12. Queries run (so a reviewer can judge coverage)

Scaling and ProteinGym: "ESM-2 scaling contact prediction model size", "protein language model fitness prediction
degrades larger models", "pLM scaling zero-shot mutation effect does not improve beyond 650M", "ProteinGym
leaderboard top methods MSA vs PLM", "medium-sized protein language models transfer learning", "compute optimal
protein language models", "data saturation protein language models", "small protein language model <100M
competitive", "Profluent E1 retrieval augmented", "new protein language model 2026 ProteinGym state of the art".
DNA: "Nucleotide Transformer DNABERT-2 HyenaDNA Caduceus Evo 2 tokenization", "genomic language model tokenization
single nucleotide vs k-mer vs BPE variant effect", "DNA language models variant effect benchmark simple baselines
conservation TraitGym", "genomic foundation model benchmark unstable rankings".
Tokenization, proteins: "protein language model BPE vs per-residue tokenization study", "PETA sub-word
tokenization protein", "reduced amino acid alphabet BPE protein language model", "evolution-informed protein
tokenization".
Text + sequence: "does adding natural language text to protein LM pretraining hurt", "ProtST ProteinChat Evolla
BioT5 Galactica NatureLM sequence handling", "protein as second language LLM".
Diffusion: "EvoDiff DPLM discrete diffusion protein", "autoregressive vs discrete diffusion protein infilling
comparison", "joint AR + diffusion protein language model", "unified autoregressive masked diffusion protein".
Low precision: "quantized protein language model int8 4-bit ESM accuracy", "BitNet 1.58-bit ternary protein or
genomic model", "deterministic reproducible inference biology GPU nondeterminism variant calling".
Interpretability: "sparse autoencoders ESM InterPLM", "attention contact prediction protein language model",
"categorical Jacobian ESM-2 coevolution".
Verifiability and regulation: "zero-knowledge proof ML inference healthcare genomics", "verifiable inference
medical AI zkSNARK clinical audit", "zero-knowledge genomic data verification", "FDA AI-enabled device software
functions lifecycle 2025", "ClinGen calibration computational tools PP3 BP4", "AMP CAP NGS pipeline validation".
Licences: UniProt licence page, RCSB usage policy, GenBank overview, PMC open-access subset / text mining, repo
LICENSE files via the GitHub API.

## Sources

Protein LM scaling and models:

- [V] Rao et al. 2020, Transformer protein language models are unsupervised structure learners. <https://doi.org/10.1101/2020.12.15.422761>
- [V] Meier et al. 2021, Language models enable zero-shot prediction of the effects of mutations. <https://doi.org/10.1101/2021.07.09.450648>
- [V] Lin et al. 2022/2023, ESM-2 / ESMFold. <https://doi.org/10.1101/2022.07.20.500902>, <https://doi.org/10.1126/science.ade2574>
- [V] facebookresearch/esm README (per-size contact and structure table, MIT). <https://github.com/facebookresearch/esm>
- [V] Hayes et al. 2024, ESM3: Simulating 500 million years of evolution with a language model. <https://doi.org/10.1101/2024.07.01.600583>
- [V] EvolutionaryScale 2024-12-04, ESM Cambrian (ESM-C 300M/600M/6B). <https://www.evolutionaryscale.ai/blog/esm-cambrian>; licence <https://github.com/evolutionaryscale/esm>
- [V] Nijkamp et al. 2022/2023, ProGen2. <https://arxiv.org/abs/2206.13517>, <https://doi.org/10.1016/j.cels.2023.10.002>
- [V] Bhatnagar et al. 2025, ProGen3 (46B, 1.5T tokens). <https://doi.org/10.1101/2025.04.15.649055>
- [V] Chen B. et al. 2024, xTrimoPGLM (100B, 1T tokens). <https://arxiv.org/abs/2401.06199>
- [V] Fournier et al. 2024, AMPLIFY / Protein Language Models: Is Scaling Necessary? <https://doi.org/10.1101/2024.09.23.614603>
- [V] Cheng X. et al. 2024, Training Compute-Optimal Protein Language Models. <https://doi.org/10.1101/2024.06.06.597716>
- [V] Serrano, Ciudad, Molina 2024, Are Protein Language Models Compute Optimal? <https://arxiv.org/abs/2406.07249>
- [V] Spinner, DeBenedictis, Hudson 2025, Scaling and Data Saturation in Protein Language Models. <https://arxiv.org/abs/2507.22210>
- [V] Li F. et al. 2024, Feature Reuse and Scaling. <https://doi.org/10.1101/2024.02.05.578959>
- [V] Vieira, Handojo, Wilke 2024, Medium-sized protein language models perform well at transfer learning. <https://doi.org/10.1101/2024.11.22.624936>
- [V] Elnaggar et al. 2023, Ankh. <https://arxiv.org/abs/2301.06568>
- [V] Truong & Bepler 2023, PoET. <https://arxiv.org/abs/2306.06156>
- [V] Truong & Bepler 2025, PoET-2. <https://arxiv.org/abs/2508.04724>
- [V] Jain et al. 2025, Profluent-E1. <https://doi.org/10.1101/2025.11.12.688125>, <https://github.com/Profluent-AI/E1>
- [V] Eris 2026, Proust (309M causal pLM). <https://arxiv.org/abs/2602.01845>
- [V] Martínez et al. 2026, ProtModernBERT. <https://arxiv.org/abs/2610.19738>
- [V] Li M. et al. 2026, ProtLingo. <https://arxiv.org/abs/2609.04793>
- [V] Siji et al. 2026, From Words to Amino Acids: Does the Curse of Depth Persist? <https://arxiv.org/abs/2602.21750>
- [V] Sun N. et al. 2024, AIDO.Protein (16B MoE). <https://doi.org/10.1101/2024.11.29.625425>
- [V] Dinh et al. 2026, Compressing the collective knowledge of ESM (co-distillation), Nature Methods. <https://doi.org/10.1038/s41592-026-03050-9>
- [V] Su et al. 2023, SaProt. <https://doi.org/10.1101/2023.10.01.560349>
- [V] Li M. et al. 2024, ProSST. <https://doi.org/10.1101/2024.04.15.589672>
- [V] Tan Y. et al. 2024, ProtREM / VenusREM. <https://arxiv.org/abs/2410.21127>
- [V] Notin et al. 2022, Tranception. <https://arxiv.org/abs/2205.13760>
- [V] Ferruz, Schmidt, Höcker 2022, ProtGPT2. <https://doi.org/10.1038/s41467-022-32007-7>

Fitness prediction, scaling anomaly and benchmarks:

- [V] Notin et al. 2023, ProteinGym. <https://doi.org/10.1101/2023.12.07.570727>; leaderboard CSVs and MIT licence <https://github.com/OATML-Markslab/ProteinGym>
- [V] Gordon, Lu, Abbeel 2024, Protein Language Model Fitness Is a Matter of Preference. <https://doi.org/10.1101/2024.10.03.616542>
- [V] Hou et al. 2025/2026, Understanding Language Model Scaling on Protein Fitness Prediction. <https://doi.org/10.1101/2025.04.25.650688>
- [V] Weinstein, Amin, Frazer, Marks 2022, Non-identifiability and the Blessings of Misspecification. <https://doi.org/10.1101/2022.01.29.478324>
- [V] Rao et al. 2019, TAPE. <https://arxiv.org/abs/1906.08230>, <https://github.com/songlab-cal/tape>
- [V] Xu M. et al. 2022, PEER. <https://arxiv.org/abs/2206.02096>
- [V] Dallago et al. 2021, FLIP. <https://doi.org/10.1101/2021.11.09.467890>
- [V] Frazer et al. 2021, EVE, Nature. <https://doi.org/10.1038/s41586-021-04043-8>
- [V] Brandes et al. 2023, ESM1b genome-wide variant effects, Nature Genetics. <https://doi.org/10.1038/s41588-023-01465-0>
- [V] Cheng J. et al. 2023, AlphaMissense, Science. <https://doi.org/10.1126/science.adg7492>

DNA / genomic models and tokenization:

- [V] Dalla-Torre et al. 2023, The Nucleotide Transformer. <https://doi.org/10.1101/2023.01.11.523679>
- [V] Zhou Z. et al. 2023, DNABERT-2. <https://arxiv.org/abs/2306.15006>
- [V] Nguyen E. et al. 2023, HyenaDNA. <https://arxiv.org/abs/2306.15794>
- [V] Schiff et al. 2024, Caduceus. <https://arxiv.org/abs/2403.03234>
- [V] Nguyen E. et al. 2024, Evo. <https://doi.org/10.1101/2024.02.27.582234>
- [V] Brixi et al. 2025, Evo 2. <https://doi.org/10.1101/2025.02.18.638918>
- [V] Benegas, Batra, Song 2023, GPN, PNAS. <https://doi.org/10.1073/pnas.2311219120>
- [V] Benegas et al. 2023, GPN-MSA. <https://doi.org/10.1101/2023.10.10.561776>
- [V] Benegas, Eraslan, Song 2025, TraitGym. <https://doi.org/10.1101/2025.02.11.637758>
- [V] Benegas et al. 2024, Genomic Language Models: Opportunities and Challenges. <https://arxiv.org/abs/2407.11435>
- [V] Marin et al. 2023, BEND. <https://arxiv.org/abs/2311.12570>
- [V] Tang Z. et al. 2025, Evaluating the representational power of pre-trained DNA language models, Genome Biology. <https://doi.org/10.1186/s13059-025-03674-8>
- [V] Ledneva et al. 2026, GENEB. <https://arxiv.org/abs/2606.04525>
- [V] Lindsey et al. 2024/2025, The impact of tokenizer selection in genomic language models. <https://doi.org/10.1101/2024.09.09.612081>, <https://doi.org/10.1093/bioinformatics/btaf456>
- [V] Gong C. et al. 2025, Evaluation of Coding Schemes for Transformer-based Gene Sequence Modeling. <https://arxiv.org/abs/2507.15087>
- [V] Kim T. et al. 2026, DNAChunker. <https://arxiv.org/abs/2601.03019>
- [V] Macala & Simecek 2026, DNA Compression with Genomic Language Models. <https://doi.org/10.64898/2026.06.10.731316>
- [V] Mahangade et al. 2026, Guided tokenization and domain knowledge. <https://doi.org/10.64898/2026.02.16.706213>
- [V] Long W. et al. 2026, Porcine MutBERT, Briefings in Bioinformatics. <https://doi.org/10.1093/bib/bbag319>
- [V] Alfisi et al. 2025, Benchmarking DNA Foundation Models for zero-shot variant effect prediction. <https://doi.org/10.1101/2025.06.15.659748>

Protein tokenization:

- [V] Dotan et al. 2023/2024, Effect of tokenization on transformers for biological sequences. <https://doi.org/10.1101/2023.08.15.553415>, <https://doi.org/10.1093/bioinformatics/btae196>
- [V] Tan Y. et al. 2024, PETA. <https://doi.org/10.1186/s13321-024-00884-3>
- [V] Suyunu, Taylan, Özgür 2024, Linguistic Laws Meet Protein Sequences. <https://arxiv.org/abs/2411.17669>
- [V] Rannon & Burstein 2026, Optimizing protein tokenization: reduced amino acid alphabets. <https://doi.org/10.1093/bioinformatics/btag226>
- [V] Banerjee, Alvarez Carreno, Petrov 2026, LEMON-ZEST. <https://arxiv.org/abs/2609.37675>
- [V] Suyunu et al. 2025, PUMA. <https://arxiv.org/abs/2503.08838>

Text + sequence:

- [V] Taylor et al. 2022, Galactica. <https://arxiv.org/abs/2211.09085>
- [V] Xia et al. 2025, NatureLM. <https://arxiv.org/abs/2502.07527>
- [V] Xu M. et al. 2023, ProtST. <https://arxiv.org/abs/2301.12040>
- [V] Pei et al. 2023, BioT5. <https://arxiv.org/abs/2310.07276>
- [V] Pei et al. 2024, BioT5+. <https://arxiv.org/abs/2402.17810>
- [V] Zhuo et al. 2024, ProtLLM. <https://arxiv.org/abs/2403.07920>
- [V] Lv et al. 2024, ProLLaMA. <https://arxiv.org/abs/2402.16445>
- [V] Zhou X. et al. 2025, Evolla. <https://doi.org/10.1101/2025.01.05.630192>
- [V] Chen X. et al. 2025, Protein as a Second Language for LLMs. <https://arxiv.org/abs/2510.11188>

Diffusion:

- [V] Alamdari et al. 2023, EvoDiff. <https://doi.org/10.1101/2023.09.11.556673>
- [V] Wang X. et al. 2024, DPLM. <https://arxiv.org/abs/2402.18567>
- [V] Wang X. et al. 2024, DPLM-2. <https://arxiv.org/abs/2410.13782>
- [V] Meshchaninov et al. 2024, DiMA. <https://arxiv.org/abs/2403.03726>
- [V] Gruver et al. 2023, Protein Design with Guided Discrete Diffusion (NOS). <https://arxiv.org/abs/2305.20009>

Quantization, interpretability, verifiability, regulation:

- [V] Peng S. et al. 2023, Exploring Post-Training Quantization of Protein Language Models. <https://arxiv.org/abs/2310.19624>
- [V] Çelik & Xie 2025, Efficient inference, training, and fine-tuning of protein language models, iScience. <https://doi.org/10.1016/j.isci.2025.113495>
- [S] TurboESM, 3-bit KV cache quantization for protein language models. <https://arxiv.org/abs/2603.26110>
- [V] Vig et al. 2020, BERTology Meets Biology. <https://arxiv.org/abs/2006.15222>
- [V] Zhang Z. et al. 2024, Protein language models learn evolutionary statistics of interacting sequence motifs, PNAS. <https://doi.org/10.1073/pnas.2406285121>
- [V] Simon & Zou 2024, InterPLM. <https://arxiv.org/abs/2412.12101>
- [V] Gujral et al. 2025, Sparse autoencoders uncover biologically interpretable features, PNAS. <https://doi.org/10.1073/pnas.2506316122>
- [V] Adams et al. 2025, From Mechanistic Interpretability to Mechanistic Biology. <https://doi.org/10.1101/2025.02.06.636901>
- [V] Frolov, Shih, Patro, Miers 2026, Icefish: Practical zk-SNARKs for Verifiable Genomics (USENIX Security 2026). <https://eprint.iacr.org/2026/463>
- [V] South et al. 2024, Verifiable evaluations of machine learning models using zkSNARKs. <https://arxiv.org/abs/2402.02675>
- [V] Peng Z. et al. 2025, A Survey of Zero-Knowledge Proof Based Verifiable Machine Learning. <https://arxiv.org/abs/2502.18535>
- [V] Sharma et al. 2025, zkFL-Health. <https://arxiv.org/abs/2512.21048>
- [V] Richards et al. 2015, ACMG/AMP standards and guidelines for the interpretation of sequence variants. <https://doi.org/10.1038/gim.2015.30>
- [V] Pejaver et al. 2022, Calibration of computational tools for missense variant pathogenicity classification, AJHG. <https://doi.org/10.1016/j.ajhg.2022.10.013>
- [V] Bergquist et al. 2025, Calibration of additional computational tools expands ClinGen recommendation options, Genetics in Medicine. <https://doi.org/10.1016/j.gim.2025.101402>
- [V] Roy et al. 2018, Standards and Guidelines for Validating NGS Bioinformatics Pipelines (AMP/CAP), J. Mol. Diagn. <https://doi.org/10.1016/j.jmoldx.2017.11.003>
- [V] FDA, Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marketing Submission Recommendations (draft, January 2025). <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/artificial-intelligence-enabled-device-software-functions-lifecycle-management-and-marketing>
- [S] FDA, Marketing Submissions for a Predetermined Change Control Plan for AI-Enabled Device Software Functions (final, December 2024).
- [V] EU AI Act Article 12, record-keeping. <https://artificialintelligenceact.eu/article/12/>

Data licences:

- [V] UniProt licence and disclaimer (CC BY 4.0). <https://www.uniprot.org/help/license>
- [V] RCSB PDB usage policy (CC0 1.0). <https://www.rcsb.org/pages/usage-policy>
- [V] GenBank overview and disclaimer. <https://www.ncbi.nlm.nih.gov/genbank/>
- [V] PMC Open Access Subset and PMC Article Datasets (licence groups, bulk-retrieval restriction). <https://pmc.ncbi.nlm.nih.gov/tools/openftlist/>, <https://pmc.ncbi.nlm.nih.gov/tools/textmining/>
