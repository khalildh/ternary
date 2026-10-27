#!/bin/zsh
# The long-context phase's tools and inputs (docs/long_context_phase.md, step 0): the trainer, the window sampler,
# modelbench and the go / no-go criteria built from this checkout into runs/longctx/bin, the stages' window starts
# (data/next-pile/longctx_l{4,8}_starts.npy + .json summaries; ~20 s each, CPU, read-only on the pile), the W 512 per-head layout and the launch scripts copied
# into runs/ (git-ignored).
#
#   scripts/longctx/make_starts.sh          (from the checkout's root)
R=/Volumes/PRO-G40/Code/ternary
P=$R/data/next-pile
D=$R/runs/longctx
mkdir -p $D/bin
export TERN_THREADS=2
nice uv run python -m tern.compiler examples/hybrid_int_train.tern -o $D/bin/hybrid_int_train || exit 1
nice uv run python -m tern.compiler examples/long_starts.tern -o $D/bin/long_starts || exit 1
nice uv run python -m tern.compiler examples/modelbench_hybrid.tern -o $D/bin/modelbench_hybrid || exit 1
nice uv run python -m tern.compiler examples/longctx_gonogo.tern -o $D/bin/longctx_gonogo || exit 1
nice $D/bin/long_starts $P 4096 1 15872 61 long=0.55 recall=0.10 cap=gutenberg:0.25 out=$P/longctx_l4_starts.npy || exit 1
nice $D/bin/long_starts $P 8192 1 3973 62 long=0.55 recall=0.10 cap=gutenberg:0.30 recall_min=4097 \
    out=$P/longctx_l8_starts.npy || exit 1
cp scripts/longctx/window_heads_next6_W512.npy $D/
for s in longctx_4k longctx_8k longctx_after_next6; do cp scripts/longctx/$s.sh $R/runs/$s.sh; chmod +x $R/runs/$s.sh; done
cp scripts/longctx/gonogo.sh $R/runs/longctx_gonogo.sh
cp scripts/longctx/dry_run.sh $R/runs/longctx_dry_run.sh
chmod +x $R/runs/longctx_gonogo.sh $R/runs/longctx_dry_run.sh
