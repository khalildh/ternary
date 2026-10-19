#!/bin/sh
# Q1: wire net repair (docs/wire.md "Recovering compiled programs") by the project's trit update, accumulator
# F = 0 (whole levels, the published `u` rows) vs F = 5. Compiled once (x86-64 or arm64), then each row is seconds.
# usage: sh scripts/research_q1/wire_grid.sh > wire_grid.log
set -e
B=build/recover_bench
[ -x $B ] || uv run python -m tern.compiler examples/wire/recover_bench.tern -o $B
run() { echo "## $*"; perl -e 'alarm 1200; exec @ARGV' ./$B "$@"; }
# the published rows (4 trials, 4 programs, 150 steps), then F = 5
run u-s150 4 ge sel minmax max4
run u-f5-s150 4 ge sel minmax max4
run u-gn-s150 4 ge sel minmax max4
run u-gn-f5-s150 4 ge sel minmax max4
# all 8 programs, 8 trials (64 per damage row), 300 steps
for m in u u-f5 u-gn u-gn-f5; do run $m-s300 8; done
# the gain and the decay (F = 5 flips far less; is its gain too small?)
for e in 4096 65536; do for f in 0 5; do run u-f$f-e$e-s300 8; done; done
for g in 64 4096; do for f in 0 5; do run u-f$f-g$g-s300 8; done; done
