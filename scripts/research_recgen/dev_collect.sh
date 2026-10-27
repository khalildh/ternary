#!/bin/sh
# The development traces' activations: every kept next6 checkpoint on the 1024 fixed B windows (one at a time).
cd "$(dirname "$0")" || exit 1
for s in 31744 39680 47616 79360 158720 190464 198400 238080 269824 293632 309504 317440 317449; do
    sh run.sh scripts/research_recgen/collect.py --step "$s" --subset dev || exit 1
done
