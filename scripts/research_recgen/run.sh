#!/bin/sh
# Run a command CPU-only, at low priority, with 2 threads (the machine is shared with a GPU training run).
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH="$PWD"
exec nice -n 15 uv run python "$@"
