#!/bin/sh
# The block-sparse prefill's speed on the GPU (docs/latent_sparse_attention.md "Block-sparse prefill"): the prompt's
# prefill time, dense (attn=fast) vs sattn=W,N, at several prompt lengths, 3 runs each.
#
#   scripts/research_lsa/time_prefill.sh CKPT IDS.npy [W,N ...]
#
# IDS.npy: int64 token ids of one long document (at least the longest length below), e.g. from a text file:
#   uv run python -c "import numpy as np, sys; from tokenizers import Tokenizer as T; \
#     np.save(sys.argv[3], np.array(T.from_file(sys.argv[1]).encode(open(sys.argv[2]).read()).ids, np.int64))" \
#     RUN/tokenizer.json book.txt ids.npy
# Lengths: LENS (default "1024 2048 4096 8000"). A shell script, not tern: it times other processes (tern has no
# process builtin).
set -e
CK=$1
IDS=$2
shift 2
CFGS=${*:-"256,4"}
LENS=${LENS:-"1024 2048 4096 8000"}
cd "$(dirname "$0")/../.."
mkdir -p build
uv run python -m tern.compiler examples/hybrid_int_gen.tern -o build/hybrid_int_gen
for n in $LENS; do
    uv run python -c "import numpy as np, sys; a = np.load(sys.argv[1]); assert len(a) >= $n, len(a); \
np.save(sys.argv[2], a[:$n])" "$IDS" build/time_prefill_ids.npy
    for cfg in dense $CFGS; do
        opt=""
        [ "$cfg" = dense ] || opt="sattn=$cfg"
        for r in 1 2 3; do
            ms=$(perl -e 'alarm 600; exec @ARGV' ./build/hybrid_int_gen "$CK" idsfile=build/time_prefill_ids.npy \
                 tmax=$((n + 8)) n=1 temp=0 topk=0 stream=1 $opt | awk '$1 == "prefill" { print $3 }')
            echo "positions $n  $cfg  run $r  prefill ${ms} ms"
        done
    done
done
