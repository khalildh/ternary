#!/bin/bash
# The PLM test of docs/plm.md on a CPU (x86-64 or ARM64 Linux, or a Mac with TERN_DEVICE=cpu): the integer hybrid
# trainer at d64 / 2 layers on the repo's docs as bytes, next-token only vs mixed=2 block diffusion vs dmode=plm
# (beta 1 and 2, the sampler's cell order and the token-id order), equal steps and clean tokens. ~1 h on 4 cores.
#   scripts/research_plm/run.sh
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/docbytes runs build
# the byte corpus of scripts/research_diffusion/masked_diffusion.py (ids 0..95, 95 / 5 split) as uint16 token files
uv run python -c "
import importlib.util
s = importlib.util.spec_from_file_location('md', 'scripts/research_diffusion/masked_diffusion.py')
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
tr, va = m.corpus()
tr.astype('<u2').tofile('data/docbytes/train.bin'); va.astype('<u2').tofile('data/docbytes/valid.bin')"
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
B=./build/hybrid_int_train
M="data=data/docbytes vocab=161 dim=64 layers=2 heads=2 ffn_dk=12 seq=256 eval_tokens=65536 seed=1"
P="mixed=1 dmode=plm dlen=256 dblock=16 naux=64 aux0=96"    # ids 96..159 the auxiliaries, 160 the mask one
T=2621440
export TERN_DEVICE=cpu TERN_THREADS=1
$B train runs/plm_ar  $M batch=4 tokens=$T > runs/plm_ar.log 2>&1 &
$B train runs/plm_bd3 $M batch=4 tokens=$T mixed=2 dlen=256 dblock=16 mask_id=160 > runs/plm_bd3.log 2>&1 &
# (batch 8: the PLM step decodes the first 4 windows, the AR steps' 1024 clean tokens, as 2048 doubled rows)
$B train runs/plm_b1  $M batch=8 tokens=$((2*T)) $P > runs/plm_b1.log 2>&1 &
$B train runs/plm_b2  $M batch=8 tokens=$((2*T)) $P pbeta=2 > runs/plm_b2.log 2>&1 &
wait
$B train runs/plm_id  $M batch=8 tokens=$((2*T)) $P porder=id > runs/plm_id.log 2>&1
grep -H "^val" runs/plm_{ar,bd3,b1,b2,id}.log | grep " 2560 "
