#!/bin/sh
# Rebuild the complete proof chain with fresh local keys, isolated inputs and two worker processes.
set -eu
hosting=0
if [ "${1:-}" = "--hosting" ]; then hosting=1; shift; fi
project=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project"
round=$(mktemp -d)
echo "Round artifacts: $round" >&2
archive=${1:-"$round/optdigits.zip"}
if [ "$#" -eq 0 ]; then
    curl -fsSL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o "$archive"
fi
export GOMAXPROCS=${GOMAXPROCS:-2}
cli="$round/score-proof"
go build -o "$cli" .
"$cli" shared prepare -data "$archive" -out "$round/inputs"
mkdir "$round/fixtures" "$round/workers"
"$cli" -mode setup -data "$archive" -keys "$round/score-keys"
"$cli" shared setup -keys "$round/merge-keys"

# Each process receives the base and exactly one binary shard, with no test set.
worker() {
    i=$1
    inputs="$round/input-$i"
    mkdir "$inputs"
    cp "$round/inputs/base.json" "$round/inputs/shard$i.bin" "$inputs/"
    "$cli" shared setup -inputs "$inputs" -slot "$i" -keys "$round/keys-$i"
    "$cli" shared worker -inputs "$inputs" -slot "$i" -keys "$round/keys-$i" -out "$round/workers/worker$i"
    cp "$round/keys-$i/Verifier.sol" "$round/fixtures/Shard$i.sol"
    cp "$round/workers/worker$i/worker.json" "$round/fixtures/worker$i.json"
}
worker 0 >"$round/worker0.log" 2>&1 &
p0=$!
worker 1 >"$round/worker1.log" 2>&1 &
p1=$!
code=0
wait "$p0" || code=1
wait "$p1" || code=1
if [ "$code" -ne 0 ]; then cat "$round/worker0.log" "$round/worker1.log" >&2; exit 1; fi
"$cli" shared merge -inputs "$round/inputs" -workers "$round/workers" -keys "$round/merge-keys" \
    -score-keys "$round/score-keys" -data "$archive" -out "$round/result"
cp "$round/merge-keys/Verifier.sol" "$round/fixtures/Merge.sol"
cp "$round/result/"*.json "$round/fixtures/"
set -- --fixtures "$round/fixtures" --score-verifier "$round/score-keys/Verifier.sol"
if [ "$hosting" = 1 ]; then
    mkdir "$round/hosting"
    "$cli" hosting setup -keys "$round/hosting-keys"
    digest=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpointSHA256"])' "$round/result/merged-score.json")
    "$cli" hosting openings -keys "$round/hosting-keys" -model "$round/result/weights.json" \
        -expect-model "$digest" -out "$round/hosting/openings.json"
    cp "$round/hosting-keys/Verifier.sol" "$round/hosting/ChunkVerifier.sol"
    set -- "$@" --hosting "$round/hosting"
fi
python3 shared_round.py "$@" > "$round/settlement.json"
cat "$round/settlement.json"
