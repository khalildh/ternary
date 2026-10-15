#!/bin/sh
# The measurements of docs/wire_stark.md: export the example nets with tern, prove + verify each,
# then synthetic M x K BitLinear layers. One JSON line per net. Threads: WIRE_STARK_THREADS
# (default 1 here, for stable numbers on a shared machine). `./bench.sh small` skips 512 x 512.
set -e
cd "$(dirname "$0")"
export WIRE_STARK_THREADS="${WIRE_STARK_THREADS:-1}"
cargo build --release --quiet --offline
OUT=target/nets
mkdir -p "$OUT"
for n in sel cmp table max8 gcd; do
    (cd .. && uv run python -m tern examples/wire/stark_export.tern "$n" "wire_stark/$OUT/$n.wnet" >/dev/null)
done
./target/release/wire_stark bench "$OUT/sel.wnet" "$OUT/cmp.wnet" "$OUT/table.wnet" "$OUT/max8.wnet" "$OUT/gcd.wnet"
SIZES="64 128 256"
[ "$1" = small ] || SIZES="$SIZES 512"
for s in $SIZES; do
    ./target/release/wire_stark bitlinear "$s" "$s"
done
