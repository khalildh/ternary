#!/bin/sh
# Time bench.tern compiled from each git REF (default: main and the working tree) against bench.c under
# clang -O0, -O2 -ftrapv and -O2; checks every version prints the same results. Prints best and median of
# RUNS (default 5) per benchmark. Usage: scripts/research_codegen/run.sh [REF ...]   (REF "." = working tree)
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
runs=${RUNS:-5}
out=$(mktemp -d)
trap 'for w in "$out"/wt-*; do [ -d "$w" ] && git -C "$root" worktree remove --force "$w"; done; rm -rf "$out"' EXIT
[ $# -eq 0 ] && set -- main .
i=0
for ref in "$@"; do
    i=$((i + 1))
    if [ "$ref" = . ]; then src=$root; else
        src="$out/wt-$i"; git -C "$root" worktree add --quiet --detach "$src" "$ref"; fi
    # compiler.py: the same assembly as ternc (tests/test_tc.py), without building ternc per ref
    (cd "$src" && TERN_COMPILER=python uv run --quiet python -m tern.compiler "$here/bench.tern" -o "$out/tern-$i")
    echo "tern-$i $ref" >> "$out/names"
done
for f in O0 "O2 -ftrapv" O2; do
    tag=$(echo "c-$f" | tr -d ' -' ); clang -$f "$here/bench.c" -o "$out/$tag"; echo "$tag clang -$f" >> "$out/names"
done
ref=""
while read -r bin label; do
    for k in $(seq "$runs"); do
        "$out/$bin" > "$out/run"
        res=$(head -3 "$out/run")
        [ -z "$ref" ] && ref=$res
        [ "$res" = "$ref" ] || { echo "$label: results differ"; exit 1; }
        tail -1 "$out/run" >> "$out/$bin.times"
    done
    printf '%-28s' "$label"
    for col in 2 4 6; do
        sort -n -k$col "$out/$bin.times" | awk -v c=$col -v n="$runs" '{v[NR]=$c} END {printf "  %s %5d best %5d median", $(c-1), v[1], v[int((n+1)/2)]}'
    done
    echo
done < "$out/names"
