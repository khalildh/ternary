"""The run grid of the factored-head study (docs/byte_level.md, "Factored output heads at large vocabularies") as a
Makefile per vocabulary, in priority order, so the vocabularies can run on separate machines:

    python -m bytelevel.factored_grid --V 6561 --root runs/tt > runs/tt/Makefile.6561
    make -f runs/tt/Makefile.6561 -j4 -k

<root>/v<V> must hold the tokenized corpus (factored_head tokenize; check it against
bytelevel/results/factored/corpus.json). `make ... collect` copies each run's result.json (a few kB) to
bytelevel/results/factored/v<V>/<run>.json and writes thr.json (factored_head thr on the saved flat model).
"""

import argparse, sys

# name, arguments, dependencies (ctx: the context vectors; tied1: the saved flat model of seed 1). Priority order:
# the flat baseline, the two-level head with context-vector groups, the scorer on a flat model, mixed at 1/16; then
# the rest. Names end in _s<seed>; a run is compared with the flat run of the same seed (tied_s<seed>).
RUNS = [
    ("full_s0", "--head full --seed 0 --save", ""),
    ("tied_s0", "--head tied --seed 0", ""),
    ("tied_s1", "--head tied --seed 1 --save", ""),
    ("two-ctx_s0", "--head two --assign ctx --seed 0", "ctx"),
    ("scorer-ctx_s1", "--head scorer --assign ctx --flat_from {d}/tied_s1 --bytes 4e6 --seed 1", "ctx tied1"),
    ("mix16-ctx_s0", "--head two --assign ctx --mix 0.0625 --seed 0", "ctx"),
    ("two-ctx_s1", "--head two --assign ctx --seed 1", "ctx"),
    ("mix4-ctx_s0", "--head two --assign ctx --mix 0.25 --seed 0", "ctx"),
    ("mix64-ctx_s0", "--head two --assign ctx --mix 0.015625 --seed 0", "ctx"),
    ("mix16decay-ctx_s0", "--head two --assign ctx --mix 0.0625 --mix_decay 0.25 --seed 0", "ctx"),
    ("two-id_s0", "--head two --assign id --seed 0", ""),
    ("two-freqbal_s0", "--head two --assign freqbal --seed 0", ""),
    ("two-brown_s0", "--head two --assign brown --seed 0", ""),
    ("two-ctx-regroup_s0", "--head two --assign ctx --regroup_at 0.5 --seed 0", "ctx"),
    ("tree-ctx_s0", "--head tree --assign ctx --seed 0", "ctx"),
    ("tree-id_s0", "--head tree --assign id --seed 0", ""),
    ("two-id-Gtied_s0", "--head two --assign id --G tied --seed 0", ""),
    ("two-ctx-Gtied_s0", "--head two --assign ctx --G tied --seed 0", "ctx"),
    ("two-id-Guntied_s0", "--head two --assign id --G untied --seed 0", ""),
    ("two-ctx-Guntied_s0", "--head two --assign ctx --G untied --seed 0", "ctx"),
    ("two-id_s1", "--head two --assign id --seed 1", ""),
    ("tree9-ctx_s0", "--head tree9 --assign ctx --seed 0", "ctx"),
]


def makefile(V, root, repo="."):
    d = f"{root}/v{V}"
    py = f'cd {repo} && XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python -m bytelevel.factored_head'
    res = lambda n: f"{d}/{n}/result.json"
    out = [f"all: {' '.join(res(n) for n, _, _ in RUNS)}", ".SECONDARY:", ""]
    deps = {"ctx": f"{d}/ctx.npy", "tied1": res("tied_s1")}
    for n, args, dep in RUNS:
        out += [f"{res(n)}: {' '.join(deps[k] for k in dep.split())}",
                f"\t{py} train --tok {d} {args.format(d=d)} --out {d}/{n} > {d}/{n}.log 2>&1", ""]
    out += [f"{d}/ctx.npy: {res('full_s0')}", f"\t{py} ctxvec --tok {d} --run {d}/full_s0 > {d}/ctxvec.log 2>&1", ""]
    dst = f"{repo}/bytelevel/results/factored/v{V}"
    out += ["collect:", f"\tmkdir -p {dst}",
            f"\tfor f in {d}/*/result.json; do n=$$(basename $$(dirname $$f)); cp $$f {dst}/$$n.json; done",
            f"\t[ -f {d}/tied_s1/params.pkl ] && {py} thr --tok {d} --run {d}/tied_s1 > {dst}/thr.json || true", ""]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--V", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    sys.stdout.write(makefile(a.V, a.root, a.repo))
