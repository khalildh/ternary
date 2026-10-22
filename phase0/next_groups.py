"""The two-level head's groups for the 3^11 tokenizer (docs/next_pretraining.md, "Getting the groups", option 1): 243
groups x 729 tokens from the current model's context vectors, as the trainer's groups file (`head=two groups=FILE`,
docs/integer_hybrid.md "Two-level head": a .npy of V ints, each token's group, every group the same size).

  text     a prefix of data/next-small/train.bin (--tokens new tokens, the data mix's shares), decoded and tokenized
           again with the current 32k tokenizer (examples/tokenize.tern) -> data/next/groups/old.bin, new.bin
  acts     the current model (--model, default runs/pile5/step_14783) over old.bin, in chunks: the residual stream after
           the last block (`hybrid_int_train acts layer=NL-1`, the GPU forward), times the final norm's gain and
           normalized per row = the direction of the h the head reads. Each row (old position p) is the context just
           before the new token that starts where old token p ends (positions where a new token starts inside an old
           one are not used: the model never saw that boundary); per new token the sum of its rows and their count
           -> data/next/groups/ctx.npz
  cluster  per token a unit vector: the mean context direction; for tokens seen fewer than --rare times, mixed (weight
           n / rare) with the direction predicted from the mean of the old model's E rows of the token's old-tokenizer
           pieces (a ridge map from piece means to context means, fitted on the frequent tokens); then balanced
           spherical k-means into exactly 243 x 729, the 17 special tokens fixed in group 0 -> data/next/groups.npy,
           data/next/groups.json (which map this is: positions used, rounds, date), data/next/groups/report.json

    uv run python -m phase0.next_groups text
    uv run python -m phase0.next_groups acts
    uv run python -m phase0.next_groups cluster

Python, not tern: it spawns the trainer binary (examples/hybrid_int_train.tern `acts`) and reads its dumps with
sae/acts.py, decodes with HF tokenizers, and clusters 177k x 768 floats with numpy.
"""

import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np

from ternary.corpus import DATA_DIR, EOT, read_tokens
from ternary.paths import BUILD, ROOT, RUNS
from . import mix_data as M

NEXT = DATA_DIR / "next"
G = NEXT / "groups"
NEW_TOK = NEXT / "tokenizer.json"
OLD_TOK = DATA_DIR / "mix" / "tokenizer.json"
SMALL = DATA_DIR / "next-small"
NG, S = 243, 729
V = NG * S
N_SPECIAL = 17


def token_bytes_len(tok_path):
    """Bytes per token id (special tokens: their text's length, as both tokenizers split them out of the text)."""
    j = json.loads(tok_path.read_text())
    # (GPT-2's bytes_to_unicode: every byte-level character of a vocabulary string stands for one byte)
    n = 1 + max([*j["model"]["vocab"].values(), *(t["id"] for t in j["added_tokens"])])
    out = np.zeros(n, np.int64)
    for s, i in j["model"]["vocab"].items():
        out[i] = len(s)
    for t in j["added_tokens"]:
        out[t["id"]] = len(t["content"].encode())
    return out


def text(a):
    from tokenizers import Tokenizer
    G.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(read_tokens(SMALL / "train.bin"))
    n = int(M.count(a.tokens))
    ends = np.flatnonzero(ids == 0)
    cut = int(ends[np.searchsorted(ends, n)]) + 1           # whole documents
    new = ids[:cut]
    tok = Tokenizer.from_file(str(NEW_TOK))
    starts = np.concatenate([[0], np.flatnonzero(new == 0)[:-1] + 1])
    stops = np.flatnonzero(new == 0)
    txt = G / "text.txt"
    with open(txt, "w", encoding="utf-8") as f:
        B = 4096
        for k in range(0, len(starts), B):
            docs = tok.decode_batch([new[s:e].tolist() for s, e in zip(starts[k:k + B], stops[k:k + B])],
                                    skip_special_tokens=False)
            for d in docs:
                f.write(d + EOT)
    new.tofile(G / "new.bin")
    old = M.tokenize(OLD_TOK, txt, G / "old.bin", a.workers)
    lo, ln = token_bytes_len(OLD_TOK), token_bytes_len(NEW_TOK)
    bo, bn = int(lo[np.asarray(old)].sum()), int(ln[new].sum())
    print(f"text: {len(new) / 1e6:.2f}M new tokens, {len(old) / 1e6:.2f}M old tokens, {txt.stat().st_size / 1e6:.0f} MB;"
          f" stream bytes {bo} (old) {bn} (new)")
    assert bo == bn, "the two tokenizations do not cover the same text"
    txt.unlink()


def targets_of(old, new, old_len, new_len):
    """Per old position p (old, new: two tokenizations of one text, ids; *_len: bytes per id): the new token that
    starts where old token p ends, -1 if none does; and the share of new tokens placed."""
    oe = np.cumsum(old_len[old])
    ns = np.cumsum(new_len[new]) - new_len[new]
    p = np.searchsorted(oe, ns)
    ok = (p < len(oe)) & (oe[np.minimum(p, len(oe) - 1)] == ns)
    tgt = np.full(len(old), -1, np.int64)
    tgt[p[ok]] = new[ok]
    return tgt, float(ok.mean())


def targets():
    old = np.fromfile(G / "old.bin", dtype=np.uint16).astype(np.int64)
    new = np.fromfile(G / "new.bin", dtype=np.uint32).astype(np.int64)
    tgt, share = targets_of(old, new, token_bytes_len(OLD_TOK), token_bytes_len(NEW_TOK))
    return tgt, share, len(old)


def acts(a):
    from sae.acts import Dump
    exe = BUILD / "hybrid_int_train"
    if not exe.exists():
        raise SystemExit(f"no {exe}: uv run python -m tern.compiler examples/hybrid_int_train.tern -o {exe}")
    tgt, aligned, n_old = targets()
    cfg = np.load(a.model.parent / "cfg.npy")
    T, NL, D = int(cfg[7]), int(cfg[2]), int(cfg[1])
    g = np.load(a.model / "gf.npy").astype(np.float32) / 65536
    out = G / "ctx.npz"
    if out.exists() and not a.force:
        z = np.load(out)
        sums, cnt, done = z["sums"].astype(np.float32), z["count"], int(z["done"])
    else:
        sums, cnt, done = np.zeros((V, D), np.float32), np.zeros(V, np.int64), 0
    chunk = (a.chunk // T) * T
    end = min(n_old, (int(M.count(a.rows)) // T) * T) if a.rows else (n_old // T) * T
    print(f"acts: {n_old / 1e6:.2f}M old positions ({100 * aligned:.1f} % of new tokens start at an old boundary); "
          f"positions {done}..{end} in chunks of {chunk}", flush=True)
    while done < end:
        k = min(chunk, end - done)
        tmp = G / "acts_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        t0 = time.time()
        r = subprocess.run(["perl", "-e", "alarm 7200; exec @ARGV", str(exe), "acts", str(a.model), f"layer={NL - 1}",
                            f"bin={G / 'old.bin'}", f"start={done}", f"tokens={k}", f"skip={a.skip}",
                            f"batch={a.batch}", "shard_windows=64", f"out={tmp}"],
                           capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": a.device})
        if r.returncode:
            raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
        t1 = time.time()
        d = Dump(tmp)
        rows = 0
        for i in range(d.n_shards):
            off = np.load(tmp / f"off_{i:05d}.npy")
            t = tgt[off]
            m = t >= 0
            if not m.any():
                continue
            x = d.real(i, np.flatnonzero(m)) * g
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            t = t[m]
            o = np.argsort(t, kind="stable")
            t, x = t[o], x[o]
            u, first = np.unique(t, return_index=True)
            sums[u] += np.add.reduceat(x, first, axis=0)
            cnt[u] += np.diff(np.append(first, len(t)))
            rows += len(t)
        shutil.rmtree(tmp)
        done += k
        np.savez(out, sums=sums, count=cnt, done=done)
        print(f"  {done / 1e6:.2f}M / {end / 1e6:.2f}M positions: {rows} rows used, forward {t1 - t0:.0f}s "
              f"({k / max(t1 - t0, 1e-9):.0f} rows/s), {np.count_nonzero(cnt)} tokens seen", flush=True)


# ---------------------------------------------------------------- cluster

def old_pieces():
    """Per new token, its old-tokenizer pieces (the 32k BPE over the token's bytes), as a CSR (ptr, ids)."""
    def load(p):
        j = json.loads(p.read_text())
        vocab = j["model"]["vocab"]
        ranks = {}
        for r, m in enumerate(j["model"]["merges"]):
            a_, b_ = m if isinstance(m, list) else m.split(" ")
            ranks[(a_, b_)] = r
        return vocab, ranks
    ov, ranks = load(OLD_TOK)
    nj = json.loads(NEW_TOK.read_text())
    inv = {i: s for s, i in nj["model"]["vocab"].items()}
    ptr, ids = [0], []
    for t in range(V):
        s = inv.get(t)
        if t < N_SPECIAL or s is None:
            ptr.append(len(ids))
            continue
        if s in ov:
            ids.append(ov[s])
        else:
            w = list(s)
            while len(w) > 1:
                best = min(((ranks.get((w[i], w[i + 1]), 1 << 30), i) for i in range(len(w) - 1)))
                if best[0] == 1 << 30:
                    break
                i = best[1]
                w = w[:i] + [w[i] + w[i + 1]] + w[i + 2:]
            ids += [ov[x] for x in w]
        ptr.append(len(ids))
    return np.asarray(ptr), np.asarray(ids)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def balanced_assign(sc, cap):
    """Each token (row of sc, scores against the groups) to a group with exactly cap[g] tokens: every round, the
    unplaced tokens propose to their best group with room left, and each group takes its best-scoring proposers up to
    its room."""
    n, ng = sc.shape
    asg = np.full(n, -1, np.int64)
    room = cap.copy()
    pend = np.arange(n)
    while len(pend):
        s = np.where(room[None, :] > 0, sc[pend], -np.inf)
        best = s.argmax(1)
        o = np.lexsort((-s[np.arange(len(pend)), best], best))      # by group, then by score (descending)
        b = best[o]
        first = np.searchsorted(b, np.arange(ng))
        rank = np.arange(len(o)) - first[b]
        take = rank < room[b]
        asg[pend[o[take]]] = b[take]
        room -= np.bincount(b[take], minlength=ng)
        pend = pend[o[~take]]
    return asg


def balanced_kmeans(X, ng, cap, iters, rng, log):
    """Spherical k-means with exact sizes (balanced_assign). X (n, D) unit rows. Returns (assignment, history of the
    mean cosine to the group centre)."""
    n = len(X)
    assert cap.sum() == n
    C = unit(X[rng.choice(n, ng, replace=False)])
    hist = []
    for it in range(iters):
        sc = X @ C.T                                            # (n, ng)
        asg = balanced_assign(sc, cap)
        cos = float(sc[np.arange(n), asg].mean())
        hist.append(cos)
        newC = np.zeros_like(C)
        np.add.at(newC, asg, X)
        C = unit(newC)
        log(f"  k-means round {it}: mean cosine to the group centre {cos:.4f}")
        if it > 2 and abs(hist[-1] - hist[-2]) < 1e-4:
            break
    return asg, hist


def cluster(a):
    z = np.load(G / "ctx.npz")
    sums, cnt = z["sums"].astype(np.float64), z["count"]
    E = np.load(a.model / "E.npy", mmap_mode="r")
    e = np.load(a.model / "E.e.npy").astype(np.float64)
    Er = unit((np.asarray(E, np.float64) / 256) * e[:, None])       # the old head's rows (directions)
    ptr, ids = old_pieces()
    D = sums.shape[1]
    P = np.zeros((V, D))
    np.add.at(P, np.repeat(np.arange(V), np.diff(ptr)), Er[ids])
    P = unit(P)
    H = unit(sums)
    seen = cnt > 0
    # the ridge map from piece means to context directions, on the frequent tokens
    fr = (cnt >= a.rare) & (np.diff(ptr) > 0)

    def ridge(m):
        return np.linalg.solve(P[m].T @ P[m] + a.ridge * m.sum() * np.eye(D), P[m].T @ H[m])
    # the fit on held-out frequent tokens (every 10th), then on all of them
    ho = fr & (np.arange(V) % 10 == 0)
    Wh = ridge(fr & ~ho)
    fit = float((unit(P[ho] @ Wh) * H[ho]).sum(1).mean())
    base = float((P[ho] * H[ho]).sum(1).mean())
    Wm = ridge(fr)
    PH = unit(P @ Wm)
    w = np.minimum(cnt / a.rare, 1.0)[:, None]
    X = unit(w * H + (1 - w) * PH)
    nopiece = (np.diff(ptr) == 0) & ~seen
    X[nopiece] = unit(np.random.default_rng(0).standard_normal((int(nopiece.sum()), D)))
    rng = np.random.default_rng(a.seed)
    free = np.arange(N_SPECIAL, V)
    cap = np.full(NG, S)
    cap[0] -= N_SPECIAL
    log = lambda s: print(s, flush=True)  # noqa: E731
    asg, hist = balanced_kmeans(X[free].astype(np.float32), NG, cap, a.iters, rng, log)
    groups = np.zeros(V, np.int64)
    groups[free] = asg
    from tern.intref_head2 import check_groups
    check_groups(groups, V)
    np.save(NEXT / "groups.npy", groups)
    np.save(G / "vectors.npy", X.astype(np.float16))
    # a look at the groups: the most frequent tokens of a few
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(NEW_TOK))
    look = {}
    for gi in list(range(0, NG, 24)):
        mem = np.flatnonzero(groups == gi)
        top = mem[np.argsort(-cnt[mem])][:16]
        look[str(gi)] = [tok.decode([int(t)]) for t in top]
    sizes = np.bincount(groups, minlength=NG)
    freq_share = np.bincount(groups, weights=cnt, minlength=NG) / max(cnt.sum(), 1)
    rep = dict(model=str(a.model), groups=NG, size=S, rows=int(cnt.sum()), tokens_seen=int(seen.sum()),
               rare_threshold=a.rare, tokens_below_rare=int((cnt < a.rare).sum()), frequent_tokens=int(fr.sum()), ridge_heldout_cosine=round(fit, 4), pieces_raw_cosine=round(base, 4),
               kmeans_mean_cosine=[round(h, 4) for h in hist], sizes=[int(sizes.min()), int(sizes.max())],
               group_mass_share=dict(min=float(freq_share.min()), max=float(freq_share.max()),
                                     median=float(np.median(freq_share))),
               examples=look)
    (G / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    # which groups.npy this is
    info = dict(file="data/next/groups.npy", status=a.status, date=time.strftime("%Y-%m-%d %H:%M"),
                model=rep["model"], old_positions_used=int(z["done"]), context_rows=int(cnt.sum()),
                tokens_seen=int(seen.sum()), tokens_below_rare=rep["tokens_below_rare"], rare_threshold=a.rare,
                kmeans_rounds=len(hist), kmeans_mean_cosine=round(hist[-1], 4), groups=NG, size=S,
                note="refresh with more positions: phase0/next_groups.py acts --rows N (resumes ctx.npz), then cluster")
    (NEXT / "groups.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=1))
    for k, v in look.items():
        print(k, v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["text", "acts", "cluster"])
    p.add_argument("--model", type=lambda s: (ROOT / s) if not os.path.isabs(s) else s,
                   default=RUNS / "pile5" / "step_14783")
    p.add_argument("--tokens", default="12M", help="text: new tokens of data/next-small/train.bin")
    p.add_argument("--rows", default=None, help="acts: stop after this many old positions (default: all)")
    p.add_argument("--chunk", type=int, default=1 << 18, help="acts: old positions per run of the binary (its memory grows with it: ~1.8 GB at 2^18, d768)")
    p.add_argument("--skip", type=int, default=64, help="acts: positions skipped at each window's start (short context)")
    p.add_argument("--batch", type=int, default=2, help="acts: windows per GPU batch")
    p.add_argument("--device", default="auto")
    p.add_argument("--rare", type=int, default=50, help="cluster: below this many contexts, mix in the pieces")
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--status", default="final", help="cluster: recorded in data/next/groups.json (final / provisional)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    from pathlib import Path
    a.model = Path(a.model)
    dict(text=text, acts=acts, cluster=cluster)[a.stage](a)


if __name__ == "__main__":
    main()
