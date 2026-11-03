"""data/next-pile2's tokenize, followers, seen and build stages (phase0/next_pile2.py)."""

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import mix_data as M
from .next_pile import BACK_ID, TOK
from .next_pile2_src import OUT, SOURCES, text_path, tok_path
from .pile_v5 import wait_memory

PREV = OUT.parent / "next-pile"
W = np.random.default_rng(12345).integers(1, 2 ** 63, size=1 << 22, dtype=np.uint64) | np.uint64(1)


def tokenize(a):
    M.PIECE_BYTES = a.piece_mb << 20
    (OUT / "tok").mkdir(parents=True, exist_ok=True)
    (OUT / "tok" / "meta.json").write_text(json.dumps(dict(dtype="uint32")))
    only = set(a.only.split(",")) if a.only else None
    for name in SOURCES:
        if only and name not in only:
            continue
        for split in ("train", "valid"):
            src, out = text_path(name, split), tok_path(name, split)
            if not Path(f"{text_path(name, 'train')}.done").exists():
                print(f"  {name}: no text yet (the text stage)", flush=True)
                break
            stamp = Path(f"{out}.src")
            sig = f"{src} {src.stat().st_size} {int(src.stat().st_mtime)}"
            if out.exists() and stamp.exists() and stamp.read_text() == sig and not a.force:
                continue
            wait_memory()
            t0 = time.time()
            ids = M.tokenize(TOK, src, out, a.workers)
            stamp.write_text(sig)
            print(f"  {split}.{name}: {len(ids) / 1e6:.1f}M tokens from {src.stat().st_size / 1e6:.0f} MB in "
                  f"{time.time() - t0:.0f}s", flush=True)


def followers(a):
    """next-pile's tok/followers.npz (the same tokenizer; counted on its text sources' train tokens)."""
    (OUT / "tok").mkdir(parents=True, exist_ok=True)
    shutil.copy(PREV / "tok" / "followers.npz", OUT / "tok" / "followers.npz")


def load(path):
    return np.memmap(path, dtype=np.uint32, mode="r") if Path(path).stat().st_size else np.zeros(0, np.uint32)


def deinject(d):
    """A document without its <|back|> corrections: every <|back|> (9) and the token before it removed."""
    b = np.flatnonzero(d == BACK_ID)
    if not len(b):
        return d
    keep = np.ones(len(d), bool)
    keep[b] = False
    keep[b[b > 0] - 1] = False
    return d[keep]


def doc_hashes(arr, starts, ends, strip_back=False, chunk=1 << 24):
    """A 64-bit hash of each document arr[s:e] (its token ids, the separator included, and its length): sum of
    id * W[position], mod 2^64, xor length. strip_back: of the document without its <|back|> corrections."""
    out = np.zeros(len(starts), np.uint64)
    i = 0
    while i < len(starts):
        j = i + 1
        while j < len(starts) and ends[j] - starts[i] <= chunk:
            j += 1
        docs = [np.asarray(arr[s:e]) for s, e in zip(starts[i:j], ends[i:j])]
        if strip_back:
            docs = [deinject(d) for d in docs]
        ln = np.array([len(d) for d in docs], np.int64)
        ids = np.concatenate(docs).astype(np.uint64)
        first = np.concatenate([[0], np.cumsum(ln)[:-1]])
        pos = (np.arange(len(ids)) - np.repeat(first, ln)) % len(W)
        with np.errstate(over="ignore"):
            out[i:j] = np.add.reduceat(ids * W[pos], first) ^ (ln.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        i = j
    return out


def seen(a):
    """tok/seen.npz: next-pile's train documents (start, end, hash without the injected corrections, source index
    into `names` by matching its token files, -1 unknown) and the hashes of its valid documents."""
    (OUT / "tok").mkdir(parents=True, exist_ok=True)
    out = OUT / "tok" / "seen.npz"
    if out.exists() and not a.force:
        return
    wait_memory()
    t0 = time.time()
    meta = json.loads((PREV / "meta.json").read_text())
    names = list(meta["sources"])
    key = {}
    for k, n in enumerate(names):
        arr = load(PREV / "tok" / f"train.{n}.bin")
        for h in doc_hashes(arr, *M.doc_bounds(arr)).tolist():
            key.setdefault(h, k)
    tr = load(PREV / "train.bin")
    s, e = M.doc_bounds(tr)
    h = doc_hashes(tr, s, e, strip_back=True)
    src = np.array([key.get(x, -1) for x in h.tolist()], np.int16)
    vh = [doc_hashes(v, *M.doc_bounds(v)) for v in (load(p) for p in sorted(PREV.glob("valid*.bin"))
                                                    if not p.name.endswith(".mask.bin")) if len(v)]
    np.savez(out, starts=s, ends=e, hashes=h, sources=src, names=np.array(names), valid=np.unique(np.concatenate(vh)))
    known = (src >= 0).mean()
    print(f"seen: {len(s)} next-pile train documents ({100 * known:.2f} % matched to a source), "
          f"{sum(len(v) for v in vh)} valid documents, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- build: the fresh documents and the replay

GENERATED_PREV = {"selfcorrect", "search", "passkey", "mqar", "bookqa", "cot"}     # next-pile's generated sources


def member(sorted_ref, x):
    if not len(sorted_ref) or not len(x):
        return np.zeros(len(x), bool)
    i = np.searchsorted(sorted_ref, x)
    i[i == len(sorted_ref)] = 0
    return sorted_ref[i] == x


class Entry:
    """Documents of one token file for one source: label, array, kind, inject, starts / ends (the fresh ones)."""

    def __init__(self, label, arr, kind, inject, s, e):
        self.label, self.arr, self.kind, self.inject, self.s, self.e = label, arr, kind, inject, s, e


def fresh(name, split, prev_sorted, taken, removed):
    """The entries of a source's fresh documents: its own token file and (train) next-pile's leftovers of the same
    source; a document seen in next-pile (train or valid) or already taken in this build is dropped (counted in
    removed[name])."""
    sc = SOURCES[name]
    files = [tok_path(name, split)]
    if split == "train" and sc.get("prev"):
        files.append(PREV / "tok" / f"train.{sc['prev']}.bin")
    out, r = [], removed.setdefault(name, dict(next_pile=0, duplicate=0, next_pile_tokens=0, duplicate_tokens=0))
    for k, f in enumerate(files):
        arr = load(f)
        s, e = M.doc_bounds(arr)
        h = doc_hashes(arr, s, e)
        old = member(prev_sorted, h)
        dup = np.zeros(len(h), bool)
        for i, x in enumerate(h.tolist()):
            if not old[i]:
                if x in taken:
                    dup[i] = True
                else:
                    taken.add(x)
        if k == 0 or split == "valid":
            r["next_pile"] += int(old.sum())
            r["next_pile_tokens"] += int((e - s)[old].sum())
        r["duplicate"] += int(dup.sum())
        r["duplicate_tokens"] += int((e - s)[dup].sum())
        keep = ~old & ~dup
        out.append(Entry(name, arr, sc["kind"], sc["inject"], s[keep], e[keep]))
    return out


def pick(entries, n_tokens, rng):
    """Whole documents of the entries (together, in a seeded shuffle) holding about n_tokens, at most once each:
    the entries with their picked starts / ends."""
    tag = np.concatenate([np.full(len(x.s), k, np.int32) for k, x in enumerate(entries)])
    s = np.concatenate([x.s for x in entries])
    e = np.concatenate([x.e for x in entries])
    p = rng.permutation(len(s))
    c = np.cumsum((e - s)[p])
    keep = p[:int(np.searchsorted(c, n_tokens)) + 1] if len(c) and c[-1] > n_tokens else p
    out = []
    for k, x in enumerate(entries):
        sel = np.sort(keep[tag[keep] == k])
        sel = sel[rng.permutation(len(sel))]
        out.append(Entry(x.label, x.arr, x.kind, x.inject, s[sel], e[sel]))
    return out


def replay(n_tokens, rng, max_passes=4):
    """next-pile train documents (each once, its generated sources and unmatched documents left out, and texts that
    next-pile already holds max_passes - 1 times: the cap of passes across next6 and this run) holding about
    n_tokens, as entries replay:<source>; and the passes statistic of every next-pile document."""
    z = np.load(OUT / "tok" / "seen.npz")
    names = [str(x) for x in z["names"]]
    s, e, h, src = z["starts"], z["ends"], z["hashes"], z["sources"]
    uh, first, counts = np.unique(h, return_index=True, return_counts=True)
    ok = (src[first] >= 0) & ~np.isin(src[first], [names.index(n) for n in GENERATED_PREV if n in names])
    over = ok & (counts >= max_passes)
    cand = first[ok & ~over]
    p = cand[rng.permutation(len(cand))]
    c = np.cumsum(e[p] - s[p])
    take = p[:int(np.searchsorted(c, n_tokens)) + 1]
    tr = load(PREV / "train.bin")
    ents = []
    for k, n in enumerate(names):
        sel = take[src[take] == k]
        if len(sel):
            ents.append(Entry(f"replay:{n}", tr, "chat", False, s[sel], e[sel]))
    picked = np.zeros(len(uh), np.int64)
    picked[np.searchsorted(uh, h[take])] = 1
    passes = counts + picked
    info = dict(max_passes_cap=max_passes, left_out_at_cap=int(over.sum()),
                max_passes_replayed=int(passes[picked == 1].max()) if picked.any() else 0, unmatched_docs=int((src[first] < 0).sum()), generated_docs_left_out=int(((src[first] >= 0) & ~ok).sum()),
                max_passes=int(passes.max()), max_passes_next_pile=int(counts.max()),
                docs_by_passes={int(k): int(v) for k, v in zip(*np.unique(passes, return_counts=True))},
                replay_docs=int(len(take)), next_pile_unique_docs=int(len(uh)),
                replay_tokens_by_source={n: int((e[take] - s[take])[src[take] == k].sum()) for k, n in enumerate(names)
                                         if (src[take] == k).any()})
    # passes by next-pile source: the most a document of it is seen across next6 and this run
    info["max_passes_by_source"] = {n: int(passes[src[first] == k].max()) for k, n in enumerate(names)
                                    if (src[first] == k).any()}
    return ents, info


# ---------------------------------------------------------------- build

def write(stem, entries, order, rng=None, inj=None, rate=0.0, long_min=None):
    from .next_pile import write_docs_masks
    return write_docs_masks(stem, [x.arr for x in entries], [x.kind for x in entries], order,
                            inject=[inj if x.inject else None for x in entries] if inj else None, rate=rate, rng=rng,
                            long_min=long_min)


def build(a):
    from .next_pile import Injector
    from .web_data import count
    (OUT / "READY").unlink(missing_ok=True)
    wait_memory()
    t0 = time.time()
    total, rng = count(a.tokens), np.random.default_rng(a.seed)
    z = np.load(OUT / "tok" / "seen.npz")
    prev_sorted = np.unique(np.concatenate([z["hashes"], z["valid"]]))
    taken, removed = set(), {}
    valid = {n: fresh(n, "valid", prev_sorted, taken, removed) for n in SOURCES}
    train = {n: fresh(n, "train", prev_sorted, taken, removed) for n in SOURCES}
    have = {n: int(sum((x.e - x.s).sum() for x in train[n])) for n in SOURCES}
    n_fresh = total * (1 - a.replay)
    scale = n_fresh / sum(s["tokens"] for s in SOURCES.values())
    want = {n: int(s["tokens"] * scale) for n, s in SOURCES.items()}
    short = {n: want[n] - have[n] for n in SOURCES if have[n] * a.max_repeat < want[n]}
    if short:                                       # FineWeb-Edu takes what a source lacks
        print(f"warning: short of fresh tokens (M): { {n: round(v / 1e6, 1) for n, v in short.items()} }")
        want["fineweb-edu"] += sum(short.values())
        for n in short:
            want[n] = have[n]
    ents = []
    for n in SOURCES:
        ents += pick(train[n], want[n], rng)
    rep, rinfo = replay(total * a.replay, rng)
    ents += rep
    labels = sorted({x.label for x in ents}, key=lambda l: (l.startswith("replay:"), l))
    order = M.interleave([(x.s, x.e) for x in ents], rng)
    fl = np.load(OUT / "tok" / "followers.npz")
    n_train, trained, st, longs = write(OUT / "train", ents, order, np.random.default_rng(a.seed + 2),
                                        Injector(fl, np.random.default_rng(a.seed + 1)), a.inject, long_min=4096)
    np.save(OUT / "long_docs.npy", longs)
    lab = np.array([labels.index(x.label) for x in ents], np.uint32)
    lab[order[0].astype(np.int64)].tofile(OUT / "train.docsrc.bin")
    (OUT / "docsrc.txt").write_text("\n".join(labels) + "\n")
    print(f"train: {n_train / 1e6:.1f}M tokens ({trained / 1e6:.1f}M trained), {time.time() - t0:.0f}s", flush=True)
    # valid: the mixed set (fresh valid documents in the shares, next-pile's valid.bin for the replay share), each
    # source's held-out documents, and valid_backspace (FineWeb-Edu's with errors)
    nv = count(a.valid_tokens)
    vents = []
    for n in SOURCES:
        vents += pick(valid[n], int(nv * (1 - a.replay) * want[n] / n_fresh), rng)
    pv = load(PREV / "valid.bin")
    vents += pick([Entry("replay", pv, "chat", False, *M.doc_bounds(pv))], int(nv * a.replay), rng)
    n_valid, v_trained, _, _ = write(OUT / "valid", vents, M.interleave([(x.s, x.e) for x in vents], rng))
    for n in SOURCES:
        es = valid[n]
        write(OUT / f"valid_{n}", es, M.interleave([(x.s, x.e) for x in es], rng))
    fw = valid["fineweb-edu"]
    _, _, bst, _ = write(OUT / "valid_backspace", fw, M.interleave([(x.s, x.e) for x in fw], rng),
                         np.random.default_rng(a.seed + 4), Injector(fl, np.random.default_rng(a.seed + 3)), 1.0)
    (OUT / "tokenizer.json").write_bytes(TOK.read_bytes())
    from .next_pile2_meta import write_meta
    write_meta(a, ents, labels, lab, order, st, n_train, trained, n_valid, v_trained, longs, have, want, removed, rinfo, bst,
               time.time() - t0)
    (OUT / "READY").write_text(f"{n_train}\n")
