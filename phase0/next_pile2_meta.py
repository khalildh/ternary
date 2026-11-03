"""data/next-pile2's meta.json and README.md (phase0/next_pile2.py build)."""

import json

import numpy as np

from . import mix_data as M
from .next_pile import TOK
from .next_pile2_src import OUT, SOURCES, text_path


def done_info(name, split):
    p = text_path(name, split).with_name(text_path(name, split).name + ".done")
    return json.loads(p.read_text().strip().splitlines()[-1]) if p.exists() else None


def write_meta(a, ents, labels, lab, order, st, n_train, trained, n_valid, v_trained, longs, have, want, removed,
               rinfo, bst, seconds):
    srcs, s, e = order
    ln = (e - s).astype(np.int64)
    el = lab[srcs.astype(np.int64)]                   # each document's label index
    src = {}
    for li, label in enumerate(labels):
        ks = [k for k, x in enumerate(ents) if x.label == label]
        m = el == li
        tok = int(sum(st[k]["tokens"] for k in ks))
        name = label.split(":")[-1]
        cfg = SOURCES.get(label, {})
        d = dict(group=cfg.get("group", "replay"), kind=cfg.get("kind", "replay"), train_tokens=tok,
                 trained_tokens=int(sum(st[k]["trained"] for k in ks)), train_docs=int(sum(st[k]["docs"] for k in ks)),
                 share=round(tok / n_train, 4), injected_docs=int(sum(st[k]["injected_docs"] for k in ks)),
                 back_tokens=int(sum(st[k]["back"] for k in ks)),
                 tokens_in_docs_ge_8k=int(ln[m & (ln >= 8192)].sum()),
                 tokens_in_docs_ge_32k=int(ln[m & (ln >= 32768)].sum()),
                 median_doc=int(np.median(ln[m])) if m.any() else 0)
        if label in SOURCES:
            d.update(planned_tokens=want[label], fresh_tokens_available=have[label], removed=removed.get(label),
                     note=cfg["note"], license=cfg.get("license", "generated (this repository)"),
                     text=done_info(label, "train"), valid_text=done_info(label, "valid"))
        else:
            d.update(note=f"next-pile's {name} documents (replay; their masks recomputed by next-pile's rule)")
        src[label] = d
    groups = {}
    for v in src.values():
        g = groups.setdefault(v["group"], dict(train_tokens=0, share=0.0))
        g["train_tokens"] += v["train_tokens"]
        g["share"] = round(g["share"] + v["share"], 4)
    long_tok = dict(ge_8k=int(ln[ln >= 8192].sum()), ge_32k=int(ln[ln >= 32768].sum()))
    meta = dict(
        source="next-pile2", encoder="tern", dtype="uint32", vocab_size=M.vocab_size(TOK),
        tokenizer="data/next/tokenizer.json (3^11 = 177147 tokens)",
        special_tokens={t["content"]: t["id"] for t in json.loads(TOK.read_text())["added_tokens"]},
        train_tokens=n_train, train_trained=trained, valid_tokens=n_valid, valid_trained=v_trained, seed=a.seed,
        replay=a.replay, max_repeat=a.max_repeat, inject_rate=a.inject, train_docs=int(len(ln)),
        long_docs=int(len(longs)), long_doc_tokens=int(longs[:, 1].sum()) if len(longs) else 0,
        long_tokens=long_tok, long_shares={k: round(v / n_train, 4) for k, v in long_tok.items()},
        groups=groups, sources=src, replay_info=rinfo, docsrc="train.docsrc.bin: uint32 per train document, its "
        "source (a line of docsrc.txt; replay:<next-pile source> for the replay)",
        valid_files={n: f"valid_{n}.bin" for n in SOURCES},
        valid_backspace=dict(back=bst[0]["back"] if bst else 0, note="the fresh FineWeb-Edu held-out documents, "
                             "each with 1-3 injected errors"),
        seconds=round(seconds),
        rebuild=["uv run --with pyarrow python -m phase0.next_pile2 fetch",
                 "uv run --with pyarrow python -m phase0.next_pile2 text --workers 2",
                 "uv run python -m phase0.next_pile2 tokenize --workers 2", "uv run python -m phase0.next_pile2 seen",
                 "uv run python -m phase0.next_pile2 followers",
                 f"uv run python -m phase0.next_pile2 build --tokens {a.tokens} --replay {a.replay} --seed {a.seed}"])
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    rows = "\n".join(f"| {n} | {v['group']} | {v['train_tokens'] / 1e6:.1f}M | {100 * v['share']:.2f} % | "
                     f"{v.get('planned_tokens', 0) / 1e6:.1f}M | {v['tokens_in_docs_ge_8k'] / 1e6:.1f}M | "
                     f"{v['tokens_in_docs_ge_32k'] / 1e6:.1f}M |" for n, v in src.items())
    (OUT / "README.md").write_text(f"""# data/next-pile2: the corpus of the pretrain after next6

{n_train / 1e6:.0f}M train tokens ({trained / 1e6:.0f}M trained targets), {n_valid / 1e6:.2f}M mixed valid tokens; uint32 ids of
the 3^11 tokenizer. Built by phase0/next_pile2.py (docs/web_data.md "next-pile2"); next-pile's layout, plus
train.docsrc.bin / docsrc.txt (each train document's source). Tokens in documents of >= 8k: {100 * long_tok['ge_8k'] / n_train:.1f} %,
>= 32k: {100 * long_tok['ge_32k'] / n_train:.1f} %.

| source | group | train tokens | share | planned | in docs >= 8k | in docs >= 32k |
|---|---|---:|---:|---:|---:|---:|
{rows}

Rebuild:

```sh
{chr(10).join(meta['rebuild'])}
```
""")
    print(json.dumps(dict(train=n_train, valid=n_valid, groups=groups, long_shares=meta["long_shares"]), indent=1))
