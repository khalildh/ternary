"""Inspect an integer hybrid checkpoint during training, against an earlier one: the first half of the "inspect during
training, adjust rates" loop (docs/integer_hybrid.md "Checkpoint inspection"; the second half, the trainer's per-layer
lr multipliers lr_layers= ..., is applied by hand on a resume).

    uv run python scripts/inspect_ckpt.py RUN/step_NNNNN [--prev RUN/step_MMMMM] [--out DIR] [--data DIR]

writes DIR/step_NNNNN.md and DIR/step_NNNNN.json (DIR default RUN/inspect):

- per-source validation loss: the trainer's own `eval` (examples/hybrid_int_train.tern eval STATE valid=FILE,...:
  the first --eval-tokens of each valid_<source>.bin, with its loss mask) in one process per checkpoint, batch 1 of the
  run's window (the same windows and numbers as batch B: every window is independent);
- fact / skill probes (capitals, facts, German / Spanish, arithmetic, code; a fixed core plus a rotating part chosen
  by the step) through the lens's CPU spec path (lens/inspector.py trace, lens/dla.py): the target token's log-prob
  and rank, its two-level score s_v and the direct logit attribution of s_v per layer (attention, FFN, heads);
- numerics (lens/numerics.py): clipped entries, the worst headroom per site, quantization error, softmax underflow;
- the change of each vs --prev and a short summary with flagged suggestions (never applied).

Python, not tern: the lens (the two-level model's spec forward with its tape, DLA, numerics) and the tokenizer are
Python (tern/intref_hybrid.py, lens/); the evals run the compiled tern trainer (built into BUILD/inspect_ckpt/ when
its sources change), on the GPU (TERN_DEVICE=gpu, --device cpu to stay off it). A --prev checkpoint's numbers are
taken from its own report in DIR when it has one with the same eval tokens and probes (no second eval)."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ternary.paths import BUILD, DATA  # noqa: E402

PROG = ROOT / "examples" / "hybrid_int_train.tern"
SOURCES = ["hybrid_int_train", "hybrid_int_model", "hybrid_int_kernels", "hybrid_model", "int_params", "trit_update"]

# (id, category, prompt, completion): the target is the first token of completion after the prompt's tokens.
# Categories: fact (knowledge the late layers recall), lang (German / Spanish), arith, code, skill.
CORE = [
    ("cap_france", "fact", "The capital of France is", " Paris"),
    ("cap_germany", "fact", "The capital of Germany is", " Berlin"),
    ("cap_japan", "fact", "The capital of Japan is", " Tokyo"),
    ("water", "fact", "Water is made of hydrogen and", " oxygen"),
    ("de_sky", "lang", "Der Himmel ist", " blau"),
    ("es_dog", "lang", "El perro es un", " animal"),
    ("add", "arith", "2 + 2 = ", "4"),
    ("code_add", "code", "def add(a, b):\n    return a", " +"),
]
POOL = [
    ("cap_italy", "fact", "The capital of Italy is", " Rome"),
    ("cap_spain", "fact", "The capital of Spain is", " Madrid"),
    ("cap_russia", "fact", "The capital of Russia is", " Moscow"),
    ("cap_china", "fact", "The capital of China is", " Beijing"),
    ("cap_egypt", "fact", "The capital of Egypt is", " Cairo"),
    ("cap_uk", "fact", "The capital of the United Kingdom is", " London"),
    ("cap_portugal", "fact", "The capital of Portugal is", " Lisbon"),
    ("cap_greece", "fact", "The capital of Greece is", " Athens"),
    ("cap_austria", "fact", "The capital of Austria is", " Vienna"),
    ("hamlet", "fact", "Hamlet was written by William", " Shakespeare"),
    ("relativity", "fact", "The theory of relativity was developed by Albert", " Einstein"),
    ("planet", "fact", "The largest planet in the solar system is", " Jupiter"),
    ("sunrise", "fact", "The sun rises in the", " east"),
    ("week", "fact", "A week has seven", " days"),
    ("river", "fact", "The longest river in Africa is the", " Nile"),
    ("mountain", "fact", "The highest mountain in the world is Mount", " Everest"),
    ("de_water", "lang", "Ich trinke ein Glas", " Wasser"),
    ("de_numbers", "lang", "eins, zwei,", " drei"),
    ("de_country", "lang", "Berlin ist die Hauptstadt von", " Deutschland"),
    ("es_water", "lang", "Quiero un vaso de", " agua"),
    ("es_numbers", "lang", "uno, dos,", " tres"),
    ("es_country", "lang", "Madrid es la capital de", " España"),
    ("count", "skill", "one, two, three, four,", " five"),
    ("opposite", "skill", "The opposite of hot is", " cold"),
    ("days", "skill", "Monday, Tuesday,", " Wednesday"),
    ("add2", "arith", "3 + 4 = ", "7"),
    ("mul", "arith", "6 * 7 = ", "4"),
    ("seq", "arith", "2, 4, 6, 8, ", "1"),
    ("code_import", "code", "import numpy as", " np"),
    ("code_range", "code", "for i in", " range"),
    ("code_self", "code", "class A:\n    def __init__(", "self"),
    ("code_print", "code", "print(\"hello", " world"),
]
N_ROT = 6
NUMERICS_TEXT = ("The capital of France is Paris. Der Himmel ist blau, und das Wasser ist kalt. El perro es un animal. "
                 "def add(a, b):\n    return a + b\n2 + 2 = 4, 3 + 4 = 7.")


def step_of(path):
    m = re.search(r"(\d+)$", str(Path(path).name))
    return int(m.group(1)) if m else 0


def probes_for(step, n_rot=N_ROT):
    """The core probes and n_rot of the pool, rotating with the step (cur and prev of a report share them)."""
    k = (step // 997) % len(POOL)
    return CORE + [POOL[(k + i) % len(POOL)] for i in range(min(n_rot, len(POOL)))]


# ---------------------------------------------------------------- the trainer's eval (compiled tern, GPU)

def trainer_exe(rebuild=False):
    """The compiled trainer, built into BUILD/inspect_ckpt/ when its sources changed (a hash of them)."""
    h = hashlib.sha256()
    for s in SOURCES:
        h.update((ROOT / "examples" / f"{s}.tern").read_bytes())
    d = BUILD / "inspect_ckpt"
    exe, stamp = d / "hybrid_int_train", d / "hybrid_int_train.hash"
    if rebuild or not exe.exists() or not stamp.exists() or stamp.read_text() != h.hexdigest():
        d.mkdir(parents=True, exist_ok=True)
        from tern.compiler import build
        t0 = time.time()
        build(PROG.read_text(), exe, PROG)
        stamp.write_text(h.hexdigest())
        print(f"built {exe} ({time.time() - t0:.0f}s)", file=sys.stderr)
    return exe


def sources(data):
    """[(name, valid file)] of a data dir: its valid_<source>.bin files, or (a dir of per-source dirs, as
    data/next-pile-vs/) each subdir's valid.bin, symlinks resolved (os.path.realpath: the size of the target, as
    stat -L; the trainer gets the real file)."""
    data = Path(data)
    out = []
    for p in sorted(data.glob("valid_*.bin")):
        if not p.name.endswith(".mask.bin"):
            out.append((p.name[len("valid_"):-len(".bin")], os.path.realpath(p)))
    if not out:
        for d in sorted(q for q in data.iterdir() if q.is_dir()):
            if (d / "valid.bin").exists():
                out.append((d.name, os.path.realpath(d / "valid.bin")))
    return out


def run_eval(exe, ckpt, srcs, eval_tokens, device="gpu", timeout=900):
    """{source: {"loss": nats per trained target, "targets": n}} of the trainer's eval on each source."""
    T = int(np.load(cfg_path(ckpt))[7])
    files = [f for _, f in srcs]
    cmd = ["perl", "-e", f"alarm {timeout}; exec @ARGV", str(exe), "eval", str(ckpt), f"valid={','.join(files)}",
           f"eval_tokens={eval_tokens}", "batch=1", f"seq={T}"]
    env = dict(os.environ, TERN_DEVICE=device)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"eval failed ({r.returncode}): {r.stderr[-2000:]}")
    by_file = {}
    for ln in r.stdout.splitlines():
        p = ln.split()
        if len(p) >= 4 and p[0] == "eval":
            n = int(p[5]) if len(p) >= 8 and p[4] == "masked" else (eval_tokens // T) * T
            by_file[p[2]] = {"loss": float(p[3]), "targets": n}
    out = {name: by_file[f] for name, f in srcs if f in by_file}
    missing = [name for name, f in srcs if f not in by_file]
    if missing:
        raise RuntimeError(f"eval: no line for {missing}: {r.stdout[-2000:]}")
    return out, time.time() - t0


def cfg_path(ckpt):
    ckpt = Path(ckpt)
    return ckpt / "cfg.npy" if (ckpt / "cfg.npy").exists() else ckpt.parent / "cfg.npy"


# ---------------------------------------------------------------- the lens (CPU spec path)

def tokenizer_of(ckpt):
    from ternary import tokens as TK
    ckpt = Path(ckpt)
    for p in (ckpt / "tokenizer.json", ckpt.parent / "tokenizer.json"):
        if p.exists():
            return TK.Tokenizer(p)
    raise FileNotFoundError(f"no tokenizer.json in {ckpt} or its run")


def encode_probe(tok, prompt, completion):
    """(ids after BOS, target id) or None when the completion's first token is not a token boundary after the prompt."""
    from ternary import tokens as TK
    p, f = tok.encode(prompt), tok.encode(prompt + completion)
    if f[:len(p)] != p or len(f) == len(p):
        return None
    return [TK.BOS] + p, f[len(p)]


def score_probes(backend, tok, probes):
    """{id: the target's log p, rank, score s_v, DLA per layer (attn, ffn, heads)} of every probe."""
    from lens import dla as DLA
    from lens import inspector as I
    out = {}
    for pid, cat, prompt, comp in probes:
        enc = encode_probe(tok, prompt, comp)
        if enc is None:
            out[pid] = {"cat": cat, "skipped": "the completion does not start at a token boundary"}
            continue
        ids, tgt = enc
        tr = I.trace(backend, ids)
        d = DLA.dla(backend, tr, len(tr.ids) - 1, tgt, tok.pieces)     # (the context's end: the trace keeps it)
        NL = tr.n_layers
        attn, ffn, heads = [0.0] * NL, [0.0] * NL, [[] for _ in range(NL)]
        emb = 0.0
        for p in d["parts"]:
            if p["kind"] == "attn":
                attn[p["layer"]] = p["value"]
            elif p["kind"] == "ffn":
                ffn[p["layer"]] = p["value"]
            elif p["kind"] == "head":
                heads[p["layer"]].append(p["value"])
            elif p["kind"] == "embed":
                emb = p["value"]
        out[pid] = {"cat": cat, "prompt": prompt, "target": d["target"]["piece"], "target_id": int(tgt),
                    "logp": d["target"]["logit"], "rank": d["target"]["rank"], "score": d["actual"],
                    "top": [t["piece"] for t in d["top"][:3]], "embed": emb, "attn": attn, "ffn": ffn,
                    "heads": heads}
    return out


def numerics_of(backend, tok, text=NUMERICS_TEXT):
    """The summary of lens/numerics.py on a short mixed text, and per layer the worst headroom and clipped count."""
    from lens import inspector as I
    from lens import numerics as NU
    from ternary import tokens as TK
    ids = [TK.BOS] + tok.encode(text)
    n = NU.of_trace(I.trace(backend, ids), backend)
    per = {}
    for s in n["sites"]:
        key = f"{s['name']}" if s["layer"] is None else f"L{s['layer']}.{s['name']}"
        per[key] = {"headroom": float(min(s["headroom_bits"])), "clipped": int(sum(s["clipped"])),
                    "limit_bits": s["limit_bits"]}
    q = {}
    for s in n["quant"]:
        key = f"{s['name']}" if s["layer"] is None else f"L{s['layer']}.{s['name']}"
        q[key] = float(max(s["rel_err"]))
    return {"T": n["T"], "summary": n["summary"], "sites": per, "quant_rel_err": q}


def lens_part(ckpt, probes):
    from chat.engine import HybridRefBackend
    tok = tokenizer_of(ckpt)
    b = HybridRefBackend(ckpt)
    t0 = time.time()
    pr = score_probes(b, tok, probes)
    nu = numerics_of(b, tok)
    return pr, nu, time.time() - t0


# ---------------------------------------------------------------- comparison, summary, suggestions

def logged_val(ckpt):
    """The run's own val line at the checkpoint's step (RUN/log.txt), or None."""
    log = Path(ckpt).parent / "log.txt"
    s = step_of(ckpt)
    if not log.exists():
        return None
    for ln in log.read_text().splitlines():
        p = ln.split()
        if len(p) >= 4 and p[0] == "val" and p[1] == str(s):
            return float(p[3])
    return None


def lr_mult_of(ckpt):
    p = Path(ckpt).parent / "lr_mult.txt"
    return p.read_text().strip() if p.exists() else ""


def compare(cur, prev):
    """The changes cur - prev of evals, probes and numerics."""
    out = {"evals": {}, "probes": {}, "layers": {}, "numerics": {}}
    for s, v in cur["evals"].items():
        if s in prev.get("evals", {}):
            out["evals"][s] = v["loss"] - prev["evals"][s]["loss"]
    NL = None
    for pid, v in cur["probes"].items():
        w = prev.get("probes", {}).get(pid)
        if "skipped" in v or not w or "skipped" in w:
            continue
        NL = len(v["attn"])
        out["probes"][pid] = {"cat": v["cat"], "logp": v["logp"] - w["logp"], "rank": v["rank"] - w["rank"],
                              "score": v["score"] - w["score"],
                              "attn": [a - b for a, b in zip(v["attn"], w["attn"])],
                              "ffn": [a - b for a, b in zip(v["ffn"], w["ffn"])],
                              "heads": [[a - b for a, b in zip(x, y)] for x, y in zip(v["heads"], w["heads"])],
                              "embed": v["embed"] - w["embed"]}
    # per category: the mean change of each layer's attention / FFN contribution
    for cat in sorted({p["cat"] for p in out["probes"].values()}):
        ps = [p for p in out["probes"].values() if p["cat"] == cat]
        out["layers"][cat] = {"n": len(ps), "score": float(np.mean([p["score"] for p in ps])),
                              "logp": float(np.mean([p["logp"] for p in ps])),
                              "attn": np.mean([p["attn"] for p in ps], 0).tolist(),
                              "ffn": np.mean([p["ffn"] for p in ps], 0).tolist(),
                              "heads": np.mean([p["heads"] for p in ps], 0).tolist()}
    cn, pn = cur.get("numerics"), prev.get("numerics")
    if cn and pn:
        out["numerics"] = {
            "total_clipped": cn["summary"]["total_clipped"] - pn["summary"]["total_clipped"],
            "worst_headroom_bits": cn["summary"]["worst_headroom_bits"] - pn["summary"]["worst_headroom_bits"],
            "sites": {k: cn["sites"][k]["headroom"] - pn["sites"][k]["headroom"] for k in cn["sites"] if k in pn["sites"]}}
    return out


def mean_loss(ev):
    """Target-weighted mean loss over the sources."""
    n = sum(v["targets"] for v in ev.values())
    return sum(v["loss"] * v["targets"] for v in ev.values()) / max(1, n)


def summarize(cur, prev, d, NL):
    """(lines of the summary, suggestions): what improved / regressed and by how much; flags, never applied."""
    lines, sugg = [], []
    if d["evals"]:
        ch = sorted(d["evals"].items(), key=lambda kv: kv[1])
        better = [(s, v) for s, v in ch if v < -0.01]
        worse = [(s, v) for s, v in ch if v > 0.01]
        common = [s for s in cur["evals"] if s in prev["evals"]]
        m = mean_loss({s: cur["evals"][s] for s in common}) - mean_loss({s: prev["evals"][s] for s in common})
        lines.append(f"val loss (target-weighted over {len(common)} sources): {m:+.4f} nats")
        if better:
            lines.append("improved: " + ", ".join(f"{s} {v:+.3f}" for s, v in better[:8]))
        if worse:
            lines.append("regressed: " + ", ".join(f"{s} {v:+.3f}" for s, v in worse[::-1][:8]))
        if worse and m < 0:
            sugg.append(f"{len(worse)} sources regressed while the mean improved ({', '.join(s for s, _ in worse[::-1][:4])}): "
                        "their share of the data mix, or a lower lr for the layers the probes below point at")
    for cat, v in d["layers"].items():
        lines.append(f"{cat} probes ({v['n']}): score {v['score']:+.2f}, log p {v['logp']:+.3f}")
    fact = d["layers"].get("fact")
    if fact and NL:
        late = list(range(max(0, NL - 3), NL))
        tot = fact["score"]
        per = [fact["attn"][l] + fact["ffn"][l] for l in range(NL)]
        worst = sorted(range(NL), key=lambda l: per[l])[:3]
        lines.append("fact probes, the layers whose DLA fell most: " +
                     ", ".join(f"L{l} {per[l]:+.2f} (attn {fact['attn'][l]:+.2f}, FFN {fact['ffn'][l]:+.2f})" for l in worst))
        hs = sorted(((fact["heads"][l][h], l, h) for l in range(NL) for h in range(len(fact["heads"][l]))))[:3]
        lines.append("heads: " + ", ".join(f"L{l}.{h} {v:+.2f}" for v, l, h in hs))
        late_drop = sum(min(0.0, per[l]) for l in late)
        # flagged when the last 3 layers carry a disproportionate share of the loss: at least half of it and at least
        # twice their share of the layers
        if tot < -0.5 and late_drop < 0 and late_drop / tot >= max(0.5, 2.0 * len(late) / NL):
            ls = [l for l in late if per[l] < -0.25 * abs(tot) / len(late)] or [worst[0]]
            spec = ",".join(f"{l}:0.5" for l in sorted(ls))
            lang = d["layers"].get("lang")
            why = f"fact scores fell {tot:+.2f} on average, {late_drop:+.2f} of it in layers {late[0]}..{late[-1]}"
            if lang and lang["score"] > 0:
                why += f" while the language probes rose ({lang['score']:+.2f})"
            sugg.append(f"late layers lose fact scores ({why}): consider lr_layers={spec}")
        elif tot < -0.5:
            sugg.append(f"fact scores fell {tot:+.2f} on average, spread over the layers (worst L{worst[0]}): "
                        "a lower global lr= rather than per-layer multipliers")
    if d["numerics"]:
        cn = cur["numerics"]["summary"]
        if cn["total_clipped"] > 0:
            sugg.append(f"numerics: {cn['total_clipped']} entries clipped ({cn['clipped_sites'][:4]})")
        if cn["worst_headroom_bits"] < 2:
            sugg.append(f"numerics: headroom {cn['worst_headroom_bits']:.2f} bits at {cn['worst_headroom_site']}")
        lines.append(f"numerics: worst headroom {cn['worst_headroom_bits']:.2f} bits "
                     f"({d['numerics']['worst_headroom_bits']:+.2f}) at {cn['worst_headroom_site']['name']} "
                     f"L{cn['worst_headroom_site']['layer']}, clipped {cn['total_clipped']} "
                     f"({d['numerics']['total_clipped']:+d}), softmax zeros {cn['softmax_zero_frac']:.3f}")
    if not sugg:
        sugg.append("nothing flagged")
    return lines, sugg


def fmt(v, f="+.3f"):
    return "" if v is None else format(v, f)


def write_md(rep, path):
    cur, prev, d = rep["cur"], rep.get("prev"), rep.get("delta")
    L = [f"# {rep['ckpt']}" + (f" vs {rep['prev_ckpt']}" if prev else ""), ""]
    L.append(f"step {cur['step']}" + (f" (prev {prev['step']})" if prev else "") +
             (f"; run's own val {cur['logged_val']:.4f}" if cur.get("logged_val") is not None else "") +
             (f" (prev {prev['logged_val']:.4f})" if prev and prev.get("logged_val") is not None else "") +
             (f"; lr multipliers in force: {rep['lr_mult']}" if rep.get("lr_mult") else ""))
    L += ["", "## Summary", ""] + [f"- {s}" for s in rep["summary"]]
    L += ["", "## Suggestions (flagged, not applied)", ""] + [f"- {s}" for s in rep["suggestions"]]
    if cur["evals"]:
        L += ["", f"## Validation loss per source ({rep['eval_tokens']} tokens each)", "",
              "| source | loss | prev | change |", "|---|---|---|---|"]
        for s, v in sorted(cur["evals"].items()):
            pv = prev["evals"].get(s, {}).get("loss") if prev else None
            L.append(f"| {s} | {v['loss']:.4f} | {fmt(pv, '.4f')} | {fmt(d['evals'].get(s) if d else None)} |")
    L += ["", "## Probes", "", "| probe | target | log p | change | rank | change | score s_v | change | top |",
          "|---|---|---|---|---|---|---|---|---|"]
    for pid, v in cur["probes"].items():
        if "skipped" in v:
            L.append(f"| {pid} | ({v['skipped']}) | | | | | | | |")
            continue
        dp = d["probes"].get(pid) if d else None
        L.append(f"| {pid} ({v['cat']}) | `{v['target']!r}` | {v['logp']:.2f} | {fmt(dp and dp['logp'], '+.2f')} | "
                 f"{v['rank']} | {fmt(dp and dp['rank'], '+d')} | {v['score']:.2f} | {fmt(dp and dp['score'], '+.2f')} | "
                 f"{' '.join(repr(t) for t in v['top'])} |")
    if d and d["layers"]:
        NL = len(next(iter(d["layers"].values()))["attn"])
        L += ["", "## DLA change per layer (mean over each category's probes: attention / FFN)", "",
              "| layer | " + " | ".join(d["layers"]) + " |", "|---|" + "---|" * len(d["layers"])]
        for l in range(NL):
            L.append(f"| L{l} | " + " | ".join(f"{v['attn'][l]:+.2f} / {v['ffn'][l]:+.2f}" for v in d["layers"].values()) + " |")
    n = cur.get("numerics")
    if n:
        s = n["summary"]
        L += ["", "## Numerics", "", f"worst headroom {s['worst_headroom_bits']:.2f} bits at "
              f"{s['worst_headroom_site']}, clipped {s['total_clipped']}, worst quantization {s['worst_quant_site']}, "
              f"softmax zeros {s['softmax_zero_frac']}", ""]
        low = sorted(n["sites"].items(), key=lambda kv: kv[1]["headroom"])[:8]
        L += ["| site (lowest headroom) | bits | change | clipped |", "|---|---|---|---|"]
        for k, v in low:
            ch = d["numerics"].get("sites", {}).get(k) if d and d["numerics"] else None
            L.append(f"| {k} | {v['headroom']:.2f} | {fmt(ch, '+.2f')} | {v['clipped']} |")
    L += ["", f"cost: evals {rep['cost'].get('eval_s', 0):.0f}s (GPU), lens {rep['cost'].get('lens_s', 0):.0f}s (CPU)", ""]
    Path(path).write_text("\n".join(L))


def measure(ckpt, probes, args, exe, cached):
    """evals, probes, numerics of one checkpoint (from cached, a report's block, where it has them)."""
    rec = {"step": step_of(ckpt), "logged_val": logged_val(ckpt)}
    cost = {"eval_s": 0.0, "lens_s": 0.0}
    srcs = sources(args.data) if not args.no_eval else []
    if args.only:
        srcs = [s for s in srcs if s[0] in args.only.split(",")]
    have = cached.get("evals", {}) if cached and cached.get("eval_tokens") == args.eval_tokens else {}
    need = [s for s in srcs if s[0] not in have]
    rec["evals"] = {s: have[s] for s, _ in srcs if s in have}
    if need:
        ev, dt = run_eval(exe(), ckpt, need, args.eval_tokens, args.device)
        rec["evals"].update(ev)
        cost["eval_s"] += dt
    rec["eval_tokens"] = args.eval_tokens
    cp = cached.get("probes", {}) if cached else {}
    want = [p for p in probes if p[0] not in cp]
    if args.no_probes:
        rec["probes"], rec["numerics"] = {}, None
    elif want or not (cached and cached.get("numerics")):
        pr, nu, dt = lens_part(ckpt, want)
        rec["probes"] = {p[0]: cp[p[0]] if p[0] in cp else pr[p[0]] for p in probes}
        rec["numerics"] = nu
        cost["lens_s"] += dt
    else:
        rec["probes"] = {p[0]: cp[p[0]] for p in probes}
        rec["numerics"] = cached["numerics"]
    return rec, cost


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--prev", default=None, help="an earlier checkpoint to compare with")
    ap.add_argument("--out", default=None, help="the report's directory (default RUN/inspect)")
    ap.add_argument("--data", default=str(DATA / "next-pile"),
                    help="valid_<source>.bin files (or per-source dirs with valid.bin, as data/next-pile-vs)")
    ap.add_argument("--eval-tokens", type=int, default=24576)
    ap.add_argument("--only", default="", help="comma-separated sources (default all)")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    ckpt = Path(a.ckpt).resolve()
    out = Path(a.out) if a.out else ckpt.parent / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    probes = probes_for(step_of(ckpt))
    built = []

    def exe():
        if not built:
            built.append(trainer_exe(a.rebuild))
        return built[0]

    def cached(c):
        p = out / f"{Path(c).name}.json"
        if p.exists():
            r = json.loads(p.read_text())
            if Path(r.get("ckpt", "")).resolve() == Path(c).resolve():
                return r["cur"]
        return None

    rep = {"ckpt": str(ckpt), "prev_ckpt": str(Path(a.prev).resolve()) if a.prev else None,
           "eval_tokens": a.eval_tokens, "data": a.data, "lr_mult": lr_mult_of(ckpt),
           "probes": [list(p) for p in probes]}
    t0 = time.time()
    cur, c1 = measure(ckpt, probes, a, exe, None)
    rep["cur"] = cur
    cost = dict(c1)
    if a.prev:
        prev, c2 = measure(Path(a.prev).resolve(), probes, a, exe, cached(a.prev))
        rep["prev"] = prev
        for k in cost:
            cost[k] += c2[k]
        d = compare(cur, prev)
        NL = int(np.load(cfg_path(ckpt))[2])
        rep["delta"] = d
        rep["summary"], rep["suggestions"] = summarize(cur, prev, d, NL)
    else:
        rep["summary"] = [f"{len(cur['evals'])} sources evaluated, {len(cur['probes'])} probes (no --prev: no changes)"]
        rep["suggestions"] = ["nothing flagged (no --prev)"]
    cost["total_s"] = time.time() - t0
    rep["cost"] = cost
    name = ckpt.name
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1))
    write_md(rep, out / f"{name}.md")
    print(f"wrote {out / name}.md and .json ({cost['total_s']:.0f}s)")
    for s in rep["summary"] + ["suggestions:"] + rep["suggestions"]:
        print("  " + s)


if __name__ == "__main__":
    main()
