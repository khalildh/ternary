"""RL with verifiable rewards on bAbI (GRPO-style, examples/grpo.tern): the Python end. tern samples the replies, scores
them and trains; Python only prepares the input directory and reads the results.

    uv run python -m phase0.babi_rl prep DIR --run runs/hybrid-d384-10m-babi-names --questions 8000
    TERN_DEVICE=auto perl -e 'alarm 2700; exec @ARGV' build/grpo grpo DIR OUT minutes=40 ...
    uv run python -m phase0.babi_rl export OUT/params.npy DIR runs/tern-grpo-NAME
    uv run python -m phase0.babi_rl samples DIR OUT [--iters 0,-1]      replies of the first / last iteration as text

prep writes DIR/cfg.npy (V D NL H F KVQ B T: B rows of T tokens per training chunk), DIR/params.npy (the run's weights
as tern's flat float32 vector, triadic/hybrid_ref.py), the questions (bAbI's train split renamed with the TRAIN name
pool, tasks drawn uniformly) as DIR/q_tok.npy + q_off.npy (prompt token ids, rendered as ternary/tokens.py render does),
DIR/q_tgt.npy + q_tgt_off.npy (the bytes of "so the answer is <answer>.", whitespace and case normalized: what
phase0.babi.check_strict compares), DIR/q_facts.npy + q_facts_off.npy (the question's supporting-fact sentences,
renamed, joined by "\n": grpo.tern's step=λ reward, phase0.babi.step_score; also q_facts.json), DIR/q_task.npy, and
DIR/vocab.npy + vocab_off.npy (each token id's bytes, for tern to decode replies)."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from ternary.paths import RUNS
from ternary.corpus import DATA_DIR

from .babi import Names, check_strict, example, read_task, step_score, task_files, vocabulary

CHAT_STOPS = ("\nUser:", "\nAssistant:")


def target_bytes(answer):
    return ("so the answer is " + " ".join(answer.split()).lower() + ".").encode()


def token_bytes(tok):
    """Every token id's bytes (byte-level BPE: the GPT-2 byte <-> unicode table inverted)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    out = []
    for i in range(tok.vocab):
        piece = tok.tok.id_to_token(i)
        out.append(bytes(inv[ch] for ch in piece) if all(ch in inv for ch in piece) else piece.encode())
    return out


def save_ragged(d, name, rows):
    """rows (lists of ints) as d/name.npy (flat int64) + d/name_off.npy (len(rows) + 1 offsets)."""
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum([len(r) for r in rows])
    np.save(Path(d) / f"{name}.npy", np.array([x for r in rows for x in r], np.int64))
    np.save(Path(d) / f"{name}_off.npy", off)


def load_ragged(d, name):
    flat, off = np.load(Path(d) / f"{name}.npy"), np.load(Path(d) / f"{name}_off.npy")
    return [flat[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]


def write_questions(d, prompts, answers, tasks, facts=None):
    facts = facts or [[] for _ in prompts]
    save_ragged(d, "q_tok", prompts)
    save_ragged(d, "q_tgt", [list(target_bytes(a)) for a in answers])
    save_ragged(d, "q_facts", [list("\n".join(f).encode()) for f in facts])
    with open(Path(d) / "q_facts.json", "w") as f:
        json.dump(facts, f)
    np.save(Path(d) / "q_task.npy", np.array(tasks, np.int64))
    with open(Path(d) / "q_answers.json", "w") as f:
        json.dump(answers, f)


def write_vocab(d, tok):
    save_ragged(d, "vocab", [list(b) for b in token_bytes(tok)])


def write_model(d, run, rows, seq_len):
    """DIR/cfg.npy and DIR/params.npy of a train_memory.py run (attn + tri FFN)."""
    from triadic import hybrid_ref as H
    cfg = H.cfg_of_run(run, rows, seq_len)
    m = H.model(cfg)
    m.load_weights(str(Path(run) / "model.safetensors"))
    np.save(Path(d) / "cfg.npy", np.array([cfg[k] for k in ["V", "D", "NL", "H", "F", "KVQ", "B", "T"]], np.int64))
    np.save(Path(d) / "params.npy", H.flatten(cfg, m.parameters()))
    return cfg


def prep(d, run, n_questions, seed=0, rows=16, max_tokens=240):
    from ternary.tokens import Tokenizer, render
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(DATA_DIR / "tokenizer.json")
    seq_len = json.load(open(Path(run) / "args.json"))["seq_len"]
    cfg = write_model(d, run, rows, seq_len)
    rng, nm = random.Random(seed), Names("train", vocabulary())
    items = {t: read_task(p) for t, p in task_files("train").items()}
    prompts, answers, tasks, facts = [], [], [], []
    while len(prompts) < n_questions:
        t = rng.choice(sorted(items))
        ex = example(t, rng.choice(items[t]), rng, nm, tok, max_tokens)
        if ex is None:
            continue
        ids, _ = render(tok, [{"role": "user", "content": ex["question"]}])
        prompts.append(ids)
        answers.append(ex["answer"])
        tasks.append(t)
        facts.append(ex["facts"])
    write_questions(d, prompts, answers, tasks, facts)
    write_vocab(d, tok)
    print(f"{d}: {len(prompts)} questions (longest prompt {max(map(len, prompts))} tokens), cfg {cfg}")


def reply_text(tok, ids):
    text = tok.decode(ids)
    for s in CHAT_STOPS:
        text = text.split(s)[0]
    return text


def read_samples(out):
    """OUT/samples.txt: per reply `it q g reward stopped tok tok ...` (grpo.tern)."""
    rows = []
    for line in open(Path(out) / "samples.txt"):
        f = line.split()
        rows.append(dict(it=int(f[0]), q=int(f[1]), g=int(f[2]), reward=int(f[3]), stopped=int(f[4]),
                         ids=[int(x) for x in f[5:]]))
    return rows


def samples(d, out, iters=(0, -1), show=4):
    """The replies of some iterations as text, and tern's rewards checked against check_strict on every reply."""
    from ternary.tokens import Tokenizer
    tok = Tokenizer(DATA_DIR / "tokenizer.json")
    answers = json.load(open(Path(d) / "q_answers.json"))
    rows = read_samples(out)
    last = max(r["it"] for r in rows)
    bad = 0
    for r in rows:
        bad += int(check_strict(answers[r["q"]], reply_text(tok, r["ids"]))) != r["reward"]
    print(f"{len(rows)} replies, {bad} where tern's reward differs from check_strict")
    if (Path(out) / "steps.txt").exists():       # step=λ runs: tern's step counts against step_score
        facts = json.load(open(Path(d) / "q_facts.json"))
        steps = [tuple(map(int, ln.split())) for ln in open(Path(out) / "steps.txt")]
        sbad = sum(step_score(reply_text(tok, r["ids"]), facts[r["q"]]) != s[3:]
                   for r, s in zip(rows, steps, strict=True))
        print(f"{len(steps)} step counts, {sbad} where tern's differ from step_score")
        bad += sbad
    for it in iters:
        it = last + 1 + it if it < 0 else it
        sel = [r for r in rows if r["it"] == it]
        print(f"--- iteration {it}: mean reward {np.mean([r['reward'] for r in sel]):.3f}")
        seen = set()
        for r in sel:
            if r["q"] in seen or len(seen) >= show:
                continue
            seen.add(r["q"])
            print(f"  q{r['q']} answer {answers[r['q']]!r}")
            for x in [x for x in sel if x["q"] == r["q"]][:3]:
                print(f"    [{x['reward']}] {reply_text(tok, x['ids']).strip()}")
    return bad


def export(params, d, out, run=None):
    """tern's parameters as a train_memory.py run directory (model.safetensors + args.json) for phase0.babi eval."""
    from triadic import hybrid_ref as H
    import mlx.core  # noqa: F401
    cfg = H.load_cfg(d)
    m = H.with_params(cfg, np.load(params))
    Path(out).mkdir(parents=True, exist_ok=True)
    m.save_weights(str(Path(out) / "model.safetensors"))
    meta = json.load(open(Path(d) / "source.json")) if (Path(d) / "source.json").exists() else {}
    args = json.load(open(Path(run or meta["run"]) / "args.json"))
    args.update(save=str(Path(out).resolve()), tern_grpo=dict(params=str(Path(params).resolve()), dir=str(Path(d).resolve())))
    with open(Path(out) / "args.json", "w") as f:
        json.dump(args, f, indent=1)
    print(f"saved {out}/model.safetensors and args.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prep", "export", "samples"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--run", default=str(RUNS / "hybrid-d384-10m-babi-names"))
    ap.add_argument("--questions", type=int, default=8000)
    ap.add_argument("--rows", type=int, default=16, help="prep: rows per training chunk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", default="0,-1")
    a = ap.parse_args()
    if a.mode == "prep":
        prep(a.args[0], a.run, a.questions, a.seed, a.rows)
        with open(Path(a.args[0]) / "source.json", "w") as f:
            json.dump({"run": str(Path(a.run).resolve())}, f)
    elif a.mode == "export":
        export(*a.args)
    else:
        samples(a.args[0], a.args[1], [int(x) for x in a.iters.split(",")])


if __name__ == "__main__":
    main()
