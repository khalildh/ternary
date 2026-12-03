"""The in-weights calculator (examples/wire/calc_net.tern, docs/tfs_tools.md) grafted onto Ternary-Bonsai-1.7B.

The compiled net runs beside the host exactly as in tfs/merge.py: it reads only the token stream (its own residual
stream, its own heads through the integer softmax) and touches only the logits,

    logits = base + B (Rc @ code + nb M (1 - fire))        B = 2^24, Rc every token's code, M -1 on reserved tokens

so the host's layers are untouched: here the host is Bonsai in float32 MLX (scripts/research_bonsai/bonsai.py's
forward, checked against transformers), and the net is the same integer program as for the integer hybrid.

Tokens: Bonsai's 151,669, then the calculator's 19 (ids 151669 .. 151687: <|calc|>, the four operators, <|calc_eq|>,
its own digits, <|calc_done|>, <|calc_err|>, <|calc_minus|>). The answer is written in Qwen's own digit tokens
(ids 15 .. 24, one token per digit) and "-" (id 12), so it reads as text (calc_net.tern's base-digits mode).

The host learns to call by LoRA SFT (rank-r adapters on every matrix, plus the 19 new embedding rows; the base frozen):

    user:      What is 123 + 45?
    assistant: <|calc|>123<|calc_add|>45<|calc_eq|> [168<|calc_done|>] 123 + 45 = 168.        [..]: forced, mask 0

Python, not tern: MLX training of the host, and tfs/'s numpy runner of the net.

    uv run python scripts/research_bonsai/graft_calc.py export          # the net for Bonsai's vocabulary
    uv run python scripts/research_bonsai/graft_calc.py check [--sessions 16]
    uv run python scripts/research_bonsai/graft_calc.py train [--steps 400] [--batch 8] [--rank 16]
    uv run python scripts/research_bonsai/graft_calc.py eval STATE [--n 60] [--no-tools]
    uv run python scripts/research_bonsai/graft_calc.py base [--n 60]    # Bonsai alone, plain chat
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bonsai  # noqa: E402
from ternary.paths import RUNS  # noqa: E402

sys.path.insert(0, str(bonsai.ROOT))
from tfs import calc as C  # noqa: E402
from tfs import circuit as CI  # noqa: E402

V0 = 151669                       # Bonsai's vocabulary (config vocab_size; the tokenizer's ids 0 .. 151668)
V = V0 + C.S                      # with the calculator's block
DIGITS = list(range(15, 25))      # Qwen's "0" .. "9"
MINUS = 12                        # Qwen's "-"
NET_DIR = RUNS / "bonsai" / "calc_net"
OUT = RUNS / "bonsai" / "calc_lora"
B_READ = 1 << 24
LAY = C.Layout(V0, DIGITS, MINUS)
SYM = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


def export():
    print(C.export(NET_DIR, LAY, V))


def load_net():
    return CI.Circuit(NET_DIR, C.features(LAY), V)


# ---- the net against its spec in Bonsai's ids ----

def check(sessions=16, seed=0):
    """Random sessions (tfs/calc.py: well-formed and malformed calls among base tokens), every position: the net's
    forced token equals the spec's or the net is exactly silent; every head read exact (tests/test_tfs_tools.check)."""
    net = load_net()
    rng = np.random.default_rng(seed)
    fired = silent = 0
    base = list(range(100, 151000, 997)) + DIGITS + [MINUS, 220, 488, 30]
    for _ in range(sessions):
        toks = C.session(LAY, rng, n_calls=int(rng.integers(4, 12)), vocab=base)
        want = C.forced(LAY, toks)
        f = net.forward(toks)
        for p, w in enumerate(want):
            code, fire = f["code"][p], int(f["fire"][p])
            if w is None:
                assert fire == 0 and not code.any(), f"position {p}: the net is not silent"
                silent += 1
            else:
                assert fire == 1 and net.decode_code(code) == w, f"position {p}: {net.decode_code(code)} != {w}"
                fired += 1
        for h in net.heads:
            assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    print(f"{sessions} sessions: {fired} forced positions equal the spec's, {silent} silent, every head read exact")


# ---- dialogues in Qwen's chat format ----

class Chat:
    def __init__(self):
        self.tok = bonsai.tokenizer()
        self.im_s, self.im_e = self.tok.token_to_id("<|im_start|>"), self.tok.token_to_id("<|im_end|>")

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def user(self, text):
        return [self.im_s, *self.enc("user\n" + text), self.im_e, *self.enc("\n"), self.im_s,
                *self.enc("assistant\n<think>\n\n</think>\n\n")]

    def decode(self, ids):
        names = {LAY.lo + i: n for i, n in enumerate(LAY.tokens())}
        out, buf = [], []
        for t in ids:
            if t in names:
                if buf:
                    out.append(self.tok.decode(buf))
                    buf = []
                out.append(names[t])
            else:
                buf.append(t)
        if buf:
            out.append(self.tok.decode(buf))
        return "".join(out)


QUESTIONS = ["What is {a} {s} {b}?", "Compute {a} {s} {b}.", "{a} {s} {b} = ?", "Please calculate {a} {s} {b}.",
             "What's {a} {s} {b}?", "Can you work out {a} {s} {b}?"]
CHAT = [("Hi!", "Hello! How can I help you today?"), ("What is the capital of France?", "The capital of France is Paris."),
        ("Thanks!", "You're welcome!"), ("Name a primary color.", "Red is a primary color."),
        ("What day comes after Monday?", "Tuesday comes after Monday.")]


def problem(rng, nd=8):
    op = ["add", "sub", "mul", "div"][int(rng.integers(4))]
    a = C.operand(rng, int(rng.integers(1, nd + 1)))
    b = C.operand(rng, int(rng.integers(1, nd + 1)))
    if op == "div":
        b = max(b % 10000, 1)
        if rng.random() < 0.8:
            a = b * int(rng.integers(0, 10 ** int(rng.integers(1, 5))))
    return a, op, b


def turn(ch, rng, a, op, b):
    """(user ids, reply ids, reply mask): the call (trained), the net's response (forced: mask 0), the restatement."""
    q = QUESTIONS[int(rng.integers(len(QUESTIONS)))].format(a=a, s=SYM[op], b=b)
    opt = {v: k for k, v in LAY.ops.items()}[op]
    call = [LAY.CALC, *LAY.number(a), opt, *LAY.number(b), LAY.EQ]
    resp = C.respond(LAY, [0, *call], len(call))
    if resp == [LAY.ERR]:
        tail = ch.enc(f" {a} {SYM[op]} {b} is not a whole number, so I can't give an exact answer.")
    else:
        r = OPS_PY[op](a, b)
        tail = ch.enc(f" {a} {SYM[op]} {b} = {r}.")
    reply = call + resp + tail + [ch.im_e]
    mask = [1] * len(call) + [0] * len(resp) + [1] * len(tail) + [1]
    return ch.user(q), reply, mask


OPS_PY = C.OPS


def session(ch, rng, nd=8):
    ids, mask = [], []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.8:
            u, r, m = turn(ch, rng, *problem(rng, nd))
        else:
            q, a = CHAT[int(rng.integers(len(CHAT)))]
            u, r = ch.user(q), ch.enc(a) + [ch.im_e]
            m = [1] * len(r)
        nl = ch.enc("\n")
        ids += u + r + nl
        mask += [0] * len(u) + m + [0] * len(nl)
    return ids, mask


# ---- the host with LoRA adapters and the new token rows ----

LIN = [("self_attn", n) for n in bonsai.LIN_ATTN] + [("mlp", n) for n in bonsai.LIN_FFN]


def init_params(W, cfg, rank, seed=0):
    rng = np.random.default_rng(seed)
    lora = []
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        d = {}
        for blk, n in LIN:
            out_f, in_f = W[p + blk + "." + n + ".weight"].shape
            d[n] = {"A": mx.array(rng.normal(0, 1 / math.sqrt(in_f), (rank, in_f)).astype(np.float32)),
                    "B": mx.zeros((out_f, rank))}
        lora.append(d)
    # the new rows: random old rows with their entries shuffled (tfs/merge.py's choice for grown vocabularies)
    E = np.asarray(W["model.embed_tokens.weight"].astype(mx.float32))
    rows = E[rng.integers(0, V0, C.S)]
    for r in rows:
        rng.shuffle(r)
    return {"lora": lora, "E_new": mx.array(rows)}


class Host:
    def __init__(self, rank=16, alpha=32):
        self.cfg = bonsai.load_config()
        self.W = bonsai.load_weights()
        self.Q = bonsai.prepare(self.W, bonsai.VARIANTS["float"], self.cfg)
        self.scale = alpha / rank
        self.tabs = bonsai.yarn_tables(4096, self.cfg)

    def embed(self, E_new, ids):
        base = self.Q["E"][mx.minimum(ids, V0 - 1)].astype(mx.float32)
        new = E_new[mx.clip(ids - V0, 0, C.S - 1)]
        return mx.where((ids >= V0)[..., None], new, base)

    def block(self, l, x, lp, cos, sin):
        cfg, Q, s = self.cfg, self.Q, self.scale
        D, H, KV = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        dh, eps = cfg["head_dim"], cfg["rms_norm_eps"]
        B, T, _ = x.shape
        p = f"model.layers.{l}."

        def lin(h, n):
            y = h @ Q[p + n].astype(mx.float32).T
            if lp is not None:
                y = y + s * ((h @ lp[n]["A"].T) @ lp[n]["B"].T)
            return y
        h = mx.fast.rms_norm(x, Q[p + "ln1"], eps)
        q = mx.fast.rms_norm(lin(h, "q_proj").reshape(B, T, H, dh), Q[p + "qn"], eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(lin(h, "k_proj").reshape(B, T, KV, dh), Q[p + "kn"], eps).transpose(0, 2, 1, 3)
        v = lin(h, "v_proj").reshape(B, T, KV, dh).transpose(0, 2, 1, 3)
        q, k = bonsai.rope(q, cos, sin), bonsai.rope(k, cos, sin)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(dh), mask="causal")
        x = x + lin(o.transpose(0, 2, 1, 3).reshape(B, T, H * dh), "o_proj")
        h = mx.fast.rms_norm(x, Q[p + "ln2"], eps)
        g = lin(h, "gate_proj")
        return x + lin(mx.sigmoid(g) * g * lin(h, "up_proj"), "down_proj")

    def hidden(self, params, ids, train=False):
        T = ids.shape[1]
        cos, sin = self.tabs[0][:T], self.tabs[1][:T]
        x = self.embed(params["E_new"], ids)
        for l in range(self.cfg["num_hidden_layers"]):
            lp = params["lora"][l] if params["lora"] is not None else None
            if train:
                x = mx.checkpoint(lambda x_, lp_, l=l: self.block(l, x_, lp_, cos, sin))(x, lp)
            else:
                x = self.block(l, x, lp, cos, sin)
                mx.eval(x)
        return mx.fast.rms_norm(x, self.Q["lnf"], self.cfg["rms_norm_eps"])

    def logits(self, params, h):
        """h (N, D) -> (N, V): the base head (fp16 rows, chunked) and the new rows."""
        E = self.Q["E"]
        parts = [h @ E[i: i + bonsai.VCHUNK].astype(mx.float32).T for i in range(0, V0, bonsai.VCHUNK)]
        return mx.concatenate(parts + [h @ params["E_new"].T], axis=-1)


def batch(ch, rng, n, nd=8, max_len=320):
    seqs = []
    while len(seqs) < n:
        ids, mask = session(ch, rng, nd)
        if len(ids) <= max_len:
            seqs.append((ids, mask))
    L = max(len(s) for s, _ in seqs)
    X = np.zeros((n, L), np.int32)
    M = np.zeros((n, L), np.float32)
    for i, (s, m) in enumerate(seqs):
        X[i, : len(s)] = s
        M[i, : len(m)] = m
    return X, M


def train(steps=400, bs=8, rank=16, lr=2e-4, seed=0, every=50):
    bonsai.smol.setup_memory(12.0, 1.0)
    host = Host(rank)
    params = init_params(host.W, host.cfg, rank, seed)
    ch = Chat()
    rng = np.random.default_rng(seed + 1)
    opt = optim.Adam(learning_rate=lr)
    OUT.mkdir(parents=True, exist_ok=True)

    def loss_fn(prm, X, M):
        h = host.hidden(prm, X[:, :-1], train=True)
        Bn, T, D = h.shape
        m = M[:, 1:].reshape(-1)
        rows = mx.array(np.nonzero(np.asarray(m))[0].astype(np.int32))
        hh = h.reshape(-1, D)[rows]
        tgt = X[:, 1:].reshape(-1)[rows]
        lg = host.logits(prm, hh)
        ce = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
        return mx.mean(ce)

    vg = mx.value_and_grad(loss_fn)
    log = []
    t0 = time.time()
    for step in range(1, steps + 1):
        X, M = batch(ch, rng, bs)
        loss, g = vg(params, mx.array(X), mx.array(M))
        params = opt.apply_gradients(g, params)
        mx.eval(params, loss)
        log.append(float(loss.item()))
        if step % 10 == 0:
            print(f"step {step}  loss {np.mean(log[-10:]):.4f}  {time.time() - t0:.0f}s  "
                  f"peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)
        if step % every == 0 or step == steps:
            save(params, OUT / f"step_{step:05d}.safetensors", rank)
    (OUT / "train_log.json").write_text(json.dumps({"steps": steps, "batch": bs, "rank": rank, "lr": lr, "loss": log}))


def save(params, path, rank):
    flat = {"E_new": params["E_new"]}
    for l, d in enumerate(params["lora"]):
        for n, ab in d.items():
            flat[f"{l}.{n}.A"], flat[f"{l}.{n}.B"] = ab["A"], ab["B"]
    mx.save_safetensors(str(path), flat, metadata={"rank": str(rank)})


def load_state(path, nl):
    w = mx.load(str(path))
    lora = [{n: {"A": w[f"{l}.{n}.A"], "B": w[f"{l}.{n}.B"]} for _, n in LIN} for l in range(nl)]
    return {"lora": lora, "E_new": w["E_new"]}


# ---- generation with the net beside the host ----

def generate(host, params, net, prompt, max_new=128, use_tools=True, stop=None):
    """Greedy reply. With tools: the merged readout every step (forced where the net fires, the reserved tokens
    B nb lower where it is silent). Returns (reply ids, forced flags)."""
    Rc = CI.code_columns(V, net.nb).astype(np.float64)
    reserved = np.array(list(LAY.reserved()))
    dec = net.decoder() if use_tools else None
    ids = list(prompt)
    if dec is not None:
        for t in ids:
            code, fire, _ = dec.step(int(t))
    out, forced = [], []
    for _ in range(max_new):
        h = host.hidden(params, mx.array([ids]))[0, -1:]
        base = np.asarray(host.logits(params, h)[0].astype(mx.float32), np.float64)
        if dec is not None:
            c, f = np.asarray(code, np.float64), int(fire)
            readout = Rc @ c
            readout[reserved] += -net.nb * (1 - f)
            lg = base + B_READ * readout
        else:
            lg = base.copy()
            f = 0
        t = int(np.argmax(lg))
        out.append(t)
        forced.append(bool(f))
        ids.append(t)
        if dec is not None:
            code, fire, _ = dec.step(t)
        if t == stop:
            break
    return out, forced


def score(n=60, state=None, use_tools=True, seed=12345, nd=8, plain=False):
    bonsai.smol.setup_memory(9.0, 1.0)
    host = Host()
    nl = host.cfg["num_hidden_layers"]
    params = load_state(state, nl) if state else {"lora": None, "E_new": mx.zeros((C.S, host.cfg["hidden_size"]))}
    net = load_net()
    ch = Chat()
    rng = np.random.default_rng(seed)
    res = {"n": n, "called": 0, "call_ok": 0, "net_ok": 0, "answer_ok": 0, "examples": [], "wrong": []}
    t0 = time.time()
    for i in range(n):
        a, op, b = problem(rng, nd)
        q = f"What is {a} {SYM[op]} {b}?"
        true = OPS_PY[op](a, b)
        out, forced = generate(host, params, net, ch.user(q), use_tools=use_tools and not plain, stop=ch.im_e)
        text = ch.decode(out)
        want_call = [LAY.CALC, *LAY.number(a), {v: k for k, v in LAY.ops.items()}[op], *LAY.number(b), LAY.EQ]
        called = LAY.CALC in out
        call_ok = out[: len(want_call)] == want_call
        # the net's answer: the tokens after the call up to <|calc_done|> / <|calc_err|> (forced with tools)
        net_ok = False
        if call_ok:
            rest = out[len(want_call):]
            want = C.respond(LAY, [0, *want_call], len(want_call))
            net_ok = rest[: len(want)] == want
        # the final answer: the last number of the reply after the call's response, the question's operands removed
        tail = re.split(r"<\|calc_done\|>|<\|calc_err\|>", text)[-1]
        nums = re.findall(r"-?\d[\d,]*", tail.replace(f"{a} {SYM[op]} {b}", " "))
        got = int(nums[-1].replace(",", "")) if nums else None
        ok = (true is None and got is None) or (true is not None and got == true)
        res["called"] += called
        res["call_ok"] += call_ok
        res["net_ok"] += net_ok
        res["answer_ok"] += ok
        rec = {"q": q, "reply": text, "true": true, "got": got, "forced": int(sum(forced))}
        if i < 12:
            res["examples"].append(rec)
        if not ok:
            res["wrong"].append(rec)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n}  call {res['call_ok']}  net {res['net_ok']}  answer {res['answer_ok']}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    tag = "base" if plain else ("tools" if use_tools else "notools")
    path = OUT / f"eval_{tag}_{Path(state).stem if state else 'none'}_n{n}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print(f"{tag}: called {res['called']}/{n}, call exact {res['call_ok']}/{n}, net's answer right {res['net_ok']}/{n}, "
          f"final answer right {res['answer_ok']}/{n}")
    for e in res["wrong"][:8]:
        print("  WRONG Q:", e["q"], "| true", e["true"], "| got", e["got"], "| reply:", e["reply"][:220].replace("\n", " "))
    for e in res["examples"][:6]:
        print("  Q:", e["q"], "| true", e["true"], "| reply:", e["reply"][:160].replace("\n", " "))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "check", "train", "eval", "base"])
    ap.add_argument("state", nargs="?")
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--no-tools", action="store_true")
    a = ap.parse_args()
    if a.cmd == "export":
        export()
    elif a.cmd == "check":
        check(a.sessions)
    elif a.cmd == "train":
        train(a.steps, a.batch, a.rank, a.lr)
    elif a.cmd == "eval":
        score(a.n, a.state, use_tools=not a.no_tools)
    else:
        score(a.n, None, plain=True)


if __name__ == "__main__":
    main()
