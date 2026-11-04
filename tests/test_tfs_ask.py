"""The self-call tool (docs/tfs_ask.md). The net (examples/wire/ask_net.tern, both parts) against its spec
(tfs/ask.py) on edge cases and random sessions at every depth, with answers that hold calls of their own: at every
position each part forces exactly the spec's token or is silent (code and fire exactly 0), and the reads the output
depends on are exact; the incremental decoder with the runtime's paging is the teacher-forced forward. Then the merged
model with the runtime (tfs/ask_rt.py): a call run in a fresh conversation and its answer copied token for token, the
depth limit in the weights (<|ask_deep|>, <|ask_err|>, nothing run), the budget (calls, tokens), an answer holding a
call copied without running it, a call quoted by the filesystem not run, the prefill taking answers from the context,
and the chat backend off by default."""

import numpy as np
import pytest

from tfs import ask as A
from tfs import ask_rt as AR

V0 = 70
D = 2


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    lay = A.Layout(V0, D)
    V = V0 + lay.S
    out = {}
    for part in ("call", "copy"):
        d = tmp_path_factory.mktemp(f"ask_{part}")
        info = A.export(d, lay, V, part)
        assert f"ask_{part} net" in info and "4 attention heads" in info
        out[part] = A.AskNet(d, lay, V)
    return out, lay


def pages_of(lay):
    """A deterministic answer per (prompt, depth): some failed, some cut, some holding calls (a deeper call with its
    answer, a call at the answer's own level answered <|ask_err|>, a deep one), which the caller must quote."""
    def pages(prompt, t):
        r = np.random.default_rng(sum(prompt) * 7 + len(prompt) + 100 * t)
        k = int(r.integers(10))
        if k == 0:
            return [lay.FAIL]
        out = [int(x) for x in r.integers(1, V0, int(r.integers(0, 6)))]
        if k < 5 and t < lay.D:
            out += lay.call([5, 6], t + 1) + [lay.ANS[t + 1], 9, 8, lay.DONE[t + 1]]
        if k in (2, 5):
            out += lay.call([7], t) + [lay.ERR]
        if k == 3 and t == lay.D:
            out += lay.call([7], lay.D + 1) + [lay.DEEP]
        if k == 6:
            out += [lay.CUT]
        return out
    return pages


def check(nets_, lay, toks, calls, pages):
    fired = 0
    for part, net in nets_.items():
        want = A.forced(lay, pages, toks, part)
        pg = [(d, A.virtual_page(lay, pages(pr, t))) for d, pr, t in calls] if part == "copy" else None
        f = net.forward(toks, pages=pg)
        for p, w in enumerate(want):
            code, fire = f["code"][p], int(f["fire"][p])
            if w is None:
                assert fire == 0 and not code.any(), f"{part}, position {p}: not silent"
                assert f["notfire"][p] == net.nb
            else:
                assert fire == 1 and np.all(np.abs(code) == 1), f"{part}, position {p}: no forced token"
                assert net.decode_code(code) == w, f"{part}, position {p}: {net.decode_code(code)} != {w}"
                fired += 1
        for h in ("ctx", "last_mark", "ans_done") + (("prev_mark",) if part == "call" else ()):
            assert f["exact"][h].all(), (part, h)
        if part == "copy":
            cp = f["vals"][net.names["copy"]]
            assert all(f["exact"]["copy"][p] for p in range(len(toks)) if cp[p] == 1)
    return fired


def run(lay, toks, pages=lambda p, t: []):
    sp = A.Spec(lay, pages)
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    out = []
    while nxt is not None:
        out.append(nxt)
        nxt = sp.feed(nxt)
    return out


def test_layout():
    lay = A.Layout(V0, D)
    assert lay.S == 15 and len(lay.tokens()) == 15 and len(set(lay.tokens())) == 15
    assert lay.name(lay.OPEN[1]) == "<|ask1|>" and lay.name(lay.END) == "<|ask_end|>"
    assert lay.name(lay.DEEP) == "<|ask_deep|>" and lay.name(lay.EOT) == "<|ask_eot|>"
    assert list(lay.reserved()) == list(range(lay.END + 1, V0 + 15))
    assert all(t not in lay.reserved() for t in lay.OPEN.values())


def test_examples(nets):
    nets_, lay = nets
    pages = pages_of(lay)
    for depth in range(D + 1):
        t = depth + 1
        toks = lay.head(depth) + [3, *lay.call([5, 6], t)]
        out = run(lay, toks, pages)
        if t <= D:
            assert out == [lay.ANS[t], *pages([5, 6], t), lay.DONE[t]], depth
            calls = [(len(toks), [5, 6], t)]
        else:
            assert out == [lay.DEEP]
            calls = []
        check(nets_, lay, toks + out, calls, pages)
        # errors: a wrong tag (a level skipped or the caller's own), an empty prompt, QMAX + 1 tokens, no open call,
        # a marker inside the prompt
        bad = [lay.call([5], tg) for tg in range(1, D + 2) if tg != t] + [
            [lay.OPEN[t], lay.END], lay.call([5] * (A.QMAX + 1), t), [lay.END], [lay.OPEN[t], 5, lay.ERR, lay.END]]
        for call in bad:
            toks = lay.head(depth) + [4, *call]
            out = run(lay, toks, pages)
            assert out == [lay.ERR], (depth, call)
            check(nets_, lay, toks + out, [], pages)
    # QMAX tokens is fine
    assert run(lay, [0, *lay.call([5] * A.QMAX, 1)])[0] == lay.ANS[1]


def test_answer_with_calls_is_quoted(nets):
    """An answer holding calls (one at the caller's own level, valid there) is copied, not run: the call part is
    silent in the copy, and the copy part forces every token of it."""
    nets_, lay = nets
    ans = [8, *lay.call([5], 1), lay.ERR, *lay.call([6], 2), lay.ANS[2], 9, lay.DONE[2], 7]
    pages = lambda p, t: ans
    toks = [0, *lay.call([5, 5], 1)]
    out = run(lay, toks, pages)
    assert out == [lay.ANS[1], *ans, lay.DONE[1]]
    toks += out
    check(nets_, lay, toks, [(len(toks) - len(out), [5, 5], 1)], pages)
    # after the copy, the same call written by the model runs
    assert run(lay, toks + lay.call([5], 1), pages)[0] == lay.ANS[1]


def test_sessions(nets):
    nets_, lay = nets
    pages = pages_of(lay)
    rng = np.random.default_rng(0)
    total, nc, deep = 0, 0, 0
    for s in range(12):
        toks, calls = A.session(lay, pages, rng, n_calls=6, depth=s % (D + 1))
        total += check(nets_, lay, toks, calls, pages)
        nc += len(calls)
        deep += toks.count(lay.DEEP)
    assert total > 200 and nc > 15 and deep > 5


def test_decoder_paging(nets):
    """The incremental decoders of both parts, the copy part paged at each answered call, equal the forward."""
    nets_, lay = nets
    pages = pages_of(lay)
    toks, calls = A.session(lay, pages, np.random.default_rng(5), n_calls=10)
    assert len(calls) >= 2
    pg = [(d, A.virtual_page(lay, pages(pr, t))) for d, pr, t in calls]
    fc, fp = nets_["call"].forward(toks), nets_["copy"].forward(toks, pages=pg)
    dc, dp = nets_["call"].decoder(), nets_["copy"].decoder()
    for p, t in enumerate(toks):
        code, fire, _ = dc.step(t)
        assert np.array_equal(code, fc["code"][p]) and fire == fc["fire"][p], p
        if fire == 1 and nets_["call"].decode_code(code) in lay.ANS.values():
            pr, tg = A.call_prompt(lay, dc.tokens)
            nets_["copy"].page(dp, A.virtual_page(lay, pages(pr, tg)))
        code, fire, _ = dp.step(t)
        assert np.array_equal(code, fp["code"][p]) and fire == fp["fire"][p], p


def test_mask(tmp_path):
    """The mask part: active everywhere, it never fires, and it allows exactly the classes of MaskSpec ({0, k + 1}: every
    token but the openers, and the opener of the conversation's own depth)."""
    from tfs.tools import MaskCircuit
    lay = A.Layout(V0, D)
    V = V0 + lay.S
    A.export(tmp_path, lay, V, "mask")
    net = MaskCircuit(tmp_path, A.features(lay), V)
    Mk = A.AskMaskTool(V0, V, D).classes()
    assert Mk.sum(1).tolist() == [1] * V and Mk[lay.OPEN[2], 2] == 1 and Mk[lay.END, 0] == 1
    rng = np.random.default_rng(1)
    for s in range(6):
        toks, _ = A.session(lay, lambda p, t: [5, 6], rng, n_calls=5, depth=s % (D + 1))
        f = net.forward(toks)
        assert not f["fire"].any() and not f["code"].any()
        ms = A.MaskSpec(lay)
        for p, t in enumerate(toks):
            ok = ms.feed(t)
            deny, active = net.mask(f["vals"][:, p])
            assert active == 1 and {c for c in range(D + 2) if deny[c] == 0} == ok, p


def test_usage():
    lay = A.Layout(V0, D)
    toks = [0, *lay.call([5], 1), lay.ANS[1], *lay.call([6], 2), lay.ANS[2], 9, lay.DONE[2], 9, lay.DONE[1],
            *lay.call([7], 1), lay.ANS[1], lay.FAIL, lay.DONE[1]]
    assert AR.usage(lay, toks) == (3, 8)       # 7 + 1 tokens in the two outermost answers


# ------------------------------------------------------------------ the merged model

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A small hybrid merged with the filesystem and the self-call tool (blocks: fs, ask)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("ask_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, Dm, NL, _, Fd = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * Dm)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, Dm), rng.normal(0, 0.05, 3 * Dm * Dm), rng.normal(0, 0.02, Dm * Dm),
                  1 + rng.normal(0, 0.1, Dm), rng.uniform(-Dm ** -0.5, Dm ** -0.5, 2 * Fd * Dm),
                  rng.normal(0, 0.02, Fd * Fd * Dm)]
    parts.append(1 + rng.normal(0, 0.1, Dm))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    w = rng.integers(0, V, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00001"
    G.save_trainer(tr, src)
    out = d / "tools" / "step_00001"
    M.merge(src, out, log=lambda s: None, tools=["fs", "ask"])
    assert M.check(src, out, k=2) > 0
    return out


def follow(d, lg, until, n=200):
    """Greedy steps until a token in `until` (stepped too); the tokens."""
    got = []
    for _ in range(n):
        t = int(np.argmax(lg))
        got.append(t)
        lg = d.step(t)
        if t in until:
            break
    return got, lg


def test_merged_call(merged):
    """A call through the merged decoder: run once in a fresh conversation at depth 1, its answer paged in and forced
    token for token, then done; the base's logits everywhere no tool fires; the forced token leads by more than B."""
    from tern import intref as R
    from tfs import model as FM
    from tfs import tools as TL
    m = FM.ToolModel(merged)
    ts = m.tools
    assert [t.kind for t in ts.tools] == ["ask_copy", "fs", "ask", "ask_mask"]
    lay = ts.get("ask").lay
    asker = AR.Asker(m, AR.Budget(4, 40), max_answer=10)
    d = m.decoder(tmax=300)
    d.ask = asker.pager()
    res = ts.M == -1
    res[[lay.OPEN[2], lay.OPEN[3]]] = True          # the mask: at depth 0 only <|ask1|> may be written
    prompt = [0, 2, 7, 9, 4, 3, *lay.call([11, 12], 1)]
    lg = None
    for t in prompt:
        lg = d.step(t)
        if t != lay.END:
            assert all(fi == 0 for _, fi in d.outs.values())
            assert np.array_equal(lg[~res], d.last[0][~res])
            assert np.array_equal(lg[res], R.sat(d.last[0][res] - TL.B * ts.nb, 32))
    r = asker.records[-1]                  # the outermost run finishes last (a nested call of its reply before it)
    assert r["depth"] == 1 and r["prompt"] == [11, 12] and "error" not in r
    got, lg = follow(d, lg, set(lay.DONE.values()))
    assert got == [lay.ANS[1], *r["answer"], lay.DONE[1]]
    assert all(fi == 0 for _, fi in d.outs.values())
    assert len(d.asked) == 1 and d.asked[0]["pos"] == len(prompt) - 1
    # the fresh conversation was BOS <|ask_ctx1|> <|user|> PROMPT <|end|> <|assistant|>: its own decoder's tokens
    # are not visible here, but its budget was taken
    assert asker.budget.used_calls == len([x for x in asker.records if "error" not in x])
    assert asker.budget.used_tokens == sum(x["generated"] for x in asker.records)


def test_depth_in_the_weights(merged):
    """In a depth-D conversation a call to D + 1 is answered <|ask_deep|>; a call with a wrong tag <|ask_err|>; neither
    runs anything."""
    from tfs import model as FM
    m = FM.ToolModel(merged)
    lay = m.tools.get("ask").lay
    for depth, tag, want in ((lay.D, lay.D + 1, lay.DEEP), (0, 2, lay.ERR), (1, 1, lay.ERR), (0, lay.D + 1, lay.ERR),
                             (1, 2, lay.ANS[2])):
        asker = AR.Asker(m, AR.Budget(4, 20), max_answer=4)
        d = m.decoder(tmax=100)
        d.ask = asker.pager(depth)
        lg = d.feed(lay.head(depth) + [2, 5, 4, 3, *lay.call([6], tag)])
        assert int(np.argmax(lg)) == want, (depth, tag)
        assert len(asker.records) == (1 if want in lay.ANS.values() else 0)
    # the runtime refuses a depth past the limit even if asked directly
    a = AR.Asker(m, AR.Budget(4, 20))
    ids, rec = a.ask([5], lay.D + 1)
    assert ids == [lay.FAIL] and "limit" in rec["error"] and a.budget.used_calls == 0


def test_budget(merged):
    """Calls past the budget are answered <|ask_fail|> (nothing run); a reply that runs out of tokens is cut."""
    from tfs import model as FM
    m = FM.ToolModel(merged)
    lay = m.tools.get("ask").lay
    asker = AR.Asker(m, AR.Budget(1, 1000), max_answer=6)
    d = m.decoder(tmax=300)
    d.ask = asker.pager()
    lg = d.feed([0, *lay.call([5], 1)])
    got, lg = follow(d, lg, set(lay.DONE.values()))
    for t in lay.call([6], 1):
        lg = d.step(t)
    got, lg = follow(d, lg, set(lay.DONE.values()))
    assert got == [lay.ANS[1], lay.FAIL, lay.DONE[1]] and "no calls" in asker.records[-1]["error"]
    assert asker.budget.used_calls == 1
    # the token budget: 2 tokens, an answer that would be longer is cut
    asker = AR.Asker(m, AR.Budget(4, 2), max_answer=6)
    ids, rec = asker.ask([5, 6], 1)
    assert rec["generated"] <= 2 and asker.budget.used_tokens <= 2
    if rec["cut"]:
        assert ids[-1] == lay.CUT
    # the budget of zero (the chat's default): every call fails
    asker = AR.Asker(m, AR.Budget(0, 0))
    assert asker.ask([5], 1)[0] == [lay.FAIL]


def test_answer_holding_a_call_not_run(merged):
    """An answer that holds a call at the caller's level (as text a reply produced) is copied exactly, and that call is
    not run: one run in all."""
    from tfs import model as FM
    m = FM.ToolModel(merged)
    lay = m.tools.get("ask").lay
    ans = [8, *lay.call([5], 1), lay.ERR, 9, *lay.call([6], 1), lay.ERR]

    class Fixed(AR.Asker):
        def ask(self, prompt, depth):
            self.budget.take_call()
            return self._done(list(ans), {"depth": depth, "prompt": prompt, "generated": 0, "calls": 0})
    asker = Fixed(m, AR.Budget(4, 40))
    d = m.decoder(tmax=200)
    d.ask = asker.pager()
    lg = d.feed([0, *lay.call([5], 1)])
    got, lg = follow(d, lg, set(lay.DONE.values()))
    assert got == [lay.ANS[1], *ans, lay.DONE[1]]
    assert len(asker.records) == 1 and len(d.asked) == 1


def test_quoted_by_the_filesystem(merged, tmp_path):
    """A file whose text holds a call and its answer, read back: the filesystem quotes it (the call part is after it
    in priority) and nothing is run."""
    from tfs import disk
    from tfs import model as FM
    m = FM.ToolModel(merged)
    fs, lay = m.tools.get("fs").lay, m.tools.get("ask").lay
    body = (*lay.call([5, 6], 1), 11, 12, 13)
    img = tmp_path / "q.tfs"
    disk.save(img, fs.v0, [((5,), body)])
    asker = AR.Asker(m, AR.Budget(4, 40))
    d = m.decoder(mount=img, tmax=200)
    d.ask = asker.pager()
    lg = d.feed([0, *d.mount.prefix, fs.READ, 5, fs.END])
    got = []
    for _ in range(len(body) + 1):
        t = int(np.argmax(lg))
        got.append(t)
        lg = d.step(t)
    assert got == [fs.DATA, *body]
    assert int(np.argmax(lg)) == fs.DONE and d.asked == [] and asker.records == []


def test_prefill_from_context(merged):
    """A context fed again (the chat, every turn): the answers already in it are paged from it, nothing is run, and
    the forced copy matches the context."""
    from tfs import model as FM
    m = FM.ToolModel(merged)
    lay = m.tools.get("ask").lay
    asker = AR.Asker(m, AR.Budget(4, 40), max_answer=8)
    d = m.decoder(tmax=300)
    d.ask = asker.pager()
    lg = d.feed([0, *lay.call([5], 1)])
    got, _ = follow(d, lg, set(lay.DONE.values()))
    ctx = [0, *lay.call([5], 1), *got]
    a2 = AR.Asker(m, AR.Budget(0, 0))
    d2 = m.decoder(tmax=300)
    d2.ask = a2.pager(known=ctx)
    for i, t in enumerate(ctx):
        lg = d2.step(t)
        if i + 1 < len(ctx) and d2.outs["ask_copy"][1] == 1:
            assert int(np.argmax(lg)) == ctx[i + 1], i
    assert a2.records == [] and d2.asked[0]["from_context"] and d2.asked[0]["answer"] == got[1:-1]
    assert AR.usage(lay, ctx)[0] == sum(t in lay.ANS.values() for t in ctx)      # (nested calls in the answer too)


def test_chat_backend(merged):
    """The chat backend: off by default (a zero budget: every call answered <|ask_fail|>); --ask's budget, less what the
    conversation's context already used."""
    from tfs import model as FM
    from tfs.chat import TfsBackend
    b = TfsBackend(merged)
    assert b.asker is not None and b.info["ask"] == {"calls": 0, "tokens": 0, "depth": D}
    m = FM.ToolModel(merged)
    lay = m.tools.get("ask").lay
    on = AR.for_chat(m, None, calls=3, tokens=50)
    ctx = [0, *lay.call([5], 1), lay.ANS[1], 7, 8, lay.DONE[1]]
    p = AR.for_conversation(on, ctx, ctx, None, 0, 0, 0)
    assert p.asker.budget.calls == 2 and p.asker.budget.tokens == 48 and p.known == ctx
