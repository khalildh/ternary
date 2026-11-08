"""The action protocol and its host runtime (tfs/act.py, tfs/act_rt.py, tfs/act_sft.py; docs/tfs_act.md).

What these tests run: the parser, the tool registry (calc on the calculator spec's operators, browse on fetch3_sft's
offline toy site: no sockets), the scheduler with an expert script (closed-loop traces, limits, cancellation,
malformed actions), checkpoint preparation and the numpy REFERENCE decoder as the model (shared weights, isolated
caches), and ServePolicy's line protocol against tests/act_fake_serve.py (the reference decoder behind the serve
protocol: a protocol test, not the compiled decoder), the compiled tool nets (calc, sort: exported by the interpreter,
run by tfs/circuit.py in numpy) behind the registry, and a trained BPE tokenizer as the codec. The compiled decoder
(CPU, or the GPU on a Mac) runs in the `compiled` cases, opt-in: TERN_ACT_SERVE_BIN=path/to/hybrid_int_gen with
TERN_DEVICE as wanted."""

import json
from collections import deque
import os
import sys

import numpy as np
import pytest

from tfs import act as A
from tfs import act_rt as RT
from tfs import act_sft as AS
from ternary.paths import ROOT

V0 = 300
LAY = A.Layout(V0)
COD = A.ByteCodec(1)


def toks(*parts):
    out = []
    for p in parts:
        out += [LAY.ids[p[2:]]] if isinstance(p, str) and p.startswith("::") else COD.encode(p)
    return out


# ---- parser ----

def feed_all(p, ts):
    acts = [p.feed(t) for t in ts]
    return [a for a in acts if a is not None]


def test_layout_names_do_not_collide_with_echo():
    assert "<|result|>" not in LAY.tokens() and all(t.startswith("<|act_") for t in LAY.tokens())
    assert LAY.V == V0 + A.S and len(set(LAY.ids.values())) == A.S


def test_parser_actions_and_malformed():
    p = A.Parser(LAY, max_field=8)
    a = feed_all(p, toks("hi ", "::call", "calc", "::args", "{}", "::end"))
    assert [x.kind for x in a] == ["call"] and COD.decode(a[0].fields[0]) == "calc"
    assert feed_all(p, toks("::recv"))[0].kind == "recv"
    bad = feed_all(p, toks("::spawn", "x", "::call"))
    assert bad[0].kind == "malformed" and bad[0].error == "nested_call"
    assert feed_all(p, toks("::ret"))[0].error == "reserved"
    one = feed_all(p, toks("::call", '{"t":1}', "::end"))[0]
    assert one.kind == "call" and len(one.fields) == 1        # the common JSON form
    assert feed_all(p, toks("::call", "::end"))[0].error == "empty_call"
    assert feed_all(p, toks("::answer", "123456789"))[0].error == "field_too_long"
    assert feed_all(p, toks("::end"))[0].error == "unexpected_end"


# ---- tools ----

def site():
    from tfs import fetch3_sft as F3S
    s = F3S.Site(np.random.default_rng(1))
    return F3S, s


def test_registry_listing_allowlist_and_errors():
    F3S, s = site()
    reg = RT.Registry([RT.calc_tool(), RT.browse_tool(RT.SiteTransport(F3S.ORIGIN, s.response), [F3S.ORIGIN])],
                      allow=["calc"])
    assert [d["name"] for d in reg.listing()] == ["calc"]
    ok, text, rec = reg.call("browse", json.dumps({"url": F3S.ORIGIN + "/"}))
    assert not ok and text == "unknown_tool"
    ok, text, rec = reg.call("calc", json.dumps({"a": 12, "op": "mul", "b": 3}))
    assert ok and text == "36" and rec["definition"]["input_schema"]["properties"]["op"]["enum"] and rec["args"]["a"] == 12
    lst = json.loads(reg.listing_text())
    assert [d["name"] for d in lst] == ["calc"] and lst[0]["input_schema"]["required"] == ["a", "op", "b"]
    assert lst[0]["id"] == RT.tool_id(RT.calc_tool()) and len(lst[0]["id"]) == 12
    ok2, text2, _ = reg.call_json(json.dumps({"tool": lst[0]["id"], "arguments": {"a": 12, "op": "mul", "b": 3}}))
    assert (ok2, text2) == (True, "36")                       # by id, the common form
    assert reg.call_json('{"tool": "calc"}')[1] == "bad_call"
    assert reg.call_json(json.dumps({"tool": "browse", "arguments": {}}))[1] == "unknown_tool"   # not allowed
    assert reg.call("calc", '{"a": 1, "op": "div", "b": 0}')[1] == "not_exact"
    assert reg.call("calc", '{"a": 1, "op": "pow", "b": 2}')[1] == "bad_args"
    assert reg.call("calc", 'not json')[1] == "bad_args"
    assert reg.call("calc", '{"a": 1000000000, "op": "add", "b": 2}')[1] == "operand_range"


def test_browse_offline_site_redirect_and_deny():
    F3S, s = site()
    reg = RT.Registry([RT.browse_tool(RT.SiteTransport(F3S.ORIGIN, s.response), [F3S.ORIGIN])])
    ok, text, _ = reg.call("browse", json.dumps({"url": F3S.ORIGIN + "/"}))
    assert ok and "weather" in text and "[1]" in text
    ok, text, _ = reg.call("browse", json.dumps({"url": f"{F3S.ORIGIN}/go/{s.k}/{s.redir}"}))
    assert ok and s.redir in text                                 # a redirect inside the allowlist
    assert reg.call("browse", json.dumps({"url": "https://example.com/"}))[1] == "denied"
    assert reg.call("browse", json.dumps({"url": F3S.ORIGIN + "/nope"}))[1] == "http_404"


# ---- the scheduler with the expert ----

@pytest.mark.parametrize("mode,recv", [("direct", None), ("actor", "wait"), ("actor", "recv_wait"), ("actor", "poll")])
def test_closed_loop_traces(mode, recv):
    rng = np.random.default_rng(7)
    seen_status = False
    for q in (1, 3, 11):
        res, m = AS.one(LAY, COD, rng, mode=mode, recv=recv, limits=RT.Limits(quantum=q))
        assert res.status == "answered" and res.answer == str(m["want"]), (res.status, res.answer, m)
        assert (len(res.actors) > 1) == (mode == "actor")
        evs = [e["ev"] for e in res.trace]
        assert all("definition" in e and "args" in e for e in res.trace if e["ev"] == "call")
        seen_status |= any(e["ev"] in ("recv", "wait") and e.get("empty") for e in res.trace)
        for ids, mask in A.documents(res):
            assert len(ids) == len(mask)
            for t, mk in zip(ids, mask):
                if t in LAY.runtime_ids:
                    assert mk == 0
                if t in LAY.opener_ids:          # (<|act_end|> closes model and runtime spans alike)
                    assert mk == 1
        assert evs[-1] == "end"
    if recv == "poll":
        assert seen_status        # a recv that found nothing yet and was answered with the children's status


def test_write_sft(tmp_path):
    res, _ = AS.one(LAY, COD, np.random.default_rng(1), mode="actor", recv="wait")
    docs = A.documents(res)
    A.write_sft(tmp_path, docs, docs[:1])
    ids = np.fromfile(tmp_path / "train.bin", np.uint16)
    mask = np.fromfile(tmp_path / "train.mask.bin", np.uint8)
    assert len(ids) == len(mask) == sum(len(d) + 1 for d, _ in docs) and (ids == 0).sum() >= len(docs)


def scripted(seq_by_actor):
    """A policy writing fixed token lists per actor id, then answering 'x'."""
    def fn(actor):
        q = seq_by_actor.setdefault(actor.id, toks("::answer", "x", "::end"))
        if not q:
            q += toks("::answer", "x", "::end")
        return q.pop(0)
    return RT.ScriptPolicy(fn)


def run_script(seqs, limits=None, task="t"):
    return RT.Scheduler(scripted(seqs), RT.Registry([RT.calc_tool()]), COD, LAY, limits or RT.Limits()).run(task)


def test_spawn_depth_and_actor_limits():
    spawn = toks("::spawn", "sub", "::end")
    res = run_script({0: spawn + spawn + toks("::answer", "r", "::end"), 1: spawn + toks("::answer", "c", "::end")},
                     RT.Limits(max_depth=1))
    refused = [e for e in res.trace if e["ev"] == "spawn_refused"]
    assert res.status == "answered" and refused and refused[0]["why"] == "depth"
    res = run_script({0: spawn * 3 + toks("::answer", "r", "::end")}, RT.Limits(max_actors=2))
    assert [e["why"] for e in res.trace if e["ev"] == "spawn_refused"] == ["actors", "actors"]


def test_root_answer_cancels_children_and_wait_without_children():
    res = run_script({0: toks("::spawn", "sub", "::end", "::wait", "::answer", "r", "::end"),
                      1: toks("::recv") * 50}, RT.Limits(quantum=2))
    assert res.status == "answered"
    # wait blocked the root until the child finished or the run ended; the child polled with recv
    res = run_script({0: toks("::spawn", "sub", "::end", "::answer", "r", "::end"), 1: toks("::recv") * 50},
                     RT.Limits(quantum=1))
    assert res.actors[1].status == "cancelled" and res.status == "answered"
    res = run_script({0: toks("::wait", "::answer", "r", "::end")})
    assert any(e["ev"] == "wait" and e.get("empty") for e in res.trace) and res.status == "answered"


def test_budgets_context_and_malformed():
    res = run_script({0: toks("::recv") * 1000}, RT.Limits(max_model_tokens=20))
    assert res.status == "budget" and res.answer is None
    res = run_script({0: toks("::recv") * 1000}, RT.Limits(max_context=40))
    assert res.status == "context"
    call = toks("::call", "calc", "::args", '{"a":1,"op":"add","b":2}', "::end")
    res = run_script({0: call * 3 + toks("::answer", "r", "::end")}, RT.Limits(max_tool_calls=2))
    assert [e.get("error") for e in res.trace if e["ev"] == "call"] == [None, None, "tool_budget"]
    res = run_script({0: toks("::ret", "::call", "nope", "::args", "{}", "::end", "::answer", "r", "::end")})
    assert [e["error"] for e in res.trace if e["ev"] == "malformed"] == ["reserved"]
    assert [e["error"] for e in res.trace if e["ev"] == "call"] == ["unknown_tool"]


def test_think_is_not_a_thought_token():
    res = run_script({0: toks("::think", "::answer", "r", "::end")})
    th = [e for e in res.trace if e["ev"] == "think"]
    assert th == [dict(th[0], latent=False, error="unsupported_latent")]
    ctx = [t for t, who in res.actors[0].context if who == "runtime"]
    assert COD.decode(ctx[1:-1]) == "unsupported_latent"


# ---- the model: a prepared random checkpoint on the reference decoder ----

@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    from tests.test_hybrid_decode import SMALL, make_ckpt
    src = make_ckpt(tmp_path_factory.mktemp("act_src"), [V0] + SMALL[1:7] + [64])
    out = tmp_path_factory.mktemp("act_run") / "step_00001"
    lay = A.prepare(src, out, log=lambda s: None)
    assert lay.v0 == V0 and A.layout_of(out).V == LAY.V
    return src, out


def test_prepare_keeps_old_logits(prepared):
    from tern import intref_hybrid_decode as HD
    src, out = prepared
    seq = [0] + COD.encode("solve: 1 add 2")
    lg = []
    for s in (src, out):
        cfg, par = HD.load_params(str(s))
        d = HD.Decoder(cfg, par)
        lg.append(np.asarray(d.prefill(np.asarray(seq).reshape(-1, 1))[0], np.int64))
    assert lg[1].shape[0] == lg[0].shape[0] + A.S
    assert np.array_equal(lg[1][:V0], lg[0])          # old tokens: the source's logits, integer for integer


def test_reference_actors_share_weights_isolated_caches(prepared):
    from tern import intref_hybrid_decode as HD
    _, step = prepared
    pol = RT.RefPolicy(step)
    a, b = pol.new(), pol.new()
    assert all(a["dec"].W8[n] is b["dec"].W8[n] is pol.template.W8[n] for n in pol.template.W8)
    assert a["dec"].KT is not b["dec"].KT
    sa, sb = [0] + COD.encode("abc"), [0] + COD.encode("zzzzz")
    pol.choose(a, sa[:2], set())
    pol.choose(b, sb, set())                          # interleaved: b writes its own cache
    ta = pol.choose(a, sa[2:], set())
    cfg, par = HD.load_params(str(step))
    d = HD.Decoder(cfg, par)
    ref = int(np.argmax(np.asarray(d.prefill(np.asarray(sa).reshape(-1, 1))[0], np.int64)))
    assert ta == ref


def test_reference_policy_runs_and_respects_masks(prepared):
    _, step = prepared
    pol = RT.RefPolicy(step)
    res = RT.Scheduler(pol, RT.Registry([RT.calc_tool()]), COD, LAY,
                       RT.Limits(max_model_tokens=40, max_context=63)).run("solve: 1 add 2")
    model = [t for a in res.actors for t, w in a.context if w == "model"]
    assert res.status in ("budget", "context", "answered") and model and res.trace[-1]["masks"] is True
    assert not set(model) & (LAY.runtime_ids | {LAY.THINK})   # masked: never chosen


# ---- the serve adapter ----

SERVE_BIN = os.environ.get("TERN_ACT_SERVE_BIN")
BACKENDS = ["fake", pytest.param("compiled", marks=pytest.mark.skipif(
    not SERVE_BIN, reason="opt-in: TERN_ACT_SERVE_BIN=compiled hybrid_int_gen (TERN_DEVICE as set)"))]


def transcript(pol, step_task="solve: 1 add 2", n=30, spawn=False, script=None, limits=None):
    """Contexts of a run; spawn: the root's first tokens are a forced spawn (two actors, caches switched), every
    other token the policy's own choice (the model always decodes, so its cache advances either way). script: actor
    id -> tokens forced after that (None: the policy's own choice), e.g. <|act_think|> for latent steps."""
    seqs = {}

    class Forced:
        latent = getattr(pol, "latent", False)
        masks = getattr(pol, "masks", False)
        tmax = getattr(pol, "tmax", None)

        def new(self):
            return pol.new()

        def choose(self, st, feed, dis, actor):
            if actor.id not in seqs:
                q = toks("::spawn", "x", "::end") if spawn and actor.id == 0 else []
                seqs[actor.id] = q + list((script or {}).get(actor.id, []))
            q = seqs[actor.id]
            t = pol.choose(st, feed, dis, actor)
            f = q.pop(0) if q else None
            return t if f is None else f

        def latent_step(self, st):
            return pol.latent_step(st)

        def commit(self, st):
            c = getattr(pol, "commit", None)
            if c is not None:
                c(st)

        def release(self, st):
            pol.release(st)
    res = RT.Scheduler(Forced(), RT.Registry([RT.calc_tool()]), COD, LAY,
                       limits or RT.Limits(max_model_tokens=n, max_context=63, quantum=3)).run(step_task)
    return [[t for t, _ in a.context] for a in res.actors], res


def serve_env():
    """The compiled decoder's device: TERN_DEVICE as set, else the CPU (never an implicit GPU run)."""
    return {"TERN_DEVICE": os.environ.get("TERN_DEVICE", "cpu")}


def serve_cmd(backend, step):
    if backend == "fake":
        return [sys.executable, str(ROOT / "tests" / "act_fake_serve.py"), str(step)], {"PYTHONPATH": str(ROOT)}
    return [SERVE_BIN, str(step)], serve_env()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("spawn", [False, True])
def test_serve_matches_reference(prepared, backend, spawn):
    """ServePolicy (one serve=1 process; actors' caches switched by save / load) against RefPolicy(mask=False), the
    reference decoder with serve's behaviour (no mask), greedy: the same tokens in every actor's context. backend
    fake: tests/act_fake_serve.py (the reference behind serve's protocol: protocol and cache switching only);
    compiled: the compiled hybrid_int_gen (examples/hybrid_int_gen.tern), on TERN_DEVICE's device."""
    _, step = prepared
    ctx_ref, res_ref = transcript(RT.RefPolicy(step, mask=False), spawn=spawn)
    cmd, env = serve_cmd(backend, step)
    sp = RT.ServePolicy(cmd, env=env, timeout=120)
    try:
        ctx_srv, res_srv = transcript(sp, spawn=spawn)
        if spawn:
            assert len(ctx_ref) >= 2 and sp.saves > 0 and sp.loads > 0
    finally:
        sp.close()
    assert sum(len(c) for c in ctx_ref) > 30
    assert ctx_srv == ctx_ref and res_srv.trace[-1]["masks"] is False


def test_serve_semantics_compiled_raw(prepared):
    """The serve=1 facts ServePolicy relies on, on the compiled binary: stop=-1 never stops, n=1 prints one token,
    the sampled token is not cached (cached = keep + len(ids)); save / reset / load restore the positions. Every
    read has a deadline (ServePolicy.request)."""
    if not SERVE_BIN:
        pytest.skip("opt-in: TERN_ACT_SERVE_BIN")
    _, step = prepared
    sp = RT.ServePolicy([SERVE_BIN, str(step)], env=serve_env(), timeout=60)
    try:
        r = sp.request("gen keep=0 ids=0,5,6,7 n=1 temp=0 topk=0 seed=1 stop=-1", ("end",))
        assert [x[0] for x in r] == ["prefill", "t", "end"] and r[-1][4] == "4"
        r = sp.request("gen keep=4 ids=9 n=3 temp=0 topk=0 seed=1 stop=-1", ("end",))
        assert [x[0] for x in r].count("t") == 3 and r[-1][4] == "7"            # the last of 3 not fed
        assert sp.request(f"save pre={sp.dir}/raw", ("saved",))[-1][:2] == ["saved", "7"]
        assert sp.request("reset", ("reset",))[-1] == ["reset", "0"]
        assert sp.request(f"load pre={sp.dir}/raw", ("loaded",))[-1][:2] == ["loaded", "7"]
    finally:
        sp.close()
    assert sp.proc.returncode == 0


FAKE = ROOT / "tests" / "act_fake_serve.py"


def test_serve_failures_are_bounded(prepared, tmp_path):
    """A serve process that floods stderr still works (stderr goes to a file); one that crashes, or never gets
    ready, raises ServeError with a bounded stderr excerpt; the work dir is removed on close."""
    _, step = prepared
    env = {"PYTHONPATH": str(ROOT)}
    noisy = tmp_path / "noisy.py"
    noisy.write_text("import sys, runpy\nsys.stderr.write('x' * 2_000_000)\nsys.argv = sys.argv[1:]\n"
                     f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n")
    sp = RT.ServePolicy([sys.executable, str(noisy), str(FAKE), str(step)], env=env, timeout=60)
    try:
        st = sp.new()
        assert isinstance(sp.choose(st, [0, 5, 6], set()), int)
        assert len(sp.stderr_tail()) == 2000
    finally:
        sp.close()
    assert not os.path.exists(sp.dir)
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nsys.stderr.write('boom: bad checkpoint')\nsys.exit(3)\n")
    with pytest.raises(RT.ServeError, match="exit 3.*boom: bad checkpoint"):
        RT.ServePolicy([sys.executable, str(crash)], timeout=30)
    hang = tmp_path / "hang.py"
    hang.write_text("import time\ntime.sleep(60)\n")
    with pytest.raises(RT.ServeError, match="no output in 1"):
        RT.ServePolicy([sys.executable, str(hang)], timeout=1)
    late = tmp_path / "late.py"               # ready, then it dies on the first request
    late.write_text("import sys\nprint('ready 64', flush=True)\nsys.stdin.readline()\n"     # the latent query
                    "print('error unknown request latent', flush=True)\nsys.stdin.readline()\nsys.stderr.write('died')\n")
    sp = RT.ServePolicy([sys.executable, str(late)], timeout=30)
    try:
        with pytest.raises(RT.ServeError, match="ended.*died"):
            sp.choose(sp.new(), [0, 1], set())
    finally:
        sp.close()


def test_serve_release_deletes_actor_caches(prepared):
    _, step = prepared
    sp = RT.ServePolicy([sys.executable, str(FAKE), str(step)], env={"PYTHONPATH": str(ROOT)}, timeout=60)
    try:
        ctx, res = transcript(sp, spawn=True)
        assert sp.saves > 0 and all(a.released for a in res.actors)
        assert not [f for f in os.listdir(sp.dir) if f.startswith("a")]       # every actor's cache files gone
    finally:
        sp.close()


# ---- compiled tool nets through the registry ----

@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("act_nets")
    return RT.calc_net_tool(d / "calc"), RT.sort_net_tool(d / "sort")


def test_compiled_calc_net_matches_spec(nets):
    from tfs import calc as C
    calc, _ = nets
    reg = RT.Registry([calc])
    assert reg.listing()[0]["where"] == "compiled-net:numpy"
    rng = np.random.default_rng(5)
    for _ in range(40):
        a, b = int(rng.integers(0, 10 ** int(rng.integers(1, 9)))), int(rng.integers(0, 10 ** int(rng.integers(1, 5))))
        op = ["add", "sub", "mul", "div"][int(rng.integers(4))]
        ok, text, rec = reg.call("calc", json.dumps({"a": a, "op": op, "b": b}))
        want = C.OPS[op](a, b)
        assert (ok, text) == ((True, str(want)) if want is not None else (False, "calc_err")), (a, op, b, text)
    assert reg.call("calc", '{"a": 7, "op": "div", "b": 0}')[1] == "calc_err"
    assert reg.call("calc", '{"a": 123456789, "op": "add", "b": 1}')[1] == "operand_range"


def test_compiled_sort_net_matches_spec(nets):
    from tfs import sort as SO
    _, srt = nets
    reg = RT.Registry([srt])
    rng = np.random.default_rng(6)
    for op in SO.OPS:
        xs = [int(x) for x in rng.integers(0, 1000, int(rng.integers(1, 9)))]
        arg = (int(rng.integers(1, len(xs) + 1)) if op == "kth" else xs[0]) if op in SO.ARGOPS else None
        args = {"op": op, "items": ",".join(map(str, xs)), **({"arg": arg} if arg is not None else {})}
        ok, text, _ = reg.call("sort", json.dumps(args))
        assert ok and text == ",".join(map(str, SO.result(op, xs, arg))), (op, xs, arg, text)
    assert reg.call("sort", '{"op": "kth", "items": "1,2"}')[1] == "bad_arg"
    assert reg.call("sort", '{"op": "sort", "items": "1,x"}')[1] == "bad_args"
    assert reg.call("sort", json.dumps({"op": "sort", "items": ",".join(["1"] * 40)}))[1] == "items_range"


def test_closed_loop_with_compiled_calc(nets):
    calc, srt = nets
    rng = np.random.default_rng(3)
    for mode in ("direct", "actor"):
        res, m = AS.one(LAY, COD, rng, mode=mode, recv="recv_wait", tools=[calc, srt])
        assert res.status == "answered" and res.answer == str(m["want"])
        assert all(e["definition"]["where"] == "compiled-net:numpy" for e in res.trace if e["ev"] == "call")


# ---- a real tokenizer as the codec ----

@pytest.fixture(scope="module")
def prepared_tok(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from tests.test_hybrid_decode import SMALL, make_ckpt
    run = tmp_path_factory.mktemp("act_tok_src")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=V0, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(['solve: (12 add 5) mul (3 sub 1) {"a": 1, "op": "add", "b": 2} calc'] * 50, tr)
    assert tk.get_vocab_size() <= V0 and tk.token_to_id("<|endoftext|>") == 0
    tk.save(str(run / "tokenizer.json"))
    src = make_ckpt(run, [V0] + SMALL[1:7] + [64])
    out = tmp_path_factory.mktemp("act_tok_run") / "step_00001"
    A.prepare(src, out, log=lambda s: None)
    return out


def test_tokenizer_codec_and_traces(prepared_tok, tmp_path):
    lay, cod = A.layout_of(prepared_tok), A.codec_for(prepared_tok)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(prepared_tok / "tokenizer.json"))
    assert [tk.token_to_id(t) for t in lay.tokens()] == list(range(lay.v0, lay.V))   # the block in the tokenizer
    ids = cod.encode("x <|act_ret|> y")
    assert ids and max(ids) < lay.v0                    # field text never becomes an act token
    res, m = AS.one(lay, cod, np.random.default_rng(2), mode="actor", recv="poll")
    assert res.status == "answered" and res.answer == str(m["want"])
    A.write_sft(tmp_path, A.documents(res))
    assert np.fromfile(tmp_path / "train.bin", np.uint16).max() < lay.V


# ---- tools from descriptions: randomized definitions, a held-out-family split ----

def test_tooldesc_split_reproducible_and_disjoint():
    from tfs import act_tooldesc as TD
    sp = TD.make_split(0, ["text"], ["rev_list"])
    assert sp == TD.make_split(0, ["text"], ["rev_list"])
    assert set(sp["heldout_families"]) == {"upper", "length", "rev_list"}
    assert not set(sp["train_families"]) & set(sp["heldout_families"])
    assert set(sp["train_families"]) | set(sp["heldout_families"]) == set(TD.FAMILIES)
    with pytest.raises(ValueError):
        TD.make_split(0, ["arith", "list", "text"])


def test_tooldesc_episodes(nets):
    from tfs import act_tooldesc as TD
    calc, srt = nets
    sp = TD.make_split(0, ["text"])
    be = {"calc": calc, "sort": srt}
    rng = np.random.default_rng(11)
    names, ids = set(), set()
    for which in ("train", "heldout"):
        for _ in range(12):
            res, m = TD.episode(LAY, COD, rng, sp, which, be)
            assert res.status == "answered" and res.answer == m["want"], (res.answer, m)
            fam_side = sp["train_families" if which == "train" else "heldout_families"]
            assert set(m["families"]) <= set(fam_side)                 # never across the split, distractors too
            lst = [e for e in res.trace if e["ev"] == "tools"][0]["listing"]
            assert {d["id"] for d in lst} >= {m["id"]} and all("input_schema" in d and d["description"] for d in lst)
            call = [e for e in res.trace if e["ev"] == "call"][0]
            assert call["tool"] == m["tool"] and call["id"] == m["id"]
            if FAMILIES_BACKEND[m["target"]] != "host":
                assert call["definition"]["where"] == "compiled-net:numpy"
            names.add(m["tool"])
            ids.add(m["id"])
    assert len(names) == len(ids) == 24                                 # fresh definitions every episode


FAMILIES_BACKEND = {f: v[4] for f, v in __import__("tfs.act_tooldesc", fromlist=["FAMILIES"]).FAMILIES.items()}


# ---- regressions (review fixes) ----

def test_backend_exceptions_are_contained():
    def boom(kind):
        def fn(x):
            raise {"type": TypeError, "key": KeyError, "os": OSError}[kind]("secret detail")
        return fn
    reg = RT.Registry([RT.ToolSpec(f"t_{k}", "fails", {"x": "int"}, "int", boom(k)) for k in ("type", "key", "os")])
    for k, exc in (("type", "TypeError"), ("key", "KeyError"), ("os", "OSError")):
        ok, text, rec = reg.call(f"t_{k}", '{"x": 1}')
        assert (ok, text, rec["exception"]) == (False, "tool_failed", exc) and "secret" not in json.dumps(rec)
    call = toks("::call", '{"tool":"t_os","arguments":{"x":1}}', "::end")
    res = RT.Scheduler(scripted({0: call * 3 + toks("::answer", "r", "::end")}), reg, COD, LAY,
                       RT.Limits(max_tool_calls=2)).run("t")
    assert [e.get("error") for e in res.trace if e["ev"] == "call"] == ["tool_failed", "tool_failed", "tool_budget"]


def test_long_results_and_listings_are_errors_not_cuts():
    long = RT.ToolSpec("long", "a long result", {"n": "int"}, "str", lambda n: "y" * n, max_result=50)
    reg = RT.Registry([long])
    assert reg.call("long", '{"n": 51}')[1] == "result_too_long" and reg.call("long", '{"n": 50}')[0]
    call = toks("::call", '{"tool":"long","arguments":{"n":40}}', "::end")
    res = RT.Scheduler(scripted({0: toks("::tools") + call + toks("::answer", "r", "::end")}), reg, COD, LAY,
                       RT.Limits(max_reply=30)).run("t")
    errs = [e for e in res.trace if e["ev"] == "reply_error"]
    assert [e["error"] for e in errs] == ["ret_too_long", "ret_too_long"]       # the listing, then the result
    rt = [t for t, w in res.actors[0].context if w == "runtime"]
    assert rt.count(LAY.ERR) == 2 and rt.count(LAY.RET) == 0 and COD.decode(rt[1:rt.index(LAY.END)]) == "ret_too_long"


def test_terminal_paths_release_each_actor_once(prepared):
    _, step = prepared
    for lim in (RT.Limits(max_context=40), RT.Limits(max_model_tokens=25, max_context=63)):
        pol = RT.RefPolicy(step)
        rel = []
        orig = pol.release
        pol.release = lambda st, _o=orig: (rel.append(id(st)), _o(st))
        seqs = {0: toks("::spawn", "sub", "::end") + toks("::recv") * 100, 1: toks("::recv") * 100}
        sch = RT.Scheduler(RT.ScriptPolicy(lambda a: seqs[a.id].pop(0)), RT.Registry([]), COD, LAY, lim)
        sch.p = type("P", (), {"latent": False, "new": lambda s: pol.new(), "release": lambda s, st: pol.release(st),
                               "choose": lambda s, st, f, d, a: seqs[a.id].pop(0)})()
        res = sch.run("t")
        assert res.status in ("context", "budget") and len(res.actors) == 2
        assert len(rel) == len(set(rel)) == 2 and pol.live == 0 and all(a.released for a in res.actors)


def test_browse_query_entities_and_hidden_text():
    pages = {"/q?x=1&y=2": "<p>A &amp;lt; B &lt; C</p><script>alert('no')</script><style>p{}</style>"
                           "<a href='/n?k=v'>next</a>"}

    def respond(path):
        b = pages.get(path)
        if b is None:
            return b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        return b"HTTP/1.1 200 OK\r\n\r\n" + b.encode()
    reg = RT.Registry([RT.browse_tool(RT.SiteTransport("https://t.test", respond), ["https://t.test"])])
    ok, text, _ = reg.call("browse", json.dumps({"url": "https://t.test/q?x=1&y=2"}))
    assert ok and "A &lt; B < C" in text                     # the query kept; entities decoded once
    assert "alert" not in text and "p{}" not in text and "[1]https://t.test/n?k=v" in text
    assert reg.call("browse", json.dumps({"url": "https://t.test/q"}))[1] == "http_404"


def test_heldout_is_eval_only_and_runs_split_whole(tmp_path):
    import subprocess
    sp = tmp_path / "split.json"
    py = [sys.executable, "-m", "tfs.act_tooldesc"]
    kw = dict(cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert subprocess.run(py + ["split", str(sp), "--heldout-groups", "text"], **kw).returncode == 0
    r = subprocess.run(py + ["data", str(tmp_path / "h"), "--split", str(sp), "--which", "heldout", "--n", "5",
                             "--v0", "300"], **kw)
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(tmp_path / "h")) == ["eval.bin", "eval.mask.bin", "meta.json", "tooldesc_meta.json"]
    assert json.loads((tmp_path / "h" / "meta.json").read_text())["dtype"] == "uint16"
    with pytest.raises(ValueError):
        A.write_sft(tmp_path / "h", [([1], [1])])
    (tmp_path / "t").mkdir()
    A.write_sft(tmp_path / "t", [([1], [1])])
    with pytest.raises(ValueError):
        A.write_eval(tmp_path / "t", [([1], [1])])
    tr, va = A.split_runs([[("p0",), ("c0",)], [("p1",)], [("p2",), ("c2",)]], every=2)
    assert va == [("p0",), ("c0",), ("p2",), ("c2",)] and tr == [("p1",)]
    arith = tmp_path / "arith.json"
    arith.write_text(json.dumps({"heldout_families": ["mul"]}))
    r = subprocess.run([sys.executable, "-m", "tfs.act_sft", str(tmp_path / "s"), "--v0", "300", "--n", "2",
                        "--split", str(arith)], **kw)
    assert r.returncode != 0 and "cross-generator leak" in r.stderr


def test_prepare_refuses_before_copying(prepared, tmp_path):
    src, _ = prepared
    before = sorted(os.listdir(src))
    for out in (src / "nested" / "step_00001", src):
        with pytest.raises(ValueError):
            A.prepare(src, out, log=lambda s: None)
    with pytest.raises(ValueError):
        A.prepare(src, src.parent / "step_00002", log=lambda s: None)     # the source run's cfg.npy
    assert sorted(os.listdir(src)) == before and not (src.parent / "step_00002").exists()


def test_tokenizer_codec_refuses_every_added_token(tmp_path):
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(["hello world <s> magic"] * 20, trainers.BpeTrainer(
        vocab_size=280, special_tokens=["<|endoftext|>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.add_tokens([AddedToken("magic", special=False)])
    tk.save(str(tmp_path / "tokenizer.json"))
    cod = A.TokenizerCodec(tmp_path / "tokenizer.json", v0=300)
    added = set(tk.get_added_tokens_decoder())
    for text in ("<s> hi </s>", "x <|endoftext|> y", "<|act_ret|>"):
        ids = cod.encode(text)
        assert ids and not set(ids) & added and cod.decode(ids) == text      # ordinary text, round trip
    assert cod.encode("hello world")
    with pytest.raises(ValueError):
        cod.encode("say magic")                                              # a non-special added token
    seqs = {0: toks("::call", '{"tool":"m","arguments":{}}', "::end", "::answer", "r", "::end")}
    reg = RT.Registry([RT.ToolSpec("m", "returns an added token", {}, "str", lambda: "magic")])

    class C:                                     # bytes for the model's own fields, the tokenizer for runtime text
        def encode(self, s):
            cod.encode(s)
            return COD.encode(s)

        def decode(self, ids):
            return COD.decode(ids)
    res = RT.Scheduler(scripted(seqs), reg, C(), LAY).run("t")
    assert [e["error"] for e in res.trace if e["ev"] == "reply_error"] == ["unencodable"]


# ---- latent reason_more (tern/intref_latent.py; the compiled decoder's serve `reason`) ----

LATENT_BIN = os.environ.get("TERN_ACT_LATENT_BIN")
needs_latent_bin = pytest.mark.skipif(not LATENT_BIN, reason="opt-in: TERN_ACT_LATENT_BIN=hybrid_int_gen with the "
                                      "latent serve requests (TERN_DEVICE as set, default cpu)")
TH = LAY.THINK


@pytest.fixture(scope="module")
def latent_step_dir(prepared, tmp_path_factory):
    """The prepared checkpoint plus STEP/latent/ (random UNTRAINED parameters, kmax 2): a copy, the original kept."""
    import shutil
    from tern import intref_hybrid_decode as HD
    from tern import intref_latent as LT
    _, step = prepared
    run = tmp_path_factory.mktemp("act_lat") / "run"
    shutil.copytree(step.parent, run)                 # the run (cfg, tokenizer) with its step
    out = run / step.name
    cfg, _ = HD.load_params(str(out))
    LT.save(LT.make_params(cfg, 0, kmax=2, init="random", seed=3, scale=0.3), out)
    return out


def thinks(res):
    return [(e["actor"], e["latent"], e.get("error"), e.get("k"), e.get("total"))
            for e in res.trace if e["ev"] == "think"]


def test_reference_latent_capability_and_masks(prepared, latent_step_dir):
    """Old checkpoint: latent False, think masked, a step refused; with STEP/latent/: latent True and think is a
    choice outside an action (still masked inside one, as every opener)."""
    _, step = prepared
    old, new = RT.RefPolicy(step), RT.RefPolicy(latent_step_dir)
    assert old.latent is False and new.latent is True
    with pytest.raises(RT.Unsupported):
        old.latent_step(old.new())
    for pol, masked in ((old, True), (new, False)):
        sch = RT.Scheduler(pol, RT.Registry([RT.calc_tool()]), COD, LAY, RT.Limits(max_context=63))
        sch.actors, sch.trace, sch.ready, sch.turn = [], [], deque(), 0
        a = sch._new(-1, 0, "x")
        assert (TH in sch._disallowed(a)) is masked
        a.parser.feed(LAY.ids["call"])
        assert TH in sch._disallowed(a)
        sch._release(a)


def test_reference_think_is_a_latent_step_not_a_token(latent_step_dir):
    """A chosen think is intercepted before any commit: no context token, no position, the next choice is the argmax
    of the step's logits (the same head: V = LAY.V, no gate); kmax (2) refuses the third step, which is then committed
    and answered latent_budget; a real token resets k; every step is counted in model_tokens; z is the actor's."""
    pol = RT.RefPolicy(latent_step_dir, mask=False)
    ctx, res = transcript(pol, script={0: [TH, TH, TH, None, TH, None, None]}, n=24)
    assert thinks(res) == [(0, True, None, 1, 1), (0, True, None, 2, 2), (0, False, "latent_budget", None, None),
                           (0, True, None, 1, 3)]
    root = res.actors[0]
    assert ctx[0].count(TH) == 1                                  # only the refused one
    i = ctx[0].index(TH)
    assert ctx[0][i + 1] == LAY.ids["err"] and COD.decode(ctx[0][i + 2:i + 2 + 13]) == "latent_budget"
    model = sum(1 for a in res.actors for _, w in a.context if w == "model")
    assert res.trace[-1]["model_tokens"] == model + 3 and res.trace[-1]["latent_steps"] == 3
    assert root.latent_steps == 3 and root.state["lat"].total == 3 and root.state["lat"].z.any()

    # the same run by hand with tern/intref_latent.py (no scheduler): X = the argmax after the refused think's reply,
    # Y = the argmax of the 3rd step's logits (a choice read from a latent step, nothing fed between)
    from tern import intref_hybrid_decode as HD
    from tern import intref_latent as LT
    cfg, par = HD.load_params(str(latent_step_dir))
    lp, d = LT.load(str(latent_step_dir), cfg), HD.Decoder(cfg, par)
    st = LT.new_state(cfg)
    who = [w for _, w in root.context]
    x = who.index("model", i + 1)
    assert ctx[0][x + 1] != TH and who[x + 1] == "model"
    LT.apply(d, lp, st)
    d.prefill(np.asarray(ctx[0][:i], np.int64).reshape(-1, 1))
    for _ in range(2):
        LT.reason_step(d, lp, st)
    LT.commit(st)
    LT.apply(d, lp, st)
    lg = d.prefill(np.asarray(ctx[0][i:x], np.int64).reshape(-1, 1))
    assert int(np.argmax(np.asarray(lg[0], np.int64))) == ctx[0][x]
    LT.commit(st)
    LT.apply(d, lp, st)
    d.prefill(np.asarray([ctx[0][x]], np.int64).reshape(-1, 1))
    lg = LT.reason_step(d, lp, st)
    assert lg.shape[-1] == LAY.V and int(np.argmax(np.asarray(lg[0], np.int64))) == ctx[0][x + 1]
    assert np.array_equal(st.z, root.state["lat"].z) or root.state["lat"].total > st.total


def test_global_latent_budget_and_accounting(latent_step_dir):
    pol = RT.RefPolicy(latent_step_dir, mask=False)
    _, res = transcript(pol, script={0: [TH, None, TH, None, TH]}, n=20,
                        limits=RT.Limits(max_model_tokens=20, max_context=63, quantum=3, max_latent_steps=2))
    assert [x[1:3] for x in thinks(res)] == [(True, None), (True, None), (False, "latent_budget")]
    _, res = transcript(pol, script={0: [TH, TH, TH]}, n=2)
    assert res.status == "budget" and res.trace[-1]["model_tokens"] == 2 and res.trace[-1]["latent_steps"] == 2


def test_serve_without_latent_is_graceful(prepared, latent_step_dir):
    """tests/act_fake_serve.py has no `latent` request (as an older binary): latent False, think committed and
    answered unsupported_latent; the run goes on."""
    for step in (prepared[1], latent_step_dir):
        sp = RT.ServePolicy(*serve_cmd("fake", step), timeout=60)
        try:
            assert sp.latent is False and sp.latent_info == {"protocol": "absent"}
            ctx, res = transcript(sp, script={0: [TH]}, n=12)
        finally:
            sp.close()
        assert thinks(res) == [(0, False, "unsupported_latent", None, None)] and ctx[0].count(TH) == 1


@needs_latent_bin
def test_compiled_latent_capability_query(prepared, latent_step_dir):
    """The compiled decoder's `latent` request: 0 for an old checkpoint (think unsupported), 1 with STEP/latent/."""
    for step, want in ((prepared[1], False), (latent_step_dir, True)):
        sp = RT.ServePolicy([LATENT_BIN, str(step)], env=serve_env(), timeout=120)
        try:
            assert sp.latent is want and sp.latent_info["version"] == 1
            if want:
                assert sp.latent_info["kmax"] == 2 and sp.latent_info["layer"] == 0
            else:
                with pytest.raises(RT.Unsupported):
                    sp.latent_step(sp.new())
        finally:
            sp.close()


@needs_latent_bin
@pytest.mark.parametrize("spawn", [False, True])
def test_compiled_latent_matches_reference(latent_step_dir, spawn):
    """ServePolicy on the compiled decoder (its own `reason`: z, re-encoding, budgets; z saved / loaded with each
    actor's cache by save / load PRE_latent.npy) against RefPolicy(mask=False) on tern/intref_latent.py: the same
    contexts, the same think events (k, total), repeated steps, a kmax refusal, and with spawn two actors switched."""
    script = {0: [TH, TH, TH, None, TH, None, TH], 1: [TH, None, TH, TH, TH]}
    lim = RT.Limits(max_model_tokens=48, max_context=63, quantum=3)
    ctx_ref, res_ref = transcript(RT.RefPolicy(latent_step_dir, mask=False), spawn=spawn, script=script, limits=lim)
    sp = RT.ServePolicy([LATENT_BIN, str(latent_step_dir)], env=serve_env(), timeout=120)
    try:
        assert sp.latent is True
        ctx_srv, res_srv = transcript(sp, spawn=spawn, script=script, limits=lim)
        if spawn:
            assert len(ctx_ref) >= 2 and sp.saves > 0 and sp.loads > 0
    finally:
        sp.close()
    t_ref, t_srv = thinks(res_ref), thinks(res_srv)
    assert sum(1 for x in t_ref if x[1]) >= (6 if spawn else 4)
    assert any(x[2] == "latent_budget" for x in t_ref)
    assert t_srv == t_ref and ctx_srv == ctx_ref
    assert res_srv.trace[-1]["latent_steps"] == res_ref.trace[-1]["latent_steps"]
