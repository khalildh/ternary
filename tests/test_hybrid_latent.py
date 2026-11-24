"""Latent reason_more (tern/intref_latent.py, docs/latent_reason.md) on a deterministic random tiny checkpoint: the
recurrence's equation against the decoder's steering semantics, the guarantees (no token consumed, no position or
slot added, layers <= `layer` bit-identical, zero parameters = the plain decoder), budgets, actor isolation, state
save / load, refusal without parameters or with user steering. Opt-in compiled cases (TERN_DEVICE=cpu set here):
TERN_LATENT_SERVE_BIN=hybrid_int_gen built from this examples/hybrid_int_gen.tern runs the recurrence ITSELF (serve=1
`reason`: its own update, re-encoding, budgets, save / load / reset) against the reference; TERN_LATENT_GEN_BIN runs
the steered forward given the reference's z. The GPU route is NOT run by these tests."""

import copy
import os
import subprocess

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern import intref_latent as LT
from tests.test_hybrid_decode import SMALL, make_ckpt

PROMPT = [0, 5, 69, 12, 12, 40, 3, 7]
LAYER = 0


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    return make_ckpt(tmp_path_factory.mktemp("lat"), SMALL[:7] + [32])


def dec_of(step, steer=None):
    cfg, par = HD.load_params(str(step))
    return cfg, HD.Decoder(cfg, par)


def fed(step, toks):
    cfg, d = dec_of(step)
    lg = d.prefill(np.asarray(toks).reshape(-1, 1))
    return cfg, d, lg


def snap(d):
    return [a.copy() for a in (d.KT, d.VT, d.KS, d.VS)]


def test_no_parameters_is_unsupported(step):
    cfg, d, _ = fed(step, PROMPT)
    lp = LT.load(step, cfg)
    assert lp is None
    with pytest.raises(LT.Unsupported):
        LT.reason_step(d, lp, LT.new_state(cfg))


def test_zero_parameters_are_the_plain_decoder(step):
    cfg, d, lg0 = fed(step, PROMPT)
    lp = LT.make_params(cfg, LAYER, kmax=3, init="zero")
    st = LT.new_state(cfg)
    kv, p = snap(d), d.pos
    for _ in range(3):
        lg = LT.reason_step(d, lp, st)
        assert np.array_equal(lg, lg0) and d.pos == p and not st.z.any() and d.steer is None
        assert all(np.array_equal(a, b) for a, b in zip(kv, snap(d)))


def test_reason_step_is_the_steered_reencoding(step):
    """One step: z1 = lin(inorm(h0)); logits = the decoder fed PROMPT[:-1] plain, then PROMPT[-1] at p - 1 steered by
    z1 (Decoder.steer): no slot added, pos unchanged, layers <= LAYER's K / V bit-identical, slots >= p untouched."""
    cfg, d, lg0 = fed(step, PROMPT)
    lp = LT.make_params(cfg, LAYER, kmax=4, init="random", seed=1, scale=0.3)
    st = LT.new_state(cfg)
    kv, p = snap(d), d.pos
    lg1 = LT.reason_step(d, lp, st)
    assert d.pos == p == len(PROMPT) and st.z.any() and st.k == 1
    _, ref = dec_of(step)
    ref.prefill(np.asarray(PROMPT[:-1]).reshape(-1, 1))
    ref.steer = {LAYER: st.z}
    assert np.array_equal(ref.step([PROMPT[-1]]), lg1)
    assert not np.array_equal(lg1, lg0)                       # an untrained random recurrence changes the choice
    after = snap(d)
    for a, b in zip(kv, after):
        assert np.array_equal(a[:LAYER + 1], b[:LAYER + 1])   # layers <= LAYER: unchanged
        assert np.array_equal(a[:, :p - 1], b[:, :p - 1])     # earlier slots: unchanged
        assert np.array_equal(a[:, p:], b[:, p:])             # no slot past the committed ones written
    # a second step reads h1 (the re-encoding's final residual)
    z1 = st.z.copy()
    lg2 = LT.reason_step(d, lp, st)
    assert d.pos == p and st.k == 2 and not np.array_equal(st.z, z1)
    ref2 = dec_of(step)[1]
    ref2.prefill(np.asarray(PROMPT[:-1]).reshape(-1, 1))
    ref2.steer = {LAYER: st.z}
    assert np.array_equal(ref2.step([PROMPT[-1]]), lg2)


def test_commit_steers_following_tokens_and_budget(step):
    cfg, d, _ = fed(step, PROMPT)
    lp = LT.make_params(cfg, LAYER, kmax=2, init="random", seed=2, scale=0.3)
    st = LT.new_state(cfg, total_max=3)
    LT.reason_step(d, lp, st)
    LT.reason_step(d, lp, st)
    with pytest.raises(LT.LatentBudget):
        LT.reason_step(d, lp, st)                             # kmax between commits
    t = 9                                                     # any real token
    LT.commit(st)
    LT.apply(d, lp, st)
    lg = d.step([t])                                          # the committed token, steered by z
    _, ref = dec_of(step)
    ref.prefill(np.asarray(PROMPT[:-1]).reshape(-1, 1))
    ref.steer = {LAYER: st.z}                                 # steering from p - 1 on (hybrid_int_gen start=p-1)
    ref.step([PROMPT[-1]])
    assert np.array_equal(ref.step([t]), lg) and d.pos == len(PROMPT) + 1
    LT.reason_step(d, lp, st)                                 # total 3 = total_max
    LT.commit(st)
    with pytest.raises(LT.LatentBudget):
        LT.reason_step(d, lp, st)
    LT.reset(d, st)
    assert d.steer is None and not st.z.any()


def test_actors_isolated_and_state_save_load(step):
    """Two actors on one weight set (copy.copy with private caches, as tfs/act_rt.py RefPolicy.new): a's latent steps
    never change b's logits; a's state + cache saved and restored continue identically."""
    cfg, t = dec_of(step)
    lp = LT.make_params(cfg, LAYER, kmax=4, init="random", seed=3, scale=0.3)

    def actor():
        d = copy.copy(t)
        d.KT, d.VT, d.KS, d.VS = (np.zeros_like(x) for x in (t.KT, t.VT, t.KS, t.VS))
        d.pos = 0
        return d
    a, b = actor(), actor()
    sa, sb = LT.new_state(cfg), LT.new_state(cfg)
    a.prefill(np.asarray(PROMPT).reshape(-1, 1))
    lb0 = b.prefill(np.asarray(PROMPT[:5]).reshape(-1, 1))
    LT.reason_step(a, lp, sa)
    saved = (LT.State.from_arrays(sa.to_arrays()), snap(a), a.pos, a.xlast.copy(), a.tlast.copy())
    lga = LT.reason_step(a, lp, sa)
    assert not sb.z.any() and b.steer is None and b.pos == 5
    LT.apply(b, lp, sb)
    assert np.array_equal(b.step([PROMPT[5]]), dec_of(step)[1].prefill(np.asarray(PROMPT[:6]).reshape(-1, 1)))
    with pytest.raises(LT.Unsupported):                       # b's decoder is not steered by a's state
        LT.apply(a, lp, sb)
    c = actor()
    st, kv, c.pos, c.xlast, c.tlast = saved
    c.KT, c.VT, c.KS, c.VS = kv
    assert np.array_equal(LT.reason_step(c, lp, st), lga)
    assert lb0 is not None


def test_user_steering_is_refused(step):
    cfg, d, _ = fed(step, PROMPT)
    d.steer = {1: np.ones(cfg.D, np.int64)}
    lp = LT.make_params(cfg, LAYER, init="random", seed=4)
    with pytest.raises(LT.Unsupported):
        LT.reason_step(d, lp, LT.new_state(cfg))


def test_params_files_and_versioning(step, tmp_path):
    cfg, _ = dec_of(step)
    lp = LT.make_params(cfg, LAYER, kmax=5, init="random", seed=5)
    d = tmp_path / "step_x"
    d.mkdir()
    LT.save(lp, d)
    with pytest.raises(FileExistsError):
        LT.save(lp, d)
    q = LT.load(d, cfg)
    assert q.layer == LAYER and q.kmax == 5 and q.trained is False
    assert np.array_equal(q.P, lp.P) and np.array_equal(q.e, lp.e) and np.array_equal(q.g, lp.g)
    m = (d / "latent" / "latent.json")
    m.write_text(m.read_text().replace('"version": 1', '"version": 9'))
    with pytest.raises(LT.Unsupported):
        LT.load(d, cfg)
    with pytest.raises(ValueError):
        LT.make_params(cfg, cfg.NL, init="zero")
    with pytest.raises(ValueError):
        LT.make_params(cfg, 0, kmax=LT.KMAX_LIMIT + 1)


GEN_BIN = os.environ.get("TERN_LATENT_GEN_BIN")


@pytest.mark.skipif(not GEN_BIN, reason="opt-in: TERN_LATENT_GEN_BIN=compiled hybrid_int_gen (run on the CPU)")
@pytest.mark.parametrize("seed", [1, 7])
def test_latent_forward_compiled_cpu(step, tmp_path, seed):
    """The latent forward on the compiled decoder (examples/hybrid_int_gen.tern steer=F start=p-1, TERN_DEVICE=cpu)
    against the reference: z from the reference recurrence (two steps), then greedy tokens under z. The compiled
    decoder computes the steered re-encoding and every later steered step; the z update itself is the reference's
    (the compiled update and a serve `reason` op are not implemented: docs/latent_reason.md "Missing")."""
    cfg, d, _ = fed(step, PROMPT)
    lp = LT.make_params(cfg, LAYER, kmax=4, init="random", seed=seed, scale=0.3)
    st = LT.new_state(cfg)
    LT.reason_step(d, lp, st)
    lg = LT.reason_step(d, lp, st)
    out = [int(np.argmax(np.asarray(lg[0], np.int64)))]
    for _ in range(3):
        out.append(int(np.argmax(np.asarray(d.step([out[-1]])[0], np.int64))))
    f = tmp_path / "z.npy"
    np.save(f, LT.steer_file_rows(cfg, lp, st))
    r = subprocess.run([GEN_BIN, str(step), "ids=" + ",".join(map(str, PROMPT)), "n=4", "temp=0", "topk=0", "seed=1",
                        "stop=-1", "out=ids", f"steer={f}", f"start={len(PROMPT) - 1}"], capture_output=True,
                       text=True, timeout=120, stdin=subprocess.DEVNULL, env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("[0] "))
    assert [int(t) for t in line[4:].split(",") if t] == out


# ---- the compiled decoder's own recurrence: hybrid_int_gen serve=1 `reason` (opt-in, CPU) ----

SERVE_BIN = os.environ.get("TERN_LATENT_SERVE_BIN")
needs_serve = pytest.mark.skipif(not SERVE_BIN, reason="opt-in: TERN_LATENT_SERVE_BIN=hybrid_int_gen built from this "
                                 "examples/hybrid_int_gen.tern (run with TERN_DEVICE=cpu)")
P2 = [0, 9, 33, 4, 61]


def serve(step, cmds, binary=None):
    """One serve=1 process (TERN_DEVICE=cpu), the requests at once (stdin closed after `quit`): its stdout lines."""
    r = subprocess.run([binary or SERVE_BIN, str(step), "serve=1"], input="\n".join(cmds + ["quit"]) + "\n",
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.splitlines()


def gen(ids, keep=0, n=1):
    return f"gen keep={keep} ids={','.join(map(str, ids))} n={n} temp=0 topk=0 seed=1 stop=-1"


def reasons(lines):
    """(argmax, sum of the logits, sum (i + 1) z_i) of each `reason` reply, and the error lines."""
    out, errs = [], [ln for ln in lines if ln.startswith("error")]
    for i, ln in enumerate(lines):
        if ln.startswith("end reason"):
            f = ln.split()
            out.append((int(lines[i - 1].split()[1]), int(f[4]), int(f[5])))
    return out, errs


def gens(lines):
    """The token lists of each `gen` reply."""
    out, cur = [], []
    for ln in lines:
        if ln.startswith("prefill"):
            cur = []
        elif ln.startswith("t "):
            cur.append(int(ln.split()[1]))
        elif ln.startswith("end "):
            if not ln.startswith("end reason"):
                out.append(cur)
            cur = []
    return out


def ref_reason(d, lp, st):
    lg = np.asarray(LT.reason_step(d, lp, st)[0], np.int64)
    return int(np.argmax(lg)), int(lg.sum()), int((st.z * (np.arange(len(st.z)) + 1)).sum())


def ref_greedy(d, lp, st, first, n):
    """Feed `first` (a commit, steered by z), then n - 1 greedy tokens: the n tokens chosen (serve gen's)."""
    LT.commit(st)
    LT.apply(d, lp, st)
    out = [int(np.argmax(np.asarray(d.step([first])[0], np.int64)))]
    while len(out) < n:
        out.append(int(np.argmax(np.asarray(d.step([out[-1]])[0], np.int64))))
    return out


@pytest.fixture(scope="module", params=[(1, 0), (7, 1)], ids=["seed1_layer0", "seed7_layer1"])
def lstep(tmp_path_factory, request):
    seed, layer = request.param
    run = tmp_path_factory.mktemp("latc")
    step = make_ckpt(run, SMALL[:7] + [32])
    cfg, _ = dec_of(step)
    lp = LT.make_params(cfg, layer, kmax=3, init="random", seed=seed, scale=0.3)
    LT.save(lp, step)
    return step, LT.load(step, cfg)


@needs_serve
def test_compiled_reason_matches_reference(lstep):
    """The compiled update (inorm + lin of the captured h, z clamped) and re-encoding: every step's argmax, logit sum
    and z checksum equal the reference's; kmax refuses the 4th step; a commit (gen) resets k, its tokens are steered
    by z as the reference's, and reasoning after it continues in parity."""
    step, lp = lstep
    cfg, d, _ = fed(step, PROMPT)
    st = LT.new_state(cfg)
    ref = [ref_reason(d, lp, st) for _ in range(3)]
    tok = ref[-1][0]
    g = ref_greedy(d, lp, st, tok, 3)
    ref += [ref_reason(d, lp, st) for _ in range(2)]
    lines = serve(step, ["latent", gen(PROMPT)] + ["reason"] * 4 + [gen([tok], len(PROMPT), 3)] + ["reason"] * 2
                  + ["latent"])
    got, errs = reasons(lines)
    assert lines[1].split()[:4] == ["latent", "1", str(lp.layer), "3"]
    assert got == ref and len(errs) == 1 and errs[0].startswith("error latent_budget")
    assert gens(lines)[1] == g
    assert lines[-1].split()[4:6] == ["2", "5"]                 # k since the commit, total


@needs_serve
def test_compiled_actor_save_load_isolation(lstep, tmp_path):
    """Two actors in one serve process: A reasons, is saved (cache + PRE_latent.npy), B runs from a reset, A is loaded
    and reasons on: A's steps equal one uninterrupted reference actor's; B's steps start from z = 0."""
    step, lp = lstep
    cfg, da, _ = fed(step, PROMPT)
    sa = LT.new_state(cfg)
    ra = [ref_reason(da, lp, sa) for _ in range(3)]
    _, db, _ = fed(step, P2)
    sb = LT.new_state(cfg)
    rb = [ref_reason(db, lp, sb)]
    a, b = tmp_path / "a", tmp_path / "b"
    lines = serve(step, [gen(PROMPT), "reason", f"save pre={a}", "reset", gen(P2), "reason", f"save pre={b}",
                         f"load pre={a}", "reason", "reason", f"load pre={b}", "latent"])
    got, errs = reasons(lines)
    assert not errs and got == [ra[0], rb[0], ra[1], ra[2]]
    assert lines[-1].split()[4:8] == ["1", "1", "256", "1"]     # B's k, total, total_max, h valid after its load


@needs_serve
def test_compiled_latent_reset_and_steer_refusal(lstep):
    step, lp = lstep
    cfg, d, _ = fed(step, PROMPT)
    st = LT.new_state(cfg)
    r1 = ref_reason(d, lp, st)
    LT.reset(d, st)
    g = ref_greedy(d, lp, st, r1[0], 2)                         # z = 0: the plain decoder's continuation
    lines = serve(step, [gen(PROMPT), "reason", f"gen keep={len(PROMPT)} ids=1 n=1 steer=/nonexistent.npy",
                         "latent_reset", gen([r1[0]], len(PROMPT), 2)])
    errs = [ln for ln in lines if ln.startswith("error")]
    assert len(errs) == 1 and "latent state steers" in errs[0]
    assert gens(lines)[1] == g


@needs_serve
def test_compiled_old_checkpoint_unchanged(step):
    """A checkpoint without latent/: `reason` is refused (never a thought token) and gen's tokens are those of the
    reference (the plain decoder: default inference unchanged)."""
    cfg, d, lg = fed(step, PROMPT)
    out = [int(np.argmax(np.asarray(lg[0], np.int64)))]
    for _ in range(4):
        out.append(int(np.argmax(np.asarray(d.step([out[-1]])[0], np.int64))))
    lines = serve(step, ["latent", gen(PROMPT, n=5), "reason", "latent_reset"])
    assert lines[1].split()[1] == "0" and gens(lines) == [out]
    assert any(ln.startswith("error latent unsupported") for ln in lines)


@needs_serve
def test_compiled_reason_commits_nothing(lstep, tmp_path):
    """A reason step caches no token: `end reason` reports p, a gen asking to keep p + 1 is refused, save writes p
    positions (and the state, h valid), and a gen after it continues from p exactly as the reference's commit."""
    step, lp = lstep
    p = len(PROMPT)
    cfg, d, _ = fed(step, PROMPT)
    st = LT.new_state(cfg)
    r = ref_reason(d, lp, st)
    g = ref_greedy(d, lp, st, 3, 2)
    pre = tmp_path / "x"
    lines = serve(step, [gen(PROMPT), "reason", f"gen keep={p + 1} ids=3 n=1 temp=0 topk=0 seed=1 stop=-1",
                         f"save pre={pre}", gen([3], p, 2)])
    got, errs = reasons(lines)
    assert got == [r] and next(ln for ln in lines if ln.startswith("end reason")).split()[-1] == str(p)
    assert len(errs) == 1 and errs[0].startswith(f"error keep={p + 1}")
    assert next(ln for ln in lines if ln.startswith("saved")).split()[1] == str(p)
    s = np.load(f"{pre}_latent.npy")
    assert list(s[:7]) == [LT.VERSION, 1, 1, 256, 1, lp.layer, p] and len(s) == 8 + 2 * cfg.D
    assert gens(lines)[1] == g


def test_two_level_head_parameters_supported():
    class C:
        D, NL, NG = 32, 2, 16
    assert LT.make_params(C, 0).P.shape == (32, 32)
    assert LT.make_trit_params(C, 0).quantization == "trit"


def test_serve_source_device_contract():
    """Source checks of the compiled route (the GPU's is not run here): h is read with a tensor op (slice +
    contiguous, which waits for queued GPU work) from d.X.X[NL], the re-encoding runs the decoder's own feed with the
    full head (set_lazy false), a two-level head reports no latent support, and the update is host tensor ops."""
    from ternary.paths import ROOT
    src = (ROOT / "examples" / "hybrid_int_gen.tern").read_text()
    body = src[src.index("fn serve_reason"):src.index("fn lat_save")]
    cap = src[src.index("fn lat_capture"):src.index("fn serve_reason")]
    assert "contiguous(D.X.X[c.NL][0..1])" in cap
    assert body.index("Dec.set_lazy(D, false)") < body.index("Dec.feed(D, [row_ids(cached[p - 1])])")
    assert "HM.inorm(" in body and "HM.lin(" in body and "push(cached" not in body
    assert "if c.NG > 0 { return () }" in src[src.index("fn lat_load"):src.index("fn lat_zero")]
    dec = (ROOT / "examples" / "hybrid_int_decode.tern").read_text()
    for fn in ("fn mv_step", "fn gpu_step", "fn cpu_step"):      # every step path writes the final residual there
        b = dec[dec.index(fn):]
        b = b[:b.index("\n}\n")]
        assert "X.X[c.NL]" in b and "steer_" in b


@needs_serve
def test_compiled_stale_state_and_user_steering(lstep, tmp_path):
    """A PRE_latent.npy that is not the loaded cache's (another actor's cache saved over PRE by a run that wrote no
    state) is ignored: the zero state, no h (reason refused until a gen). A gen with steer= marks the actor
    user-steered: reason is refused (as the reference), until a gen without it."""
    step, lp = lstep
    cfg, _ = dec_of(step)
    a, b = tmp_path / "a", tmp_path / "b"
    serve(step, [gen(PROMPT), "reason", f"save pre={a}", "reset", gen(P2), f"save pre={b}"])
    import shutil
    shutil.copy(f"{a}_latent.npy", f"{b}_latent.npy")             # a stale state beside b's cache
    np.save(tmp_path / "s.npy", np.ones((cfg.NL, cfg.D), np.int64))
    lines = serve(step, [f"load pre={b}", "latent", "reason", gen([1], len(P2)), "reason", "latent_reset",
                         f"gen keep={len(P2) + 1} ids=2 n=1 temp=0 topk=0 seed=1 stop=-1 steer={tmp_path / 's.npy'}",
                         "reason", gen([3], len(P2) + 2), "reason"])
    st = next(ln for ln in lines if ln.startswith("latent ")).split()
    assert st[4:8] == ["0", "0", "256", "0"]                      # k, total, total_max, h valid: the zero state
    errs = [ln for ln in lines if ln.startswith("error")]
    assert errs[0].startswith("error latent no_hidden") and errs[1].startswith("error latent steered")
    assert len(errs) == 2 and len(reasons(lines)[0]) == 2
