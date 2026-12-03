"""The LLM crowd (docs/crowd_training.md "Training the LLM"; crowd/llm.py, crowd/llm_jobs.py, examples/crowd_llm_tool.tern,
crowd/static/llm_core.js) on a tiny integer hybrid (d32, 2 layers, trit E): a job's data dir gives the corpus's windows,
the job is the same interpreted and compiled, one result merged alone is that result bit for bit (full weights and
adapters), lora_init + lora_from= continue as lora= starts, the format check, the JS and Python delta bundles, and the
coordinator end to end over HTTP with Node workers (a lazy one banned), full weights and LoRA. The WebAssembly Node
worker equals the native one when TERN_CROWD_LLM_WASM names a Node build of the trainer (~15 s to build:
docs/wasm.md)."""

import gzip
import json
import os
import random
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

from crowd import llm as L  # noqa: E402
from crowd import llm_jobs as J  # noqa: E402

pytestmark = pytest.mark.skipif(not target.RUNS_COMPILED, reason="compiled programs don't run here")
SHAPE = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
OPTS = "etrit=1"
T, S = 32, 2
ENV = {**os.environ, "TERN_DEVICE": "cpu", "TERN_THREADS": "2"}


def node():
    from tern import wasm
    return wasm.node() or shutil.which("node")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The trainer and the tool, compiled; a corpus; a base checkpoint with trit E (10 steps)."""
    d = tmp_path_factory.mktemp("crowd_llm")
    exe = {}
    for name, src in (("hybrid_int_train", J.TRAINER_SRC), ("crowd_llm_tool", J.TOOL_SRC)):
        exe[name] = d / name
        build(src.read_text(), str(exe[name]), src)
    data = d / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 70, 20000).astype(np.uint16).tofile(data / "train.bin")
    (rng.random(20000) < 0.8).astype(np.uint8).tofile(data / "train.mask.bin")
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "valid.bin")
    subprocess.run([str(exe["hybrid_int_train"]), "train", str(d / "base"), "tokens=640", "eval_tokens=128",
                    f"data={data}", "etrit=1", "resume_dir=0"] + SHAPE, check=True, env=ENV, capture_output=True)
    base = d / "base" / "step_00010"
    assert (base / "E.tacc.npy").exists() and not (d / "base" / "resume.npy").exists()
    return dict(dir=d, tr=exe["hybrid_int_train"], tool=exe["crowd_llm_tool"], data=data, base=base)


def files(d):
    return {p.name: p.read_bytes() for p in Path(d).iterdir() if p.is_file()}


def job(tiny, name, seed=5, state=None, lora_from=None, extra=()):
    """jobdata + a job run natively: (the job's data dir, the result dir)."""
    jd = tiny["dir"] / f"job_{name}"
    if not jd.exists():
        J.run([tiny["tool"], "jobdata", tiny["data"] / "train.bin", jd, S, T, 12345, tiny["data"] / "valid.bin", T])
    run = tiny["dir"] / f"run_{name}"
    args = J.job_args(state or tiny["base"], jd, S, T, seed, OPTS, lora_from=lora_from) + list(extra)
    if run.exists():
        shutil.rmtree(run)
    J.run([tiny["tr"], "train", run] + args)
    return jd, run / f"step_{S:05d}"


def test_job_data_gives_the_corpus_windows(tiny):
    """A job on its data dir (the windows cut out, uint32) = the same steps on the corpus with the windows' starts."""
    jd, res = job(tiny, "a")
    starts = [int(x) for x in (jd / "windows.txt").read_text().split()[3:]]
    assert len(starts) == S and (jd / "train.bin").stat().st_size == 4 * S * (T + 1)
    np.save(tiny["dir"] / "starts_a.npy", np.array(starts, dtype=np.int64))
    run = tiny["dir"] / "run_corpus"
    J.run([tiny["tr"], "train", run, f"from={tiny['base']}", "from_opt=1", f"data={tiny['data']}",
           f"starts={tiny['dir'] / 'starts_a.npy'}", "batch=1", f"seq={T}", f"tokens={S * T}", "sched=wsd",
           "warmup_tokens=0", f"ckpt_every={S}", "eval_tokens=32", "resume_dir=0", "seed=5"] + OPTS.split())
    a, b = files(res), files(run / f"step_{S:05d}")
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a)
    assert not list(run.glob("resume_*"))                     # resume_dir=0
    # the base changed (a full-weight job): masters, E's accumulators
    assert a["0.qkv.npy"] != (tiny["base"] / "0.qkv.npy").read_bytes()


def test_job_interpreted_matches_compiled(tiny):
    jd, res = job(tiny, "a")
    run = tiny["dir"] / "run_interp"
    if run.exists():
        shutil.rmtree(run)
    subprocess.run([sys.executable, "-m", "tern", str(J.TRAINER_SRC), "train", str(run)] +
                   J.job_args(tiny["base"], jd, S, T, 5, OPTS), check=True, env=ENV, capture_output=True, cwd=ROOT,
                   timeout=1800)
    a, b = files(res), files(run / f"step_{S:05d}")
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a)


def test_merge_full(tiny):
    """One result merged alone is that result, bit for bit; two copies of it too; two results average."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    for k, rs in (("one", [r1]), ("twice", [r1, r1])):
        out = tiny["dir"] / f"merged_{k}"
        J.merge(tiny["tool"], out, names, st, rs)
        a, b = files(out), files(r1)
        assert sorted(a) == sorted(b) and all(a[n] == b[n] for n in b), k
    out = tiny["dir"] / "merged_ab"
    J.merge(tiny["tool"], out, names, st, [r1, r2])
    for n in ("0.qkv", "1.C", "gf"):
        m, x, y = (np.load(d / f"{n}.npy").astype(np.int64) for d in (out, r1, r2))
        if (r1 / f"{n}.e.npy").exists():
            e = np.maximum(np.load(r1 / f"{n}.e.npy"), np.load(r2 / f"{n}.e.npy"))
            assert np.array_equal(np.load(out / f"{n}.e.npy"), e)
            x = x * np.load(r1 / f"{n}.e.npy")[:, None]
            y = y * np.load(r2 / f"{n}.e.npy")[:, None]
            m = m * e[:, None]
            assert np.abs(m - (x + y) / 2).max() <= e.max() / 2 + 1, n     # within half a step of the mean
        else:
            assert np.abs(m - (x + y) / 2).max() <= 1, n
    mm = np.load(out / "0.qkv.m.npy").astype(np.int64)
    assert np.abs(mm - (np.load(r1 / "0.qkv.m.npy").astype(np.int64) + np.load(r2 / "0.qkv.m.npy")) / 2).max() <= 0.5
    w = np.load(out / "E.npy")
    assert set(np.unique(w)) <= {-256, 0, 256}
    # a merged state is a job's state: the next round trains from it
    for f in J.RUN_FILES:
        if (tiny["base"].parent / f).exists():
            shutil.copyfile(tiny["base"].parent / f, out / f)
    job(tiny, "next", state=out)


def test_merge_momentum_modes(tiny):
    """merge momentum=zero / first: the mean merge's files, with the momentum zero or the first result's."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    outs = {}
    for mode in ("mean", "zero", "first"):
        outs[mode] = tiny["dir"] / f"merged_m{mode}"
        J.merge(tiny["tool"], outs[mode], names, st, [r1, r2], momentum=mode)
    mean = files(outs["mean"])
    ms = [n for n in names if n.endswith(".m.npy")]
    assert len(ms) > 10
    for mode in ("zero", "first"):
        got = files(outs[mode])
        assert all(got[n] == mean[n] for n in names if n not in ms), mode
        for n in ms:
            want = np.zeros_like(np.load(r1 / n)) if mode == "zero" else np.load(r1 / n)
            assert np.array_equal(np.load(outs[mode] / n), want), (mode, n)


def rdiv(a, b):
    """tern's integer division: rounded to nearest, ties toward zero (b > 0, numpy int64 / Python ints)."""
    return np.sign(a) * ((2 * np.abs(a) + b - 1) // (2 * b))


def masters(names):
    """The int16 master matrices' stems (not trit E)."""
    return [n[:-7] for n in names if n.endswith(".ct.npy") and n[:-7] + ".e.npy" in names and n[:-7] != "E"]


def real(d, s):
    return np.load(d / f"{s}.npy").astype(np.int64) * np.load(d / f"{s}.e.npy")[:, None]


def norms(base, rs, names):
    """The merge's norms: per result sqrt(sum of (its change from base, in base's row scales)^2), floored."""
    import math
    out = []
    for r in rs:
        n2 = 0
        for s in masters(names):
            d = rdiv(real(r, s) - real(base, s), np.load(base / f"{s}.e.npy")[:, None])
            n2 += int((d * d).sum())
        out.append(math.isqrt(n2))
    return out


def test_merge_options_reduce_to_the_mean(tiny):
    """merge outer=nesterov at lr 1, beta 0; from= the round itself; clip= far above every norm: the plain merge, byte
    for byte. The merge prints the results' norms (as the reference computes them)."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    plain = tiny["dir"] / "merged_plain"
    o = J.merge(tiny["tool"], plain, names, st, [r1, r2])
    assert J.merge_norms(o) == norms(st, [r1, r2], names)
    for k, kw in (("outer", dict(outer=dict(lr=1, beta=0, om_out=tiny["dir"] / "om_x"))), ("from", dict(base=st)),
                  ("clip", dict(clip=1000))):
        out = tiny["dir"] / f"merged_{k}"
        J.merge(tiny["tool"], out, names, st, [r1, r2], **kw)
        assert files(out) == files(plain), k


def test_merge_outer_nesterov(tiny):
    """outer=nesterov: m' = beta m + mean change, the new masters cur + lr (beta m' + mean change) over one common
    denominator, rounded once to the largest row scale (numpy reference, exact), two rounds through om_in / om_out;
    trit E, the gains and the rule states as the plain merge's."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    plain = tiny["dir"] / "merged_plain_n"
    J.merge(tiny["tool"], plain, names, st, [r1, r2])
    K, (ln, ld), (bn, bd) = 2, (7, 10), (9, 10)
    m = {s: np.zeros_like(real(st, s)) for s in masters(names)}
    for rnd in (1, 2):
        out = tiny["dir"] / f"merged_nest{rnd}"
        J.merge(tiny["tool"], out, names, st, [r1, r2], outer=dict(
            lr="0.7", beta="9/10", om_in=tiny["dir"] / "om1" if rnd == 2 else None, om_out=tiny["dir"] / f"om{rnd}"))
        for s in masters(names):
            e = np.maximum.reduce([np.load(d / f"{s}.e.npy") for d in (r1, r2)])
            S = sum(real(r, s) - real(st, s) for r in (r1, r2))
            m[s] = rdiv(m[s] * bn * K + S * bd, bd * K)
            q = rdiv(real(st, s) * ld * bd * K + (m[s] * bn * K + S * bd) * ln, (e * ld * bd * K)[:, None])
            assert np.array_equal(np.load(tiny["dir"] / f"om{rnd}" / f"{s}.om.npy"), m[s]), (rnd, s)
            assert np.array_equal(np.load(out / f"{s}.npy"), np.clip(q, -32512, 32512).astype(np.int16)), (rnd, s)
        got, want = files(out), files(plain)
        assert [n for n in names if got[n] != want[n]] == [f"{s}.npy" for s in sorted(masters(names))]
    # (the second round moved further than the plain merge: the outer momentum)
    s = masters(names)[0]
    assert np.abs(np.load(tiny["dir"] / "merged_nest2" / f"{s}.npy").astype(np.int64) - np.load(st / f"{s}.npy")).sum() > \
        np.abs(np.load(plain / f"{s}.npy").astype(np.int64) - np.load(st / f"{s}.npy")).sum()


def test_merge_from_another_base(tiny):
    """merge from=OLD: each result's change from OLD applied to the round's state (jobs handed out a round early):
    masters cur + mean change, requantized to the largest scale; gains, normalizers and step counts cur's plus the
    change; trit E's lambda the same way. A result merged from its own base onto that base is itself."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    cur = tiny["dir"] / "merged_cur"
    J.merge(tiny["tool"], cur, names, st, [r2])                    # (= r2: a state that isn't the base)
    out = tiny["dir"] / "merged_stale"
    o = J.merge(tiny["tool"], out, names, cur, [r1], base=st)
    assert "changes from" in o
    for s in masters(names):
        e = np.maximum(np.load(cur / f"{s}.e.npy"), np.load(r1 / f"{s}.e.npy"))
        q = rdiv(real(cur, s) + real(r1, s) - real(st, s), e[:, None])
        assert np.array_equal(np.load(out / f"{s}.npy"), np.clip(q, -32512, 32512).astype(np.int16)), s
        ct = np.load(cur / f"{s}.ct.npy") + np.load(r1 / f"{s}.ct.npy") - np.load(st / f"{s}.ct.npy")
        assert np.array_equal(np.load(out / f"{s}.ct.npy"), ct), s
    g = "gf"
    assert np.array_equal(np.load(out / f"{g}.npy"), np.load(cur / f"{g}.npy") + np.load(r1 / f"{g}.npy") - np.load(st / f"{g}.npy"))
    U1 = 1 << (int(np.load(st / "E.tst.npy")[6]) + 1)
    lam = lambda d: np.load(d / "E.npy").astype(np.int64) // 256 * U1 - np.load(d / "E.tacc.npy")  # noqa: E731
    assert np.array_equal(lam(out), lam(cur) + lam(r1) - lam(st))
    same = tiny["dir"] / "merged_self"
    J.merge(tiny["tool"], same, names, st, [r1], base=st)
    assert files(same) == files(r1)


def test_merge_clip(tiny):
    """merge clip=2: a result whose change of the masters is above 2x the (lower) median norm is scaled down to it
    (Q16, rounded down) before averaging; the others are as they are (numpy reference, exact)."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    bad = tiny["dir"] / "bad_big"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(r1, bad)
    for s in masters(names):                     # 4x r1's change, within the masters' range
        P0 = np.load(st / f"{s}.npy").astype(np.int64)
        np.save(bad / f"{s}.npy", np.clip(P0 + 4 * (np.load(r1 / f"{s}.npy") - P0), -32512, 32512).astype(np.int16))
        np.save(bad / f"{s}.e.npy", np.load(st / f"{s}.e.npy"))
    rs = [r1, r2, bad]
    nm = norms(st, rs, names)
    med = sorted(nm)[1]
    assert nm[2] > 2 * med and max(nm[:2]) <= 2 * med
    out = tiny["dir"] / "merged_clip"
    o = J.merge(tiny["tool"], out, names, st, rs, clip=2)
    assert J.merge_norms(o) == nm and "1 scaled down" in o
    sc = [65536, 65536, 2 * med * 65536 // nm[2]]
    for s in masters(names):
        e = np.maximum.reduce([np.load(d / f"{s}.e.npy") for d in rs])
        S = 0
        for r, c in zip(rs, sc):
            d = real(r, s) - real(st, s)
            S = S + (rdiv(d * c, 65536) if c != 65536 else d)
        q = rdiv(real(st, s) * 3 + S, (e * 3)[:, None])
        assert np.array_equal(np.load(out / f"{s}.npy"), np.clip(q, -32512, 32512).astype(np.int16)), s


def test_merge_interpreted_matches_compiled(tiny):
    """crowd_llm_tool merge with every option (outer=, from=, clip=) gives the same bytes interpreted and compiled."""
    _, r1 = job(tiny, "a")
    _, r2 = job(tiny, "b", seed=9)
    names = J.state_files(tiny["base"])
    st = J.complete_state(tiny["base"], tiny["dir"] / "round0")
    cur = tiny["dir"] / "merged_cur_i"
    J.merge(tiny["tool"], cur, names, st, [r2])
    outs = []
    for k, tool in (("c", tiny["tool"]), ("i", None)):
        out = tiny["dir"] / f"merged_all_{k}"
        args = ["merge", out, tiny["dir"] / "names_all.txt", cur, "momentum=zero", f"from={st}", "outer=nesterov",
                "outer_lr=7/10", "outer_beta=9/10", f"om_out={tiny['dir'] / f'om_all_{k}'}", "clip=1/2", r1, r2]
        (tiny["dir"] / "names_all.txt").write_text("".join(n + "\n" for n in names))
        if tool:
            J.run([tool] + args)
        else:
            subprocess.run([sys.executable, "-m", "tern", str(J.TOOL_SRC)] + [str(x) for x in args], check=True,
                           env=ENV, capture_output=True, cwd=ROOT, timeout=1800)
        outs.append(out)
    assert files(outs[0]) == files(outs[1])
    assert files(tiny["dir"] / "om_all_c") == files(tiny["dir"] / "om_all_i")


def test_manifest_js_equals_python(tiny):
    """A state's identity: the SHA-256 of its manifest (`NAME SIZE SHA256` per file), the same in llm_core.js."""
    if node() is None:
        pytest.skip("no Node")
    names = J.state_files(tiny["base"])
    script = tiny["dir"] / "manifest.js"
    script.write_text(f"""
const fs = require("fs"), core = require({json.dumps(str(ROOT / "crowd/static/llm_core.js"))});
const d = {json.dumps(str(tiny["base"]))};
const m = new Map({json.dumps(names)}.map(n => [n, new Uint8Array(fs.readFileSync(d + "/" + n))]));
(async () => {{ process.stdout.write(await core.manifest(m) + "SHA " + await core.manifestSha(m) + "\\n"); }})();
""")
    out = subprocess.run([node(), str(script)], check=True, capture_output=True, text=True).stdout
    assert out == J.manifest(tiny["base"], names) + f"SHA {J.manifest_sha(tiny['base'], names)}\n"


def test_check(tiny):
    _, r1 = job(tiny, "a")
    names = J.state_files(tiny["base"])
    nf = tiny["dir"] / "names.txt"
    assert J.check(tiny["tool"], names, tiny["base"], r1, S, nf) == "ok"
    bad = tiny["dir"] / "bad"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(r1, bad)
    p = np.load(bad / "0.o.npy")
    p[0, 0] = 32600
    np.save(bad / "0.o.npy", p)
    with pytest.raises(RuntimeError, match="beyond"):
        J.check(tiny["tool"], names, tiny["base"], bad, S, nf)
    shutil.copyfile(r1 / "0.o.npy", bad / "0.o.npy")
    (bad / "1.xy.ct.npy").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        J.check(tiny["tool"], names, tiny["base"], bad, S, nf)


def test_lora_init_from_and_merge(tiny):
    """lora_init + lora_from= continue as lora= starts (bit for bit); save_base=0 writes only the adapters; one result
    merged alone is it; eval lora_from= reads them."""
    ad = tiny["dir"] / "adapters0"
    J.run([tiny["tr"], "lora_init", tiny["base"], ad, "lora=4", "lora_sites=qkv,C", "seed=5"])
    _, r1 = job(tiny, "lora", seed=5, lora_from=ad)
    names = sorted(p.name for p in r1.iterdir())
    assert names == sorted(p.name for p in ad.iterdir()) and "lora.npy" in names and "0.qkv.la.m.npy" in names
    assert not any(n.startswith("E.") or n == "0.qkv.npy" for n in names)            # the adapters only
    jd = tiny["dir"] / "job_lora"
    run = tiny["dir"] / "run_lora_new"
    if run.exists():
        shutil.rmtree(run)
    J.run([tiny["tr"], "train", run, f"from={tiny['base']}", f"data={jd}", f"starts={jd}/starts.npy", "batch=1",
           f"seq={T}", f"tokens={S * T}", "sched=wsd", "warmup_tokens=0", f"ckpt_every={S}", f"eval_tokens={T}",
           "resume_dir=0", "seed=5", "lora=4", "lora_sites=qkv,C"])
    new = run / f"step_{S:05d}"
    for n in names:
        assert (r1 / n).read_bytes() == (new / n).read_bytes(), n
    out = tiny["dir"] / "lora_merged"
    J.merge(tiny["tool"], out, names, ad, [r1])
    assert all((out / n).read_bytes() == (r1 / n).read_bytes() for n in names)
    v = J.evaluate(tiny["tr"], tiny["base"], jd, T, T, lora_from=r1)
    logged = [ln.split() for ln in (tiny["dir"] / "run_lora" / "log.txt").read_text().splitlines()
              if ln.startswith("val ")][0][3]
    assert v == float(logged)


def test_delta_bundles_js_equals_python(tiny):
    """crowd/static/llm_core.js's delta bundle of a result over the base = crowd/llm.py's, and both apply back."""
    if node() is None:
        pytest.skip("no Node")
    _, r1 = job(tiny, "a")
    names = J.state_files(tiny["base"])
    py = L.delta_bundle(r1, tiny["base"], names)
    out = tiny["dir"] / "applied"
    L.apply_delta(py, tiny["base"], out)
    assert J.bundle(out, names) == J.bundle(r1, names)
    script = tiny["dir"] / "delta.js"
    script.write_text(f"""
const fs = require("fs"), core = require({json.dumps(str(ROOT / "crowd/static/llm_core.js"))});
const rd = d => new Map(fs.readdirSync(d).filter(n => {json.dumps(names)}.includes(n)).map(n => [n, new Uint8Array(fs.readFileSync(d + "/" + n))]));
const nw = rd({json.dumps(str(r1))}), old = rd({json.dumps(str(tiny["base"]))});
const d = core.deltaBundle(nw, old);
fs.writeFileSync({json.dumps(str(tiny["dir"] / "delta_js.bin"))}, d);
const back = core.applyDelta(d, old);
fs.writeFileSync({json.dumps(str(tiny["dir"] / "back_js.bin"))}, core.bundle(back));
""")
    subprocess.run([node(), str(script)], check=True, capture_output=True)
    assert (tiny["dir"] / "delta_js.bin").read_bytes() == py
    assert (tiny["dir"] / "back_js.bin").read_bytes() == J.bundle(r1, names)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def coordinator(tiny, tmp_path, *extra):
    port = free_port()
    a = L.parse_args(["--port", str(port), "--dir", str(tmp_path / "co"), "--base", str(tiny["base"]),
                      "--data", str(tiny["data"]), "--opts", OPTS, "--seq", str(T), "--steps", str(S),
                      "--workers-per-round", "2", "--eval-tokens", "128", "--trainer", str(tiny["tr"]),
                      "--tool", str(tiny["tool"])] + list(extra))
    co = L.LLMCoordinator(a)
    httpd = L.ThreadingHTTPServer(("127.0.0.1", port), L.make_handler(co))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return co, httpd, f"http://127.0.0.1:{port}"


def node_worker(url, name, tiny, tmp_path, jobs=None, wasm=False, storage=False):
    """A Node worker running the native trainer, or with wasm=True the WebAssembly one when TERN_CROWD_LLM_WASM
    names it."""
    tr = os.environ.get("TERN_CROWD_LLM_WASM") if wasm else None
    cmd = [node(), str(ROOT / "crowd/llm_node_worker.js"), url, name, tr or str(tiny["tr"]), str(tmp_path / f"w_{name}")]
    if storage:
        cmd += ["--storage-transport"]
    if jobs:
        cmd += ["--jobs", str(jobs)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)


def lazy_upload(url, co, name):
    """A worker that takes a job and sends the round's state back untrained (every file `same`)."""
    j = urllib.request.urlopen(f"{url}/api/llm/job?worker={name}").read().decode()
    jid = [ln.split()[1] for ln in j.splitlines() if ln.startswith("job ")][0]
    body = gzip.compress(b"".join(f"{n} 0 same\n".encode() for n in co.names))
    req = urllib.request.Request(f"{url}/api/llm/result?worker={name}&job={jid}", data=body, method="POST")
    return urllib.request.urlopen(req).read().decode().strip()


def wait_done(co, procs, timeout=600):
    t0 = time.time()
    while not co.done and time.time() - t0 < timeout:
        time.sleep(0.3)
    outs = []
    for p in procs:
        try:
            outs.append(p.communicate(timeout=60)[0])
        except subprocess.TimeoutExpired:
            p.kill()
            outs.append(p.communicate()[0])
    return outs


def get(url):
    return urllib.request.urlopen(url, timeout=120).read()


def post(url, body):
    try:
        return urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST"), timeout=600).read().decode().strip()
    except urllib.error.HTTPError as e:
        return f"{e.code} {e.read().decode().strip()}"


def take_job(url, name, extra=""):
    """A job request: (its fields, the text)."""
    t = get(f"{url}/api/llm/job?worker={name}{extra}").decode()
    return {ln.split(" ", 1)[0]: ln.split(" ", 1)[1] for ln in t.splitlines() if " " in ln}, t


def run_job_over_http(url, job, tiny, wd):
    """An honest Python worker's job: the round's state and the job's data over HTTP, the trainer, and the upload (a
    delta bundle from the state, gzip'd): (the result dir, the upload's body)."""
    st = wd / f"state_{job['state']}_{job['state_sha'][:8]}"
    if not st.exists():
        J.unbundle(gzip.decompress(get(f"{url}/llm/state/{job['state']}")), st)
    assert J.manifest_sha(st, [p.name for p in st.iterdir()]) == job["state_sha"]
    dd, run = wd / f"data_{job['job']}", wd / f"run_{job['job']}"
    for d in (dd, run):
        if d.exists():
            shutil.rmtree(d)
    J.unbundle(get(url + job["data"]), dd)
    sub = {"{run}": str(run), "{state}": str(st), "{data}": str(dd), "{base}": ""}
    args = []
    for x in job["args"].split(" "):
        for k, v in sub.items():
            x = x.replace(k, v)
        args.append(x)
    J.run([tiny["tr"]] + args)
    res = run / f"step_{int(job['steps']):05d}"
    return res, gzip.compress(L.delta_bundle(res, st, [p.name for p in res.iterdir()]), 1)


def honest(url, name, tiny, wd, lazy=False, poison=False):
    """One job of an honest worker over HTTP: (the job's id, the reply), or (None, the wait / done text). lazy=True:
    the state sent back untrained; poison=True: the trained result with one master matrix pushed (its rule state and
    every check's format as an honest result's)."""
    job, t = take_job(url, name)
    if "job" not in job:
        return None, t
    if lazy:
        body = gzip.compress(b"".join(f"{n} 0 same\n".encode() for n in J.state_files(tiny["base"])))
    else:
        res, body = run_job_over_http(url, job, tiny, wd)
        if poison:
            for f in res.glob("*.e.npy"):
                if f.name != "E.e.npy":
                    m = f.with_name(f.name.replace(".e.npy", ".npy"))
                    np.save(m, np.clip(np.load(m).astype(np.int64) + 3000, -32512, 32512).astype(np.int16))
            st = wd / f"state_{job['state']}_{job['state_sha'][:8]}"
            body = gzip.compress(L.delta_bundle(res, st, [p.name for p in res.iterdir()]), 1)
    return job["job"], post(f"{url}/api/llm/result?worker={name}&job={job['job']}", body)


def until(cond, timeout=300):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < timeout, "timed out"
        time.sleep(0.2)


def test_rate_limit_and_name_hooks():
    from crowd import name_check
    rl = L.RateLimit(3, 60)
    assert [rl.take("a", 0) for _ in range(4)] == [True, True, True, False] and rl.take("b", 0)
    assert rl.take("a", 20) and not rl.take("a", 20)                  # (one token back every 20 s)
    assert L.RateLimit(0, 60).take("a")
    assert name_check.allow("x", "1.2.3.4", "") is None
    os.environ["CROWD_NAME_SECRET"] = "s3cret"
    try:
        tok = name_check.name_token("alice")
        assert name_check.signed_names("alice", "", tok) is None
        assert "invite" in name_check.signed_names("alice", "", "0" * 64)
        assert "invite" in name_check.signed_names("bob", "", tok)
        assert L.load_hook("crowd.name_check:signed_names") is name_check.signed_names
    finally:
        del os.environ["CROWD_NAME_SECRET"]


def test_limits_over_http(tiny, tmp_path, monkeypatch):
    """Per address: new names (--new-names), job requests (--rate-jobs: a wait), uploads (--rate-uploads: 429, before
    the body is read), and the new-name hook (--name-check crowd.name_check:signed_names: an invite token)."""
    from crowd import name_check
    monkeypatch.setenv("CROWD_NAME_SECRET", "s3cret")
    co, httpd, url = coordinator(tiny, tmp_path, "--rate-jobs", "3", "--new-names", "2", "--rate-uploads", "1",
                                 "--strikes", "9", "--name-check", "crowd.name_check:signed_names")
    try:
        tok = lambda n: f"&token={name_check.name_token(n)}"  # noqa: E731
        job, _ = take_job(url, "alice", tok("alice"))
        assert "job" in job
        _, t = take_job(url, "bob")                                         # (no token: the hook)
        assert t.startswith("done 1") and "invite" in t and "bob" not in co.workers
        _, t = take_job(url, "carol", tok("carol"))                         # (a third new name from 127.0.0.1)
        assert t.startswith("done 1") and "too many new names" in t
        _, t = take_job(url, "alice")                                       # (the 4th request in a minute)
        assert t == "wait 10000\n"
        assert post(f"{url}/api/llm/result?worker=alice&job={job['job']}", b"garbage").startswith("rejected: malformed")
        assert post(f"{url}/api/llm/result?worker=alice&job={job['job']}", b"garbage").startswith("429 ")
        assert co.workers["alice"]["rejected"] == 1
    finally:
        httpd.shutdown()


def test_rollback_after_a_ban(tiny, tmp_path):
    """A cheater past probation whose bad result was merged unverified, caught later: its round is rebuilt from the
    round before with the other results only (here: one, so the state is that result, bit for bit), the rounds after
    are discarded, the round's jobs are handed out again under new ids (an old job's upload is stale), and the run
    finishes. An unverified result whose rule step counts aren't the round's verified result's is malformed (it would
    stall the merge). --clip 1.5: the poisoned result is scaled down, honest ones aren't."""
    co, httpd, url = coordinator(tiny, tmp_path, "--rounds", "2", "--probation", "1", "--verify", "0", "--clip", "1.5",
                                 "--strikes", "2")
    wd = tmp_path / "w"
    wd.mkdir()
    try:
        assert honest(url, "eve", tiny, wd)[1] == "accepted (verified)"      # (probation)
        r = honest(url, "eve", tiny, wd, lazy=True)[1]                       # (untrained: the rule's counts differ)
        assert r.startswith("rejected: malformed") and "step counts differ" in r, r
        assert honest(url, "eve", tiny, wd, poison=True)[1] == "accepted"    # (unverified: --verify 0)
        until(lambda: co.round == 1 and not co.merging)
        good = co.merged[1][0]
        assert co.merged[1][1]["name"] == "eve" and not co.merged[1][1]["verified"] and Path(good["path"]).exists()
        bad_sha = co.published[1]["sha256"]
        old_job, _ = take_job(url, "alice")                                  # (a job of the round to be discarded)
        _, old_body = run_job_over_http(url, old_job, tiny, wd)
        co.a.verify = 1.0
        assert honest(url, "eve", tiny, wd, lazy=True)[1] == "rejected: replay mismatch"
        until(lambda: co.gen == 1 and not co.merging)
        assert co.round == 1 and co.workers["eve"]["banned"]
        assert J.manifest_sha(co.state(1), co.names) == J.manifest_sha(Path(good["path"]), co.names) != bad_sha
        assert co.published[1]["sha256"] != bad_sha and "rebuilt" in co.history[-1]["note"]
        assert [j["id"] for j in co.jobs] == ["1-0g1", "1-1g1"]
        assert post(f"{url}/api/llm/result?worker=alice&job={old_job['job']}", old_body).startswith("rejected: stale")
        while not co.done:
            jid, reply = honest(url, "alice", tiny, wd)
            assert jid is None or reply.startswith("accepted"), reply
            if jid is None:
                time.sleep(0.3)
        assert [h["round"] for h in co.history] == [0, 1, 2]
        nl = [e for e in co.events if "norms of the results" in e]
        assert "1 scaled down" in nl[0] and all("0 scaled down" in e for e in nl[1:]), nl   # (the poisoned one only)
    finally:
        httpd.shutdown()


def coordinator_process(tiny, d, port, *extra):
    cmd = [sys.executable, "-m", "crowd.llm", "--port", str(port), "--dir", str(d), "--base", str(tiny["base"]),
           "--data", str(tiny["data"]), "--opts", OPTS, "--seq", str(T), "--steps", str(S), "--workers-per-round", "2",
           "--eval-tokens", "128", "--trainer", str(tiny["tr"]), "--tool", str(tiny["tool"]), "--rounds", "3",
           "--verify", "1"] + list(extra)
    p = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=open(d.with_suffix(".log"), "a"), stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"

    def up():
        assert p.poll() is None, d.with_suffix(".log").read_text()[-3000:]
        try:
            return json.loads(get(f"{url}/api/llm/status"))
        except OSError:
            return None
    until(up, 120)
    return p, url, up


def test_restart_resumes_the_round(tiny, tmp_path):
    """The coordinator killed (SIGKILL) and restarted, once right after a round's last upload (its merge cut short:
    merged again on the restart) and once in the middle of a round (one job of two in): it resumes from coord.json,
    and the run ends with the same rounds' manifest hashes and losses as a run never interrupted."""
    runs = {}
    for kind in ("straight", "killed"):
        d, wd, port = tmp_path / kind, tmp_path / f"w_{kind}", free_port()
        wd.mkdir()
        p, url, up = coordinator_process(tiny, d, port)
        try:
            kills = 0
            while True:
                st = up()
                if st["done"]:
                    break
                jid, reply = honest(url, "alice", tiny, wd)
                if jid is None:
                    time.sleep(0.2)
                    continue
                assert reply.startswith("accepted"), reply
                if kind == "killed" and jid in ("0-1", "1-0") and kills < 2:
                    p.kill()                     # (SIGKILL: no clean-up)
                    p.wait()
                    kills += 1
                    p, url, up = coordinator_process(tiny, d, port)
            assert kills == (2 if kind == "killed" else 0)
            runs[kind] = (d / "val.txt").read_text()
            hist = up()["history"]
            assert [h["round"] for h in hist] == [0, 1, 2, 3]
        finally:
            p.kill()
            p.wait()
    assert runs["killed"] == runs["straight"], runs
    assert "resumed round 1" in (tmp_path / "killed.log").read_text()


def test_overlap_hands_out_the_next_round_early(tiny, tmp_path):
    """--overlap 1: once every job of a round is out, the next round's jobs go out on that round's state (one round
    stale) and are accepted while the round merges; each result is merged as its change from its base onto the newer
    state (merge from=), and the run finishes with every result verified. Two honest workers in a fixed order give
    the states of the dynamics harness's --stale 1 arm (merge from= is tested against numpy above)."""
    co, httpd, url = coordinator(tiny, tmp_path, "--rounds", "3", "--verify", "1", "--overlap", "1")
    wd = tmp_path / "w"
    wd.mkdir()
    try:
        a, _ = take_job(url, "alice")
        b, _ = take_job(url, "bob")
        assert (a["job"], a["state"], b["job"], b["state"]) == ("0-0", "0", "0-1", "0")
        c, _ = take_job(url, "carol")                 # (round 0 is all out: round 1's job, on round 0's state)
        assert (c["job"], c["state"]) == ("1-0", "0") and "handed out early" in co.events[-1]
        for who, j in (("alice", a), ("bob", b), ("carol", c)):
            _, body = run_job_over_http(url, j, tiny, wd)
            assert post(f"{url}/api/llm/result?worker={who}&job={j['job']}", body).startswith("accepted")
        while not co.done:
            for who in ("alice", "bob"):
                jid, reply = honest(url, who, tiny, wd)
                assert jid is None or reply.startswith("accepted"), reply
            time.sleep(0.1)
        assert [h["round"] for h in co.history] == [0, 1, 2, 3]
        assert any("the results' changes from" in e for e in co.events)
        assert all(w["rejected"] == 0 for w in co.workers.values())
    finally:
        httpd.shutdown()


def static_server(root, log):
    """A static file server on root (as a CDN would serve the coordinator's state files), logging the paths asked."""
    import functools
    from http.server import SimpleHTTPRequestHandler

    class H(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            log.append(self.path)

        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()
    port = free_port()
    s = L.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=str(root)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{port}"


def test_state_from_a_static_host(tiny, tmp_path):
    """--state-base-url + --publish-hook: each round's state files are copied to a static host before its jobs go
    out, and the Node worker downloads them from there (none from the coordinator); a corrupted copy fails the
    manifest hash, and the worker falls back to the coordinator's."""
    if node() is None:
        pytest.skip("no Node")
    for corrupt in (False, True):
        mirror, log = tmp_path / f"mirror{int(corrupt)}", []
        mirror.mkdir()
        hook = f"cp {{files}} {mirror}"
        if corrupt:          # (round 1's files altered on the host: one byte of each)
            (tmp_path / "corrupt.py").write_text(
                "import sys, gzip, shutil\nfor f in sys.argv[2:]:\n    d = sys.argv[1] + '/' + f.split('/')[-1]\n"
                "    shutil.copy(f, d)\n    if 'round_1.' in d:\n        b = bytearray(gzip.decompress(open(d, 'rb').read()))\n"
                "        b[-1] ^= 1\n        open(d, 'wb').write(gzip.compress(bytes(b)))\n")
            hook = f"{sys.executable} {tmp_path / 'corrupt.py'} {mirror} {{files}}"
        srv, surl = static_server(mirror, log)
        co, httpd, url = coordinator(tiny, tmp_path / f"c{int(corrupt)}", "--rounds", "2", "--verify", "1",
                                     "--state-base-url", surl, "--publish-hook", hook)
        try:
            assert sorted(p.name for p in mirror.iterdir()) == ["round_0.bundle.gz"]
            outs = wait_done(co, [node_worker(url, "dave", tiny, tmp_path / f"c{int(corrupt)}")])
            assert co.done, outs
            assert (mirror / "round_2.from_1.gz").exists() and "/round_0.bundle.gz" in log and "/round_1.from_0.gz" in log
            t = co.traffic
            if corrupt:      # (the delta and the whole state from the host fail their hash: the coordinator's)
                assert "/round_1.bundle.gz" in log and t["state_full_n"] == 1 and "failed" in outs[0], (t, outs)
            else:
                assert t["state_full_n"] == t["state_delta_n"] == 0, t
            assert co.workers["dave"]["rejected"] == 0
        finally:
            httpd.shutdown()
            srv.shutdown()


@pytest.mark.parametrize("storage", [False, True])
def test_end_to_end_full(tiny, tmp_path, storage):
    """Two rounds of full-weight training over HTTP with two Node workers (the native trainer, and the WebAssembly one
    with TERN_CROWD_LLM_WASM), every result verified by replay; a lazy worker is rejected and banned."""
    if node() is None:
        pytest.skip("no Node")
    co, httpd, url = coordinator(tiny, tmp_path, "--rounds", "2", "--verify", "1")
    try:
        assert lazy_upload(url, co, "lazy").startswith("rejected: replay mismatch")
        assert co.workers["lazy"]["banned"]
        assert urllib.request.urlopen(f"{url}/api/llm/job?worker=lazy").read().decode().startswith("done")
        outs = wait_done(co, [node_worker(url, "alice", tiny, tmp_path, storage=storage), node_worker(url, "bob", tiny, tmp_path, wasm=True, storage=storage)])
        assert co.done, outs
        st = json.loads(urllib.request.urlopen(f"{url}/api/llm/status").read())
        assert [h["round"] for h in st["history"]] == [0, 1, 2]
        assert sum(w["verified"] for n, w in st["workers"].items() if n != "lazy") >= 4
        assert all(w["rejected"] == 0 for n, w in st["workers"].items() if n != "lazy")
        assert "delta from round 0" in "".join(outs)            # round 1 came as a delta
        # the round's state is the merge of its accepted results, and the next round's downloads check out
        assert (tmp_path / "co" / "round_2.from_1.gz").exists()
    finally:
        httpd.shutdown()


def test_end_to_end_zero_momentum(tiny, tmp_path):
    """--momentum zero: the jobs' uploads leave the momentum out (their manifests name it), replay verifies the whole
    result, and every round's state has zero momentum. A full-weight coordinator gives a browser's CPU no jobs."""
    if node() is None:
        pytest.skip("no Node")
    co, httpd, url = coordinator(tiny, tmp_path, "--rounds", "2", "--verify", "1", "--momentum", "zero")
    try:
        cpu = urllib.request.urlopen(f"{url}/api/llm/job?worker=web&device=wasm-cpu").read().decode()
        assert cpu.startswith("done 1") and "need a GPU" in cpu
        outs = wait_done(co, [node_worker(url, "dave", tiny, tmp_path)])
        assert co.done, outs
        w = co.workers["dave"]
        assert w["verified"] == 4 and w["rejected"] == 0 and w["device"] == "native-cpu", w
        ms = [n for n in co.names if n.endswith(".m.npy")]
        assert ms
        for r in (1, 2):
            assert all(not np.load(co.state(r) / n).any() for n in ms), r
        assert "delta from round 0" in outs[0]
        st = json.loads(urllib.request.urlopen(f"{url}/api/llm/status").read())
        assert st["momentum"] == "zero" and st["traffic"]["upload_n"] == 4
        assert st["history"][1]["traffic"]["upload_mean"] > 0
    finally:
        httpd.shutdown()


def test_replay_draw_is_not_reproducible(tiny, tmp_path):
    """Which uploads get replayed is drawn from the OS's generator: two coordinators with the same --seed draw
    different sequences, and neither is random.Random(seed)'s (a cheater who could compute the draw would cheat only
    on the unchecked uploads). The jobs' seeds stay a function of --seed. A new worker's first 2 results are replayed."""
    cos = []
    for k in range(2):
        a = L.parse_args(["--dir", str(tmp_path / f"co{k}"), "--base", str(tiny["base"]), "--data", str(tiny["data"]),
                          "--opts", OPTS, "--seq", str(T), "--steps", str(S), "--workers-per-round", "2",
                          "--eval-tokens", "128", "--trainer", str(tiny["tr"]), "--tool", str(tiny["tool"]),
                          "--seed", "1"])
        cos.append(L.LLMCoordinator(a))
    assert cos[0].a.probation == 2
    draws = []
    for co in cos:
        assert isinstance(co.verify_rng, secrets.SystemRandom)
        co.verify_rng.seed(1)                   # (ignored by SystemRandom)
        draws.append([co.verify_rng.random() for _ in range(64)])
    r = random.Random(1)
    assert draws[0] != draws[1] and draws[0] != [r.random() for _ in range(64)]
    assert [j["seed"] for j in cos[0].jobs] == [j["seed"] for j in cos[1].jobs]


def test_end_to_end_lora(tiny, tmp_path):
    """One round of LoRA training: the base once, the adapters per round."""
    if node() is None:
        pytest.skip("no Node")
    co, httpd, url = coordinator(tiny, tmp_path, "--rounds", "1", "--mode", "lora", "--lora", "4", "--verify", "1")
    try:
        outs = wait_done(co, [node_worker(url, "carol", tiny, tmp_path, wasm=True)])
        assert co.done, outs
        assert "downloading the base" in outs[0]
        assert len(co.history) == 2 and co.workers["carol"]["verified"] == 2
        assert not any(n.startswith("E.") for n in co.names)
    finally:
        httpd.shutdown()


def test_wasm_node_worker_equals_native(tiny):
    """The trainer compiled to WebAssembly (Node build) runs a job to the native bytes."""
    js = os.environ.get("TERN_CROWD_LLM_WASM")
    if not js or not Path(js).exists() or node() is None:
        pytest.skip("TERN_CROWD_LLM_WASM: a Node build of examples/hybrid_int_train.tern (docs/wasm.md)")
    jd, res = job(tiny, "a")
    run = tiny["dir"] / "run_wasm"
    if run.exists():
        shutil.rmtree(run)
    subprocess.run([node(), js, "train", str(run)] + J.job_args(tiny["base"], jd, S, T, 5, OPTS), check=True,
                   env=ENV, capture_output=True, timeout=1800)
    a, b = files(res), files(run / f"step_{S:05d}")
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a)
