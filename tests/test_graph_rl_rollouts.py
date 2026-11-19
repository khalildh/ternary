"""Row-private RNG/cache parity and prompt reuse in graph rollouts."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tern import intref_hybrid as IH, target
from tern.compiler import build
from tfs.act_rt import ServePolicy
from tfs.graph_rl import Runner, trainer_env

ROOT = Path(__file__).resolve().parents[1]


class EmptyCircuits:
    ts = SimpleNamespace(M=np.zeros(80, dtype=np.int64), v0=80)
    supported = set()

    def fork(self):
        return EmptyCircuits()

    def reset(self):
        pass

    def close(self):
        pass

    def feed(self, token):
        return -1


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    if os.environ.get("GRAPH_RL_DECODER_BINARY"):
        return Path(os.environ["GRAPH_RL_DECODER_BINARY"])
    out = tmp_path_factory.mktemp("batch-decoder") / "decode"
    p = ROOT / "examples/hybrid_int_gen.tern"
    build(p.read_text(), str(out), path=str(p))
    return out


@pytest.fixture
def model(tmp_path):
    from test_hybrid_int import make_dir
    d = make_dir(tmp_path / "model", cfg=[80, 32, 1, 2, 6, 1, 1, 64], batches=1, seed=48)
    cv = np.load(d / "cfg.npy").tolist() + [127, 0, 32, 4]
    np.save(d / "cfg.npy", np.array(cv, np.int64))
    cfg = IH.Cfg(*cv)
    groups = np.arange(cfg.V, dtype=np.int64) % 4
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    tr = IH.Trainer(cfg, par, groups=groups)
    for name, value in tr.state().items():
        np.save(d / f"{name}.npy", value)
    np.save(d / "groups.npy", groups)
    return d


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("shared", [0, 1, 2])
@pytest.mark.parametrize("fused", [False, True])
def test_batched_sampler_has_private_rng_and_cache(model, decoder, device, greedy, shared, fused):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")

    class BatchPolicy(ServePolicy):
        def _query_latent(self):
            return False, {}

    def policy(rows=1):
        cls = BatchPolicy if rows > 1 else ServePolicy
        return cls([str(decoder), str(model), f"cfg={model}", "tmax=64", "raw_policy=1",
                    f"rows={rows}", f"batch_serve={int(rows > 1)}", f"batch_share={int(shared)}",
                    f"batch_fused={int(fused)}"], env=trainer_env(device))

    seq, batch = policy(), policy(3)
    histories = [[0, 2, 11, 4, 3]] * 3
    seeds = [39, 11, 107]
    feed = [t for t in histories[0] for _ in seeds]
    keep = 0
    try:
        for step in range(8):
            active = [1, int(step < 4), 1]
            response = batch.request(f"bgen keep={keep} ids={','.join(map(str, feed))} "
                                     f"seeds={','.join(map(str, seeds))} active={','.join(map(str, active))} "
                                     f"temp={0 if greedy else 1}", ("bend",))
            got = next([int(t) for t in row[1:]] for row in response if row[0] == "bt")
            for row, history in enumerate(histories):
                if not active[row]:
                    assert got[row] == 0
                    continue
                seq.request("reset", ("reset",))
                response = seq.request(f"gen keep=0 ids={','.join(map(str, history))} n=1 "
                                       f"temp={0 if greedy else 1} topk=0 seed={seeds[row]} stop=-1", ("end",))
                want = next(int(r[1]) for r in response if r[0] == "t")
                assert got[row] == want, (step, row)
            # Diverge histories, including arbitrary forced tokens and padding
            # in a completed lane: neither may contaminate another lane.
            if step == 2:
                got[0] = 9
            if step >= 4:
                got[1] = 0
            histories = [h + [t] for h, t in zip(histories, got)]
            keep += len(feed) // 3
            feed = got
    finally:
        seq.close()
        batch.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("trit", [False, True])
def test_resident_decoder_reloads_all_weight_forms(model, decoder, tmp_path, device, shared, trit):
    import shutil
    from tfs.graph_rl import BatchedRunner
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")
    if trit:
        e = np.load(model / "E.npy")
        np.save(model / "E.npy", np.sign(e).astype(np.int16)*256)
    updated = tmp_path / "updated weights"
    shutil.copytree(model, updated)
    # Change embeddings, group scores, transformer matrices, scales and gains.
    # A gain-only or last-layer-only update would miss stale packed/GEMM copies.
    cfg = IH.Cfg(*np.load(model / "cfg.npy").tolist())
    rng = np.random.default_rng(847)
    for name, _, _ in IH.mat_names(cfg):
        master = np.load(updated / f"{name}.npy")
        value = rng.integers(-16000, 16000, master.shape, dtype=np.int16)
        if trit and name == "E":
            value = np.sign(value).astype(np.int16)*256
        np.save(updated / f"{name}.npy", value)
        scale = np.load(updated / f"{name}.e.npy")
        np.save(updated / f"{name}.e.npy", np.maximum(1, scale//2))
    for name in IH.gain_names(cfg):
        gain = np.load(updated / f"{name}.npy")
        np.save(updated / f"{name}.npy", gain*3//4)
    c = EmptyCircuits()
    resident = BatchedRunner(model, decoder, c, 4, tmax=128, device=device, shared=shared)
    pid = resident.policy.proc.pid
    histories = [[0, 2, 9, 4, 3], [0, 2, 17, 9, 20, 4, 3]]
    old, new = [], []
    try:
        # Revisit original weights after the update as well: no old activation
        # or derived weight may survive either transition.
        for round_no, step in enumerate((model, updated, model)):
            if round_no:
                resident.reload(step)
            fresh = BatchedRunner(step, decoder, c, 4, tmax=128, device=device, shared=shared)
            try:
                rows = []
                for prompt in histories:
                    got = resident.sample_group(prompt, 20, [11, 39, 73, 107])
                    assert got == fresh.sample_group(prompt, 20, [11, 39, 73, 107])
                    rows.extend(got)
                if round_no == 0:
                    old = rows
                elif round_no == 1:
                    new = rows
                else:
                    assert rows == old
            finally:
                fresh.close()
            assert resident.policy.proc.pid == pid
        assert new != old  # The test must actually exercise changed behavior.
        np.save(updated / "qlevels.npy", np.array([4], dtype=np.int64))
        with pytest.raises(ValueError, match="qlevels.npy"):
            resident.reload(updated)
        # Rejected metadata changes leave the running decoder usable.
        assert resident.sample_group(histories[0], 20, [11, 39, 73, 107]) == old[:4]
        if trit and device == "gpu":
            (updated / "qlevels.npy").unlink()
            e = np.load(updated / "E.npy")
            e[0, 0] = 2048
            np.save(updated / "E.npy", e)
            with pytest.raises(RuntimeError, match="90|ended"):
                resident.reload(updated)
    finally:
        resident.close()


@pytest.mark.skipif(not target.METAL, reason="Metal required")
@pytest.mark.parametrize("shared", [False, True])
def test_rollout_prefill_chunk_capacity_does_not_change_history(model, decoder, shared):
    from tfs.graph_rl import BatchedRunner
    prompt = [0, 2] + [9, 17, 20]*30 + [4, 3]
    seeds = [11, 39, 73, 107]
    reference = Runner(model, decoder, EmptyCircuits(), tmax=128, reuse_prompt=False)
    try:
        want = reference.sample_group(prompt, 24, seeds)
    finally:
        reference.close()
    for capacity in (16, 64, 256):
        runner = BatchedRunner(model, decoder, EmptyCircuits(), 4, tmax=128,
                               shared=shared, prefill=capacity)
        try:
            assert runner.sample_group(prompt, 24, seeds) == want
        finally:
            runner.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_prompt_reuse_matches_reset(model, decoder, device):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")

    class EmptyCircuits:
        ts = SimpleNamespace(M=np.zeros(80, dtype=np.int64), v0=80)
        supported = set()

        def reset(self):
            pass

        def feed(self, token):
            return -1

    expected = []
    prompts = [[0, 2, 11, 4, 3]] * 3 + [[0, 2, 17, 4, 3]] * 2
    for reuse in [False, True]:
        runner = Runner(model, decoder, EmptyCircuits(), tmax=64, device=device, reuse_prompt=reuse)
        try:
            rows = [runner.sample(p, 12, 31+i) for i, p in enumerate(prompts)]
            if reuse:
                assert rows == expected
                assert runner.reused_prefix_tokens == 12
            else:
                expected = rows
        finally:
            runner.close()


@pytest.mark.parametrize("reuse_mb", [0, 8])
def test_compiled_circuit_contexts_are_isolated(tmp_path, monkeypatch, reuse_mb):
    from tfs import tools as TL, calc
    from tfs.graph_rl import Circuits
    from space.web import toolnets
    ts = TL.Toolset.plan(32, ["calc"])
    ts.export(tmp_path / "nets", log=lambda _: None)
    for tool in ts.tools:
        tool.load(tmp_path / "nets" / tool.dirname)
    monkeypatch.setattr(toolnets, "load", lambda _: (ts, ts.tools))
    root = Circuits(tmp_path / "nets", tmp_path / "native", 512, reuse_mb=reuse_mb)
    lanes = [root.fork() for _ in range(3)]
    streams = [calc.session(ts.get("calc").lay, np.random.default_rng(i), n_calls=5) for i in range(3)]
    expected = []
    for stream in streams:
        spec = ts.get("calc").spec()
        expected.append([spec.feed(token) for token in stream])
    try:
        forced = 0
        # Lane 1 advances twice as fast; switching contexts must preserve each
        # tool's attention history and pending forced-output state.
        positions = [0, 0, 0]
        while any(p < len(s) for p, s in zip(positions, streams)):
            for r in [0, 1, 2, 1]:
                p = positions[r]
                if p < len(streams[r]):
                    got = lanes[r].feed(streams[r][p])
                    want = expected[r][p]
                    assert got == (-1 if want is None else want)
                    forced += got >= 0
                    positions[r] += 1
        assert forced > 20
        lanes[0].reset()
        for i, token in enumerate(streams[2]):
            got = lanes[0].feed(token)
            assert got == (-1 if expected[2][i] is None else expected[2][i])
    finally:
        for lane in lanes:
            lane.close()
        root.close()


@pytest.mark.parametrize("live_only", [False, True])
def test_skill_reuse_matches_state_not_transformer_history(tmp_path, monkeypatch, live_only):
    import ctypes
    from tfs import tools as TL, calc
    from tfs.graph_rl import Circuits
    from space.web import toolnets
    ts = TL.Toolset.plan(32, ["calc"])
    ts.export(tmp_path / "nets", log=lambda _: None)
    ts.get("calc").load(tmp_path / "nets" / "calc")
    monkeypatch.setattr(toolnets, "load", lambda _: (ts, ts.tools))
    root = Circuits(tmp_path / "nets", tmp_path / "native", 128, reuse_mb=8)
    a, b, reference = [root.fork() for _ in range(3)]
    for c in (a, b):
        root.lib.tn_context_live_only(c.context, int(live_only))
    root.lib.tn_reuse_attach(reference.context, None)
    root.lib.tn_wire.argtypes = [ctypes.c_int, ctypes.c_int64]
    root.lib.tn_wire.restype = ctypes.c_int64
    root.lib.tn_wires.argtypes = [ctypes.c_int]
    root.lib.tn_wires.restype = ctypes.c_int64
    lay = ts.get("calc").lay
    call = [lay.CALC, lay.digits[2], next(t for t, op in lay.ops.items() if op == "add"),
            lay.digits[3], lay.EQ]
    try:
        # Different ordinary tokens are distinct transformer histories. The
        # pure calculator may share only if its actual features and K/V agree.
        for c, prefix in [(a, [0, 6, 7]), (b, [0, 8, 9]), (reference, [0, 8, 9])]:
            for t in prefix:
                c.feed(t)
        before = root.reuse.stats()["hits"]
        for t in call + [lay.digits[5], lay.DONE]:
            a.feed(t)
            assert b.feed(t) == reference.feed(t)
            root.lib.tn_context_select(reference.context)
            want = [root.lib.tn_wire(0, i) for i in range(root.lib.tn_wires(0))]
            root.lib.tn_context_select(b.context)
            assert [root.lib.tn_wire(0, i) for i in range(len(want))] == want
        assert root.reuse.stats()["hits"] > before
        assert root.reuse.stats()["live_hits"] > 0
        # The last live producer may disappear while another lane continues.
        b.close()
        b = root.fork()
        root.lib.tn_context_live_only(b.context, int(live_only))
        # Same final EQ token, different resolved operand and circuit state.
        for c in (b, reference):
            c.reset()
        other = call.copy()
        other[1] = lay.digits[9]
        for t in [0, 8, 9] + other:
            assert b.feed(t) == reference.feed(t)
        # Cache is version/limit scoped and cannot attach to a shorter context.
        short = root.lib.tn_context_create(root.blob, 64)
        assert root.lib.tn_reuse_attach(short, root.reuse.pointer) == 1
        root.lib.tn_context_destroy(short)
        other_blob = ctypes.create_string_buffer(root.blob.raw)
        other_version = root.lib.tn_context_create(other_blob, 128)
        assert root.lib.tn_reuse_attach(other_version, root.reuse.pointer) == 1
        root.lib.tn_context_destroy(other_version)
        assert root.reuse.stats()["stored_bytes"] <= 8 * 1048576
        if live_only:
            assert root.reuse.stats()["stored_bytes"] == 0
    finally:
        for c in (a, b, reference, root):
            c.close()


def test_skill_reuse_resolves_each_attempts_references(tmp_path, monkeypatch):
    from tfs import tools as TL
    from tfs.graph_rl import Circuits
    from space.web import toolnets
    ts = TL.Toolset.plan(70, ["calc", "bind"])
    ts.export(tmp_path / "nets", log=lambda _: None)
    for t in ts.tools:
        t.load(tmp_path / "nets" / t.dirname)
    monkeypatch.setattr(toolnets, "load", lambda _: (ts, ts.tools))
    root = Circuits(tmp_path / "nets", tmp_path / "native", 256, reuse_mb=8)
    cached, reference = root.fork(), root.fork()
    root.lib.tn_reuse_attach(reference.context, None)
    ca, bl = ts.get("calc").lay, ts.get("bind").lay
    skeleton = [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[1], ca.EQ]

    def execute(c, a, word):
        c.reset()
        prompt = [0, 2, word, *ca.number(a), 12, *ca.number(13), 4, 3]
        for t in prompt:
            c.feed(t)
        tape = []
        for t in skeleton:
            tape.append(t)
            nxt = c.feed(t)
            while nxt >= 0:
                assert len(tape) < 128
                tape.append(nxt)
                nxt = c.feed(nxt)
        return tape

    try:
        # Same skeleton resolves to 27+13 in different language contexts, then
        # to 28+13. The binder must run independently before any pure-net reuse.
        for a, word in [(27, 10), (27, 11), (28, 11), (27, 10)]:
            hits = root.reuse.stats()["hits"]
            got = execute(cached, a, word)
            if (a, word) == (27, 11):
                assert root.reuse.stats()["hits"] > hits
            assert got == execute(reference, a, word)
            assert got == skeleton + [bl.GO] + ca.call(a, "add", 13) + ca.number(a+13) + [ca.DONE]
        assert root.reuse.stats()["hits"] > 0
    finally:
        for c in (cached, reference, root):
            c.close()


@pytest.mark.skipif(not target.METAL, reason="Metal required")
def test_trajectory_cache_reuses_continuations_without_crossing_branches(model, decoder):
    class EmptyCircuits:
        ts = SimpleNamespace(M=np.zeros(80, dtype=np.int64), v0=80)
        supported = set()

        def reset(self):
            pass

        def feed(self, token):
            return -1

    outputs = []
    for cached in [False, True]:
        runner = Runner(model, decoder, EmptyCircuits(), tmax=64, device="gpu",
                        reuse_prompt=True, trajectory_cache=cached)
        try:
            rows = []
            # Repeated greedy paths, then stochastic branches, then a changed
            # prompt. Reuse must stop exactly where the input history differs.
            for prompt, greedy in [([0, 2, 11, 79, 3], True), ([0, 2, 11, 79, 3], False),
                                   ([0, 2, 17, 79, 3], False)]:
                rows.extend(runner.sample_group(prompt, 12, [31, 32, 39, 107], greedy=greedy))
            if cached:
                assert rows == outputs
                assert runner.reused_trajectory_tokens > 24
            else:
                outputs = rows
        finally:
            runner.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_shared_prefix_branches_inside_prefill_and_resets(model, decoder, device):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")

    class BatchPolicy(ServePolicy):
        def _query_latent(self):
            return False, {}

    cmd = [str(decoder), str(model), f"cfg={model}", "tmax=64", "raw_policy=1"]
    seq = ServePolicy(cmd, env=trainer_env(device))
    batch = BatchPolicy(cmd + ["rows=4", "batch_serve=1", "batch_share=1"], env=trainer_env(device))
    seeds = [31, 39, 17, 107]
    histories = [[] for _ in seeds]
    keep = 0

    def check(columns, live, expected_stats):
        nonlocal keep, histories
        feed = [t for col in columns for t in col]
        response = batch.request(f"bgen keep={keep} ids={','.join(map(str, feed))} "
                                 f"seeds={','.join(map(str, seeds))} live={','.join(map(str, live))} "
                                 f"active={','.join(map(str, live))} temp=1", ("bend",))
        got = next([int(v) for v in row[1:]] for row in response if row[0] == "bt")
        stats = next([int(v) for v in row[1:]] for row in response if row[0] == "shared")
        assert stats == expected_stats
        for r in range(4):
            histories[r] += [col[r] for col in columns]
            if not live[r]:
                assert got[r] == 0
                continue
            seq.request("reset", ("reset",))
            response = seq.request(f"gen keep=0 ids={','.join(map(str, histories[r]))} "
                                   f"n=1 temp=1 topk=0 seed={seeds[r]} stop=-1", ("end",))
            assert got[r] == next(int(row[1]) for row in response if row[0] == "t")
        keep += len(columns)

    try:
        check([[t]*4 for t in [0, 2, 11, 4, 3]], [1]*4, [20, 5, 0])
        # Split 1 -> 2 -> 3 within a single feed. The equal final tokens cannot
        # merge histories that diverged earlier.
        check([[10, 10, 11, 11], [12, 13, 14, 14], [9, 9, 9, 9]], [1]*4, [32, 13, 2])
        check([[0, 3, 6, 0]], [0, 1, 1, 0], [36, 16, 2])
        batch.request("reset", ("reset",))
        keep = 0
        histories = [[] for _ in seeds]
        check([[t]*4 for t in [0, 19, 3]], [1]*4, [12, 3, 0])
    finally:
        seq.close()
        batch.close()


def test_live_binding_and_echo_preserve_reference_isolation(tmp_path, monkeypatch):
    import ctypes
    from tfs import tools as TL
    from tfs.graph_rl import Circuits
    from space.web import toolnets
    ts = TL.Toolset.plan(70, ["calc", "bind", "echo"])
    ts.export(tmp_path / "nets", log=lambda _: None)
    for tool in ts.tools:
        tool.load(tmp_path / "nets" / tool.dirname)
    monkeypatch.setattr(toolnets, "load", lambda _: (ts, ts.tools))
    root = Circuits(tmp_path / "nets", tmp_path / "native", 256, reuse_mb=8, profile=True)
    live = [root.fork() for _ in range(2)]
    reference = [root.fork() for _ in range(2)]
    for lane in live:
        root.lib.tn_context_live_only(lane.context, 1)
    for lane in reference:
        root.lib.tn_reuse_attach(lane.context, None)
    root.lib.tn_wire.argtypes = [ctypes.c_int, ctypes.c_int64]
    root.lib.tn_wire.restype = ctypes.c_int64
    root.lib.tn_wires.argtypes = [ctypes.c_int]
    root.lib.tn_wires.restype = ctypes.c_int64
    ca, bl, ec = (ts.get(k).lay for k in ("calc", "bind", "echo"))
    skeleton = [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[1], ca.EQ]

    def stream(a):
        return ([0, 2, 10, *ca.number(a), 12, *ca.number(13), 4, 3] + skeleton +
                [bl.GO] + ca.call(a, "add", 13) + ca.number(a+13) + [ca.DONE] +
                [ec.RES] + ca.number(a+13) + [ec.END])

    try:
        for operands in [(27, 27), (27, 28), (28, 28), (28, 27)]:
            streams = [stream(a) for a in operands]
            for lane in live + reference:
                lane.reset()
            for p in range(max(map(len, streams))):
                for lane, ref, tokens in zip(live, reference, streams):
                    if p >= len(tokens):
                        continue
                    assert lane.feed(tokens[p]) == ref.feed(tokens[p])
                    # All wires plus continued reference expansion/result copying,
                    # not merely the first forced token, must be identical.
                    for t in range(len(ts.tools)):
                        root.lib.tn_context_select(ref.context)
                        want = [root.lib.tn_wire(t, i) for i in range(root.lib.tn_wires(t))]
                        root.lib.tn_context_select(lane.context)
                        assert [root.lib.tn_wire(t, i) for i in range(len(want))] == want
        for t, tool in enumerate(ts.tools):
            if tool.kind in ("bind", "echo"):
                assert root.lib.tn_profile_stat(t, 3) > 0  # Actual live-copy path used.
        assert root.reuse.stats()["stored_bytes"] == 0
    finally:
        for lane in live + reference + [root]:
            lane.close()
