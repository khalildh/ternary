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
def test_batched_sampler_has_private_rng_and_cache(model, decoder, device, greedy):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")

    class BatchPolicy(ServePolicy):
        def _query_latent(self):
            return False, {}

    def policy(rows=1):
        cls = BatchPolicy if rows > 1 else ServePolicy
        return cls([str(decoder), str(model), f"cfg={model}", "tmax=64", "raw_policy=1",
                    f"rows={rows}", f"batch_serve={int(rows > 1)}"], env=trainer_env(device))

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


def test_compiled_circuit_contexts_are_isolated(tmp_path, monkeypatch):
    from tfs import tools as TL, calc
    from tfs.graph_rl import Circuits
    from space.web import toolnets
    ts = TL.Toolset.plan(32, ["calc"])
    ts.export(tmp_path / "nets", log=lambda _: None)
    for tool in ts.tools:
        tool.load(tmp_path / "nets" / tool.dirname)
    monkeypatch.setattr(toolnets, "load", lambda _: (ts, ts.tools))
    root = Circuits(tmp_path / "nets", tmp_path / "native", 512)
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
