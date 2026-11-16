"""Policy gradient signs, integer CPU/Metal parity, forced-token masking."""
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tfs.graph_rl import advantages, policy_batch, grouped_batch, outcome
from tern import intref_hybrid as IH, target
from tern.intref import rshr
from tern.compiler import build

ROOT = Path(__file__).resolve().parents[1]


def test_mask_and_shift():
    samples = [dict(prompt=[1, 2], reply=[3, 4, 5, 6], written=[True, False, False, True]),
               dict(prompt=[1, 2], reply=[7, 8], written=[True, True])]
    tok, tgt, weights = policy_batch(samples, [65536, 0])
    assert tok.tolist() == [[1, 2, 3, 4, 5], [1, 2, 7, 0, 0]]
    assert tgt.tolist() == [[-1, 3, -1, -1, 6], [-1, 7, 8, -1, -1]]
    assert weights.tolist() == [[0, 81920, 0, 0, 81920], [0, -81920, -81920, 0, 0]]
    assert np.all(weights[tgt < 0] == 0)
    assert advantages([123, 123, 123]).tolist() == [0, 0, 0]


def test_auxiliary_does_not_make_degenerate_group_rl():
    sample = dict(prompt=[1], reply=[2, 3], written=[True, False])
    _, tgt, w = policy_batch([sample, sample], [0, 0], [([1, 4, 5], [0, 1, 0], 3277)])
    assert not w[:2].any()
    assert w[2, 0] > 0 and w[2, 1] == 0
    assert tgt[2].tolist() == [4, -1]
    _, _, control = policy_batch([sample, sample], [65536, 0], [([1, 4, 5], [0, 1, 0], 3277)], policy_q16=0)
    assert not control[:2].any()
    np.testing.assert_array_equal(w[2], control[2])


def test_short_failure_scales_whole_batch_without_overflow():
    samples = [dict(prompt=[1], reply=[2] * 1000, written=[True] + [False] * 999),
               dict(prompt=[1], reply=[3] * 1000, written=[True] * 1000)]
    (_, tgt, w), scale = policy_batch(samples, [0, 65536], return_scale=True, normalization="sequence")
    assert 0 < scale < 1
    assert np.abs(w).max() == 64 * 65536
    assert w[0, 0] < 0 and (w[1] > 0).all()
    assert not w[tgt < 0].any()
    assert abs(int(w[0, 0]) + int(w[1].sum())) <= 1000  # only Q16 rounding


def test_group_normalization_cancels_identical_action_prefix():
    # Both attempts chose the same first action, but one failed after one token.
    # Unequal length normalization wrongly assigns that common action a gradient.
    samples = [dict(prompt=[1], reply=[2], written=[True]),
               dict(prompt=[1], reply=[2, 3, 4, 5], written=[True] * 4)]
    _, _, group = policy_batch(samples, [0, 65536])
    _, _, sequence = policy_batch(samples, [0, 65536], normalization="sequence")
    assert int(group[:, 0].sum()) == 0
    assert int(sequence[:, 0].sum()) != 0
    assert int(advantages([0, 4369, 4369, 4369]).sum()) == 0


def test_batched_graphs_have_separate_baselines_and_contexts():
    a = dict(prompt=[1, 2], reply=[3], written=[True])
    b = dict(prompt=[8, 9], reply=[10, 11], written=[True, False])
    (tok, tgt, w), _ = grouped_batch([([a, a], [65536, 65536], []), ([b, b], [65536, 0], [])])
    assert tok.tolist() == [[1, 2, 0], [1, 2, 0], [8, 9, 10], [8, 9, 10]]
    assert not w[:2].any()  # all-success group cannot borrow the other group's failure
    assert w[2, 1] > 0 and w[3, 1] < 0
    assert not w[tgt < 0].any()


def test_reward_requires_calls_and_stopping():
    from test_tfs_graphs import V0, KINDS, CONFIGS, codec_of
    from tfs import graphs as G, tools as TL
    ts = TL.Toolset.plan(V0, KINDS, configs=CONFIGS)
    _, tm, enc, prompt = codec_of(ts)
    d = G.generate(ts, prompt, enc, tm, np.random.default_rng(71), "train", lengths=[2])
    assert d is not None
    ids, mask, _, info, graph = d
    n = info["prompt"]
    case = dict(calls=G.calls(ts, graph), value=info["value"])
    sample = dict(prompt=ids[:n], reply=ids[n:], written=mask[n:], stopped=True, invalid=False)
    result = outcome(case, sample, ts, None)
    assert result["success"] and result["reward"] == 65536
    assert not outcome(case, {**sample, "stopped": False}, ts, None)["success"]
    assert outcome(case, {**sample, "invalid": True}, ts, None)["reward"] == 0
    # Correct answer alone cannot receive terminal reward for a different graph.
    assert outcome({**case, "calls": []}, sample, ts, None)["reward"] < 65536


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    # Allow the locally built production binary, otherwise compile this source.
    if os.environ.get("GRAPH_RL_TRAIN_BINARY"):
        return Path(os.environ["GRAPH_RL_TRAIN_BINARY"])
    out = tmp_path_factory.mktemp("policy-bin") / "train"
    p = ROOT / "examples/hybrid_int_train.tern"
    build(p.read_text(), str(out), path=str(p))
    return out


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("microbatch", [1, 2])
@pytest.mark.parametrize("trit", [False, True])
@pytest.mark.parametrize("divisor", [1, 16])
def test_signed_gradient_matches_reference(tmp_path, binary, grouped, device, microbatch, trit, divisor):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")
    from test_hybrid_int import make_dir
    d = make_dir(tmp_path / "model", cfg=[80, 32, 1, 2, 6, 1, 2, 8], batches=1, seed=48)
    cv = np.load(d / "cfg.npy").tolist()
    if grouped:
        cv += [127, 0, 32, 4]
        np.save(d / "cfg.npy", np.array(cv, np.int64))
    micro_cv = cv.copy()
    micro_cv[6] = microbatch
    cfg = IH.Cfg(*micro_cv)
    groups = np.arange(cfg.V, dtype=np.int64) % 4 if grouped else None
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    if trit:
        par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    tr = IH.Trainer(cfg, par, seed=31, groups=groups, etrit=trit, lr=16777, steps=10**9)
    for name, v in tr.state().items():
        np.save(d / f"{name}.npy", v)
    if grouped:
        np.save(d / "groups.npy", groups)
    batch = tmp_path / "batch"
    batch.mkdir()
    tok = np.load(d / "tok.npy")[0].reshape(2, 8)
    tgt = np.load(d / "tgt.npy")[0].reshape(2, 8)
    tgt[:, :2] = -1
    weights = np.array([[0, 0, 65539, -65541, 32773, 0, -32771, 65536]]*2, np.int64)
    for name, v in [("tok", tok), ("tgt", tgt), ("weights", weights)]:
        np.save(batch / f"{name}.npy", v)
    grads, losses = [], []
    chunks = 2 // microbatch
    for j in range(chunks):
        sl = slice(j*microbatch, (j+1)*microbatch)
        f = tr.forward(tok[sl].ravel(), tgt[sl].ravel())
        for key in ("dlogits", "dlg", "dgl"):
            if key in f:
                f[key] = rshr(f[key] * rshr(weights[sl], divisor.bit_length() - 1).ravel()[:, None], 16)
        grads.append({k: v.astype(np.int64)*divisor for k, v in tr.backward(f, tok[sl].ravel(), 1 if chunks == 1 else 1024+j).items()})
        losses.extend(f["loss"])
    want = {k: (sum(g[k].astype(np.int64) for g in grads) + chunks//2) // chunks for k in grads[0]}
    out = tmp_path / "grad"
    p = subprocess.run([str(binary), "policy_step", str(d), str(batch), str(out), "update=0", "seed=31", f"grad_divisor={divisor}",
                        f"microbatch={microbatch}", f"etrit={int(trit)}"],
                       capture_output=True, text=True, timeout=180,
                       env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
    assert p.returncode == 0, p.stdout + p.stderr
    for name, expected in want.items():
        got = np.load(out / f"{name}.grad.npy").reshape(-1)
        np.testing.assert_array_equal(got, expected.reshape(-1), err_msg=name)
    np.testing.assert_array_equal(np.load(out / "losses.npy"), losses)
    if grouped:
        # A real update, including persisted optimizer state, equals the integer
        # reference. This catches signs being lost between backward and update.
        from test_hybrid_int import check_state
        tr.lr = 16777
        tr.update(want, 1)
        dest = tmp_path / "updated"
        p = subprocess.run([str(binary), "policy_step", str(d), str(batch), str(dest), "seed=31", f"grad_divisor={divisor}",
                            f"microbatch={microbatch}", f"etrit={int(trit)}"],
                           capture_output=True, text=True, timeout=180,
                           env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
        assert p.returncode == 0, p.stdout + p.stderr
        check_state(tr.state(), dest)
        np.testing.assert_array_equal(np.load(dest / "cfg.npy"), cv)
        if trit and microbatch == 1:
            # The second trit step uses Metal's RF-masked fast update (the first
            # initializes on CPU); it must consume ALL microbatches' E rows.
            gs = []
            for j in range(chunks):
                sl = slice(j*microbatch, (j+1)*microbatch)
                f = tr.forward(tok[sl].ravel(), tgt[sl].ravel())
                for key in ("dlogits", "dlg", "dgl"):
                    if key in f:
                        f[key] = rshr(f[key] * rshr(weights[sl], divisor.bit_length() - 1).ravel()[:, None], 16)
                gs.append({k: v.astype(np.int64)*divisor for k, v in tr.backward(f, tok[sl].ravel(), 2048+j).items()})
            tr.update({k: (sum(g[k].astype(np.int64) for g in gs)+chunks//2)//chunks for k in gs[0]}, 2)
            dest2 = tmp_path / "resumed"
            p = subprocess.run([str(binary), "policy_step", str(dest), str(batch), str(dest2), "seed=31", f"grad_divisor={divisor}",
                                "microbatch=1", "etrit=1", "from_opt=1", "iteration=2"],
                               capture_output=True, text=True, timeout=180,
                               env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
            assert p.returncode == 0, p.stdout + p.stderr
            check_state(tr.state(), dest2)


def test_resume_discards_inference_only_suffix():
    from tfs.graph_rl import resumable_records
    rows = [{"iteration": 1, "resumable": False}, {"iteration": 2, "resumable": True},
            {"iteration": 3, "resumable": False}]
    assert resumable_records(rows) == rows[:2]
    assert resumable_records(rows[:1]) == []
    assert resumable_records([{"iteration": 1}]) == [{"iteration": 1}]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("divisor", [1, 16])
@pytest.mark.parametrize("microbatch", [1, 2])
def test_resident_optimizer_matches_restarted_updates(tmp_path, binary, device, divisor, microbatch):
    if device == "gpu" and not target.METAL:
        pytest.skip("Metal required")
    from types import SimpleNamespace
    from test_hybrid_int import make_dir
    from tfs.graph_rl import persistent_trainer
    d = make_dir(tmp_path / "model", cfg=[80, 32, 1, 2, 6, 1, 2, 8], batches=1, seed=48)
    cv = np.load(d / "cfg.npy").tolist() + [127, 0, 32, 4]
    np.save(d / "cfg.npy", np.array(cv, np.int64))
    cfg = IH.Cfg(*cv)
    groups = np.arange(cfg.V, dtype=np.int64) % 4
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    tr = IH.Trainer(cfg, par, seed=31, groups=groups, etrit=True, lr=16777, steps=10**9)
    for name, value in tr.state().items():
        np.save(d / f"{name}.npy", value)
    np.save(d / "groups.npy", groups)
    a = SimpleNamespace(trainer=binary, seed=31, lr=16777, microbatch=microbatch, gradient_divisor=divisor, step=str(d), device=device)
    server = persistent_trainer(a, d.resolve())
    reference = d
    try:
        for iteration, length in enumerate([8, 5, 8], 1):
            batch = tmp_path / f"batch-{iteration}"
            batch.mkdir()
            ids = np.load(d / "tok.npy")[0].reshape(2, 8)[:, :length]
            targets = np.load(d / "tgt.npy")[0].reshape(2, 8)[:, :length].copy()
            targets[:, :2] = -1
            weights = np.full_like(ids, 65536)
            weights[1] *= -1
            weights[:, :2] = 0
            for name, value in [("tok", ids), ("tgt", targets), ("weights", weights)]:
                np.save(batch / f"{name}.npy", value)
            dest = tmp_path / f"resident-{iteration}"
            server.request(f"step\t{batch}\t{dest}\t{iteration}\t{int(iteration == 3)}", ("trained",))
            fresh = tmp_path / f"process-{iteration}"
            p = subprocess.run([str(binary), "policy_step", str(reference), str(batch), str(fresh),
                                "diagnostics=1",
                                "seed=31", f"microbatch={microbatch}", f"grad_divisor={divisor}", "etrit=1", "egamma=0.000125", "elr=0",
                                f"from_opt={int(iteration > 1)}", f"iteration={iteration}"],
                               capture_output=True, text=True, timeout=180,
                               env={**os.environ, "TERN_DEVICE": device, "TERN_THREADS": "2"})
            assert p.returncode == 0, p.stdout + p.stderr
            for path in dest.glob("*.npy"):
                np.testing.assert_array_equal(np.load(path), np.load(fresh / path.name), err_msg=path.name)
            if iteration < 3:
                assert (dest / "inference_only.txt").exists()
                assert not (dest / "E.m.npy").exists()
                if iteration == 1:
                    # Saving after a skipped/zero-gradient batch must preserve
                    # the resident optimizer without applying weight decay.
                    saved = tmp_path / "checkpoint-only"
                    server.request(f"checkpoint\t{saved}", ("checkpointed",))
                    for path in fresh.glob("*.npy"):
                        if path.name not in ("losses.npy", "saturations.npy", "backward_scale.npy"):
                            np.testing.assert_array_equal(np.load(saved / path.name), np.load(path),
                                                          err_msg=path.name)
            else:
                assert {p.name for p in dest.glob("*.npy")} == {p.name for p in fresh.glob("*.npy")}
            reference = fresh
    finally:
        server.close()


@pytest.mark.parametrize("batched", [False, True])
def test_circuit_disagreement_stops_only_affected_completion(batched):
    from types import SimpleNamespace
    from tfs.graph_rl import Runner, BatchedRunner, CircuitMismatch

    class Circuit:
        ts = SimpleNamespace(M=np.zeros(16), v0=16)
        supported = set()

        def reset(self):
            pass

        def feed(self, token):
            if token == 7:
                raise CircuitMismatch(4, 8, 9)
            return -1

    class Policy:
        def __init__(self):
            self.requests = []

        def request(self, command, _):
            self.requests.append(command)
            if command == "reset":
                return []
            if command.startswith("bgen"):
                return [["bt", "7", "2"]]  # one failed lane, one valid stop
            return [["t", "7"]]

    policy = Policy()
    if batched:
        runner = object.__new__(BatchedRunner)
        runner.policy, runner.rows, runner.circuits = policy, 2, [Circuit(), Circuit()]
        runner.shared_positions = runner.computed_positions = runner.prefix_branches = 0
        runner.prefix_allocation_seconds = runner.prefix_copy_seconds = 0
        samples = runner.sample_group([1, 2, 3, 4, 5], 10, [11, 12], end_token=2)
        assert samples[1]["stopped"] and not samples[1]["invalid"]
        assert samples[1]["reply"] == [2]
    else:
        runner = object.__new__(Runner)
        runner.policy, runner.circuits = policy, Circuit()
        runner.reuse_prompt, runner.cached_prompt = False, None
        runner.reused_prefix_tokens = runner.reused_trajectory_tokens = 0
        samples = [runner.sample([1, 2, 3], 10, 11)]
    sample = samples[0]
    assert sample["invalid"] and not sample["stopped"]
    assert sample["reply"] == [7] and sample["written"] == [True]
    assert sample["circuit_mismatch"] == dict(position=4, compiled=8, expected=9)
    assert len(policy.requests) == 2  # neither disputed output entered the decoder
    # A broken prompt is a dataset error, not a failed model decision.
    with pytest.raises(CircuitMismatch):
        if batched:
            runner.sample_group([1, 7, 3], 10, [11, 12])
        else:
            runner.sample([1, 7, 3], 10, 11)


def test_optimizer_reset_keeps_checkpoint_trit_reference_rate(tmp_path):
    from types import SimpleNamespace
    from tfs.graph_rl import optimizer_options
    base = tmp_path / "base"
    base.mkdir()
    (base / "E.tset.txt").write_text("egamma=0.000125\npeak=67109\n")
    np.save(tmp_path / "sched.npy", np.array([1, 0, 16777]))
    a = SimpleNamespace(step=str(base), lr=8389)
    assert optimizer_options(a, base) == ["from_opt=0", "peak=67109"]
    a.initial_optimizer = "preserve"
    assert optimizer_options(a, base) == ["from_opt=1", "peak=67109"]
    resumed = tmp_path / "step_0016"
    resumed.mkdir()
    (resumed / "E.tset.txt").write_text("peak=8389\n")
    # Existing runs resume at their own reference, even if the initial checkpoint
    # has a different peak. An explicit override is recorded in the run config.
    assert optimizer_options(a, resumed) == ["from_opt=1", "peak=8389"]
    a.trit_peak = 33554
    assert optimizer_options(a, resumed) == ["from_opt=1", "peak=33554"]
    a.trit_peak = 0
    with pytest.raises(ValueError, match="positive"):
        optimizer_options(a, base)
    a.trit_peak = None
    (base / "E.tset.txt").unlink()
    assert optimizer_options(a, base)[1] == "peak=16777"
    (tmp_path / "sched.npy").unlink()
    assert optimizer_options(a, base)[1] == "peak=8389"


def test_graph_prefix_curriculum_masks_context_and_rewards_only_remaining_work():
    from test_tfs_graphs import V0, KINDS, CONFIGS, codec_of
    from tfs import graphs as G, tools as TL
    from tfs.graph_rl import curriculum_prefix, continuation_outcome
    ts = TL.Toolset.plan(V0, KINDS, configs=CONFIGS)
    _, tm, enc, prompt = codec_of(ts)
    rng = np.random.default_rng(71)
    for _ in range(100):
        generated = G.generate(ts, prompt, enc, tm, rng, "train", lengths=[3])
        if generated is not None and len(G.calls(ts, generated[-1])) >= 2:
            break
    else:
        pytest.fail("could not generate multi-call case")
    ids, mask, _, info, graph = generated
    n = info["prompt"]
    case = dict(prompt=ids[:n], teacher=ids[n:], teacher_mask=mask[n:], calls=G.calls(ts, graph), value=info["value"])
    prefix, pm, provided = curriculum_prefix(case, ts, 31, 1.0)
    assert 0 < provided < len(case["calls"])
    assert curriculum_prefix(case, ts, 31, 1.0) == (prefix, pm, provided)
    assert curriculum_prefix(case, ts, 31, 0.0) == ([], [], 0)
    cut = len(prefix)
    sample = dict(prompt=case["prompt"] + prefix, reply=case["teacher"][cut:],
                  written=case["teacher_mask"][cut:], stopped=True, invalid=False)
    assert continuation_outcome(case, sample, ts, None, prefix, pm, provided)["success"]
    incomplete = {**sample, "reply": [], "written": [], "stopped": False}
    score = continuation_outcome(case, incomplete, ts, None, prefix, pm, provided)
    assert score["prefix"] == provided and score["reward"] == 0
    _, targets, weights = policy_batch([sample, sample], [65536, 0])
    boundary = len(sample["prompt"]) - 1
    assert (targets[:, :boundary] == -1).all() and not weights[:, :boundary].any()
    assert weights[:, boundary:].any()


def test_retention_documents_preserve_masks_and_resume_selection(tmp_path):
    import hashlib
    import json
    from tokenizers import Tokenizer, models
    from tfs.graph_rl import load_retention, retention_example
    t = Tokenizer(models.WordLevel({str(i): i for i in range(8)}, unk_token='0'))
    t.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'tools.json').write_text('{}')
    data = {f'{name}_sha256': hashlib.sha256((tmp_path / f'{name}.json').read_bytes()).hexdigest()
            for name in ('tokenizer', 'tools')}
    doc = dict(id='original:0:6', ids=[0, 1, 2, 3, 4, 5], mask=[0, 0, 1, 0, 0, 1])
    data['documents'] = [doc, {**doc, 'id': 'original:6:12'}]
    p = tmp_path / 'retention.json'
    p.write_text(json.dumps(data))
    docs = load_retention(p, tmp_path)
    first, label = retention_example(docs, 31, 7, 0.5)
    assert (first, label) == retention_example(docs, 31, 7, 0.5)
    samples = [dict(prompt=[0, 1], reply=[2], written=[1])] * 2
    _, targets, weights = policy_batch(samples, [0, 0], [first])
    assert targets[-1].tolist() == [-1, 2, -1, -1, 5]
    assert weights[-1, [0, 2, 3]].tolist() == [0, 0, 0]
    assert first[0] == doc['ids'] and first[1] == doc['mask'] and first[2] == 32768
    data['documents'][0]['mask'][0] = 1
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='mask'):
        load_retention(p, tmp_path)
    data['tools_sha256'] = 'incorrect'
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='tools'):
        load_retention(p, tmp_path)


def test_retention_splits_only_complete_original_documents():
    from tfs.graph_retention import select_documents
    ids = np.array([7, 8, 4, 0, 2, 7, 4, 0, 2, 6, 8, 4, 0, 2, 9])
    mask = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1], dtype=np.uint8)
    # Discard the leading partial document, an overlength complete document,
    # and the trailing incomplete document. Never shorten any of them.
    assert select_documents(ids, mask, 0, 4, 4) == [(3, 7)]
    assert select_documents(ids, mask, 0, 4, 5) == [(3, 7), (7, 12)]
    with pytest.raises(ValueError, match='length'):
        select_documents(ids, mask[:-1], 0, 4, 5)
    mask[5] = 2
    with pytest.raises(ValueError, match='mask'):
        select_documents(ids, mask, 0, 4, 5)


def test_monitor_allows_shared_structures_but_rejects_seen_inputs():
    from tfs.graph_rl import check_monitor
    train = [dict(prompt=[0, 2, 3], keys=[['pair', [1, 2]]], shape='same')]
    fresh = [dict(prompt=[0, 4, 3], keys=[['pair', [3, 4]]], shape='same')]
    check_monitor(fresh, train, 384)
    with pytest.raises(ValueError, match='prompts'):
        check_monitor(train, train, 384)
    with pytest.raises(ValueError, match='operands'):
        check_monitor([{**fresh[0], 'keys': train[0]['keys']}], train, 384)


def test_evaluation_process_blocks_keep_case_order_and_global_seeds(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tfs import graph_rl as g
    runs, seeds = [], []
    class Runner:
        def __init__(self, *args, **kwargs):
            self.count, self.closed = 0, False
            runs.append(self)
        def sample(self, prompt, budget, seed, greedy):
            assert greedy
            self.count += 1
            seeds.append((prompt[0], seed))
            return {}
        def close(self):
            self.closed = True
    monkeypatch.setattr(g, 'Runner', Runner)
    monkeypatch.setattr(g, 'outcome', lambda *args: dict(success=True, answer_ok=True, call_exact=True,
                                                        stopped=True, invalid=False))
    cases = [dict(id=str(i), prompt=[i], length=1) for i in range(129)]
    score = g.evaluate(None, cases, None, SimpleNamespace(ts=None), None, tmp_path/'score.json', 384, 'cpu')
    assert [r.count for r in runs] == [64, 64, 1] and all(r.closed for r in runs)
    assert seeds == [(i, 700000+i) for i in range(129)]
    assert score['n'] == score['success'] == 129


def test_continuation_rate_uses_checkpoint_step_not_schedule_peak(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tfs.graph_rl import checkpoint_learning_rate
    step = tmp_path/'step_05860'
    step.mkdir()
    np.save(tmp_path/'sched.npy', np.array([1, 0, 16777, 0, 5860, 6554, 0, 5860, 0]))
    def native(cmd, **kwargs):
        assert cmd == ['trainer', 'lr', str(tmp_path/'sched.npy'), '5860', '5860']
        assert kwargs['env']['TERN_DEVICE'] == 'cpu'
        return SimpleNamespace(returncode=0, stdout='step 5860 factor 6554 lr 1677\n')
    monkeypatch.setattr('tfs.graph_rl.subprocess.run', native)
    assert checkpoint_learning_rate(step, 'trainer') == 1677
    with pytest.raises(ValueError, match='explicitly'):
        checkpoint_learning_rate(tmp_path/'unknown', 'trainer')
    monkeypatch.setattr('tfs.graph_rl.subprocess.run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='unknown mode'))
    with pytest.raises(ValueError, match='explicitly'):
        checkpoint_learning_rate(step, 'trainer')


def test_shorter_training_budget_keeps_every_complete_teacher():
    from tfs.graph_rl import rollout_budget
    rows = [dict(teacher=[1]*234), dict(teacher=[1]*38)]
    assert rollout_budget(256, 384, rows) == 256
    assert rollout_budget(0, 384, rows) == 384
    with pytest.raises(ValueError, match='completion'):
        rollout_budget(128, 384, rows)
    with pytest.raises(ValueError, match='larger'):
        rollout_budget(512, 384, rows)
