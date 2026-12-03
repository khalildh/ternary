"""Durable checkpoint decisions under failed guards and rejected candidates."""
import copy
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from crowd import agent_package as P
from scripts.webgpu_train.campaign_round import atomic, read
from scripts.webgpu_train.campaign_server import Campaign, handler, training_url
from test_agent_package import package  # noqa: F401


@pytest.mark.parametrize("guard_ok,approve", [(True, True), (True, False), (False, True)])
def test_only_guarded_verified_approved_results_advance_checkpoint(package, tmp_path, guard_ok, approve):
    base, m = package
    campaign = Campaign.__new__(Campaign)
    campaign.root = tmp_path / "root"; campaign.state = tmp_path / "state"
    campaign.config = dict(campaign_id="c" * 64)
    campaign.initial = m; campaign.backend = None
    campaign.lock = threading.RLock(); campaign.public = {}
    campaign.journal = dict(campaign_id="c" * 64, round=0, attempts=1, package_id=m["package_id"],
                            checkpoint="initial", active="attempt-test", promoted=0, verified=0)
    for name in ("attempts", "checkpoints", "receipts"): (campaign.state / name).mkdir(parents=True)
    attempt = campaign.state / "attempts/attempt-test"; attempt.mkdir()
    (attempt / "guard").mkdir(); (attempt / "round").mkdir()
    P.snapshot(base, attempt / "round/current")
    current = copy.deepcopy(m)
    if approve:
        np.save(attempt / "round/current/learned.npy", np.array([[2, 3]], np.int16))
        current["files"]["learned.npy"].update(sha256=P.J.file_sha(attempt / "round/current/learned.npy"))
        current = P._write_manifest(attempt / "round/current", current)
    atomic(attempt / "request.json", dict(round=0))
    atomic(attempt / "guard/execution.json", dict(returncode=0 if guard_ok else -15,
        stop_reason=None if guard_ok else "memory_floor", leftover_owned_pids=[]))
    if not guard_ok: atomic(attempt/'verification-handoff.json',dict(pending='fixture'))
    outcome = dict(native_replay_verified=True, promoted=approve, active_package_id=current["package_id"],
                   evaluation=dict(approved=approve, evaluation_pins=m["evaluation_pins"], candidate_package_id=current["package_id"]))
    atomic(attempt / "result.json", dict(campaign_id="c" * 64, request_sha256=P.J.file_sha(attempt / "request.json"),
        source_package_id=m["package_id"], completed=True, outcome=outcome))
    campaign.finish(attempt)
    saved = read(campaign.state / "state.json")
    assert saved["round"] == int(guard_ok) and saved["active"] is None
    assert saved["promoted"] == int(guard_ok and approve)
    assert saved["package_id"] == (current["package_id"] if guard_ok and approve else m["package_id"])
    assert not attempt.exists()
    if not guard_ok: assert (campaign.state/'receipts/attempt-test/retained-attempt/verification-handoff.json').exists()
    assert read(campaign.state / "receipts/attempt-test/receipt.json")["next_state"] == saved
    if guard_ok and approve: P.check_package(campaign.state / "checkpoints" / saved["checkpoint"], saved["package_id"])


@pytest.mark.parametrize("profile", ["desktop", "portable-paged"])
def test_campaign_link_selects_the_pinned_browser_profile(profile):
    status = dict(phase="ready", verified=0, promoted=0, browser_profile=profile,
                  training_url=training_url(dict(browser_profile=profile), "b" * 64))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(SimpleNamespace(status=lambda: status)))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/").read().decode()
        if profile == "portable-paged":
            assert "&amp;storage=1" in page and "3 GB" in page
            assert "Chrome with supported" not in page
        else:
            assert "storage=1" not in page and "Chrome with supported" in page
        assert "Every update is replayed" in page
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)
    assert "storage=1" not in training_url({}, "b" * 64)


def test_resource_interruption_retains_one_staged_update_and_retries(monkeypatch, tmp_path):
    campaign = Campaign.__new__(Campaign)
    campaign.backend = 1234
    states, spawned = [], []
    campaign.set_status = lambda phase, **fields: states.append((phase, fields))
    campaign.spawn = lambda path: spawned.append(path)
    attempt = tmp_path / "attempt"; attempt.mkdir(); (attempt / "guard").mkdir()
    atomic(attempt / "verification-handoff.json", {"pin":"fixture"})
    atomic(attempt / "guard/execution.json", {"stop_reason":"memory_floor"})
    payload = attempt / "staged-upload.fixture"; payload.write_bytes(b"retain this donation")
    monkeypatch.setattr(P.J, "free_memory_percent", lambda: 44)
    assert campaign.retry_verification(attempt)
    assert not spawned and payload.read_bytes() == b"retain this donation"
    assert states[-1][0] == "waiting_for_verification_memory"
    atomic(attempt / "result.json", {"completed": True, "unguarded": True})
    monkeypatch.setattr(P.J, "free_memory_percent", lambda: 45)
    assert campaign.retry_verification(attempt)
    assert spawned == [attempt] and (attempt / "guard-retry-1/execution.json").exists()
    assert not (attempt / "result.json").exists()
    assert read(attempt / "guard-retry-1/uncommitted-result.json")["unguarded"]
    for n in (2,3): (attempt / f"guard-retry-{n}").mkdir()
    (attempt / "guard").mkdir(); atomic(attempt / "guard/execution.json", {"stop_reason":"memory_floor"})
    assert campaign.retry_verification(attempt)
    assert len(spawned) == 1 and states[-1][0] == "verification_interrupted"
    assert payload.exists()
    atomic(attempt / "guard/execution.json", {"stop_reason":None})
    assert not campaign.retry_verification(attempt)


def test_device_dashboard_survives_receiver_shutdown(tmp_path):
    campaign = Campaign.__new__(Campaign)
    campaign.state = tmp_path
    campaign.config = dict(workers_per_round=2,browser_profile='portable-paged')
    campaign.lock = threading.RLock()
    campaign.public = dict(phase='verifying',round=1,package_id='b'*64)
    campaign.journal = dict(active='attempt-test')
    (tmp_path/'receipts').mkdir()
    attempt = tmp_path/'attempts/attempt-test'; attempt.mkdir(parents=True)
    atomic(attempt/'device-status.json',dict(workers={'phone':dict(stage='submitted'),'mac':dict(stage='submitted')},
        jobs=[dict(id='one'),dict(id='two')],events=[],traffic={},shards_submitted=2))
    status = campaign.dashboard_status()
    assert status['phase'] == 'verifying' and len(status['workers']) == len(status['jobs']) == 2
    server = ThreadingHTTPServer(('127.0.0.1',0),handler(campaign))
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}/llm') as response:
            assert 'Previous rounds' in response.read().decode()
            assert response.headers['Cross-Origin-Embedder-Policy'] == 'require-corp'
    finally: server.shutdown();server.server_close();thread.join(timeout=3)


@pytest.mark.parametrize('verified,promoted', [(True, False), (True, True), (False, True)])
def test_dashboard_separates_rounds_and_only_reports_guarded_results(tmp_path, verified, promoted):
    campaign = Campaign.__new__(Campaign)
    campaign.state = tmp_path
    campaign.config = dict(workers_per_round=2)
    campaign.lock = threading.RLock()
    campaign.public = dict(phase='ready', round=1, package_id='b'*64)
    campaign.journal = dict(active='attempt-new')
    prior = tmp_path/'receipts/attempt-old';prior.mkdir(parents=True)
    attempt = tmp_path/'attempts/attempt-new';attempt.mkdir(parents=True)
    snapshot = dict(workers={'phone':dict(step=9,steps=9,stage='submitted',loss=3.9)},
        jobs=[dict(id='old')],events=[dict(kind='staged')],traffic=dict(upload=200),shards_submitted=1)
    atomic(prior/'device-status.json', snapshot)
    outcome = dict(promoted=promoted, active_package_id='b'*64,
        shard_receipts=[dict(worker='phone',native_replay_verified=True,replay_files={'a':{},'b':{}})],
        evaluation=dict(macro_gain_passed=False,regressed_families=['language'],scores={
            'base': {'language':dict(tokens=2,loss_sum_q16=4*65536)},
            'candidate': {'language':dict(tokens=2,loss_sum_q16=6*65536)}}))
    atomic(prior/'receipt.json',dict(request=dict(round=0),verified=verified,result=dict(outcome=outcome)))
    # A fresh round must not inherit old jobs, traffic, events or devices.
    status=campaign.dashboard_status()
    assert status['workers']=={} and status['jobs']==[] and status['events']==[]
    assert status['traffic']['upload']==0 and status['shards_submitted']==0
    result=status['round_history'][0]
    assert result['round']==0 and result['verified'] is verified
    if verified:
        assert result['promoted'] is promoted and result['workers']['phone']['replay_file_count']==2
        assert result['macro_base_loss']==2 and result['macro_candidate_loss']==3
    else:
        assert result['promoted'] is None and result['families']==[]
        assert result['workers']['phone']['native_replay_verified'] is False
    # Same device starts another round; its old result remains separate.
    atomic(attempt/'device-status.json',dict(workers={'phone':dict(step=1,loss=4.2)},jobs=[dict(id='new')],
        events=[],traffic=dict(upload=0),shards_submitted=0))
    status=campaign.dashboard_status()
    assert status['workers']['phone']['step']==1 and status['jobs'][0]['id']=='new'
    assert status['round_history'][0]['workers']['phone']['step']==9
    # No active snapshot during preparation must never fall back to old work.
    campaign.journal['active']=None
    assert campaign.dashboard_status()['workers']=={}
    assert read(prior/'device-status.json')==snapshot
    # A committed receipt takes precedence during the cursor transition.
    campaign.journal['active']='attempt-old'
    assert campaign.dashboard_status()['workers']=={}
