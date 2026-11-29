"""Existing crowd HTTP + shared JS worker + genuine tiny native CPU training.

The evaluator here is explicitly a fixture gate. No browser/WebGPU, full-model,
learned-delegation or production-judge result is inferred from these tests.
"""

import gzip
import inspect
import json
import os
import shutil
import subprocess
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from crowd import agent_package as P
from crowd import llm as L
from crowd.agent_donor import AgentCoordinator
from test_agent_package import native_tools, package_step, record, select, tiny_step  # noqa: F401


def fixture_evaluation(base, candidate, pins, approved, stale=False):
    return dict(approved=approved, source_package_id=P.check_package(base)["package_id"],
                candidate_package_id="0" * 64 if stale else P.check_package(candidate)["package_id"],
                evaluation_pins=pins, evidence_class="fixture", scope="tiny CPU transport lifecycle gate only")


def approve_fixture(base, candidate, pins):
    return fixture_evaluation(base, candidate, pins, True)


def reject_fixture(base, candidate, pins):
    return fixture_evaluation(base, candidate, pins, False)


def stale_fixture(base, candidate, pins):
    return fixture_evaluation(base, candidate, pins, True, stale=True)


def coordinator(tmp_path, native_tools, evaluator, web=None, verification_schedule="inline", upload_chunk_bytes=0):
    if (tmp_path / "round").exists():
        raise ValueError("choose a fresh fixture round directory")
    p = tmp_path / "package"
    pins = {name + "_sha256": P.J.file_sha(path) for name, path in native_tools.items()}
    if web:
        pins.update(browser_js_sha256=P.J.file_sha(Path(web) / "hybrid_int_train.js"),
                    browser_wasm_sha256=P.J.file_sha(Path(web) / "hybrid_int_train.wasm"))
    m = package_step(tiny_step(tmp_path / "source"), p, pins)
    inputs = {}
    for key in ("judge_dependencies_sha256", "judge_config_sha256", "heldout_sha256"):
        path = tmp_path / (key + ".fixture")
        path.write_text("fixed external fixture " + key)
        inputs[key] = path
    m["evaluation_pins"] = {"judge_sha256": P.J.file_sha(inspect.getsourcefile(evaluator)),
                             "judge_entrypoint_sha256": P.digest(dict(module=evaluator.__module__, qualname=evaluator.__qualname__)),
                             **{key: P.J.file_sha(path) for key, path in inputs.items()}}
    m = P._write_manifest(p, m)
    c = select(m, [record(m), record(m, "valid", "run-valid", "trace-valid")])
    data = tmp_path / "data"
    P.prepare_job_data(native_tools["tool"], c, data, steps=1, seq=4, seed=3)
    return AgentCoordinator(p, data, tmp_path / "round", expected_package_id=m["package_id"],
                             **native_tools, evaluator=evaluator, evaluator_path=inspect.getsourcefile(evaluator),
                             evaluation_files=inputs, web=str(web or ""), verification_schedule=verification_schedule,
                             upload_chunk_bytes=upload_chunk_bytes)


@pytest.mark.parametrize("storage", [False, True])
def test_chunked_real_worker_upload_then_native_replay(tmp_path, native_tools, storage):
    co = coordinator(tmp_path, native_tools, reject_fixture, verification_schedule="staged", upload_chunk_bytes=1024)
    output = run_worker(co, tmp_path, storage=storage)
    assert "staged (unverified)" in output and co.pending
    assert "uploaded " in output
    assert co.chunk_upload.received > 1024
    assert not co.chunk_upload.path.exists()
    owner, digest, reply = co.chunk_receipt
    query = {"job": [co.job_id], "ticket": [co.chunk_upload.ticket], "sha256": [digest]}
    assert co.chunk_submit("/api/llm/agent/finish", query, owner, b"finish") == reply
    assert "rejected" in co.chunk_submit("/api/llm/agent/finish", query, "another-worker", b"finish")
    assert co.verify_staged() == "accepted (verified; rolled back)"
    assert co.outcome["native_replay_verified"] and not co.outcome["promoted"]


def run_worker(co, tmp_path, storage=False):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    server = ThreadingHTTPServer(("127.0.0.1", 0), L.make_handler(co))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        denied = urllib.request.urlopen(url + "/api/llm/job?worker=unconsented").read().decode()
        assert "explicit compute donation consent" in denied and "unconsented" not in co.assigned
        page = urllib.request.urlopen(url + "/train-agent").read().decode()
        assert 'id="agent-consent" type="checkbox"' in page and "checked)" in page
        for script in ("agent_package.js", "byte_sources.js", "storage_transport.js", "vendor/hash-wasm/sha256.umd.min.js"):
            with urllib.request.urlopen(url + "/static/" + script) as response:
                assert response.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
                assert response.headers["Content-Type"].startswith("text/javascript")
        result = subprocess.run([node, str(P.J.ROOT / "crowd/llm_node_worker.js"), url, "same-host-native",
                                 str(co.trainer), str(tmp_path / "worker"), "--jobs", "1", "--agent-opt-in",
                                 *(["--storage-transport"] if storage else [])],
                                capture_output=True, text=True, timeout=45,
                                env={**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu", "TERN_THREADS": "1"})
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("evaluator,promoted", [(approve_fixture, True), (reject_fixture, False)])
@pytest.mark.parametrize("storage", [False, True])
def test_real_worker_http_replay_pinned_evaluate_promote_or_rollback(tmp_path, native_tools, evaluator, promoted, storage):
    co = coordinator(tmp_path, native_tools, evaluator)
    baseline = {n: (co.saved / n).read_bytes() for n in P._files(co.saved)}
    output = run_worker(co, tmp_path, storage=storage)
    assert "protected package, curriculum and mutable allowlist verified" in output
    assert "accepted (verified; " + ("promoted" if promoted else "rolled back") + ")" in output
    assert co.done and co.outcome["promoted"] is promoted
    assert co.outcome["evaluation"]["evidence_class"] == "fixture"
    assert co.outcome["native_replay_verified"] is True
    assert co.status()["browser_webgpu_certified"] is False
    # Audit the actual uploaded bytes after the temporary reconstruction has
    # been removed, without trusting an acceptance string or a verified flag.
    upload = (co.dir / "accepted-upload.bundle.gz").read_bytes()
    assert P.J.sha256_bytes(upload) == co.outcome["upload_sha256"]
    assert json.loads((co.dir / "job.json").read_text()) == co.contract
    metadata = {}
    recovered = tmp_path / "recovered-upload"
    L.apply_delta(gzip.decompress(upload), co.saved, recovered, metadata=metadata)
    inventory = P._files(recovered)
    assert co.outcome["replay_files"] == inventory
    assert co.outcome["replay_sha256"] == co.outcome["update_sha256"] == P.digest(inventory)
    assert metadata["agent_provenance"]["job_sha256"] == co.contract["job_sha256"]
    assert metadata["agent_provenance"]["update_sha256"] == co.outcome["update_sha256"]
    replay_event = next(e for e in co.events if e["kind"] == "native-replay-merged")
    assert replay_event["replay_files"] == inventory
    assert replay_event["update_sha256"] == P.digest(inventory)
    active = P.check_package(co.current)
    assert active["package_id"] == co.outcome["active_package_id"]
    if promoted:
        assert active["package_id"] != co.manifest["package_id"]
    else:
        assert {n: (co.current / n).read_bytes() for n in P._files(co.current)} == baseline
    kinds = [e["kind"] for e in co.events]
    assert kinds == ["ready", "assigned", "received", "native-replay-merged", "evaluated",
                     "promoted" if promoted else "rolled-back"]
    assert P.check_package(co.current)["files"]["circuit/fixed.npy"] == co.manifest["files"]["circuit/fixed.npy"]


@pytest.mark.parametrize("failure", ["stale-candidate-score", "changed-configuration", "changed-heldout"])
def test_stale_scores_or_changed_judge_inputs_cannot_promote(tmp_path, native_tools, failure):
    co = coordinator(tmp_path, native_tools, stale_fixture if failure == "stale-candidate-score" else approve_fixture)
    if failure != "stale-candidate-score":
        key = "judge_config_sha256" if failure == "changed-configuration" else "heldout_sha256"
        co.evaluation_files[key].write_bytes(b"changed externally after package was pinned")
    output = run_worker(co, tmp_path)
    assert "rejected:" in output
    assert not co.done and co.outcome is None
    assert "promoted" not in [e["kind"] for e in co.events]
    assert P.check_package(co.current)["package_id"] == co.manifest["package_id"]


def test_protected_upload_rejected_before_native_replay(tmp_path, native_tools, monkeypatch):
    co = coordinator(tmp_path, native_tools, approve_fixture)
    co.next_job("bad", opted_in=True)
    update = tmp_path / "bad"
    update.mkdir()
    for n in co.names:
        shutil.copyfile(co.saved / n, update / n)
    (update / "act.json").write_text("{}")
    provenance = P.update_provenance(co.contract, update, worker_id="bad", opted_in=True, evidence_class="fixture")
    manifest = P.J.manifest(update, co.names + ["act.json"]).encode()
    pb = P.canonical(provenance)
    data = (f"MANIFEST {len(manifest)} manifest\n".encode() + manifest +
            f"PROVENANCE {len(pb)} agent-provenance\n".encode() + pb +
            L.delta_bundle(update, co.saved, co.names + ["act.json"]))
    monkeypatch.setattr(P, "verify_and_merge", lambda *_a, **_k: pytest.fail("invalid upload reached replay"))
    assert "inventory differs" in co.submit("bad", co.job_id, gzip.compress(data))
    assert P.check_package(co.current)["package_id"] == co.manifest["package_id"]


def test_staged_upload_waits_for_separate_operator_replay(tmp_path, native_tools, monkeypatch):
    co = coordinator(tmp_path, native_tools, reject_fixture, verification_schedule="staged")
    baseline = {n: (co.saved / n).read_bytes() for n in P._files(co.saved)}
    with monkeypatch.context() as guard:
        guard.setattr(P, "verify_and_merge", lambda *_a, **_k: pytest.fail("upload started native replay"))
        output = run_worker(co, tmp_path)
    assert "staged (unverified)" in output
    assert co.contract["verification_schedule"] == "staged"
    assert co.pending and not co.busy and not co.done and co.outcome is None
    assert co.status()["jobs"][0]["verified"] is False
    assert not (co.dir / "candidate").exists()
    assert not (co.dir / "accepted-upload.bundle.gz").exists()
    assert {n: (co.current / n).read_bytes() for n in P._files(co.current)} == baseline
    assert "done 1" in co.next_job("same-host-native", opted_in=True)
    with monkeypatch.context() as guard:
        guard.setattr(P.J, "free_memory_percent", lambda: 24)
        with pytest.raises(ValueError, match="25 percent free memory"):
            co.verify_staged()
    assert co.pending and not co.busy and (co.dir / "update").exists()
    # The Node donor and HTTP server have exited before the real CPU replay.
    assert co.verify_staged() == "accepted (verified; rolled back)"
    assert co.done and not co.pending and co.outcome["native_replay_verified"]
    assert co.outcome["promoted"] is False
    assert {n: (co.current / n).read_bytes() for n in P._files(co.current)} == baseline
    assert (co.dir / "accepted-upload.bundle.gz").read_bytes() == (co.dir / "staged-upload.bundle.gz").read_bytes()
    assert [e["kind"] for e in co.events] == ["ready", "assigned", "received", "staged",
                                             "native-replay-merged", "evaluated", "rolled-back"]
    with pytest.raises(ValueError, match="no idle staged update"):
        co.verify_staged()


@pytest.mark.parametrize("tamper", ["pending", "upload", "update", "judge"])
def test_staged_tampering_rejected_before_native_work(tmp_path, native_tools, monkeypatch, tamper):
    co = coordinator(tmp_path, native_tools, approve_fixture, verification_schedule="staged")
    assert "staged (unverified)" in run_worker(co, tmp_path)
    baseline = {n: (co.saved / n).read_bytes() for n in P._files(co.saved)}
    if tamper == "pending":
        path = co.dir / "pending.json"
        pending = json.loads(path.read_text())
        pending["provenance"]["worker_id"] = "changed-after-upload"
        path.write_bytes(P.canonical(pending))
    elif tamper == "upload":
        with (co.dir / "staged-upload.bundle.gz").open("ab") as stream:
            stream.write(b"changed-after-upload")
    elif tamper == "update":
        (co.dir / "update" / co.names[0]).write_bytes(b"changed-after-upload")
    else:
        co.evaluation_files["judge_config_sha256"].write_bytes(b"changed-after-upload")
    monkeypatch.setattr(P.J, "run_job", lambda *_a, **_k: pytest.fail("tampered handoff reached trainer"))
    assert co.verify_staged().startswith("rejected:")
    assert not co.pending and not co.done and not co.busy and co.outcome is None
    assert co.verification_failure and "done 1" in co.next_job("same-host-native", opted_in=True)
    assert {n: (co.current / n).read_bytes() for n in P._files(co.current)} == baseline
    assert not (co.dir / "accepted-upload.bundle.gz").exists()


def test_browser_artifacts_must_match_pins_before_delivery(tmp_path, native_tools):
    web = tmp_path / "web"
    web.mkdir()
    (web / "hybrid_int_train.js").write_bytes(b"fixture source only; never executed")
    (web / "hybrid_int_train.wasm").write_bytes(b"fixture wasm only; never executed")
    co = coordinator(tmp_path, native_tools, reject_fixture, web=web)
    assert co.agent_get("/web/hybrid_int_train.js")[0] == 200
    assert co.agent_get("/web/hybrid_int_train.wasm")[0] == 200
    (web / "hybrid_int_train.wasm").write_bytes(b"tamper")
    assert co.agent_get("/web/hybrid_int_train.wasm")[0] == 409
    assert co.agent_get("/web/../unrelated")[0] == 404


def test_protected_client_requires_contract_before_state_or_training():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    script = r"""
const core=require('./crowd/static/llm_core.js');
let requests=0,trained=0,prepared=0,error=null;
global.fetch=async url=>{
  requests++;
  if(requests!==1) throw new Error('unexpected state/data download');
  return {ok:true,text:async()=> 'job legacy\nstate 0\nmode full\nsteps 1\nseq 4\nargs train ignored\n'};
};
const io={say:()=>{},prepare:async()=>{prepared++;throw new Error('unexpected trainer setup');},
  train:async()=>{trained++;throw new Error('unexpected training');}};
(async()=>{
  try {await core.run('http://fixture.invalid','fixture',io,{},
    {optedIn:true,requireProtectedAgent:true});} catch(e) {error=e.message;}
  console.log(JSON.stringify({requests,trained,prepared,error}));
})();
"""
    run = subprocess.run([node,"-e",script],cwd=P.J.ROOT,capture_output=True,text=True,timeout=10)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    assert got["trained"] == got["prepared"] == 0 and got["requests"] == 1
    assert "protected job contract is required" in got["error"]


def test_browser_worker_enforces_protected_contract_before_wasm_setup():
    """Execute the real worker/shared client in a VM; no browser/device is used."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    script = r"""
const fs=require('fs'),vm=require('vm');
const source=fs.readFileSync('crowd/static/llm_worker.js','utf8');
(async()=>{
  const outcomes=[];
  for(const [optedIn,required] of [[true,true],[false,true],[false,false]]) {
    const imports=[],requests=[],events=[];let compiles=0,trainers=0;
    let finish;
    const done=new Promise(r=>{finish=r;});
    const ctx={TextEncoder,TextDecoder,Map,Set,Date,URL,Number,Uint8Array,encodeURIComponent,
      crossOriginIsolated:true,postMessage:m=>{events.push(m);if(m.type==='error')finish();},
      fetch:async url=>{requests.push(url);return {ok:true,text:async()=> 'job legacy\nstate 0\nmode full\n'};},
      WebAssembly:{compileStreaming:async()=>{compiles++;throw new Error('fixture stops legacy setup');}},
      Worker:class {constructor(){trainers++;throw new Error('unexpected trainer');}}};
    ctx.self=ctx;
    vm.createContext(ctx);
    ctx.importScripts=url=>{imports.push(url);vm.runInContext(fs.readFileSync('crowd'+url,'utf8'),ctx);};
    vm.runInContext(source,ctx);
    ctx.onmessage({data:{type:'start',name:'fixture',threads:1,device:'cpu',optedIn,requireProtectedAgent:required}});
    let timer;
    await Promise.race([done,new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error('worker fixture timed out')),2000);})]);
    clearTimeout(timer);
    outcomes.push({imports,requests,compiles,trainers,error:events.find(m=>m.type==='error').text});
  }
  console.log(JSON.stringify(outcomes));
})();
"""
    run = subprocess.run([node,"-e",script],cwd=P.J.ROOT,capture_output=True,text=True,timeout=10)
    assert run.returncode == 0, run.stderr
    protected, unconsented, legacy = json.loads(run.stdout)
    assert "protected job contract is required" in protected["error"]
    assert protected["compiles"] == protected["trainers"] == 0 and len(protected["requests"]) == 1
    assert "explicit compute donation consent" in unconsented["error"]
    assert unconsented["requests"] == [] and unconsented["compiles"] == unconsented["trainers"] == 0
    assert "fixture stops legacy setup" in legacy["error"] and legacy["compiles"] == 1
    assert legacy["imports"] == ["/static/llm_core.js"]


def test_legacy_headless_defaults_remain_unbounded_and_use_page_threads():
    """Mock control flow only; no Chrome or long-running job is started."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    script = r"""
const fs=require('fs'),vm=require('vm');
const source=fs.readFileSync('crowd/headless_worker.js','utf8');
(async()=>{
  const outcomes=[];
  for(const extra of [[],['--timeout','5'],['--threads','4']]) {
    let url=null,args=null,consent=false,ticks=0;
    const exit=await new Promise(resolve=>{
      const page={on:()=>{},goto:async x=>{url=x;},locator:()=>({check:async()=>{consent=true;},click:async()=>{}}),
        evaluate:async()=>[{type:'result',id:'legacy',round:0,reply:'accepted (verified)',ms:700000,tok_s:1,upload:1,down:1}]};
      const browser={newPage:async()=>page,close:async()=>{},version:()=> 'mock-fixture-only'};
      vm.runInNewContext(source,{require:n=>n==='playwright'?{chromium:{launch:async x=>{args=x.args;return browser;}}}:{},
        process:{argv:['node','driver','http://fixture.invalid','legacy','--jobs','1',...extra],env:{},exit:resolve,
          stderr:{write:()=>{}}},console:{log:()=>{},error:()=>{}},setTimeout:r=>r(),
        Date:{now:()=>ticks++?700001:0},Map,JSON,Number,encodeURIComponent});
    });
    outcomes.push({exit,url,args,consent});
  }
  console.log(JSON.stringify(outcomes));
})();
"""
    run = subprocess.run([node,"-e",script],cwd=P.J.ROOT,capture_output=True,text=True,timeout=10)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    assert [x["exit"] for x in got] == [0,1,0]
    assert all("/train-llm?" in x["url"] and "auto=1" in x["url"] and not x["consent"] for x in got)
    assert "threads=" not in got[0]["url"] and "threads=4" in got[2]["url"]
    assert all("--renderer-process-limit=2" not in x["args"] for x in got)


def test_observer_gate_requires_job_dispatches_and_matching_native_acceptance():
    """Mock Playwright control flow only; these are not real browser observations."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    script = r"""
const fs=require('fs'), vm=require('vm');
const source=fs.readFileSync('crowd/headless_worker.js','utf8');
const job='a'.repeat(64), update='b'.repeat(64);
const gpu={type:'gpu',phase:'training',job_sha256:job,launches:3,up:4,down:4};
const result={type:'result',id:'fixture',round:0,job_sha256:job,update_sha256:update,
  reply:'accepted (verified; rolled back)',ms:1,tok_s:1,upload:1,down:1};
const cases=[[gpu,result],[{...gpu,phase:'initialization'},result],[result],
  [{...gpu,job_sha256:'c'.repeat(64)},result],[gpu,{...result,reply:'rejected: replay mismatch'}],
  [{...gpu,launches:0},result],
  [gpu,{...result,reply:'accepted (unverified; rolled back)'}],
  [gpu,{...result,reply:'rejected: unverified'}],
  [gpu,{...result,reply:'rejected: accepted (verified; rolled back)'}],
  [gpu,{...result,reply:'accepted (verified; rolled back) extra'}],
  [gpu,{...result,reply:'staged (unverified)'}],
  [gpu,{...result,reply:'staged (unverified)'},{type:'done'}],
  [{...result,reply:'staged (unverified)'}],
  [gpu,{...result,job_sha256:'c'.repeat(64),reply:'staged (unverified)'}],
  [gpu,{...result,reply:'staged (unverified) extra'}],
  [gpu,{type:'error',text:'fixture failure'},{...result,reply:'staged (unverified)'}],
  [gpu,{...result,reply:'rejected: fixture failure'},{...result,reply:'staged (unverified)'}]];
(async()=>{
  const outcomes=[];
  for(const [index,events] of cases.entries()) {
    let evidence=null, consent=false;
    const exit=await new Promise(resolve=>{
      const page={on:()=>{},goto:async()=>{},locator:selector=>({
        check:async()=>{consent=true;},click:async()=>{}}),evaluate:async()=>events};
      const browser={newPage:async()=>page,close:async()=>{},version:()=> 'mock-fixture-only'};
      vm.runInNewContext(source,{require:name=>name==='playwright'?{chromium:{launch:async()=>browser}}:
        {writeFileSync:(_p,text)=>{evidence=JSON.parse(text);}},
        process:{argv:['node','driver','http://fixture.invalid','fixture','--agent-opt-in',
          '--require-gpu-work','--jobs','1','--evidence','unused',...(index>=11?['--stage-only']:[])],
          env:{},exit:resolve,stderr:{write:()=>{}}},
        console:{log:()=>{},error:()=>{}},setTimeout:resolve=>resolve(),Date,Map,JSON,Number,encodeURIComponent});
    });
    outcomes.push({exit,consent,verified:evidence.verified_gpu_jobs,submitted:evidence.submitted_gpu_jobs,
      pending:evidence.native_verification_pending,end:evidence.end});
  }
  console.log(JSON.stringify(outcomes));
})();
"""
    run = subprocess.run([node, "-e", script], cwd=P.J.ROOT, capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    assert [x["exit"] for x in got] == [0] + [1] * 10 + [0, 1, 1, 1, 1, 1]
    assert all(x["consent"] for x in got)
    assert got[0]["verified"] == [{"job_sha256": "a" * 64, "update_sha256": "b" * 64, "dispatches": 3}]
    assert got[11]["verified"] == []
    assert got[11]["submitted"] == got[0]["verified"]
    assert got[11]["pending"] is True and got[11]["end"] == "staged"


def test_upload_expansion_budget_excludes_fixed_assets(tmp_path, native_tools):
    co = coordinator(tmp_path, native_tools, reject_fixture, verification_schedule="staged")
    mutable = sum(e["size"] for e in co.manifest["files"].values() if e["role"] in ("learned", "optimizer"))
    assert co.max_expanded_upload == mutable + (8 << 20)
    assert co.a.max_upload <= 512 << 20
    co.next_job("bounded", opted_in=True)
    # Small compressed requests must not expand up to the multi-GB fixed-runtime
    # package budget, nor reach the delta parser or native executor.
    bomb = gzip.compress(bytes(co.max_expanded_upload + 1))
    reply = co.submit("bounded", co.job_id, bomb)
    assert reply.startswith("rejected:") and "budget" in reply
    assert not co.pending and not co.done
    assert not any(e["kind"] == "received" for e in co.events)


def test_staged_verifier_reopens_pinned_disk_state(tmp_path, native_tools):
    co = coordinator(tmp_path, native_tools, reject_fixture, verification_schedule="staged")
    assert "staged (unverified)" in run_worker(co, tmp_path)
    kwargs = dict(expected_job_sha256=co.contract["job_sha256"], expected_pending_sha256=co.pending_pin,
                  expected_package_id=co.package_id, trainer=co.trainer, tool=co.tool,
                  evaluator=co.evaluator, evaluator_path=co.evaluator_path, evaluation_files=co.evaluation_files)
    with pytest.raises(ValueError, match="handoff pin changed"):
        AgentCoordinator.resume_staged(co.dir, **{**kwargs, "expected_pending_sha256":"0"*64})
    # Simulate artifacts left by an interrupted replay/evaluation.
    (co.dir / "candidate").mkdir(); (co.dir / "campaign-judge-base").mkdir()
    resumed = AgentCoordinator.resume_staged(co.dir, **kwargs)
    assert not (co.dir / "candidate").exists() and not (co.dir / "campaign-judge-base").exists()
    assert resumed.pending and not resumed.done
    assert resumed.verify_staged() == "accepted (verified; rolled back)"
    assert resumed.outcome["native_replay_verified"] and not resumed.outcome["promoted"]
    assert (resumed.dir / "accepted-upload.bundle.gz").read_bytes() == (co.dir / "staged-upload.bundle.gz").read_bytes()
