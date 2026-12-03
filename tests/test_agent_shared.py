"""Real tiny CPU donors + shared native replay/merge; no GPU claim."""
import concurrent.futures
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer

import pytest

from crowd import agent_package as P, llm as L
from crowd.agent_donor import AgentCoordinator
from crowd.agent_shared import SharedCoordinator, verify_shared
from scripts.webgpu_train.campaign_round import split_curriculum
from test_agent_package import native_tools, record, select  # noqa: F401
from test_agent_donor import coordinator, reject_fixture, run_worker


@pytest.fixture
def shared_tools(request):
    directory = os.environ.get('TERN_SHARED_TEST_NATIVE')
    if directory:
        return dict(trainer=Path(directory)/'hybrid_int_train',tool=Path(directory)/'crowd_llm_tool')
    return request.getfixturevalue('native_tools')


def test_split_covers_each_training_example_once():
    rows = [dict(record=dict(split='train',trace_id=str(i))) for i in range(18)]
    valid = dict(record=dict(split='valid',trace_id='validation'))
    shards = split_curriculum(dict(examples=rows+[valid]))
    assert [len(s['examples']) for s in shards] == [10,10]
    assert [x for s in shards for x in s['examples'] if x != valid] == rows


def test_single_staged_donor_can_replay_after_admission_deadline(tmp_path,shared_tools,monkeypatch):
    co = coordinator(tmp_path,shared_tools,reject_fixture,verification_schedule='staged',upload_chunk_bytes=1024)
    run_worker(co,tmp_path,storage=True)
    monkeypatch.setattr(P.time,'time',lambda:co.contract['expires_at']+60)
    assert co.verify_staged() == 'accepted (verified; rolled back)'


def test_two_http_donors_share_base_then_replay_and_merge_once(tmp_path,shared_tools,monkeypatch):
    first = coordinator(tmp_path,shared_tools,reject_fixture,verification_schedule='staged',upload_chunk_bytes=1024)
    train = record(first.manifest); train['token_ids'] = [5,4,3,2,1,0]
    curriculum = select(first.manifest,[train,record(first.manifest,'valid','run-valid','trace-valid')])
    data = tmp_path/'data2'
    P.prepare_job_data(shared_tools['tool'],curriculum,data,steps=1,seq=4,seed=4)
    second = AgentCoordinator(first.saved,data,tmp_path/'second',expected_package_id=first.package_id,
        **shared_tools,evaluator=reject_fixture,evaluator_path=inspect.getsourcefile(reject_fixture),
        evaluation_files=first.evaluation_files,steps=1,seq=4,seed=4,verification_schedule='staged',upload_chunk_bytes=1024)
    co = SharedCoordinator(tmp_path/'shared',[first,second])
    assert 'done' in co.next_job('unconsented')
    server = ThreadingHTTPServer(('127.0.0.1',0),L.make_handler(co))
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def run(name):
        return subprocess.run([shutil.which('node'),str(P.J.ROOT/'crowd/llm_node_worker.js'),
            f'http://127.0.0.1:{server.server_port}',name,str(shared_tools['trainer']),str(tmp_path/name),
            '--jobs','1','--agent-opt-in','--storage-transport'],capture_output=True,text=True,timeout=60,
            env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_THREADS':'1'})
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run,['mac-fixture','phone-fixture']))
        for result in results: assert result.returncode == 0, result.stdout+result.stderr
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)
    assert co.pending and len(first.assigned|second.assigned) == 2
    assert first.assigned.isdisjoint(second.assigned)
    assert first.contract['dataset_sha256'] != second.contract['dataset_sha256']
    assert len(co.status()['jobs']) == len(co.status()['workers']) == 2
    assert 'wait' in co.next_job('third','webgpu',opted_in=True)
    name = next(iter(first.assigned))
    query = {'job':[first.job_id],'ticket':[first.chunk_upload.ticket]}
    assert co.report_progress(query,name,json.dumps(dict(step=1,loss=3.2,text='submitted')).encode()) == 'recorded'
    with pytest.raises(ValueError,match='unassigned'):
        co.report_progress(query,'wrong-device',b'{}')
    bad_query = {**query,'ticket':['wrong']}
    with pytest.raises(ValueError): co.report_progress(bad_query,name,b'{}')
    output = tmp_path/'combined'
    # A completed, pinned admission survives a later replay delay/lease expiry.
    with monkeypatch.context() as delayed:
        delayed.setattr(P.time,'time',lambda:first.contract['expires_at']+60)
        resumed = [AgentCoordinator.resume_staged(c.dir, expected_job_sha256=c.contract['job_sha256'],
            expected_pending_sha256=c.pending_pin,expected_package_id=c.package_id,**shared_tools,
            evaluator=reject_fixture,evaluator_path=inspect.getsourcefile(reject_fixture),evaluation_files=c.evaluation_files)
            for c in (first,second)]
        result = verify_shared(resumed,output)
    assert result['native_replay_verified'] and not result['promoted']
    assert len(result['shard_receipts']) == 2
    assert result['active_package_id'] == first.package_id
    candidate = P.check_package(output)
    assert {n:e for n,e in candidate['files'].items() if e['role']=='protected'} == {
        n:e for n,e in first.manifest['files'].items() if e['role']=='protected'}
    expected = tmp_path/'expected-merge'
    runs = [c.dir/'shared-replay'/'step_00001' for c in (first,second)]
    P.J.merge(first.tool,expected,first.names,first.saved,runs,momentum='zero',threads=1)
    assert all((output/n).read_bytes() == (expected/n).read_bytes() for n in first.names)
    upload = second.dir/'staged-upload.bundle.gz'
    upload.write_bytes(upload.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='upload changed'):
        verify_shared([first,second],tmp_path/'must-not-promote')
