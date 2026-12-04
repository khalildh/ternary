"""Transport restart checks on a tiny CPU fixture; no model-quality claim."""
import inspect

from crowd import agent_package as P
from scripts.webgpu_train.cloud_receiver import save, restore
from test_agent_package import native_tools  # noqa: F401
from test_agent_donor import coordinator, reject_fixture


def test_partial_upload_survives_fresh_receiver_and_retry(tmp_path, native_tools):
    co = coordinator(tmp_path, native_tools, reject_fixture,
                     verification_schedule='staged', upload_chunk_bytes=1024)
    assert co.next_job('donor', opted_in=True).startswith('job ')
    data = b'a' * 1024
    query = dict(ticket=[co.chunk_upload.ticket], job=[co.job_id], offset=['0'],
                 total=['2048'], sha256=[P.J.sha256_bytes(data)])
    assert co.chunk_submit('/api/llm/agent/chunk', query, 'donor', data) == 'stored 1024'
    save([co], tmp_path / 'snapshot')
    resumed, = restore(tmp_path / 'snapshot', tmp_path / 'package', **native_tools,
        evaluator=reject_fixture, evaluator_path=inspect.getsourcefile(reject_fixture),
        evaluation_files=co.evaluation_files)
    assert resumed.contract == co.contract
    assert resumed.assigned == {'donor'}
    assert resumed.next_job('another', opted_in=True).startswith('wait ')
    assert resumed.chunk_upload.ticket == co.chunk_upload.ticket
    assert resumed.chunk_submit('/api/llm/agent/chunk', query, 'donor', data) == 'stored 1024'
    query['offset'] = ['1024']
    assert resumed.chunk_submit('/api/llm/agent/chunk', query, 'donor', data) == 'stored 2048'
    assert resumed.chunk_upload.path.read_bytes() == data * 2
