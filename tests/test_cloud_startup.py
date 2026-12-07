import json
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from scripts.webgpu_train.cloud_startup import Startup, public_handler


def test_http_and_waiting_jobs_work_during_blocked_restoration(tmp_path):
    entered, release = threading.Event(), threading.Event()
    static = tmp_path / 'static'; static.mkdir()
    (static / 'public.html').write_text('<h1>Public training</h1>')
    class Ready:
        a = SimpleNamespace(mode='full', web='', trust_proxy=False)
        def status(self): return {'phase': 'ready', 'package_id': 'a'*64}
        def next_job(self, *args, **kwargs): return 'job ready\n'
        def agent_get(self, path): return None
        def allow(self, *args): return True
    def factory(*args, **kwargs):
        kwargs['progress']('Restoring saved state: 4 of 8 MiB')
        entered.set()
        assert release.wait(10)
        return Ready()
    store = {'pilot/journal': {'round': 3, 'package_id': 'a'*64,
        'history': [], 'latest_status': {'workers': {'existing': {'stage': 'submitted'}}}}}
    boot = Startup(tmp_path, tmp_path/'work', store, 'pilot', None, factory=factory)
    server = ThreadingHTTPServer(('127.0.0.1', 0), public_handler(boot, static))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start(); boot.start()
    url = f'http://127.0.0.1:{server.server_port}'
    def get(path): return urllib.request.urlopen(url+path, timeout=2)
    try:
        assert entered.wait(2)
        response = get('/')
        assert b'Public training' in response.read()
        assert response.headers['Cross-Origin-Embedder-Policy'] == 'require-corp'
        assert json.load(get('/healthz'))['training_ready'] is False
        status = json.load(get('/api/campaign'))
        assert status['phase'] == 'preparing' and status['round'] == 3
        assert status['workers']['existing']['stage'] == 'submitted'
        assert '4 of 8 MiB' in status['preparation_stage']
        assert get('/api/llm/job?worker=test&opt_in=1').read().startswith(b'wait 2000')
        assert get('/api/llm/job?worker=test').read().startswith(b'done 1')
        request = urllib.request.Request(url+'/api/llm/agent/finish', data=b'not acknowledged')
        try: urllib.request.urlopen(request, timeout=2)
        except urllib.error.HTTPError as error: assert error.code == 503
        else: raise AssertionError('must not acknowledge an upload during recovery')
        release.set(); boot.thread.join(3)
        assert json.load(get('/healthz'))['training_ready'] is True
        assert json.load(get('/api/campaign'))['phase'] == 'ready'
        assert get('/api/llm/job?worker=test&opt_in=1').read() == b'job ready\n'
    finally:
        release.set(); server.shutdown(); server.server_close()


def test_startup_failure_is_visible_and_does_not_accept_work(tmp_path, monkeypatch):
    from scripts.webgpu_train import cloud_startup
    monkeypatch.setattr(cloud_startup.time, 'sleep', lambda _: None)
    attempts = []
    def broken(*args, **kwargs):
        attempts.append(1)
        raise ValueError('private internal failure details')
    boot = Startup(tmp_path, tmp_path/'work', {}, 'pilot', None, factory=broken)
    boot.start(); boot.thread.join(3)
    assert len(attempts) == 3 and boot.error
    assert boot.status()['phase'] == 'startup_failed'
    assert 'private internal' not in json.dumps(boot.status())
    assert boot.next_job('donor', opted_in=True).startswith('done 1')


def test_renewal_keeps_submitted_shard_and_reissues_only_expired_work(tmp_path, monkeypatch):
    import time
    from scripts.webgpu_train import cloud_serving as module
    from scripts.webgpu_train.cloud_serving import ServingService
    from scripts.webgpu_train.cloud_service import Service
    pending = SimpleNamespace(pending=True, pending_pin='accepted-pin',
        contract={'expires_at': 1}, data=tmp_path/'accepted-data')
    expired = SimpleNamespace(pending=False, contract=dict(expires_at=1,
        steps=40, seq=192, seed=8, opts={'lr': 3}), data=tmp_path/'unfinished-data')
    previous = SimpleNamespace(children=[pending, expired], telemetry={'submitted': {}},
        traffic={'upload': 176}, contract={'expires_at': 1})
    service = ServingService.__new__(ServingService)
    service.co = previous; service.directory = tmp_path; service.root = tmp_path
    service.package = tmp_path/'package'; service.config = {'ttl': 3600, 'upload_chunk_bytes': 8<<20}
    service.journal = {'receiver': 'old-snapshot', 'round': 3, 'package_id': 'same-model', 'phase': 'preparing'}
    service.preparation_status = {}; commits = []; saved = []
    service.commit = lambda: commits.append(json.loads(json.dumps(service.journal)))
    service.persist_receiver = lambda: saved.append(service.co)
    monkeypatch.setattr(module, 'options', lambda _: {})
    requests = []
    def replacement(package, data, destination, **kwargs):
        requests.append((package, data, kwargs))
        assert commits[0]['expired_receivers'][0]['receiver'] == 'old-snapshot'
        return SimpleNamespace(pending=False, contract={'expires_at': time.time()+3600})
    monkeypatch.setattr(module, 'AgentCoordinator', replacement)
    monkeypatch.setattr(module, 'SharedCoordinator', lambda path, children: SimpleNamespace(
        children=children, contract={'expires_at': 1}, telemetry={}, traffic={}))
    service.renew_expired()
    assert service.co.children[0] is pending and pending.pending_pin == 'accepted-pin'
    assert service.co.children[1] is not expired
    assert len(requests) == 1 and requests[0][1] == expired.data
    opts = requests[0][2]
    assert (opts['steps'], opts['seq'], opts['seed'], opts['opts']) == (40,192,8,{'lr':3})
    assert opts['expected_package_id'] == 'same-model'
    assert opts['verification_schedule'] == 'staged' and opts['replay_device'] == 'gpu'
    assert service.co.contract['expires_at'] > time.time()
    assert service.journal['phase'] == 'ready' and saved == [service.co]
    assert service.co.traffic == {'upload': 176}
    # The frozen coordinator's submission and promotion implementation remains in use.
    assert ServingService.chunk_submit is Service.chunk_submit
    assert ServingService.refresh is Service.refresh
