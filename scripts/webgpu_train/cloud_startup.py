"""Serve the public UI while the durable coordinator initializes off-thread."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit


class Startup:
    protected_agent = True

    def __init__(self, root, work, store, namespace, dispatch, *, factory=None):
        self.root, self.work = Path(root), Path(work)
        self.store, self.namespace, self.dispatch = store, namespace, dispatch
        self.factory = factory
        self.service = None
        self.error = False
        self.started = time.monotonic()
        self.message = 'Starting the training service'
        self.snapshot = dict(round=None, workers={}, jobs=[], events=[], traffic={},
                             verified=None, promoted=None, round_history=[])
        self.thread = threading.Thread(target=self.initialize, daemon=True)

    def start(self):
        self.thread.start()

    def progress(self, text):
        self.message = text
        print('cloud startup: ' + text, flush=True)

    def initialize(self):
        # Imports and remote state reads must not delay opening the HTTP port.
        from scripts.webgpu_train.cloud_serving import ServingService
        factory = self.factory or ServingService
        for attempt in range(3):
            attempt_dir = None
            try:
                self.progress('Reading the saved campaign')
                journal = self.store.get(self.namespace + '/journal')
                if journal:
                    status = copy.deepcopy(journal.get('latest_status') or {})
                    self.snapshot = dict(status, round=journal['round'],
                        package_id=journal['package_id'],
                        verified=len(journal.get('history', [])),
                        promoted=sum(bool(h['outcome']['promoted']) for h in journal.get('history', [])))
                self.work.mkdir(parents=True, exist_ok=True)
                attempt_dir = Path(tempfile.mkdtemp(prefix='startup-', dir=self.work))
                service = factory(self.root, attempt_dir / 'receiver', self.store,
                    self.namespace, self.dispatch, progress=self.progress, restore_workers=8)
                # Publish only a completely constructed coordinator.
                self.service = service
                return
            except Exception as error:
                print(f'cloud startup attempt {attempt+1} failed: {type(error).__name__}: {error}', flush=True)
                if attempt_dir: shutil.rmtree(attempt_dir, ignore_errors=True)
                if attempt < 2:
                    self.progress('Retrying restoration of the saved campaign')
                    time.sleep(10)
        self.error = True
        self.progress('The training service could not restore its saved state. Please try again later.')

    @property
    def a(self):
        return self.service.a if self.service else SimpleNamespace(
            mode='full', web=str(self.root/'web'), trust_proxy=False, max_upload=8 << 20)

    def status(self):
        if self.service: return self.service.status()
        result = copy.deepcopy(self.snapshot)
        result.update(phase='startup_failed' if self.error else 'preparing',
            preparation_stage=self.message,
            preparation_elapsed_seconds=int(time.monotonic()-self.started),
            startup=True, protected_agent=True, shared=True, contributors_required=2,
            rounds='ongoing', done=False, mode='full', settings={}, history=[],
            same_host_simulation=False, browser_webgpu_certified=False)
        pin = result.get('package_id')
        result['training_url'] = '/train-agent?' + (f'package_id={pin}&' if pin else '') + 'campaign=1&storage=1'
        return result

    def next_job(self, *args, **kwargs):
        if self.service: return self.service.next_job(*args, **kwargs)
        if not kwargs.get('opted_in'):
            return 'done 1\nreason explicit compute donation consent required\n'
        if self.error: return 'done 1\nreason Training service restoration failed. Please try again later.\n'
        return f'wait 2000\nreason {self.message} ({int(time.monotonic()-self.started)}s elapsed). Your browser has not started training yet.\n'

    def allow(self, kind, address):
        return self.service.allow(kind, address) if self.service else True

    def agent_get(self, path):
        if self.service: return self.service.agent_get(path)
        if path.startswith(('/llm/', '/api/llm/agent/')):
            return 503, 'Training state is still restoring; retry shortly.\n', 'text/plain'
        return None

    def __getattr__(self, name):
        if self.service: return getattr(self.service, name)
        raise AttributeError(name)


def public_handler(startup, static):
    from scripts.webgpu_train.cloud_service import handler
    static = Path(static)
    class PublicHandler(handler(startup)):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                return self.send(200, (static/'public.html').read_text(), 'text/html; charset=utf-8')
            if path == '/healthz':
                return self.send(200, json.dumps(dict(http_ready=True,
                    training_ready=startup.service is not None, startup_failed=startup.error)), 'application/json')
            return super().do_GET()

        def do_POST(self):
            if startup.service is None:
                # Never consume or acknowledge an upload before durable recovery.
                return self.send(503, 'Training state is still restoring; retry shortly.\n')
            return super().do_POST()
    return PublicHandler
