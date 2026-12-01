"""Bounded cloud pilot coordinator; GPU execution is a private callback.

Run exactly one HTTP coordinator container. Stop it before redeploying; hot
overlapping deployments are not supported. All acknowledged mutations are
persisted before replying. Failed persistence makes this receiver fail closed.
"""
import copy
import html
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid
from urllib.parse import urlsplit

from crowd import agent_package as P, llm as L
from crowd.agent_donor import AgentCoordinator
from crowd.agent_shared import SharedCoordinator
from scripts.webgpu_train import cloud_receiver
from scripts.webgpu_train.cloud_artifacts import Artifacts
from scripts.webgpu_train.cloud_verify import options
from scripts.webgpu_train.campaign_round import check_config, bound_curriculum, split_curriculum, dataset

MAX_ROUNDS = 8
MAX_ATTEMPTS = 12
PILOT_SECONDS = 3 * 86400


def accept_result(result, request, evaluation_pins):
    """A process exit or an upload receipt alone never authorizes promotion."""
    guard = result.get('guard') or {}
    value = result.get('result') or {}
    if (type(result.get('kernel_launches')) is not int or result['kernel_launches'] <= 0 or
            guard.get('returncode') != 0 or guard.get('stop_reason') is not None or
            guard.get('leftover_owned_pids') != [] or value.get('completed') is not True or
            value.get('request_sha256') != P.digest(request) or
            value.get('campaign_id') != request['campaign_id'] or
            value.get('source_package_id') != request['package_id']):
        raise ValueError('remote verification did not complete under its guard')
    outcome = value['outcome']; evaluation = outcome['evaluation']
    shards = outcome.get('shard_receipts', [])
    if (outcome.get('native_replay_verified') is not True or len(shards) != 2 or
            [s['job_sha256'] for s in shards] != [s['job_sha256'] for s in request['shards']] or
            not all(s.get('native_replay_verified') is True for s in shards) or
            evaluation.get('evaluation_pins') != evaluation_pins or
            evaluation.get('source_package_id') != request['package_id'] or
            type(evaluation.get('approved')) is not bool or
            outcome.get('promoted') is not evaluation['approved'] or
            outcome.get('active_package_id') != (evaluation['candidate_package_id'] if evaluation['approved'] else request['package_id']) or
            evaluation['approved'] and not result.get('checkpoint')):
        raise ValueError('remote result lacks exact replay and pinned quality decision')
    return outcome


class Service:
    protected_agent = True

    def __init__(self, root, directory, store, namespace, dispatch):
        self.root, self.directory = Path(root), Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        config = json.loads((self.root / 'campaign.json').read_text())
        self.config = check_config(self.root, config['campaign_id'])
        self.initial = P.check_package(self.root / 'package', self.config['package_id'])
        self.store, self.namespace, self.dispatch = store, namespace, dispatch
        self.artifacts = Artifacts(store, namespace)
        self.lock = threading.RLock(); self.co = None; self.failed = False
        self.preparing = False; self.preparation_status = None; self.prepare_started = None
        self.journal = store.get(namespace + '/journal')
        if self.journal is None:
            self.journal = dict(campaign_id=self.config['campaign_id'], round=0, attempts=0,
                package_id=self.initial['package_id'], checkpoint=None, receiver=None,
                verification=None, history=[], phase='ready', expires_at=int(time.time())+PILOT_SECONDS)
            self.commit()
        if self.journal['campaign_id'] != self.config['campaign_id']:
            raise ValueError('cloud journal belongs to a different campaign')
        if self.journal['phase'] == 'preparing':
            self.journal['phase'] = 'ready'  # Retry an interrupted, unacknowledged preparation.
        self.package = self.root / 'package'
        if self.journal['checkpoint']:
            self.package = self.directory / 'checkpoint'
            self.artifacts.restore(self.journal['checkpoint'], self.package)
            P.check_package(self.package, self.journal['package_id'])
        self.model = P.check_package(self.package, self.journal['package_id'])
        self.limits = {kind:L.RateLimit(n,60) for kind,n in (('job',120),('chunk',240),('upload',6),('progress',240))}
        if self.journal['receiver'] and not self.journal['verification']:
            with self.lock: self.begin_prepare()

    def begin_prepare(self):
        if self.preparing or self.co is not None: return
        self.preparation_status = self.status()
        self.preparation_status.update(phase='preparing', preparation_stage='Checking the protected model and restoring jobs')
        self.prepare_started = time.monotonic()
        self.preparing = True
        self.journal['phase'] = 'preparing'; self.commit()
        def work():
            with self.lock:
                try:
                    self.ensure()
                    self.journal.update(phase='ready',last_preparation_seconds=time.monotonic()-self.prepare_started)
                    self.commit()
                except Exception as error:
                    self.journal['phase'] = 'preparation_failed'
                    self.commit()
                    print('cloud preparation failed: '+str(error),flush=True)
                finally: self.preparing = False
        threading.Thread(target=work,daemon=True).start()

    def preparation_reply(self):
        seconds = int(time.monotonic()-self.prepare_started)
        stage = self.preparation_status.get('preparation_stage','Preparing the cloud round')
        return f'wait 1000\nreason {stage} ({seconds}s elapsed). Your browser has not started training yet.\n'

    def commit(self):
        try:
            self.store[self.namespace + '/journal'] = copy.deepcopy(self.journal)
        except Exception:
            self.failed = True
            raise

    def persist_receiver(self):
        try:
            with tempfile.TemporaryDirectory(dir=self.directory) as temporary:
                snapshot = Path(temporary) / 'snapshot'
                cloud_receiver.save(self.co.children, snapshot)
                self.journal['receiver'] = self.artifacts.save(snapshot)
            self.journal['telemetry'] = self.co.telemetry
            self.journal['traffic'] = self.co.traffic
            self.journal['latest_status'] = self.co.status()
            self.commit()
        except Exception:
            self.failed = True
            raise

    def ensure(self):
        if self.failed: raise RuntimeError('receiver persistence failed; restart required')
        if self.co is not None: return
        directory = self.directory / ('attempt-' + uuid.uuid4().hex)
        if self.journal['receiver']:
            self.artifacts.restore(self.journal['receiver'], directory)
            children = cloud_receiver.restore(directory, self.package, **options(self.root), web=self.root / 'web')
        else:
            directory.mkdir()
            current = P.check_package(self.package, self.journal['package_id'])
            curriculum = bound_curriculum(json.loads((self.root / 'source-package.json').read_text()), current,
                json.loads((self.root / 'curriculum.json').read_text()), self.journal['round'])
            children = []
            for i, shard in enumerate(split_curriculum(curriculum)):
                if self.preparing:
                    self.preparation_status = {**self.preparation_status,
                        'preparation_stage':f'Preparing part {i+1} of 2: checking model files and building the download'}
                seed = self.journal['round']*2+i+1
                data = directory / ('data-'+str(i))
                steps, seq = dataset(self.root / 'native/crowd_llm_tool', shard, data, seed)
                children.append(AgentCoordinator(self.package, data, directory / ('shard-'+str(i)),
                    expected_package_id=current['package_id'], **options(self.root),
                    steps=steps,seq=seq,seed=seed,opts=self.config['opts'],ttl=self.config['ttl'],
                    web=str(self.root / 'web'),max_package_bytes=4096 << 20,verification_schedule='staged',
                    replay_device='gpu',upload_chunk_bytes=self.config['upload_chunk_bytes']))
            self.journal['attempts'] += 1
        self.co = SharedCoordinator(directory / 'shared', children)
        self.co.telemetry = self.journal.get('telemetry', {})
        self.co.traffic = {**self.co.traffic, **self.journal.get('traffic', {})}
        self.persist_receiver()

    def refresh(self):
        if self.failed: raise RuntimeError('receiver persistence failed; restart required')
        pending = self.journal['verification']
        if not pending: return
        result = self.store.get(self.namespace + '/result/' + pending)
        if result is None: return
        request = self.store[self.namespace + '/request/' + pending]
        try: outcome = accept_result(result, request, self.initial['evaluation_pins'])
        except ValueError:
            self.journal['phase'] = 'verification_interrupted'; self.commit(); return
        if any(r['request_sha256'] == pending for r in self.journal['history']):
            raise ValueError('duplicate verification cursor')
        if outcome['promoted']:
            dest = self.directory / ('checkpoint-' + outcome['active_package_id'])
            self.artifacts.restore(result['checkpoint'], dest)
            P.check_package(dest, outcome['active_package_id'])
            self.package = dest
            self.model = P.check_package(dest, outcome['active_package_id'])
            self.journal.update(checkpoint=result['checkpoint'], package_id=outcome['active_package_id'])
        snapshot = self.co.status() if self.co else self.journal.get('submitted_status', {})
        self.journal['history'].append(dict(request_sha256=pending, round=self.journal['round'],
            outcome=outcome, snapshot=snapshot, guard=result['guard']))
        self.journal.update(round=self.journal['round']+1, receiver=None, verification=None,
                            phase='ready', telemetry={}, traffic={}, latest_status={})
        self.commit()
        if self.co: shutil.rmtree(self.co.dir.parent)
        self.co = None

    def training_url(self):
        return '/train-agent?package_id=' + self.journal['package_id'] + '&campaign=1&storage=1'

    def stopped(self):
        return (self.journal['round'] >= MAX_ROUNDS or self.journal['attempts'] >= MAX_ATTEMPTS or
                time.time() >= self.journal['expires_at'])

    def next_job(self, *args, **kwargs):
        if self.preparing: return self.preparation_reply()
        with self.lock:
            self.refresh()
            if not kwargs.get('opted_in'): return 'done 1\nreason explicit compute donation consent required\n'
            if self.stopped(): return 'done 1\nreason free pilot donation limit reached\n'
            name = args[0] if args else kwargs.get('name')
            if self.co and any(name in c.assigned and c.pending for c in self.co.children):
                return 'done 1\nreason Your update was submitted. Open Devices and results for cloud verification.\n'
            if self.journal['phase'] != 'ready': return 'wait 10000\n'
            if self.co is None:
                self.begin_prepare()
                return self.preparation_reply()
            if time.time() >= self.co.contract['expires_at']:
                if any(c.pending for c in self.co.children):
                    self.journal['phase'] = 'partial_round_expired'; self.commit()
                    return 'done 1\nreason partial round retained; verification needs attention\n'
                old = self.co.dir.parent
                self.journal.update(receiver=None,telemetry={},traffic={},latest_status={}); self.co=None; self.commit()
                shutil.rmtree(old)
                return 'wait 1000\n'
            result = self.co.next_job(*args, **kwargs)
            self.persist_receiver()
            return result

    def chunk_submit(self, path, query, name, body):
        with self.lock:
            self.ensure()
            result = self.co.chunk_submit(path, query, name, body)
            self.persist_receiver()
            if self.co.pending and not self.journal['verification']:
                request = dict(campaign_id=self.config['campaign_id'],package_id=self.journal['package_id'],
                    checkpoint=self.journal['checkpoint'], receiver=self.journal['receiver'],
                    shards=self.co.handoff(), round=self.journal['round'])
                pin = P.digest(request)
                self.store[self.namespace + '/request/' + pin] = request
                self.journal.update(verification=pin, phase='verifying', submitted_status=self.co.status())
                self.commit()
                try:
                    call = self.dispatch(self.namespace, pin)
                    self.journal['verification_call'] = call
                    self.commit()
                except Exception:
                    self.journal['phase'] = 'waiting_for_verification'; self.commit()
            return result

    def report_progress(self, query, name, body):
        if self.preparing: return 'receiver restoring; progress report not recorded'
        with self.lock:
            if self.co is None: return 'no assigned job; progress report not recorded'
            result = self.co.report_progress(query,name,body)
            self.journal['telemetry'] = copy.deepcopy(self.co.telemetry)
            self.journal['latest_status'] = self.co.status()
            self.commit()
            return result

    def allow(self, kind, address): return self.limits[kind].take(address)
    def count(self, kind, count):
        if self.co: self.co.count(kind,count)

    @property
    def a(self):
        from types import SimpleNamespace
        return SimpleNamespace(mode='full',web=str(self.root/'web'),trust_proxy=False,max_upload=8 << 20)

    @property
    def chunk_upload(self):
        from types import SimpleNamespace
        return SimpleNamespace(chunk_bytes=self.config['upload_chunk_bytes'])

    @property
    def dir(self):
        with self.lock:
            self.ensure(); return self.co.dir

    def agent_get(self, path):
        if path.startswith(('/web/','/llm/agent/package/')):
            # Downloads are independent of receiver initialization/recovery.
            shell = AgentCoordinator.__new__(AgentCoordinator)
            shell.a, shell.manifest, shell.saved = self.a, self.model, self.package
            shell.job_id = ''
            return shell.agent_get(path)
        if path.startswith('/api/llm/agent/job/'):
            with self.lock:
                self.ensure(); return self.co.agent_get(path)
        return None

    def status(self):
        if self.preparing:
            result = copy.deepcopy(self.preparation_status)
            result['preparation_elapsed_seconds'] = int(time.monotonic()-self.prepare_started)
            return result
        with self.lock:
            self.refresh()
            current = self.co.status() if self.co else self.journal.get('latest_status') or dict(workers={},jobs=[],events=[],traffic={})
            history = []
            for receipt in self.journal['history']:
                outcome = receipt['outcome']; evaluation = outcome['evaluation']; families=[]
                workers = copy.deepcopy(receipt['snapshot'].get('workers',{}))
                for shard in outcome['shard_receipts']:
                    worker = workers.get(shard.get('worker'))
                    if worker is not None:
                        worker.update(native_replay_verified=True,replay_file_count=len(shard['replay_files']))
                for name, row in evaluation['scores']['base'].items():
                    other = evaluation['scores']['candidate'][name]
                    families.append(dict(name=name,tokens=row['tokens'],base_loss=row['loss_sum_q16']/65536/row['tokens'],
                        candidate_loss=other['loss_sum_q16']/65536/other['tokens'],regressed=name in evaluation['regressed_families']))
                history.append(dict(round=receipt['round'],attempt=receipt['request_sha256'][:12],verified=True,
                    promoted=outcome['promoted'],workers=workers,families=families,
                    traffic=receipt['snapshot'].get('traffic',{}),regressed_families=evaluation['regressed_families'],
                    macro_gain_passed=evaluation['macro_gain_passed'],
                    macro_base_loss=sum(f['base_loss'] for f in families)/len(families),
                    macro_candidate_loss=sum(f['candidate_loss'] for f in families)/len(families)))
            return dict(current, phase='complete' if self.stopped() else self.journal['phase'],
                round=self.journal['round'],rounds=MAX_ROUNDS,done=self.stopped(),mode='full',settings={},history=[],
                round_history=history,protected_agent=True,shared=True,contributors_required=2,
                package_id=self.journal['package_id'],training_url=self.training_url(),
                verified=len(history),promoted=sum(h['promoted'] for h in history),
                browser_webgpu_certified=False,same_host_simulation=False,storage_retention='seven inactive days',
                merging=self.journal['phase']=='verifying')


def handler(service):
    base = L.make_handler(service)
    class Handler(base):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/campaign': return self.send(200,json.dumps(service.status()),'application/json')
            if path == '/':
                status = service.status()
                link = html.escape(status['training_url'],quote=True)
                page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Train M5c together</title><style>body{font:18px/1.6 system-ui;max-width:760px;margin:8vh auto;padding:24px;background:#10141c;color:#eef2fa}a{color:#9ed8ff}.button{display:inline-block;padding:12px 20px;border:1px solid #9ed8ff;border-radius:8px}small{color:#adb8c9}</style>
<h1>Train M5c together</h1><p>Donate a GPU training round from your browser to a model with compiled skills and actors.</p>
<p>Two devices train different parts of a round. A cloud GPU replays both updates, merges them once, and checks held-out skills, actors and language before keeping a checkpoint.</p>
<p>WebGPU and about 3 GB of free browser storage are required. Expect roughly 470 MB of downloads and 150–250 MB uploaded per donation. Keep the tab open; you can stop at any time.</p>
<a class="button" href="'''+link+'''">Donate a training round</a> <a href="/llm">Devices and results</a>
<p>Status: '''+html.escape(status['phase'])+''' · Verified rounds: '''+str(status['verified'])+''' · Approved checkpoints: '''+str(status['promoted'])+'''</p>
<small>Experimental, limited free pilot. Device reports are self-reported; native verification is recorded separately. Training on skill/actor transcripts preserves the fixed compiled circuits. Submitted files expire after seven inactive days. No donation requires the owner's computer to stay online.</small></html>'''
                return self.send(200,page,'text/html; charset=utf-8')
            return super().do_GET()

        def do_POST(self):
            if urlsplit(self.path).path not in ('/api/llm/agent/progress','/api/llm/agent/chunk','/api/llm/agent/finish'):
                return self.send(404,'not found')
            if self.headers.get('Transfer-Encoding'): return self.send(400,'unsupported transfer encoding')
            self.connection.settimeout(60)
            return super().do_POST()

        def send(self, code, body, ctype='text/plain; charset=utf-8'):
            b = body.encode() if isinstance(body,str) else body
            self.send_response(code)
            for key,value in (('Content-Type',ctype),('Content-Length',str(len(b))),('X-Tern-Body-Bytes',str(len(b))),('Cache-Control','no-store'),
                ('Cross-Origin-Opener-Policy','same-origin'),('Cross-Origin-Embedder-Policy','require-corp'),
                ('Cross-Origin-Resource-Policy','same-origin'),('Connection','close')):
                self.send_header(key,value)
            self.end_headers(); self.wfile.write(b)
    return Handler
