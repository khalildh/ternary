"""HTTP coordinator construction with bounded parallel checkpoint recovery.

Keep cloud_service.py and cloud_artifacts.py byte-identical to the qualified
image: both occur in its frozen dependency inventory. This subclass changes
only construction/transport; inherited job, upload and verification behavior
still comes from the original Service.
"""
import json
from pathlib import Path
import threading
import time
import uuid

from crowd import agent_package as P, llm as L
from scripts.webgpu_train.cloud_service import Service
from scripts.webgpu_train.cloud_restore import ParallelArtifacts as Artifacts
from scripts.webgpu_train.campaign_round import check_config
from scripts.webgpu_train.cloud_verify import options
from crowd.agent_donor import AgentCoordinator
from crowd.agent_shared import SharedCoordinator


class ServingService(Service):
    def __init__(self, root, directory, store, namespace, dispatch, *, progress=None, restore_workers=1):
        progress = progress or (lambda text: None)
        progress('Checking the frozen campaign and model files')
        self.root, self.directory = Path(root), Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        config = json.loads((self.root / 'campaign.json').read_text())
        self.config = check_config(self.root, config['campaign_id'])
        self.initial = P.check_package(self.root / 'package', self.config['package_id'])
        self.store, self.namespace, self.dispatch = store, namespace, dispatch
        self.artifacts = Artifacts(store, namespace, restore_workers=restore_workers, progress=progress)
        self.lock = threading.RLock(); self.co = None; self.failed = False
        self.preparing = False; self.preparation_status = None; self.prepare_started = None
        self.journal = store.get(namespace + '/journal')
        if self.journal is None:
            self.journal = dict(campaign_id=self.config['campaign_id'], round=0, attempts=0,
                package_id=self.initial['package_id'], checkpoint=None, receiver=None,
                verification=None, history=[], phase='ready')
            self.commit()
        if self.journal['campaign_id'] != self.config['campaign_id']:
            raise ValueError('cloud journal belongs to a different campaign')
        if self.journal['phase'] == 'preparing':
            self.journal['phase'] = 'ready'  # Retry an interrupted, unacknowledged preparation.
        self.package = self.root / 'package'
        if self.journal['checkpoint']:
            self.package = self.directory / 'checkpoint'
            self.artifacts.restore(self.journal['checkpoint'], self.package)
            progress('Verifying the restored checkpoint')
            P.check_package(self.package, self.journal['package_id'])
        self.model = P.check_package(self.package, self.journal['package_id'])
        self.limits = {kind:L.RateLimit(n,60) for kind,n in (('job',120),('chunk',240),('upload',6),('progress',240))}
        if self.journal['receiver'] and not self.journal['verification']:
            with self.lock: self.begin_prepare()
        progress('Training service initialized')

    def active_deadline(self):
        # A submitted shard was admitted under its original lease. Its expiry
        # must not prevent a fresh lease for the other, unsubmitted shard.
        waiting = [c.contract['expires_at'] for c in self.co.children if not c.pending]
        if waiting: self.co.contract['expires_at'] = min(waiting)

    def renew_expired(self):
        """Called under the coordinator lock; archive before replacing leases."""
        expired = [i for i,c in enumerate(self.co.children)
                   if not c.pending and time.time() >= c.contract['expires_at']]
        if not expired: return
        self.journal.setdefault('expired_receivers', []).append(dict(
            receiver=self.journal['receiver'], round=self.journal['round'],
            archived_at=time.time(), replaced_shards=expired))
        self.commit()
        previous = self.co
        root = self.directory / ('renew-' + uuid.uuid4().hex)
        root.mkdir()
        children = list(previous.children)
        for i in expired:
            old = children[i]
            self.preparation_status['preparation_stage'] = f'Renewing unfinished part {i+1} of 2; submitted work is retained'
            c = old.contract
            children[i] = AgentCoordinator(self.package, old.data, root / f'shard-{i}',
                expected_package_id=self.journal['package_id'], **options(self.root),
                steps=c['steps'], seq=c['seq'], seed=c['seed'], opts=c['opts'],
                ttl=self.config['ttl'], web=str(self.root/'web'), max_package_bytes=4096 << 20,
                verification_schedule='staged', replay_device='gpu',
                upload_chunk_bytes=self.config['upload_chunk_bytes'])
        self.co = SharedCoordinator(root/'shared', children)
        self.co.telemetry, self.co.traffic = previous.telemetry, previous.traffic
        self.active_deadline()
        self.journal['phase'] = 'ready'
        self.persist_receiver()

    def next_job(self, *args, **kwargs):
        if self.preparing: return self.preparation_reply()
        with self.lock:
            if self.failed: raise RuntimeError('receiver persistence failed; restart required')
            self.refresh()
            if kwargs.get('opted_in') and self.co:
                self.active_deadline()
                expired = any(not c.pending and time.time() >= c.contract['expires_at']
                              for c in self.co.children)
                if expired and self.journal['phase'] in ('ready', 'partial_round_expired'):
                    self.preparation_status = self.status()
                    self.preparation_status.update(phase='preparing',
                        preparation_stage='Renewing unfinished jobs; submitted work is retained')
                    self.prepare_started = time.monotonic()
                    self.preparing = True
                    self.journal['phase'] = 'preparing'; self.commit()
                    def work():
                        with self.lock:
                            try: self.renew_expired()
                            except Exception as error:
                                self.journal['phase'] = 'preparation_failed'
                                self.commit()
                                print('cloud lease renewal failed: '+str(error), flush=True)
                            finally: self.preparing = False
                    threading.Thread(target=work, daemon=True).start()
                    return self.preparation_reply()
            return super().next_job(*args, **kwargs)

