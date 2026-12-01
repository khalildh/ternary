"""Explicit receiver snapshots for serverless restarts, without pickle.

Only a trusted private artifact manifest may select a snapshot. Upload bytes
remain unverified until the existing native replay and family gate run.
"""
import gzip
import inspect
import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace

from crowd import agent_package as P, llm as L
from crowd.agent_donor import AgentCoordinator
from crowd.agent_upload import ChunkUpload

FIELDS = ('done', 'pending', 'pending_pin', 'verification_failure', 'traffic',
          'outcome', 'worker_claims', 'chunk_receipt', 'events', 'state_sha')
FILES = ('job.json', 'agent-events.jsonl', 'upload.part', 'pending.json', 'staged-upload.bundle.gz')


def save(children, destination):
    """Called under the receiver lock, before acknowledging any mutation."""
    if not 1 <= len(children) <= 2:
        raise ValueError('invalid receiver count')
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
    for index, co in enumerate(children):
        if co.busy:
            raise ValueError('cannot snapshot an in-flight admission')
        root = destination / f'shard-{index}'; root.mkdir()
        for name in FILES:
            if (co.dir / name).is_file(): shutil.copyfile(co.dir / name, root / name)
        shutil.copytree(co.jobs, root / 'jobs')
        row = {name:getattr(co, name) for name in FIELDS}
        row.update(format='tern-cloud-receiver-v1', assigned=sorted(co.assigned),
                   job_sha256=co.contract['job_sha256'], package_id=co.package_id,
                   upload=None if co.chunk_upload is None else dict(
                       ticket=co.chunk_upload.ticket, received=co.chunk_upload.received,
                       total=co.chunk_upload.total, hashes={str(k):v for k,v in co.chunk_upload.hashes.items()},
                       chunk_bytes=co.chunk_upload.chunk_bytes, max_bytes=co.chunk_upload.max_bytes))
        (root / 'receiver.json').write_bytes(P.canonical(row))


def restore(snapshot, package, *, trainer, tool, evaluator, evaluator_path, evaluation_files, web=''):
    """Restore transport state while rechecking its pinned package/job authority."""
    snapshot, package = Path(snapshot), Path(package)
    directories = sorted(snapshot.iterdir())
    if [p.name for p in directories] not in (['shard-0'], ['shard-0','shard-1']):
        raise ValueError('invalid receiver snapshot inventory')
    model = P.check_package(package)
    pins = model['evaluation_pins']
    if (P.J.file_sha(trainer) != model['replay_pins']['trainer_sha256'] or
            P.J.file_sha(tool) != model['replay_pins']['tool_sha256'] or
            Path(inspect.getsourcefile(evaluator)).resolve() != Path(evaluator_path).resolve() or
            P.J.file_sha(evaluator_path) != pins['judge_sha256'] or
            P.digest(dict(module=evaluator.__module__,qualname=evaluator.__qualname__)) != pins['judge_entrypoint_sha256']):
        raise ValueError('receiver executable/evaluator authority differs')
    children = []
    for root in directories:
        row = json.loads((root / 'receiver.json').read_text())
        if row['format'] != 'tern-cloud-receiver-v1' or row['package_id'] != model['package_id']:
            raise ValueError('receiver package identity differs')
        co = AgentCoordinator.__new__(AgentCoordinator)
        co.dir = root
        co.manifest, co.package_id = model, model['package_id']
        co.contract = json.loads((root / 'job.json').read_text())
        co.job_id = co.contract['job_id']; P._relative(co.job_id)
        co.jobs, co.data = root / 'jobs', root / 'jobs' / co.job_id
        P.validate_job(co.contract, package, co.data, opted_in=True,
            expected_job_sha256=row['job_sha256'], current_package_id=model['package_id'],
            now=co.contract['expires_at'] - 1)
        if co.contract['verification_schedule'] != 'staged':
            raise ValueError('receiver must use staged verification')
        co.trainer, co.tool = Path(trainer), Path(tool)
        co.evaluator, co.evaluator_path = evaluator, Path(evaluator_path)
        co.evaluation_files = {k:Path(v) for k,v in evaluation_files.items()}
        co._check_evaluation_files(pins)
        co.current, co.saved = root / 'current', root / 'saved'
        P.snapshot(package, co.current); P.snapshot(package, co.saved)
        co.max_expanded_upload = sum(f['size'] for f in model['files'].values()
                                    if f['role'] in ('learned','optimizer')) + (8 << 20)
        co.a = SimpleNamespace(mode='full', web=str(web), trust_proxy=False,
                               max_upload=min(512 << 20, co.max_expanded_upload + (1 << 20)))
        co.lock, co.busy = threading.RLock(), False
        co.verification_schedule = 'staged'
        for name in FIELDS: setattr(co, name, row[name])
        co.assigned = set(row['assigned'])
        co.names = co.contract['allowed_files']
        co.state_names = sorted(p.name for p in co.saved.iterdir() if p.is_file())
        if co.state_sha != P.J.manifest_sha(co.saved, co.state_names):
            raise ValueError('receiver download identity differs')
        co.data_bundle = P.J.bundle(co.data)
        if (co.jobs / (co.job_id + '.bundle')).read_bytes() != co.data_bundle:
            raise ValueError('receiver dataset bundle differs')
        co.limits = {kind:L.RateLimit(count,60) for kind,count in (('job',120),('upload',6),('chunk',120))}
        co.chunk_upload = None
        if row['upload'] is not None:
            upload = row['upload']
            # Constructor rejects an existing partial file; restoration validates
            # that file and the acknowledged chunk hashes explicitly instead.
            co.chunk_upload = ChunkUpload.__new__(ChunkUpload)
            spool = co.chunk_upload; spool.path = root / 'upload.part'
            for name in ('ticket','received','total','chunk_bytes','max_bytes'):
                setattr(spool, name, upload[name])
            spool.hashes = {int(k):v for k,v in upload['hashes'].items()}
            if spool.chunk_bytes != co.contract['upload_chunk_bytes'] or spool.max_bytes != co.a.max_upload:
                raise ValueError('receiver upload budget differs')
            if not co.pending and spool.received:
                if not spool.path.is_file() or spool.path.stat().st_size != spool.received:
                    raise ValueError('receiver acknowledged spool is missing')
                with spool.path.open('rb') as stream:
                    offset = 0
                    while data := stream.read(spool.chunk_bytes):
                        if spool.hashes.get(offset) != P.J.sha256_bytes(data):
                            raise ValueError('receiver acknowledged spool differs')
                        offset += len(data)
                if len(spool.hashes) != (spool.received + spool.chunk_bytes - 1) // spool.chunk_bytes:
                    raise ValueError('receiver spool inventory differs')
        if co.pending:
            pending = json.loads((root / 'pending.json').read_text())
            if (P.digest(pending) != co.pending_pin or pending['job_sha256'] != row['job_sha256'] or
                    P.J.file_sha(root / 'staged-upload.bundle.gz') != pending['upload_sha256']):
                raise ValueError('receiver staged upload differs')
        if children:
            (root / 'round_0.bundle.gz').hardlink_to(children[0].dir / 'round_0.bundle.gz')
        else:
            (root / 'round_0.bundle.gz').write_bytes(gzip.compress(P.J.bundle(co.saved, co.state_names),1))
        children.append(co)
    return children
