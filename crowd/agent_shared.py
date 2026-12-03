"""Two independent donor shards, one exact replay/merge/gate decision.

Device telemetry is observational only. It never authorizes acceptance.
"""
import copy
import json
import shutil
import threading
import time
from pathlib import Path

from crowd import agent_package as P, llm as L


class SharedCoordinator:
    protected_agent = True

    def __init__(self, directory, children):
        P._require(len(children) == 2, "shared round requires two shards")
        self.children = children
        self.dir = Path(directory)
        self.dir.mkdir(exist_ok=True)
        first = children[0]
        P._require(all(c.package_id == first.package_id and c.names == first.names and
                       c.contract['steps'] == first.contract['steps'] and c.state_sha == first.state_sha
                       for c in children), "shared shards must use the same base and equal update counts")
        P._require(len({c.contract['dataset_sha256'] for c in children}) == 2,
                   'shared shards must have different datasets')
        self.a, self.chunk_upload = first.a, first.chunk_upload
        self.lock = threading.RLock()
        self.limits = {key:L.RateLimit(240,60) for key in ('job','chunk','upload','progress')}
        self.traffic = dict(first.traffic)
        self.telemetry = {}
        self.contract = dict(first.contract, expires_at=min(c.contract['expires_at'] for c in children))
        self.outcome = None
        self.done = False
        (self.dir/'jobs').mkdir(exist_ok=True)
        for child in children:
            shutil.copy2(child.jobs/(child.job_id+'.bundle'),self.dir/'jobs'/(child.job_id+'.bundle'))
        # One common immutable download, with separate contracts and datasets.
        (self.dir/'round_0.bundle.gz').hardlink_to(first.dir/'round_0.bundle.gz')
        (self.dir/'job.json').write_bytes(P.canonical(dict(shared=True, shards=[c.contract for c in children])))

    @property
    def pending(self): return all(c.pending for c in self.children)

    @property
    def verification_failure(self):
        return next((c.verification_failure for c in self.children if c.verification_failure), None)

    def handoff(self):
        return [dict(directory=c.dir.name, job_sha256=c.contract['job_sha256'], pending_sha256=c.pending_pin)
                for c in self.children]

    def allow(self, kind, address): return self.limits[kind].take(address)

    def count(self, kind, count):
        with self.lock: self.traffic[kind] += count

    def next_job(self, name, device='', adapter='', addr='', token='', *, opted_in=False):
        if not opted_in: return 'done 1\nreason protected jobs require explicit compute donation consent\n'
        with self.lock:
            child = next((c for c in self.children if name in c.assigned), None)
            if child is None: child = next((c for c in self.children if not c.assigned and not c.pending), None)
            if child is None: return 'wait 1000\n'
            reply = child.next_job(name,device,adapter,addr,token,opted_in=True)
            return reply + ('progress_url /api/llm/agent/progress\n' if reply.startswith('job ') else '')

    def agent_get(self, path):
        child = next((c for c in self.children if path == '/api/llm/agent/job/'+c.job_id), self.children[0])
        return child.agent_get(path)

    def chunk_submit(self, path, query, name, body):
        child = next((c for c in self.children if c.job_id == query.get('job',[''])[0]), None)
        if child is None: return 'rejected: unknown shard'
        return child.chunk_submit(path,query,name,body)

    def submit(self, name, job, body, *args):
        child = next((c for c in self.children if c.job_id == job), None)
        if child is None: return 'rejected: unknown shard'
        return child.submit(name,job,body,*args)

    def report_progress(self, query, name, body):
        child = next((c for c in self.children if c.job_id == query.get('job',[''])[0]), None)
        P._require(child is not None and name in child.assigned, 'unassigned progress report')
        child.chunk_upload.authenticate(query.get('ticket',[''])[0])
        report = json.loads(body)
        P._require(isinstance(report,dict) and isinstance(report.get('text',''),str), 'invalid progress report')
        fields = dict(text=report.get('text','')[:240], last_seen=time.time())
        step = report.get('step')
        if type(step) is int and 0 <= step <= child.contract['steps']: fields['step'] = step
        loss = report.get('loss')
        if type(loss) in (int,float) and 0 <= loss < 1000: fields['loss'] = loss
        with self.lock: self.telemetry[name] = {**self.telemetry.get(name,{}), **fields}
        return 'recorded'

    def status(self):
        with self.lock:
            states = [c.status() for c in self.children]
            workers, jobs, events = {}, [], []
            for i,(c,s) in enumerate(zip(self.children,states)):
                jobs.extend(dict(job,results=int(c.pending or c.done)) for job in s['jobs']); events.extend(s['events'])
                for name,worker in s['workers'].items():
                    workers[name] = {**worker, **self.telemetry.get(name,{}), 'shard':i+1,
                        'steps':c.contract['steps'], 'stage':'submitted' if c.pending else 'assigned',
                        'upload_bytes':c.chunk_upload.received if c.chunk_upload else 0}
            return dict(states[0], shared=True, jobs=jobs, workers=workers, events=events[-80:],
                        traffic=dict(self.traffic), verification_pending=self.pending,
                        contributors_required=2, shards_submitted=sum(c.pending for c in self.children))


def verify_shared(children, output):
    """Replay each shard serially, merge raw replay states once, then gate once."""
    P._require(len(children) == 2, 'two shard handoffs required')
    first = children[0]; base = first.manifest
    P._require(all(c.manifest == base and c.contract['allowed_files'] == first.contract['allowed_files'] and
                   c.contract['steps'] == first.contract['steps'] for c in children), 'incompatible shard bases')
    P._require(len({c.contract['job_sha256'] for c in children}) == 2 and
               len({c.contract['dataset_sha256'] for c in children}) == 2, 'duplicate shared shard')
    names, replays, receipts = first.contract['allowed_files'], [], []
    output = Path(output)
    P._require(not output.exists(), 'combined output exists')
    for c in children:
        pending = json.loads((c.dir/'pending.json').read_text())
        P._require(P.digest(pending) == c.pending_pin, 'shared pending pin changed')
        upload = c.dir/'staged-upload.bundle.gz'
        P._require(upload.stat().st_size <= c.a.max_upload and P.J.file_sha(upload) == pending['upload_sha256'],
                   'shared staged upload changed')
        # Reconstruct using the same bounded admission checks as the receiver.
        import zlib
        unpack = zlib.decompressobj(31)
        raw = unpack.decompress(upload.read_bytes(),c.max_expanded_upload+1)
        P._require(len(raw) <= c.max_expanded_upload and unpack.eof and not unpack.unused_data,
                   'shared upload expansion invalid')
        update = c.dir/'shared-update'; run = c.dir/'shared-replay'
        for path in (update,run):
            if path.exists(): shutil.rmtree(path)
        update.mkdir()
        metadata = {}
        actual_names, manifest = L.apply_delta(raw,c.saved,update,metadata=metadata)
        del raw
        P._require(sorted(actual_names) == names and len(actual_names) == len(set(actual_names)) and
                   manifest == P.J.manifest(update,names) and
                   metadata.get('agent_provenance') == pending['provenance'], 'shared upload inventory/provenance differs')
        P.validate_update(c.contract,c.saved,c.data,update,pending['provenance'],
            expected_job_sha256=c.contract['job_sha256'], current_package_id=base['package_id'],now=pending.get('admitted_at'))
        P._check_native_roles(c.saved,base)
        P._require(P.J.file_sha(c.trainer) == base['replay_pins']['trainer_sha256'] and
                   P.J.file_sha(c.tool) == base['replay_pins']['tool_sha256'], 'shared replay executable changed')
        replay,_ = P.J.run_job(c.trainer,run,c.saved,c.data,c.contract['steps'],c.contract['seq'],
            c.contract['seed'],c.contract['opts'],threads=1,device=c.contract.get('replay_device','cpu'))
        files = {n:dict(size=(replay/n).stat().st_size,sha256=P.J.file_sha(replay/n)) for n in names if (replay/n).is_file()}
        P._require(files == P._files(update) and P.digest(files) == pending['provenance']['update_sha256'],
                   'shared native replay mismatch')
        P.J.check(c.tool,names,c.saved,replay,c.contract['steps'],c.dir/'shared-names.txt')
        receipts.append(dict(job_sha256=c.contract['job_sha256'],worker=pending['provenance']['worker_id'],
            update_sha256=P.digest(files),replay_files=files,native_replay_verified=True))
        replays.append(replay)
        shutil.rmtree(update)
    merged = output.with_name(output.name+'-merged')
    if merged.exists(): shutil.rmtree(merged)
    P.J.merge(first.tool,merged,names,first.saved,replays,momentum='zero',threads=1)
    P.snapshot(first.saved,output)
    manifest = copy.deepcopy(base)
    for name in names:
        shutil.copyfile(merged/name,output/name)
        manifest['files'][name].update(size=(output/name).stat().st_size,sha256=P.J.file_sha(output/name))
    candidate = P._write_manifest(output,manifest)
    P.check_package(output,candidate['package_id'])
    first._check_evaluation_files(base['evaluation_pins'])
    P._require(P.J.file_sha(first.evaluator_path) == base['evaluation_pins']['judge_sha256'], 'shared judge changed')
    evaluation = first.evaluator(first.saved,output,dict(base['evaluation_pins']))
    P._require(type(evaluation.get('approved')) is bool and evaluation.get('evaluation_pins') == base['evaluation_pins'] and
               evaluation.get('source_package_id') == base['package_id'] and
               evaluation.get('candidate_package_id') == candidate['package_id'], 'shared judge receipt differs')
    first._check_evaluation_files(base['evaluation_pins'])
    P._require(P.J.file_sha(first.evaluator_path) == base['evaluation_pins']['judge_sha256'], 'shared judge changed during evaluation')
    P.check_package(first.saved,base['package_id']); P.check_package(output,candidate['package_id'])
    return dict(native_replay_verified=True, shard_receipts=receipts, aggregation='equal-weight-lambda-mean',
                promoted=evaluation['approved'], evaluation=evaluation,
                active_package_id=candidate['package_id'] if evaluation['approved'] else base['package_id'])
