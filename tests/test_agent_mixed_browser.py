"""Exercise browser staging and protected mixed intake without running a model."""
import copy
import json
import shutil
import subprocess

import numpy as np
import pytest

from crowd import agent_mixed_browser as Browser
from crowd import agent_mixed_contract as Mixed
from crowd import agent_mixed_data as Data
from crowd import agent_mixed_jobs as Native
from crowd import agent_mixed_package as Source
from crowd import agent_package as Package
from tfs import ordinary_k0 as Ordinary
from test_agent_mixed_jobs import job_case, inputs, mixed, checkpoint, state, pinned  # noqa: F401


def variant(case, mode, temp):
    """Build explicit synthetic source snapshots for the other schedule profiles."""
    if mode == 'K1':
        return case
    package, data, trainer, manifest, _, _ = case
    raw = temp / 'raw-variant'
    shutil.copytree(package, raw)
    (raw / Package.MANIFEST).unlink()
    dataset = temp / 'data-variant'
    shutil.copytree(data, dataset)
    logical = json.loads((dataset / Data.LOGICAL).read_text())
    entry = logical['buckets'][2]
    folder = dataset / 'buckets/bucket-2'
    targets = np.load(folder / 'targets.npy')
    if mode == 'K2':
        entry['K'] = 2
        np.save(folder / 'targets.npy', np.concatenate([targets, targets[:, -1:]], axis=1))
        phase = json.loads((folder / 'phase_manifest.json').read_text())
        phase['K'] = 2
        (folder / 'phase_manifest.json').write_bytes(Package.canonical(phase))
    else:
        entry.update(K=0, state_encoding='implicit_zero', **{'class': 'skill_sft'})
        np.save(folder / 'targets.npy', targets[:, :1])
        for name in ('ledger.npy', 'initial_z.npy', 'phase_manifest.json', 'phase_metadata.jsonl'):
            (folder / name).unlink()
        ordinary = json.loads((dataset / 'buckets/bucket-1/sft_manifest.json').read_text())
        ordinary.update(N=entry['N'], S=entry['S'])
        (folder / 'sft_manifest.json').write_bytes(Package.canonical(ordinary))
        rows = [dict(index=i, document_id=f'fixture-{i}', document_sha256='a'*64, span=[0, 3],
                     origin=['prompt', 'policy'], mask=[0, 1], successful_latent_steps=0, initial_state='zero')
                for i in range(entry['S'])]
        (folder / 'sft_metadata.jsonl').write_bytes(b''.join(Package.canonical(row)+b'\n' for row in rows))
        meta = np.load(raw / 'bucket.meta.npy')
        meta[5] += meta[9]
        meta[8] += meta[9]
        meta[9] = 0
        np.save(raw / 'bucket.meta.npy', meta)
        np.save(raw / 'bucket.classes.npy', np.array([0, 1, 1], np.int64))
    entry['pin'] = Ordinary.content_pin(folder, entry['class'], entry['state_encoding'])
    (folder / 'bucket.pin').write_text(entry['pin']+'\n')
    pinned(raw / 'schedule.json', logical, 'schedule.pin')
    schedule_pin = (raw / 'schedule.pin').read_text().strip()
    (dataset / Data.LOGICAL).write_bytes((raw / 'schedule.json').read_bytes())
    for path in (raw / 'schedule.mapping.json', dataset / Data.MAPPING):
        mapping = json.loads(path.read_text())
        mapping['logical_schedule_sha256'] = schedule_pin
        if path.parent == raw:
            pinned(path, mapping, 'schedule.mapping.pin')
        else:
            path.write_bytes(Package.canonical(mapping))
    profiles = [[entry[key] for key in ('N', 'K', 'S')] for entry in logical['buckets']]
    np.save(raw / 'bucket.profiles.npy', np.array(profiles, np.int64))
    out = temp / 'source-variant'
    manifest = Source.create_source_package(raw, out, expected_source_inventory_sha256=Package.digest(Package._files(raw)),
        protected_source_files=Mixed.describe_checkpoint(raw)['unclassified_source_files'],
        capabilities=manifest['capabilities'], replay_pins=manifest['replay_pins'], evaluation_pins=manifest['evaluation_pins'])
    desc = Data.inspect_inputs(dataset, manifest, expected_decoder=Data.source_decoder(out))
    receipt = dict(evidence_class='fixture', source_package_id=manifest['package_id'], inputs_sha256=desc['inventory_sha256'],
        source_profile_sha256=Package.digest(dict(profile=manifest['profile'], capabilities=manifest['capabilities'])),
        verifier_sha256='c'*64)
    job = Native.make_job(out, dataset, expected_package_id=manifest['package_id'], steps=2, trainer=trainer,
        receipt=receipt, receipt_verifier=lambda *_: True, expected_receipt_verifier_sha256='c'*64, opted_in=True)
    return out, dataset, trainer, manifest, None, job


def staged(case, temp):
    source, data, _, manifest, _, native = case
    artifacts = temp / 'browser-artifacts'
    artifacts.mkdir()
    for name in Browser.ARTIFACTS:
        (artifacts / name).write_bytes(f'synthetic pinned fixture {name}'.encode())
    trusted = dict(expected_native_job_sha256=native['job_sha256'], current_package_id=manifest['package_id'],
                   expected_artifact_inventory_sha256=Package.digest(Package._files(artifacts)), opted_in=True)
    job = Browser.stage_job(native, source, data, artifacts, **trusted)
    trusted['expected_browser_job_sha256'] = job['browser_job_sha256']
    return job, artifacts, trusted


def fixture_result(path, source, data, native, *, browser):
    shutil.copytree(source, path)
    (path / Package.MANIFEST).unlink()
    for filename, input_name in [('schedule.json', Data.LOGICAL), ('schedule.mapping.json', Data.MAPPING),
                                 ('dataset.profile.json', Data.PROFILE)]:
        content = (data / input_name).read_bytes()
        (path / filename).write_bytes(content)
        (path / (filename.removesuffix('.json')+'.pin')).write_text(Package.J.sha256_bytes(content)+'\n')
    logical = json.loads((data / Data.LOGICAL).read_text())
    entry = logical['buckets'][2]
    actor = int(entry['class'] == 'actor_phase')
    meta = np.load(path / 'bucket.meta.npy')
    meta[1] += 2
    meta[2] = 3
    meta[8] += 2-actor
    meta[9] += actor
    np.save(path / 'bucket.meta.npy', meta)
    np.save(path / 'bucket.cursors.npy', np.array([1, 0, 0], np.int64))
    embedding = np.load(path / 'E.tst.npy')
    embedding[0] += 2
    np.save(path / 'E.tst.npy', embedding)
    if actor:
        for name, index in [('meta.npy', 6), ('train.meta.npy', 1), ('trit.meta.npy', 0)]:
            file = path / 'latent' / name
            values = np.load(file)
            values[index] += 1
            np.save(file, values)
        file = path / 'latent/latent.json'
        value = json.loads(file.read_text())
        value['training_steps'] += 1
        file.write_bytes(Package.canonical(value))
    locator = '/mixed/source' if browser else str(source.resolve())
    (path / 'policy.json').write_bytes(Package.canonical(dict(version=4, kind='experimental_mixed_policy',
        training_profile=Mixed.ABI, optimizer_restart=False, source=locator,
        source_inventory_sha256=native['source_state_inventory_sha256'], benefit='unestablished')))
    (path / 'native_bundle.json').write_bytes(Package.canonical(dict(version=1, tool_weights=locator)))


@pytest.mark.parametrize('mode', ['K0', 'K1', 'K2'])
def test_protected_exact_comparison_keeps_mixed_continuation(job_case, tmp_path, mode):
    case = variant(job_case, mode, tmp_path)
    source, data, _, _, _, native = case
    job, artifacts, trusted = staged(case, tmp_path)
    donor, replay = tmp_path/'donor', tmp_path/'replay'
    fixture_result(donor, source, data, native, browser=True)
    fixture_result(replay, source, data, native, browser=False)
    receipt = Browser.compare_update(job, source, data, artifacts, donor, replay, **trusted)
    assert receipt['continuation']['global_steps'] == 7
    assert receipt['continuation']['bucket_cursors'] == [1, 0, 0]
    assert receipt['continuation']['latent_u_steps'] == (2 if mode == 'K0' else 3)
    assert receipt['continuation']['embedding_u_steps'] == 11
    assert receipt['continuation']['base_rule_domains']['E']['steps'] == 0
    assert receipt['native_job_sha256'] == native['job_sha256']
    assert receipt['evidence_class'] == 'fixture'
    assert not any(receipt[key] for key in ('native_replay_executed', 'browser_profile_verified', 'donor_admission'))
    if mode == 'K0':
        weight = donor / 'latent/lat.npy'
        payload = np.load(weight)
        payload[0, 0] = -256
        np.save(weight, payload)
        with pytest.raises(ValueError, match='K0 visits changed latent bytes'):
            Browser.compare_update(job, source, data, artifacts, donor, replay, **trusted)


@pytest.mark.parametrize('fault', ['alias', 'optimizer', 'protected', 'cursor', 'scope', 'artifact'])
def test_protected_update_rejects_tampering(job_case, tmp_path, fault):
    source, data, _, _, _, native = job_case
    job, artifacts, trusted = staged(job_case, tmp_path)
    donor, replay = tmp_path/'donor', tmp_path/'replay'
    fixture_result(donor, source, data, native, browser=True)
    fixture_result(replay, source, data, native, browser=False)
    if fault == 'alias':
        replay = donor
    elif fault == 'optimizer':
        file = donor/'E.tacc.npy'
        value = np.load(file)
        value[0, 0] = 1
        np.save(file, value)
    elif fault == 'protected':
        (donor/'component/fixed.npy').write_bytes(b'changed circuit bytes')
    elif fault == 'cursor':
        np.save(donor/'bucket.cursors.npy', np.array([0, 0, 0], np.int64))
    elif fault == 'scope':
        job = copy.deepcopy(job)
        job['donor_admission'] = True
    else:
        (artifacts/'kernels.wgsl').write_bytes(b'changed shader')
    with pytest.raises(ValueError):
        Browser.compare_update(job, source, data, artifacts, donor, replay, **trusted)


@pytest.mark.parametrize('mode', ['K0', 'K1', 'K2'])
def test_node_prepares_pinned_wasm_job_with_native_argument_parity(job_case, tmp_path, mode):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node unavailable')
    case = variant(job_case, mode, tmp_path)
    source, data, _, _, _, native = case
    job, artifacts, trusted = staged(case, tmp_path)
    def encoded(directory):
        return {name: (directory/name).read_bytes().hex() for name in Package._files(directory)}
    donor = tmp_path / "node-fixture-donor"
    fixture_result(donor, source, data, native, browser=True)
    payload = dict(job=job, source=encoded(source), data=encoded(data), artifacts=encoded(artifacts),
                   donor=encoded(donor), trusted=dict(
        expectedBrowserJobSha256=trusted['expected_browser_job_sha256'], expectedNativeJobSha256=native['job_sha256'],
        currentPackageId=trusted['current_package_id'], expectedArtifactInventorySha256=trusted['expected_artifact_inventory_sha256'],
        optedIn=True))
    command = [node, 'tests/fixtures/agent_mixed_browser_check.js']
    result = subprocess.run(command, cwd=Package.J.ROOT, input=json.dumps(payload), text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output['args'] == Native.training_args(native, '/mixed/source', '/mixed/inputs', '/run/mixed')
    assert output['finalCheckpoint'] == '/run/mixed/step_7'
    assert output['closed'] and output['tamperRejected'] and output['optOutRejected']
    assert output['submission']['submitted_inventory_sha256'] == Package.digest(Package._files(donor))
    Browser._check_submission(job, Package._files(donor), output['submission'])


def test_bad_submission_never_starts_native_replay(job_case, tmp_path, monkeypatch):
    source, data, trainer, _, _, native = job_case
    job, artifacts, trusted = staged(job_case, tmp_path)
    donor = tmp_path / 'donor'
    fixture_result(donor, source, data, native, browser=True)
    monkeypatch.setattr(Native, 'execute_native', lambda *_a, **_kw: pytest.fail('no process may launch'))
    with pytest.raises(ValueError, match='submission identity or inventory'):
        Browser.verify_with_native(job, source, data, artifacts, donor, tmp_path/'unused',
                                   submission={'native_job_sha256': '0'*64}, trainer=trainer, **trusted)

