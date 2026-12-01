"""Bounded remote GPU qualification of a full M5c saved training job.

Prepare uses only local file copying/hashing. It never trains on the Mac.
Execution is an explicit Modal invocation after checking credits/spend limits.
This diagnostic cannot promote checkpoints or advertise a campaign as ready.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): dict(size=p.stat().st_size, sha256=sha(p))
            for p in sorted(Path(root).rglob('*')) if p.is_file()}


def prepare(command_record, reference, output):
    record = json.loads(Path(command_record).read_text())
    command = record['command']
    if len(command) < 4 or command[1] != 'train':
        raise ValueError('expected recorded native training command')
    args = command[3:]
    options = dict(arg.split('=', 1) for arg in args)
    if len(options) != len(args):
        raise ValueError('duplicate training options')
    state, data = Path(options.pop('from')), Path(options.pop('data'))
    if Path(options.pop('starts')).resolve() != (data / 'starts.npy').resolve():
        raise ValueError('starts must belong to recorded dataset')
    if options.get('batch') != '1' or int(options['tokens']) % int(options['seq']):
        raise ValueError('expected whole batch-one training steps')
    steps = int(options['tokens']) // int(options['seq'])
    if not 1 <= steps <= 18 or int(options['ckpt_every']) != steps:
        raise ValueError('qualification is limited to 1–18 recorded steps')
    expected = inventory(Path(reference))
    if len(expected) < 400 or any('/' in name for name in expected):
        raise ValueError('full flat model checkpoint reference required')
    reference_files = len(expected)
    recorded_native = inventory(Path(command[2]) / f'step_{steps:05d}')
    if any(recorded_native.get(name) != row for name, row in expected.items()):
        raise ValueError('recorded native checkpoint does not match browser reference')
    # Native checkpoints also save actor/tool/configuration companions that the
    # browser's learned-state comparison omits. Pin and check those too.
    expected = recorded_native
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(state, output / 'state')
    shutil.copytree(data, output / 'data')
    config = dict(format='tern-full-model-cuda-qualification-v1', steps=steps, reference_files=reference_files,
                  options=options, expected=expected, inputs=inventory(output),
                  recorded_command_sha256=sha(command_record),
                  scope='full-model recorded training replay; not campaign merge or quality-gate qualification')
    (output / 'qualification.json').write_text(json.dumps(config, sort_keys=True, indent=2) + '\n')
    return dict(bundle=str(output.resolve()), manifest_sha256=sha(output / 'qualification.json'),
                files=len(config['inputs']), expected_files=len(expected), steps=steps)


def compare_checkpoint(directory, expected):
    actual = inventory(directory)
    return dict(exact_files=sum(actual.get(n) == row for n, row in expected.items()),
                missing=sorted(set(expected) - set(actual)), extra=sorted(set(actual) - set(expected)),
                mismatched=sorted(n for n in set(actual) & set(expected) if actual[n] != expected[n]))


def check_native_references(checkpoint, run, state):
    """Check the two relocatable source pointers; never exempt tensor bytes."""
    checkpoint, run, state = map(Path, (checkpoint, run, state))
    references = {}
    for directory, target in ((checkpoint, run), (run, state)):
        reference = json.loads((directory / 'native_bundle.json').read_text())
        if reference != dict(version=1, tool_weights=str(target.resolve())):
            raise ValueError('native skill reference does not resolve to pinned source')
        if sha(directory / 'tools.json') != sha(state / 'tools.json'):
            raise ValueError('native tool schema differs from pinned source')
        references[str(directory)] = reference
    return references


def execute(bundle, expected_pin, output):
    bundle, output = Path(bundle), Path(output)
    if sha(bundle / 'qualification.json') != expected_pin:
        raise ValueError('qualification manifest differs from external pin')
    config = json.loads((bundle / 'qualification.json').read_text())
    if config['format'] != 'tern-full-model-cuda-qualification-v1':
        raise ValueError('unsupported qualification format')
    actual = inventory(bundle)
    actual.pop('qualification.json')
    if actual != config['inputs']:
        raise ValueError('qualification input bytes differ')
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[2]
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,driver_version',
                                  '--format=csv,noheader'], text=True, timeout=30).strip()
    architecture = 'sm_' + gpu.splitlines()[0].split(',')[1].strip().replace('.', '')
    environment = {**os.environ, 'TERN_PTX_ARCH': architecture, 'TERN_DEVICE': 'gpu',
        'TERN_THREADS': '1', 'TERN_GPU_LOG': '1', 'TERN_GPU_RESIDENT': '0',
        'TERN_GPU_BATCH_MB': '64', 'TERN_GPU_POOL_MB': '0', 'TERN_GC_MAX_MB': '128',
        'TERN_H2_LOW_MEMORY': '1', 'OMP_NUM_THREADS': '1'}
    trainer = output / 'hybrid_int_train'
    started = time.monotonic()
    with (output / 'compile.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'tern.compiler', 'examples/hybrid_int_train.tern',
                        '-o', str(trainer)], cwd=source, env=environment,
                       stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
    sys.path.insert(0, str(source / 'scripts'))
    from native_qualification_guard import run
    args = [str(trainer), 'train', str(output / 'run'), f'from={bundle / "state"}',
            f'data={bundle / "data"}', f'starts={bundle / "data/starts.npy"}',
            *[f'{key}={value}' for key, value in config['options'].items()]]
    code = run(args, output / 'guard', seconds=1200, rss_mib=20000,
               environment=environment, lease='remote public-pilot qualification; bounded full-model replay')
    gpu_log = (output / 'guard/stderr.log').read_text()
    launches = gpu_log.count('gpu: kernel ')
    checkpoint = output / 'run' / f'step_{config["steps"]:05d}'
    comparison = compare_checkpoint(checkpoint, config['expected'])
    references = check_native_references(checkpoint, output / 'run', bundle / 'state') if code == 0 else None
    # native_bundle.json embeds absolute run paths, unlike the tensor/schema
    # files. Require its exact expected relocation chain instead of its Mac hash.
    numerical_match = (not comparison['missing'] and not comparison['extra'] and
                       set(comparison['mismatched']) <= {'native_bundle.json'})
    result = dict(passed=code == 0 and launches > 0 and numerical_match and references is not None,
                  gpu=gpu, architecture=architecture, kernel_launches=launches,
                  manifest_sha256=expected_pin, trainer_sha256=sha(trainer),
                  steps=config['steps'], seconds=time.monotonic()-started, **comparison,
                  browser_reference_files=config['reference_files'],
                  native_references=references,
                  guard=json.loads((output / 'guard/execution.json').read_text()), scope=config['scope'])
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    for name in ('command_record', 'reference', 'output'): p.add_argument(name)
    p = sub.add_parser('execute')
    for name in ('bundle', 'expected_pin', 'output'): p.add_argument(name)
    args = vars(parser.parse_args())
    command = args.pop('command')
    result = (prepare if command == 'prepare' else execute)(**args)
    print(json.dumps(result, indent=2))
    if command == 'execute' and not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
