"""Prepare a new Linux campaign without changing an existing campaign's pins."""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from crowd import agent_package as P
from crowd.agent_donor import evaluation_file_pin
from scripts.webgpu_train import campaign_judge as judge
from scripts.webgpu_train.campaign_round import atomic, check_config
from scripts.webgpu_train.dependencies import manifest as dependencies
from scripts.webgpu_train.modal_qualification import inventory, sha


def stage(campaign, output):
    campaign, output = Path(campaign), Path(output)
    config = json.loads((campaign / 'campaign.json').read_text())
    if P.digest({k:v for k,v in config.items() if k != 'campaign_id'}) != config['campaign_id']:
        raise ValueError('source campaign identity differs')
    current = P.check_package(campaign / 'package', config['package_id'])
    for name, expected in config['inputs'].items():
        P._relative(name)
        if evaluation_file_pin(campaign / name) != expected:
            raise ValueError('source campaign input differs: ' + name)
    # Keep the current learned weights, original teacher binding, and frozen
    # heldout arrays. Native executables and their authority are rebuilt below.
    shutil.copytree(campaign, output, ignore=shutil.ignore_patterns('native'))
    manifest = dict(format='tern-cloud-campaign-input-v1', package_id=current['package_id'],
                    files=inventory(output))
    atomic(output / 'inputs.json', manifest)
    return dict(directory=str(output), sha256=sha(output / 'inputs.json'), files=len(manifest['files']))


def build(inputs, expected_pin, output):
    inputs, output = Path(inputs), Path(output)
    if sys.platform != 'linux':
        raise ValueError('cloud campaign must be built on Linux')
    if sha(inputs / 'inputs.json') != expected_pin:
        raise ValueError('cloud campaign input pin differs')
    manifest = json.loads((inputs / 'inputs.json').read_text())
    actual = inventory(inputs); actual.pop('inputs.json')
    if manifest['format'] != 'tern-cloud-campaign-input-v1' or actual != manifest['files']:
        raise ValueError('cloud campaign input inventory differs')
    source = Path(__file__).resolve().parents[2]
    binaries = output.with_name(output.name + '-binaries'); binaries.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'TERN_PTX_ARCH': 'sm_75'}
    for name in ('hybrid_int_train', 'crowd_llm_tool'):
        subprocess.run([sys.executable, '-m', 'tern.compiler', f'examples/{name}.tern',
                        '-o', str(binaries / name)], cwd=source, env=env, timeout=600, check=True)
    shutil.copytree(inputs, output, ignore=shutil.ignore_patterns('inputs.json'))
    shutil.copytree(binaries, output / 'native')
    deps = dependencies(output, source)
    for name in ('campaign_round.py', 'campaign_server.py', 'campaign_judge.py', 'cloud_campaign.py'):
        deps['source/scripts/webgpu_train/' + name] = sha(source / 'scripts/webgpu_train' / name)
    for name in ('native_qualification_guard.py', 'local_native_archive_guard.py'):
        deps['source/scripts/' + name] = sha(source / 'scripts' / name)
    atomic(output / 'judge-dependencies.json', deps)
    original = P.check_package(output / 'package', manifest['package_id'])
    updated = copy.deepcopy(original)
    updated['replay_pins'].update(trainer_sha256=sha(binaries / 'hybrid_int_train'),
                                  tool_sha256=sha(binaries / 'crowd_llm_tool'))
    updated['evaluation_pins'] = dict(judge_sha256=sha(inspect.getsourcefile(judge.evaluate)),
        judge_entrypoint_sha256=P.digest(dict(module=judge.evaluate.__module__, qualname=judge.evaluate.__qualname__)),
        **{key:evaluation_file_pin(output / name) for key,name in (
            ('judge_config_sha256','judge-config.json'), ('judge_dependencies_sha256','judge-dependencies.json'),
            ('heldout_sha256','heldout'))})
    updated = P._write_manifest(output / 'package', updated)
    P.check_package(output / 'package', updated['package_id'])
    config = json.loads((output / 'campaign.json').read_text())
    config.update(package_id=updated['package_id'], browser_profile='portable-paged')
    config['inputs'] = {name:evaluation_file_pin(output / name) for name in config['inputs']}
    config.update(ttl=3600, workers_per_round=2)
    config['campaign_id'] = P.digest({k:v for k,v in config.items() if k != 'campaign_id'})
    atomic(output / 'campaign.json', config)
    check_config(output, config['campaign_id'])
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    stage_parser = sub.add_parser('stage')
    for name in ('campaign', 'output'): stage_parser.add_argument(name)
    build_parser = sub.add_parser('build')
    for name in ('inputs', 'expected_pin', 'output'): build_parser.add_argument(name)
    args = vars(parser.parse_args()); mode = args.pop('mode')
    print(json.dumps((stage if mode == 'stage' else build)(**args), indent=2))


if __name__ == '__main__': main()
