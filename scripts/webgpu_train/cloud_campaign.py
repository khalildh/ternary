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


def model_content_pin(model):
    return P.digest({k:v for k,v in model.items() if k not in ('package_id','replay_pins','evaluation_pins')})


def rebind_completed_checkpoint(journal, old, new, active, rebound, checkpoint):
    """Operator-only runtime upgrade preserving every approved checkpoint byte.

    The receiver must be stopped and idle. Callers validate the artifact files
    and supply authenticated campaign identities. Only execution/evaluator pins
    change; learned weights, optimizer, protected circuits, data and gate stay
    identical. This cannot authorize a training update or discard an active job.
    """
    from scripts.webgpu_train.cloud_artifacts import pin
    pin(checkpoint)
    if (journal['campaign_id'] != old['config']['campaign_id'] or
            journal['package_id'] != active['package_id'] or
            journal['phase'] != 'ready' or journal['receiver'] or journal['verification'] or
            not journal['checkpoint'] or not journal['history'] or
            not any(row['outcome']['promoted'] for row in journal['history'])):
        raise ValueError('runtime upgrade requires an idle approved checkpoint')
    if old['model_content_sha256'] != new['model_content_sha256']:
        raise ValueError('initial model content changed')
    for model, identity in ((active, old), (rebound, new)):
        if (P.digest({k:v for k,v in model.items() if k != 'package_id'}) != model['package_id'] or
                any(model[key] != identity[key] for key in ('replay_pins','evaluation_pins'))):
            raise ValueError('active checkpoint runtime identity differs')
    if model_content_pin(active) != model_content_pin(rebound):
        raise ValueError('approved weights, optimizer or protected runtime changed')
    def policy(identity):
        value = copy.deepcopy(identity['config'])
        for name in ('campaign_id', 'package_id'): value.pop(name)
        value['inputs'].pop('judge-dependencies.json')
        return value
    if policy(old) != policy(new):
        raise ValueError('training data or quality policy changed')
    updated = copy.deepcopy(journal)
    updated.setdefault('deployments', []).append(dict(
        campaign_id=journal['campaign_id'], package_id=journal['package_id'],
        checkpoint=journal['checkpoint'], completed_rounds=journal['round'],
        kind='approved-checkpoint-runtime-rebind'))
    updated.update(campaign_id=new['config']['campaign_id'],
                   package_id=rebound['package_id'], checkpoint=checkpoint)
    return updated


def rebind_idle_journal(journal, old, new, *, examples_per_family=None, curriculum_sha256=None):
    """Operator-only redeploy of identical model bytes after a finished round.

    Stop the old receiver first and archive the original journal. Active jobs
    and approved checkpoints require a separate migration; never discard them.
    ``old`` and ``new`` are authenticated inspect_campaign results.
    An explicit ``examples_per_family`` permits only that training-budget change;
    learning rate, quality thresholds, and model bytes must still match. A new
    curriculum additionally requires its explicit authenticated input pin.
    """
    if (journal['campaign_id'] != old['config']['campaign_id'] or
            journal['package_id'] != old['config']['package_id'] or
            journal['phase'] != 'ready' or journal['verification'] or journal['receiver'] or
            journal['checkpoint'] or not journal['history'] or
            any(row['outcome']['promoted'] for row in journal['history'])):
        raise ValueError('campaign is not an idle, unpromoted checkpoint')
    if old['model_content_sha256'] != new['model_content_sha256']:
        raise ValueError('model bytes or runtime metadata changed')
    def policy(config):
        value=copy.deepcopy(config)
        for name in ('campaign_id','package_id'): value.pop(name)
        value['inputs'].pop('judge-dependencies.json')
        return value
    old_policy, new_policy = policy(old['config']), policy(new['config'])
    if examples_per_family is not None:
        if (type(examples_per_family) is not int or not 1 <= examples_per_family <= 64 or
                new_policy.get('examples_per_family') != examples_per_family):
            raise ValueError('explicit training-budget migration differs')
        old_policy['examples_per_family'] = examples_per_family
    if curriculum_sha256 is not None:
        if (not isinstance(curriculum_sha256, str) or not P.SHA.fullmatch(curriculum_sha256) or
                new_policy['inputs'].get('curriculum.json') != curriculum_sha256):
            raise ValueError('explicit curriculum migration differs')
        old_policy['inputs']['curriculum.json'] = curriculum_sha256
    if old_policy != new_policy:
        raise ValueError('training data or quality policy changed')
    updated=copy.deepcopy(journal)
    updated.setdefault('deployments',[]).append(dict(campaign_id=journal['campaign_id'],
        package_id=journal['package_id'],completed_rounds=journal['round'],
        examples_per_family=old['config'].get('examples_per_family',1),
        curriculum_sha256=old['config']['inputs'].get('curriculum.json')))
    updated.update(campaign_id=new['config']['campaign_id'],package_id=new['config']['package_id'])
    return updated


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
    for name in ('campaign_round.py', 'campaign_server.py', 'campaign_judge.py', 'cloud_campaign.py',
                 'cloud_service.py', 'cloud_verify.py', 'cloud_artifacts.py', 'cloud_receiver.py'):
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
