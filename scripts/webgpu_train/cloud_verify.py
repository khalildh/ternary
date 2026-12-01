"""Private cloud handoff verification using the existing exact shared verifier."""
import json
import os
from pathlib import Path
import sys

from crowd import agent_package as P
from crowd.agent_donor import AgentCoordinator
from crowd.agent_shared import verify_shared
from scripts.webgpu_train import campaign_judge as judge
from scripts.webgpu_train.campaign_round import atomic, check_config


def options(root):
    root = Path(root)
    return dict(trainer=root / 'native/hybrid_int_train', tool=root / 'native/crowd_llm_tool',
                evaluator=judge.evaluate, evaluator_path=Path(judge.__file__),
                evaluation_files={key:root / name for key,name in (
                    ('judge_config_sha256','judge-config.json'),
                    ('judge_dependencies_sha256','judge-dependencies.json'), ('heldout_sha256','heldout'))})


def verify(root, snapshot, package, request_file, output):
    root, snapshot, package, request_file, output = map(Path, (root,snapshot,package,request_file,output))
    request = json.loads(request_file.read_text())
    config = check_config(root, request['campaign_id'])
    model = P.check_package(package, request['package_id'])
    initial = P.check_package(root / 'package', config['package_id'])
    if model['replay_pins'] != initial['replay_pins'] or model['evaluation_pins'] != initial['evaluation_pins']:
        raise ValueError('cloud package verification authority changed')
    if len(request['shards']) != 2:
        raise ValueError('two shard handoffs required')
    os.environ['TERN_AGENT_CAMPAIGN_JUDGE_CONFIG'] = str(root / 'judge-config.json')
    children = []
    for index, shard in enumerate(request['shards']):
        directory = snapshot / f'shard-{index}'
        P.snapshot(package, directory / 'saved')
        children.append(AgentCoordinator.resume_staged(directory,
            expected_job_sha256=shard['job_sha256'], expected_pending_sha256=shard['pending_sha256'],
            expected_package_id=request['package_id'], **options(root)))
    outcome = verify_shared(children, output / 'candidate')
    result = dict(completed=True, request_sha256=P.digest(request), source_package_id=request['package_id'],
                  campaign_id=config['campaign_id'], outcome=outcome)
    atomic(output / 'result.json', result)
    return result


if __name__ == '__main__':
    if len(sys.argv) != 6: raise SystemExit('root snapshot package request.json output required')
    verify(*sys.argv[1:])
