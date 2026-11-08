"""Extract a small raw-source witness from an externally pinned prior preflight.

Reads metadata only. This does not rehash the source checkpoint, authenticate a
new training run or qualify a current package. The eventual local observer must
verify actual source bytes and effective RUN metadata against this witness.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crowd import agent_package as P
from scripts.local_native_archive import pinned_json
from tfs import native_training_archive as A


def extract(ready_path,expected_ready_raw_sha256,expected_source_inventory_sha256,
            expected_initial_binding_sha256,out):
    ready_path,out=Path(ready_path),Path(out)
    P._require(not out.exists() and not out.is_symlink(),'fresh source-witness output required')
    ready=pinned_json(ready_path,expected_ready_raw_sha256)
    P._require(ready['format']=='tern-local-native-archive-ready-v1' and
        set(ready['files'])=={'candidate-inventory.json','plan.json','observation.json'} and
        ready['current_archive_written'] is False and ready['full_model_execution'] is False,
        'unsupported prior read-only preflight evidence')
    values={n:pinned_json(ready_path.parent/n,pin) for n,pin in ready['files'].items()}
    inventory=values['candidate-inventory.json'];plan=values['plan.json'];obs=values['observation.json']
    P._require(P.digest(inventory)==ready['candidate_inventory_sha256']==
        plan['candidate_inventory_sha256']==expected_source_inventory_sha256,
        'source snapshot differs from independently trusted inventory identity')
    P._require(plan['plan_sha256']==ready['plan_sha256']==P.digest({k:v for k,v in plan.items() if k!='plan_sha256'}) and
        P.digest(obs)==ready['observation_sha256'] and
        plan['initial_binding_sha256']==expected_initial_binding_sha256,
        'prior preflight lineage differs from trusted source')
    A._observation(obs,plan,'native-local-run-observed')
    value=dict(format='tern-native-raw-source-state-witness-v1',
        source_parent=dict(kind='raw-native-checkpoint-inventory',sha256=expected_source_inventory_sha256),
        initial_binding_sha256=expected_initial_binding_sha256,checkpoint_files=inventory,
        effective_fixed_run_files=plan['expected_run_files'],
        base_rule_counters=plan['current_base_rule_counters'],embedding_u_steps=plan['current_embedding_u_steps'],
        embedding_settings=plan['current_embedding_settings'],
        prior_preflight=dict(ready_raw_sha256=expected_ready_raw_sha256,plan_sha256=ready['plan_sha256'],
            observation_sha256=ready['observation_sha256'],verifier_module_pins=ready['modules']),
        source_rehashed_now=False,new_training_execution_authenticated=False,
        current_package_qualified=False,independent_numerical_replay_verified=False,data_rng_resume_verified=False)
    A._write(out,value)
    return dict(path=str(out.resolve()),raw_sha256=P.J.file_sha(out),
        source_parent=value['source_parent'],source_rehashed_now=False,current_package_qualified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('ready','expected_ready_raw_sha256','expected_source_inventory_sha256',
                 'expected_initial_binding_sha256','out'):parser.add_argument(name)
    a=parser.parse_args()
    import json
    print(json.dumps(extract(a.ready,a.expected_ready_raw_sha256,a.expected_source_inventory_sha256,
        a.expected_initial_binding_sha256,a.out)),flush=True)
