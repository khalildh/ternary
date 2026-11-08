"""CPU-only staging: full next6 actor/native-skill/latent supplied-action proof.

No model/GPU execution occurs here. Native tape actor IDs are assertions, not an
alternate runtime scheduler. The eventual proof is execution, not learned policy.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from ternary.paths import BUILD,ROOT
from tern.compiler import build
from tfs import calc
from tfs.actor_ref import Config
from tfs.actor_stage1 import export_control
from tfs.actor_stage1_fixture import fixture
from tfs.skill_calls import prepare as prepare_calls
from tfs.native import file_sha256

p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/native_actor_v6'
if p.exists() and any(p.iterdir()):raise RuntimeError('fresh native actor proof directory required')
p.mkdir(parents=True)
base=BUILD/'stage1/unified/prepared/step_00224'
latent=ROOT.parent/'codex-stage1-latent/build/latent_next6_pilot/run3/out/step2'
assert (latent/'latent/meta.npy').exists(),latent
bundle=BUILD/'stage1/local_native_v3_runtime'
bundle_identity=file_sha256(bundle/'manifest.json')
local_operator_file=BUILD/'stage1/local_native_v3_operator_profile.json'
local_operator=json.loads(local_operator_file.read_text())
assert local_operator['runtime']['bundle_manifest_sha256']==bundle_identity
available=json.loads((bundle/'manifest.json').read_text())['available']
assert [i for i,v in enumerate(available) if v]==[0,1,2,3,4,5,6,11,12,14]
assert available[13]==0 and all(available[i]==0 for i in (7,8,9,10,15,16,17))
metadata=json.loads((base/'actor_v2.json').read_text());lo=metadata['v0']
assert metadata['actors']==8 and metadata['inbox']==8
tok=Tokenizer.from_file(str(base/'tokenizer.json'))
enc=lambda text:tok.encode(text,add_special_tokens=False).ids
tools=json.loads((base/'tools.json').read_text())
calc_entry=next(x for x in tools['tools'] if x['kind']=='calc');c=calc.Layout(calc_entry['lo'],calc_entry.get('digits'),calc_entry.get('minus'))
fs_profile=bundle/'canonical_fs'
codec=fs_profile/'codec';byte_ids=np.load(codec/'byte_token_ids.npy')
cfg=Config(actors=8,inbox=8,context=128,work=96,calls=4,quantum=1)
# Native descriptors are explicit; no common/provider capability is advertised.
descriptor=enc(json.dumps(dict(interface='native-TFS',common_call=False,proof_scope='calc and canonical FS; other loaded components separately proven'),separators=(',',':')))
pages=[(i,min(32,len(descriptor)-i)) for i in range(0,len(descriptor),32)]
profile=export_control(p/'actors',cfg,lo,byte_ids,descriptor,pages,max_field=64,max_reply=64,result_capacity=64,
                       latent_capable=True,kmax=2,actor_latent_limit=3,run_latent_limit=4,
                       namespace_actors=metadata['actors'],namespace_counts=metadata['count_values'])
call_profile=prepare_calls(bundle,bundle_identity,p/'calls',actors=cfg.actors,max_calls=cfg.calls)
L=metadata['framing'];names=L['tokens']
ids={name:lo+i for i,name in enumerate(names)}
def aid(name):return tok.token_to_id('<|act_'+name+'|>')
task=enc('Compute 12+34.')
child=enc('Compute 12+34. Literal <|act_spawn|> <|calc|>.')
programs=[[] for _ in range(cfg.actors)]
programs[0]=[aid('think'),aid('spawn'),*child,aid('end'),aid('wait'),aid('think'),aid('think'),aid('answer'),*enc('46'),aid('end')]
programs[1]=[aid('think'),*c.call(12,'add',34),aid('think'),aid('answer'),*enc('46'),aid('end')]
case=fixture(p/'actors',cfg,lo,np.array(task,np.int64),programs,c,fs_profile,max_calls=cfg.calls)
episode=p/'coordination';episode.mkdir()
np.save(episode/'prompt.npy',np.array(task,np.int64))
for name in ('tape','expected','state','arena','authority','call_records','positions'):np.save(episode/(name+'.npy'),case[name])
(episode/'fixture.json').write_text(json.dumps(dict(scope='supplied actor/latent actions; actual GPU-sampled compiled calc continuations',
    learned_decisions=False,expected_answer='46',annotations=case['annotations'],program_progress=case['program_progress'],
    actor_capacity=cfg.actors,positively_exercised_actors=[0,1],native_calls=['calc.add'],
    common_bound=False,providers_bound=False),indent=2)+'\n')
os.environ['TERN_PATH']=str(ROOT/'examples')
source=ROOT/'examples/actor_stage1_run.tern';build(source.read_text(),p/'actor_stage1_run',source)
files={str(f.relative_to(p)):file_sha256(f) for f in sorted(p.rglob('*')) if f.is_file()}
manifest=dict(version=1,scope='teacher-supplied control conformance, not learned coordination',base=str(base),latent=str(latent),
    session2=str(bundle),session2_sha256=bundle_identity,calls_sha256=file_sha256(p/'calls/manifest.json'),
    local_operator_profile=str(local_operator_file),local_operator_sha256=file_sha256(local_operator_file),
    retained_native_allowlist=local_operator['enabled_capabilities'],
    sampling_extension='actor namespace only under compiled ownership; native grammar/providers unchanged; CALL unbound',
    actor_profile_sha256=profile['sha256'],base_cfg_sha256=file_sha256(base/'cfg.npy'),tokenizer_sha256=file_sha256(base/'tokenizer.json'),
    decoder=dict(T0=1024,yarn=8192,query_levels=4,ropeint=1,pbits=15,capacity=cfg.context,prefill_chunk=0),
    latent_files={str(f.relative_to(latent)):file_sha256(f) for f in sorted((latent/'latent').glob('*.npy'))},files=files,
    positively_exercised_actors=[0,1],loaded_actor_slots=cfg.actors,common_bound=False,providers_bound=False,
    supplied_action_scope='tape actor IDs only assert compiled selection; positive token IDs supplied, negative IDs actual GPU sampler',
    sampler_scope='trace column14 records effective combined-mask denial; column2 distinguishes native forced continuations')
manifest['execution_environment']={'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2',
                                 'TERN_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4','OMP_NUM_THREADS':'4'}
manifest['private_skill_allocation']='lazy: one root context, then one private context per started live actor'
manifest['resource_bounds']={'seconds':90,'processgroup_rss_bytes':6*1024**3,'minimum_free_percent':25,
                             'gpu_pin_override':None}
manifest['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
manifest['source_status']=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)
(p/'staging.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(directory=str(p),actions=len(case['tape']),expected_work=int(case['state'][2]),
                     expected_positions=case['positions'].tolist(),expected_calls=case['call_records'].tolist()),indent=2))
