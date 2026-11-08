"""Offline explicit canonical-FS replacement plans for a unified native bundle.

A plan is reviewable data, not an applied checkpoint mutation or a declaration
that the combined model/Session has passed its still-required proofs.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from grow import core as G

from . import tools as TL
from .native import file_sha256
from .skill_abi import schema_sha256


def canonical_fs_plan(step,profile,proof,catalog,*,base_artifacts=None):
    step,profile,proof,catalog=map(Path,(step,profile,proof,catalog))
    metadata=json.loads((step/'tools.json').read_text())
    cfgfile=G.run_file(str(step),'cfg.npy')
    if cfgfile is None:
        raise ValueError('unified source model config unavailable')
    model_cfg=np.load(cfgfile)
    if len(model_cfg)<3 or model_cfg[:3].tolist()!=[metadata['V'],768,12]:
        raise ValueError('Stage1 source must be the actual D768/L12 vocabulary config')
    binding=json.loads((profile/'manifest.json').read_text())
    evidence=json.loads(proof.read_text())
    registry=json.loads(catalog.read_text())
    identity={key:value for key,value in registry.items() if key!='sha256'}
    registry_hash=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if registry.get('sha256')!=registry_hash:
        raise ValueError('registry catalogue hash differs')
    rows=[(index,row) for index,row in enumerate(metadata['tools']) if row['kind']=='fs']
    if len(rows)!=1:
        raise ValueError('unified profile must have exactly one FS component')
    component,old=rows[0]
    expected_cap=registry['capability_ids']['fs']
    if registry['operations']['fs']!={'write':0,'read':1,'list':2,'delete':3}:
        raise ValueError('FS registry operation mapping differs')
    if (binding.get('kind')!='canonical-fs64' or binding['vocabulary']!=metadata['V'] or
        binding['token_lo']!=old['lo'] or binding['token_count']!=old['S'] or old['S']!=139 or
        binding['capability_id']!=expected_cap or binding['component_id']!=component):
        raise ValueError('canonical FS binding differs from unchanged unified token/component layout')
    if binding['interface_sha256']!=schema_sha256():
        raise ValueError('canonical FS ABI differs')
    for name,expected in binding['graphs'].items():
        if file_sha256(profile/(name+'.npy'))!=expected:
            raise ValueError('canonical FS graph hash differs: '+name)
    for name,key in (('config.npy','config_sha256'),('codec/manifest.json','codec_manifest_sha256')):
        if file_sha256(profile/name)!=binding[key]:
            raise ValueError('canonical FS side manifest/config hash differs')
    codec=json.loads((profile/'codec/manifest.json').read_text())
    for name,expected in codec['tables'].items():
        if file_sha256(profile/'codec'/name)!=expected:
            raise ValueError('canonical byte table hash differs')
    if codec['tokenizer_sha256']!=binding['tokenizer_sha256']:
        raise ValueError('canonical FS tokenizer binding differs')
    profile_hash=file_sha256(profile/'manifest.json')
    if evidence.get('status')!='passed' or evidence.get('profile_sha256')!=profile_hash or evidence.get('model_present') is not False or evidence.get('vocabulary')!=metadata['V'] or evidence.get('backend')!='native Tern/Metal; no model':
        raise ValueError('isolated FS native proof is missing or differs')
    if len(evidence['episodes'])!=3 or any(row.get('all21_columns_exact') is not True for row in evidence['episodes']):
        raise ValueError('isolated FS native state proof incomplete')
    cfg=np.load(profile/'config.npy')
    fs=np.load(profile/'fs.npy',mmap_mode='r')
    if len(cfg)!=8 or cfg[7]!=metadata['V'] or fs[17]!=2 or fs[19]!=cfg[2]+3:
        raise ValueError('canonical FS runtime maps differ')
    new={**copy.deepcopy(old),'path_slots':64,'field_codec':TL.FS_CANONICAL_BYTES}
    proposed=copy.deepcopy(metadata)
    proposed['tools'][component]=new
    proposed['native_runtime']=dict(version=2,required='skill-session-v2',interface_sha256=schema_sha256(),
                                    registry_sha256=registry_hash,canonical_fs_profile_sha256=profile_hash,
                                    tokenizer_sha256=binding['tokenizer_sha256'])
    base=None
    if base_artifacts is not None:
        path=Path(base_artifacts)/'manifest.json'
        raw=json.loads(path.read_text())
        if raw['vocabulary']!=metadata['V']:
            raise ValueError('base native artifacts vocabulary differs')
        base=dict(directory=str(Path(base_artifacts).resolve()),manifest_sha256=file_sha256(path))
    return dict(version=2,kind='explicit-canonical-fs-override-plan',
                source_checkpoint=str(step.resolve()),source_tools_sha256=file_sha256(step/'tools.json'),
                model_config_sha256=file_sha256(cfgfile),model=dict(D=768,layers=12),
                source_profile=str(profile.resolve()),source_profile_sha256=profile_hash,
                isolated_native_proof_sha256=file_sha256(proof),registry_sha256=registry_hash,
                vocabulary=metadata['V'],token_ids_unchanged=True,model_weights_modified=False,
                old_fs=old,new_fs=new,component_index=component,proposed_tools_metadata=proposed,
                base_artifacts=base,composition_core_output_cells=int(cfg[2])+2,
                fs_component_output_cells=int(cfg[2])+3,d_copy_output=int(cfg[2])+2,
                native_pipeline_proven=True,combined_session_proven=False,full_model_proven=False,
                apply_scope='explicitly reprepare only FS source/profile and Session maps; preserve other approved configs',
                legacy_policy='Toolset.load and FsTool.spec reject canonical execution without the ABI2 byte pipeline',
                required_before_promotion=['Session2 routing/source/call-budget proof','full D768/L12 GPU caller proof',
                                           'sealed heldout evaluation/data manifests','language-retention guard'])
