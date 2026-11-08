"""Pinned bounded native-opcode candidate; no actor/common/provider promotion."""
import json
from pathlib import Path

import numpy as np

from .native import file_sha256
from .skill_abi import schema_sha256
from .skill_manifest import DECLARATIONS,digest

CAPABILITIES=('fs','calc','json','spell','big','sort','vm.execute','echo','sha','dictionary.lookup')
RETENTION='45f70dbfad89eade1d743995bf44790d57b32c7bb729fde453ce79a83ec29476'
ASSISTANT_VALIDATION='c1e71dcb07dd7e1355ed7c3e30a15def3f56be8b23d03c83fed5b39fbf672fd8'
ASSISTANT_REPLAY='6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921'


def build(step,bundle,calls,catalog_file):
    """Read sealed small metadata; callers verify the asset bundles separately."""
    step,bundle,calls,catalog_file=map(Path,(step,bundle,calls,catalog_file))
    metadata=json.loads((step/'tools.json').read_text())
    runtime=json.loads((bundle/'manifest.json').read_text())
    ledger=json.loads((calls/'manifest.json').read_text())
    catalog=json.loads(catalog_file.read_text())
    cfg=np.load(step/'cfg.npy')
    if cfg[:3].tolist()!=[metadata['V'],768,12]:
        raise ValueError('local profile requires the pinned full-model shape')
    if digest({key:value for key,value in catalog.items() if key!='sha256'})!=catalog['sha256'] or runtime['registry_sha256']!=catalog['sha256']:
        raise ValueError('local profile registry identity differs')
    kinds=[row['kind'] for row in metadata['tools']]
    if kinds!=runtime['components'] or file_sha256(step/'tools.json')!=runtime['source_tools_sha256']:
        raise ValueError('local profile source component schema differs')
    if any(not set(DECLARATIONS[name]['components'])<=set(kinds) for name in CAPABILITIES):
        raise ValueError('local profile enabled capability lacks its compiled component')
    if file_sha256(bundle/'manifest.json')!=ledger['session2_manifest_sha256']:
        raise ValueError('local profile call/runtime binding differs')
    if not runtime.get('unbound_control_namespaces_masked'):
        raise ValueError('local profile must mask actor/common/THINK/unbound namespaces')
    enabled=[name for name,flag in zip(catalog['capability_order'],runtime['available']) if flag]
    if set(enabled)!=set(CAPABILITIES) or ledger['enabled']!=runtime['available'] or ledger['max_calls']!=4:
        raise ValueError('local candidate availability/budget differs')
    fs=json.loads((bundle/'canonical_fs/manifest.json').read_text())
    if fs['capacity']!=1024 or fs['payload_bytes']!=512:
        raise ValueError('local profile requires the pinned FS history/payload bounds')
    spell=next(row for row in metadata['tools'] if row['kind']=='spell')
    dictionary=next(row for row in metadata['tools'] if row['kind']=='dictionary')
    bodies={digest(value) for _,value in dictionary['entries']}
    profile=dict(version=1,kind='bounded-native-opcode-candidate',profile='local-native-v3',
        advertisement='unpromoted candidate; per-operation runtime/policy evidence is recorded separately',
        vocabulary=metadata['V'],base_vocabulary=metadata['v0'],token_ids_unchanged=True,
        model=dict(D=768,layers=12),model_config_sha256=file_sha256(step/'cfg.npy'),
        interface_sha256=schema_sha256(),registry_sha256=catalog['sha256'],tokenizer_sha256=fs['tokenizer_sha256'],
        runtime=dict(required='skill-session-v2',bundle_manifest_sha256=file_sha256(bundle/'manifest.json'),
                     call_manifest_sha256=file_sha256(calls/'manifest.json'),call_budget=4,
                     private_tool_history=fs['capacity'],actor_executor=False,latent_executor=False,
                     common_adapter=False,live_io=False,bos='one explicit MODEL BOS before opaque prompt replay'),
        component_order=runtime['components'],enabled_capabilities=enabled,
        capability_ids={name:catalog['capability_ids'][name] for name in CAPABILITIES},
        native_operations={name:DECLARATIONS[name]['operations'] for name in CAPABILITIES},
        blocked_token_ranges=runtime['additional_restricted_namespaces'],
        bounds={
          'fs':dict(codec='utf8-bytes-v2',normalization='none',path_bytes=[1,64],payload_bytes=[0,fs['payload_bytes']],
                    lifetime_file_slots=32,history=fs['capacity'],reset_reserve=3,physical_disk=False,
                    raw_END='delimiter; its literal text uses ordinary byte-token IDs',
                    curriculum_path_bytes=[1,32],curriculum_payload_bytes=[0,128]),
          'calc':dict(nonnegative_operand_digits=[1,8],operations=['add','sub','mul','div'],
                      division='exact integer division; zero/inexact returns native ERR'),
          'sort':dict(items=[1,32],integer_range=[0,999],kth='one-based kth largest',count='count occurrences of argument value'),
          'spell':dict(input_tokens=[1,spell['M']],letters_per_piece=[1,spell['K']],alphabet='ASCII letters, source table case-folding',
                       at='one-based; at most two decimal digits and no greater than word length',curriculum_own_letter_tokens=[1,8]),
          'big':dict(input='canonical nonnegative decimal',add_sub_cmp_operand_digits=[1,12],mul_operand_digits=[1,6],
                     div_numerator_digits=[1,12],div_divisor_digits=[1,6],division='nonzero divisor; quotient and remainder'),
          'vm.execute':dict(backend='legacy native opcode VM; wider source VM is a separate disabled capability',
                            instructions=[1,16],registers=4,integer_absolute_max=999999,
                            positive_trace_limit=900,history=fs['capacity'],
                            variants=['sum','fact','fib','gcd'],arbitrary_source_parser=False,
                            exhaustion='compiled context error106; exhausted tool context must be retired'),
          'sha':dict(algorithm='SHA-256',message_bytes=[0,55],padding_blocks=1,
                     output='32 dedicated native digest-byte IDs',multi_block_profile=False,
                     reason='one complete serial trace fits the pinned1024-position private history'),
          'json':dict(interface='native BEGIN/END mask-only region, not common CALL JSON',depth=4,
                      invalid_targets='never supervise a token rejected by the active compiled grammar'),
          'echo':dict(operation='copy latest declared completed native result span',
                      sources=['fs.read','calc','sort','spell','big','vm.execute','sha'],
                      dictionary_or_json_span=False,logical_call='model RES opener; observed boundaries/results are not calls'),
          'dictionary.lookup':dict(interface='native exact token-key identity; not the FS byte codec',key_tokens=[1,8],
                                   aliases=len(dictionary['entries']),canonical_bodies=len(bodies),
                                   arbitrary_utf8_common_alias_adapter=False,missing='native NONE')},
        unsupported=['actors','common JSON CALL/RET adapters','latent THINK/reason_more','find/page search',
                     'web.fetch','dns.resolve','ask','msg','wire.execute','text.upper','text.length',
                     'physical filesystem mounts','live I/O','strict HTTP/HTTPS','provider RPC',
                     'filesystem eviction/paging','multi-block SHA under this context profile'],
        data=dict(dtype='uint32',framing='ternary.tokens.build_prompt/chat-v1',
                  supervised='assistant native invocation/opcode/argument tokens and independently grounded answer/END',
                  masked='user/system/role/EOT and every runtime-forced token',
                  unbound_model_targets='forbidden; adversarial supplied control tapes are evaluation-only',
                  actors_included=False,assistant_replay_manifest_sha256=ASSISTANT_REPLAY,
                  evaluation_manifests={'retention_v3':RETENTION,'assistant_validation_v1':ASSISTANT_VALIDATION},
                  evaluation_documents_training_forbidden=245,
                  split_axes=['DAG topology for composed tasks','disjoint arguments for primitives','canonical dictionary body/alias groups']),
        retention=dict(suite_sha256=RETENTION,starting_candidate_ce=3.2322054717,original_prepared_ce=3.1587721379,
                       candidate_delta=.03,original_delta=.08,absolute_ce_ceiling=3.2387721379,
                       qualitative='same sealed chat-v1 generations and assistant-only validation; CE alone is insufficient'),
        provenance=dict(parent_tools_sha256=file_sha256(step/'tools.json'),
                        canonical_fs_profile_sha256=file_sha256(bundle/'canonical_fs/manifest.json'),
                        parent_preparation='preserve every learned/optimizer array in a separately pinned fresh package; no weight blending'),
        promotion_requires=['fresh package binding','positive/failure native operation coverage','independent held-out policy evaluation',
                            'language/assistant retention guards','no unsupported namespace emission'])
    profile['profile_sha256']=digest(profile)
    return profile


def write(step,bundle,calls,catalog_file,out):
    profile=build(step,bundle,calls,catalog_file)
    Path(out).write_text(json.dumps(profile,indent=2)+'\n')
    return profile


