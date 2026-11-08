"""Small metadata/prefix staging only; never hash/copy a model or run Tern.

The source inventory inherits previously authenticated binding hashes. This is
an unbound resource diagnostic, not a producer receipt or training admission.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

BINDING = '4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6'
REPLAY = '6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921'
DOC = '447f296dddc7713a4b9382c94c5e4a801a96e5b922c3797e9563afe0914d9068'
SLOTS = ['tokens.npy','targets.npy','ledger.npy','initial_z.npy','sft_metadata.jsonl','sft_manifest.json','phase_metadata.jsonl','phase_manifest.json']


def sha(path):
    assert path.stat().st_size <= 2**20, 'only small metadata/prefix hashes here'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path, value):
    path.write_bytes(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())
    return sha(path)


def read_i64(path):
    data = path.read_bytes()
    assert len(data) < 4096 and data[:8] == b'\x93NUMPY\x01\x00'
    n = struct.unpack('<H', data[8:10])[0]
    h = ast.literal_eval(data[10:10+n].decode())
    assert h['descr'] == '<i8' and not h['fortran_order']
    return list(struct.unpack('<' + 'q'*((len(data)-10-n)//8), data[10+n:]))


def write_i64(path, values, shape):
    header = repr(dict(descr='<i8', fortran_order=False, shape=shape)).encode()
    header += b' ' * ((64-(10+len(header)+1)%64)%64) + b'\n'
    path.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<'+'q'*len(values),*values))


def stage(repo, out, n):
    assert n in (256,512) and not out.exists()
    source = repo/'build/stage1/local_native_prepared_v2/step_00224'
    binding_path = source/'native_binding.json'
    assert sha(binding_path) == BINDING and not (source/'latent').exists()
    binding = json.loads(binding_path.read_text())
    names = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    assert names == set(binding['files']) | {'native_binding.json','BOUND.sha256'}
    inventory = {name:dict(size=(source/name).stat().st_size, sha256=pin) for name,pin in binding['files'].items()}
    for name in ['native_binding.json','BOUND.sha256']:
        inventory[name] = dict(size=(source/name).stat().st_size, sha256=sha(source/name))
    cfg = read_i64(source/'cfg.npy')
    assert (cfg[0],cfg[1],cfg[2],cfg[11]) == (179334,768,12,246)
    for name in ['cfg.npy','E.ct.npy','E.tst.npy','grp.ct.npy','0.qkv.ct.npy']:
        assert sha(source/name) == inventory[name]['sha256']

    replay = repo/'build/stage1/assistant_replay_v1'
    assert sha(replay/'manifest.json') == REPLAY
    manifest = json.loads((replay/'manifest.json').read_text())
    with (replay/'accepted_documents.jsonl').open() as f:
        row_bytes = f.readline().encode(); row = json.loads(row_bytes)
    assert row['document_sha256'] == DOC and row['output_token_span'] == [0,1419]
    with (replay/'corpus/train.bin').open('rb') as f:
        doc = f.read(1419*4)
    with (replay/'corpus/train.mask.bin').open('rb') as f:
        mask = f.read(1419)
    ids = list(struct.unpack('<'+'I'*1419,doc))
    assert hashlib.sha256(doc).hexdigest() == DOC and ids[-1] == 0
    assert len(mask)==1419 and set(mask)<={0,1} and sum(mask)==row['supervised_tokens']
    assert 178363 not in ids and min(ids)>=0 and max(ids)<177147
    tokens = ids[:n]; targets = [ids[i+1] if mask[i+1] else -1 for i in range(n)]
    assert sum(t>=0 for t in targets)>0 and len(ids)>=n+1

    out.mkdir(parents=True)
    table_pin = canonical(out/'source_inventory.json',inventory)
    bucket = out/'ordinary_resource'; bucket.mkdir()
    write_i64(bucket/'tokens.npy',tokens,(n,))
    write_i64(bucket/'targets.npy',targets,(n,))
    (out/'source_document.u32le').write_bytes(doc)
    (out/'source_document.mask.u8').write_bytes(mask)
    witness = dict(kind='resource-only-ordinary-window',producer_admission=False,split='train',
        source_manifest_sha256=REPLAY,accepted_row_sha256=hashlib.sha256(row_bytes).hexdigest(),
        document_sha256=DOC,document_token_span=[0,1419],rendered_token_span=[0,n+1],
        target_origin_span=[1,n+1],N=n,supervised_targets=sum(t>=0 for t in targets),
        source_framing=manifest['framing'],mask_description=manifest['mask'],inserted_BOS=False,
        mask_shift='target[i]=source[i+1] iff stored_source_mask[i+1]',
        last_target_source_token=ids[n],last_target_source_mask=mask[n],
        whole_document_witness_sha256=sha(out/'source_document.u32le'),
        whole_document_mask_sha256=sha(out/'source_document.mask.u8'))
    # This deliberately is NOT the strict ordinary-producer manifest. The
    # metadata initializer accepts declarations; no mixed loader is invoked.
    canonical(bucket/'sft_manifest.json',witness)
    (bucket/'sft_metadata.jsonl').write_text(json.dumps(dict(resource_only=True,origin_targets=list(range(1,n+1))))+'\n')
    preimage='phase-mixed-bucket-v1\nclass:language_sft\nstate_encoding:implicit_zero\n'
    for name in SLOTS:
        p=bucket/name
        if not p.exists():preimage+=name+':absent\n';continue
        dtype='<i8' if name.endswith('.npy') else 'utf8'
        dims=json.dumps([n]) if name.endswith('.npy') else '-'
        preimage+=f'{name}:{dtype}:{dims}:{p.stat().st_size}:{sha(p)}\n'
    bucket_pin=hashlib.sha256(preimage.encode()).hexdigest()
    profile=dict(version=1,kind='exact-phase-mixed-data-profile',
        renderer_sha256=sha(repo/'ternary/tokens.py'),tokenizer_sha256=binding['files']['tokenizer.json'],
        package_sha256=BINDING,runtime_sha256=sha(repo/'build/stage1/local_native_v3_runtime/manifest.json'),
        operator_sha256=binding['operator_profile_sha256'],latent_think_id=178363)
    profile_pin=canonical(out/'profile.json',profile)
    logical=dict(version=3,kind='exact-phase-mixed-schedule',training_profile='integer-hybrid-joint-mixed-buckets-v1',
        gradient_counter_profile='phase_stride65_global_v1',dataset_canonical_sha256=sha(bucket/'sft_manifest.json'),
        buckets=[dict(id=f'resource-only-N{n}',**{'class':'language_sft'},state_encoding='implicit_zero',N=n,K=0,S=1,pin=bucket_pin)],order=[0])
    logical_pin=canonical(out/'logical.json',logical)
    mapping_pin=canonical(out/'mapping.json',dict(version=1,kind='exact-phase-physical-mapping',logical_schedule_sha256=logical_pin,buckets=[dict(id=f'resource-only-N{n}',path='ordinary_resource')]))
    request=dict(version=1,kind='native-fresh-latent-init-request',training_profile=logical['training_profile'],
        source_inventory_sha256=table_pin,source_cfg_sha256=inventory['cfg.npy']['sha256'],logical_schedule_sha256=logical_pin,
        mapping_sha256=mapping_pin,data_profile_sha256=profile_pin,base_seed=20261108,latent_seed=0,layer=6,kmax=2,
        row_scale_q32=1<<24,norm_gain_q16=1<<16,fraction_bits=5,lr=67109,next_schedule_position=0,bucket_cursors=[0])
    request_pin=canonical(out/'request.json',request)
    initializer=repo/'.claude/worktrees/codex-stage1-fresh-latent-init/build/latent_fresh_init_native'
    assert sha(initializer)=='c259d001aaca9fb9108858c14eeee06b55a3efb77f77885678be1f75ec47ed9f'
    plan=dict(kind='unbound-resource-only-k0-plan',base=str(source),N=n,source_binding_raw_sha256=BINDING,
        source_inventory_sha256=table_pin,source_inventory_basis='inherited previously verified binding hashes plus stat sizes; no model rehash',
        request_sha256=request_pin,profile=profile,witness=witness,
        observed_clocks={name:read_i64(source/name) for name in ['E.ct.npy','E.tst.npy','grp.ct.npy','0.qkv.ct.npy']},
        initializer_command=[str(initializer),'fresh-latent-init-experimental',str(source),str(out/'request.json'),str(out/'logical.json'),str(out/'mapping.json'),str(out/'profile.json'),str(out/'source_inventory.json'),str(out/'delta'),table_pin,'enable_fresh_init=1'],
        compiler_command=['uv','run','python','-m','tern.compiler','tests/latent_fresh_k0_resource.tern','-o','build/latent_fresh_k0_resource'],
        gpu_command=['build/latent_fresh_k0_resource','fresh-k0-resource',str(source),str(out/'delta'),str(bucket/'tokens.npy'),str(bucket/'targets.npy'),str(out/'gpu_result'),table_pin,'etrit=1','attn=recompute','attn_chunk=128','layer_recompute=1'],
        no_new_binding=True,no_base_checkpoint_writes=True,ordinary_producer_admission=False)
    canonical(out/'plan.json',plan)
    print(json.dumps(dict(out=str(out),N=n,source_files=len(inventory),inventory_pin=table_pin,request_pin=request_pin,plan_pin=sha(out/'plan.json'),supervised_targets=witness['supervised_targets'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--N',type=int,choices=[256,512],default=256)
    a=p.parse_args();stage(a.repo_root.resolve(),a.out.resolve(),a.N)
