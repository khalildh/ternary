"""Offline artifact/header accounting; never executes a model or compiled circuit.

Reports persistent tensor payloads, not allocator residency or physical peaks.
The Session2 enumeration follows native constructor aliases exactly. Disabled
components are still loaded and counted. Duplicate loads count separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def account(base,package,outer):
    from tern.intref_hybrid import Cfg,mat_names,gain_names
    base,package,outer=map(Path,(base,package,outer))
    session=package/'session';binding=package/'binding_v2';calls=package/'calls'
    engines=[]
    def array(path):return np.load(path,mmap_mode='r',allow_pickle=False)
    def engine(path,scope):
        a=array(path)
        assert a.dtype==np.int64 and a.ndim==1
        # skill_runtime.Engine: a shared, x/cache/output/pages/clock private.
        private=8*(int(a[1])+max(int(a[20]),1)+int(a[19])+int(a[3])+2)
        row=dict(path=str(path.relative_to(package)),scope=scope,sha256=digest(path),
                 file_bytes=path.stat().st_size,immutable_tensor_bytes=a.nbytes,
                 private_tensor_bytes=private,inputs=int(a[17]),outputs=int(a[19]),
                 history_capacity=int(a[8]))
        engines.append(row)
        return row
    cfg=array(session/'config.npy');V,components,caps,fs_index=map(int,cfg[[1,3,4,5]])
    names=(session/'component_files.txt').read_text().strip().splitlines()
    fronts=(session/'controller_files.txt').read_text().strip().splitlines()
    assert len(names)==components and len(fronts)==caps
    fs=session/'canonical_fs'
    fs_cfg=array(fs/'config.npy');fs_cap=int(fs_cfg[3])
    fs_engine=engine(fs/'fs.npy','session')
    for name in ['frontend','span','utf8','reset']:engine(fs/(name+'.npy'),'session')
    for i,name in enumerate(names):
        if i!=fs_index:engine(session/name,'session')
    for cap,name in enumerate(fronts):
        if cap!=fs_cap:engine(session/name,'session')
    composition=engine(session/'composition.npy','session')
    route=engine(session/'router/route.npy','session')
    engine(session/'commit.npy','session');engine(session/'common_span.npy','session')
    bind=engine(binding/'bind.npy','binding');engine(binding/'adapter.npy','binding')
    ledger=engine(calls/'ledger.npy','calls');callbind=engine(calls/'binding.npy','calls')
    engine(calls/'grant.npy','calls')
    # Scalar-list metadata/object overhead deliberately excluded; native peaks
    # include these. Empty frontend events and codec tables are immutable/shared.
    immutable_aux=8*(4+components+12*caps)
    codec=[]
    for name in ['token_piece_offsets','token_piece_bytes','byte_token_ids']:
        path=fs/'codec'/(name+'.npy');a=array(path)
        codec.append(dict(path=str(path.relative_to(package)),file_bytes=path.stat().st_size,
                          loaded_int64_bytes=a.size*8,sha256=digest(path)))
        immutable_aux+=a.size*8
    # Frontend input/tool/enabled/event/active; FS common view adds only span_input.
    private_session_aux=8*(caps*(11+2+1+12+1)+(15+7+2+1+2+1+fs_engine['outputs'])+15+
        route['inputs']+21+composition['inputs']+(V+2+components)+12+components+3+
        components*3+caps*4)
    private_binding_aux=8*(bind['outputs']+7+19+4+4+2*caps+(V+2+components)+12+2)
    private_calls_aux=8*(callbind['inputs']+ledger['inputs']+3+2*caps+4)
    private_by_scope={scope:sum(e['private_tensor_bytes'] for e in engines if e['scope']==scope)
                      for scope in ['session','binding','calls']}
    private_by_scope['session']+=private_session_aux
    private_by_scope['binding']+=private_binding_aux
    private_by_scope['calls']+=private_calls_aux
    # Source checkpoint arrays are int16 masters; inference loaders stream W8.
    cfg_path=base/'cfg.npy'
    if not cfg_path.exists():cfg_path=base.parent/'cfg.npy'
    model=Cfg(*map(int,array(cfg_path)))
    matrices=[]
    for name,rows,cols in mat_names(model):
        w=array(base/(name+'.npy'));sc=array(base/(name+'.e.npy'))
        matrices.append(dict(name=name,parameters=w.size,checkpoint_payload=w.nbytes+sc.nbytes,
                             loaded_w8_and_scale_bytes=w.size+sc.nbytes))
    gains=sum(array(base/(name+'.npy')).nbytes for name in gain_names(model))
    outer_paths=[outer/(name+'.npy') for name in ['embedding','enc','wq','wk','down','up','residual','dec','head']]
    outer_bytes=sum(array(p).nbytes for p in outer_paths)
    trunk=matrices[1:1+4*model.NL]
    # Current architecture has exactly E plus four matrices per trunk layer.
    assert len(trunk)==4*model.NL
    dummy_bytes=729*model.D+729*8
    width=int(array(outer/'embedding.npy').shape[1])
    # dn_new packs K/V into four-bit entries for KVQ<=7 and DH divisible by8.
    packed_kv=model.KVQ<=7 and model.DH%8==0
    kv_per_position=model.NL*(2*model.D//(2 if packed_kv else 1)+8*model.H)
    loaded_unique={e['sha256']:e['file_bytes'] for e in engines}
    pinned_files={}
    for folder in [session,binding,calls]:
        path=folder/'manifest.json';manifest=json.loads(path.read_text())
        pinned_files[str(path.relative_to(package))]=dict(bytes=path.stat().st_size,sha256=digest(path))
        for name,sha in manifest['artifacts'].items():
            path=folder/name
            pinned_files[str(path.relative_to(package))]=dict(bytes=path.stat().st_size,sha256=sha)
    unique_pinned={entry['sha256']:entry['bytes'] for entry in pinned_files.values()}
    result=dict(format='tryte-workflow-accounting-v1',base=str(base),package=str(package),outer=str(outer),
        source_pins={name:digest(ROOT/'examples'/name) for name in ['skill_runtime.tern','skill_session_v2.tern',
            'skill_fs_bytes.tern','skill_fs_frontend.tern','skill_bind_session.tern','skill_calls.tern',
            'hybrid_int_decode.tern','tryte_hnet_cached.tern']},
        circuit_engine_loads=engines,codec_tables=codec,
        circuit_loaded_immutable_tensor_bytes=sum(e['immutable_tensor_bytes'] for e in engines)+immutable_aux,
        circuit_serialized_int64_cells_including_indices_and_constants=sum(e['immutable_tensor_bytes']//8 for e in engines),
        circuit_engine_file_bytes_with_repeated_loads=sum(e['file_bytes'] for e in engines),
        circuit_unique_engine_file_bytes=sum(loaded_unique.values()),
        pinned_package_files=pinned_files,
        pinned_package_file_bytes=sum(entry['bytes'] for entry in pinned_files.values()),
        pinned_package_content_deduplicated_bytes=sum(unique_pinned.values()),
        circuit_private_payload_per_context=private_by_scope,
        circuit_private_payload_per_additional_actor=private_by_scope['session']+private_by_scope['binding'],
        circuit_private_payload_per_independent_case=sum(private_by_scope.values()),
        model=dict(matrices=matrices,gain_payload_bytes=gains,outer_float32_bytes=outer_bytes,
            base_parameters=sum(m['parameters'] for m in matrices)+gains//8,
            hnet_parameters=sum(m['parameters'] for m in trunk)+gains//8+outer_bytes//4,
            base_checkpoint_parameter_payload=sum(m['checkpoint_payload'] for m in matrices)+gains,
            hnet_checkpoint_parameter_payload=sum(m['checkpoint_payload'] for m in trunk)+gains+outer_bytes,
            base_loaded_w8_scales_gains=sum(m['loaded_w8_and_scale_bytes'] for m in matrices)+gains,
            hnet_loaded_w8_scales_gains_outer=sum(m['loaded_w8_and_scale_bytes'] for m in trunk)+gains+outer_bytes,
            hnet_unused_dummy_embedding_and_scale_bytes=dummy_bytes,
            kv_four_bit_entries=packed_kv,kv_payload_bytes_per_reserved_position_per_actor=kv_per_position,
            hnet_outer_recurrent_state_bytes_per_actor=4*(4*width+729)),
        scope_notes=[
            'Tensor payload subtotals are not process RSS, Metal allocation, or physical memory peaks.',
            'KV includes K,V and their int32 per-head scales; decoder/prefill scratch and rope tables are excluded from this subtotal.',
            'GPU matrix-vector execution retains additional word-packed copies; packing four int8 entries per word does not compress weights. Auto-packed ternary E is separate.',
            'The base template and active case both reserve private contexts/caches. Collectable old contexts and allocator heap windows can persist beyond a case.',
            'Calls is shared by actors in one conversation, but separate for independent heldout cases.',
            'All components and repeated null/frontend/binder loads are included even when disabled; explicit constructor aliases are counted only once.',
            'Original model/trunk storage excludes optimizer, dataset, executable, and historical checkpoints; source compiled graph scalars include indices/constants and are not learned parameters.',
            'Measured serving RSS/OS footprint and mapped-resource evidence must accompany these structural subtotals.'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base');p.add_argument('package');p.add_argument('outer');p.add_argument('output')
    a=p.parse_args();r=account(a.base,a.package,a.outer)
    Path(a.output).write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ['circuit_engine_loads','codec_tables','source_pins']},indent=2))
