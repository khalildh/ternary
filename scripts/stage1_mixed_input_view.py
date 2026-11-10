"""Explicit UNBOUND local STEP/RUN input construction; leased CPU work only.

Never chmod, truncate, rename or write an original source member. Hardlinks are
read-only by contract: consumer output must be a separate fresh directory.
No archive/binding/serving authority or learned latent donor is imported.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

FIXED=['cfg.npy','groups.npy','tokenizer.json','qlevels.npy','ropeint.npy','rope.npy',
       'rope_glob.npy','window.npy','rot.npy','codegate.npy','padding.npy','etrit.txt','ttrit.txt']
LATENT=['meta.npy','lat.npy','lat.e.npy','lat.g.npy','trit.acc.npy','trit.meta.npy','train.meta.npy','latent.json']
FORBIDDEN=['BOUND.sha256','native_binding.json','bucket.meta.npy','policy.meta.npy','latent']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(1<<20):h.update(chunk)
    return h.hexdigest()


def canonical(p,value):
    p.write_bytes(json.dumps(value,sort_keys=True,separators=(',',':')).encode());return sha(p)


def validate_delta(delta,receipt):
    """Exactly the frozen23 outputs plus receipt; no aliases or undeclared bytes."""
    entries=receipt['output_inventory'];assert len(entries)==23,'fresh delta requires exactly23 outputs'
    declared=[];preimage='fresh-latent-delta-v1\n'
    for e in entries:
        assert set(e)=={'path','size','sha256'}
        name=e['path'];assert isinstance(name,str) and name
        parts=name.split('/')
        assert not name.startswith('/') and '\\' not in name
        assert all(part not in ('','.','..') for part in parts) and name!='native_init.json'
        assert name not in declared,'duplicate delta output'
        assert type(e['size']) is int and e['size']>=0
        assert isinstance(e['sha256'],str) and len(e['sha256'])==64 and all(x in '0123456789abcdef' for x in e['sha256'])
        declared.append(name);preimage+=f"{name}:{e['size']}:{e['sha256']}\n"
    assert declared==sorted(declared),'noncanonical delta inventory order'
    assert hashlib.sha256(preimage.encode()).hexdigest()==receipt['output_inventory_sha256'],'delta inventory digest'
    actual=set();identities=set()
    for f in delta.rglob('*'):
        assert not f.is_symlink(),'delta symlink/path alias'
        if f.is_dir():
            prefix=str(f.relative_to(delta))+'/'
            assert any(name.startswith(prefix) for name in declared),'undeclared delta directory'
            continue
        assert f.is_file(),'delta member must be regular'
        actual.add(str(f.relative_to(delta)));s=f.stat();identity=(s.st_dev,s.st_ino)
        assert identity not in identities,'delta hardlink/path alias'
        identities.add(identity)
    assert actual==set(declared)|{'native_init.json'},'undeclared/missing delta file'
    for e in entries:
        f=delta/e['path'];assert f.stat().st_size==e['size'] and sha(f)==e['sha256'],'delta output bytes'
    return declared


def inventory(directory):
    result={}
    for p in sorted(directory.rglob('*')):
        assert not p.is_symlink(),'symlinks are not source members'
        if p.is_file():result[str(p.relative_to(directory))]=dict(size=p.stat().st_size,sha256=sha(p))
    return result


def link(src,dst):
    assert src.is_file() and not src.is_symlink() and not dst.exists()
    dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)


def same_fixed(left,right):
    if sha(left)==sha(right):return True
    if left.suffix!='.npy':return False
    # Tern and NumPy may align an otherwise identical NPY header differently.
    # Retain exact STEP bytes; permit only identical typed/shape/data values.
    def parts(path):
        with path.open('rb') as f:
            assert f.read(8)==b'\x93NUMPY\x01\x00'
            n=struct.unpack('<H',f.read(2))[0];head=ast.literal_eval(f.read(n).decode());body=f.read()
        return head,body
    return parts(left)==parts(right)


def base(pilot,pin,out,repo):
    assert sha(pilot/'pilot.json')==pin and not out.exists()
    p=json.loads((pilot/'pilot.json').read_text());s=p['selected_source']
    assert s is not None and s['provisional_research_source'] and not s['promoted']
    step=Path(s['step']);run=Path(s['run']);assert step.parent==run
    assert not any((step/name).exists() for name in FORBIDDEN)
    assert out.resolve() not in [step.resolve(),run.resolve()] and not out.resolve().is_relative_to(run.resolve())
    for name,e in s['headers'].items():
        assert (run/name).stat().st_size==e['size'] and sha(run/name)==e['sha256'],'selected header changed'
    # Full raw STEP inventory and selected fixed RUN metadata are independent
    # source domains; mutable logs/ordinary data RNG are not invented or resumed.
    step_inv=inventory(step)
    fixed={name:dict(path=str(run/name),size=(run/name).stat().st_size,sha256=sha(run/name))
           for name in FIXED if (run/name).is_file()}
    assert 'cfg.npy' in fixed and 'tokenizer.json' in fixed
    out.mkdir(parents=True);view=out/'input';view.mkdir()
    origins={}
    for name,e in step_inv.items():
        assert '/' not in name,'this raw source is expected to be flat'
        if name=='native_bundle.json':continue # functional locator recreated below
        link(step/name,view/name);origins[name]=dict(origin='selected_STEP',path=str(step/name),**e)
    for name,e in fixed.items():
        if (view/name).exists():
            assert same_fixed(view/name,run/name),'STEP/RUN fixed metadata conflict'
        else:
            link(run/name,view/name);origins[name]=dict(origin='fixed_RUN',**e)
    for name in ['logical.json','mapping.json','profile.json']:
        shutil.copyfile(pilot/name,out/name)
    for id,e in p['data_sources'].items():
        src=Path(e['path']);dst=out/'data'/id;dst.mkdir(parents=True)
        for path in src.iterdir():
            assert path.is_file() and not path.is_symlink();link(path,dst/path.name)
    fixed_graph=repo/'build/stage1/local_native_prepared_v2/step_00224'
    assert sha(fixed_graph/'native_binding.json')=='4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6'
    assert sha(view/'tools.json')==sha(fixed_graph/'tools.json'),'fixed skill schema changed'
    # A fresh functional locator to immutable compiled circuits is not a model
    # donor or package authority. Old source native_bundle bytes are inventoried
    # above but are not copied. Historical preparation/actor metadata stays so.
    canonical(view/'native_bundle.json',dict(version=1,tool_weights=str(fixed_graph)))
    step_pin=canonical(out/'selected_step_inventory.json',step_inv)
    fixed_pin=canonical(out/'fixed_run_inventory.json',fixed)
    origins_pin=canonical(out/'input_origins.json',origins)
    canonical(view/'LOCAL_UNBOUND_INPUT.json',dict(version=1,kind='local-fresh-mixed-input',serving_authority=False,
        selected_STEP=s['step'],fixed_RUN=s['run'],selected_step_inventory_sha256=step_pin,
        fixed_run_inventory_sha256=fixed_pin,input_origins_sha256=origins_pin,
        selection='provisional research source; no best/final promotion',ordinary_data_rng_continuation=False,
        fresh_joint_cursors=True,new_joint_gradient_profile='phase_stride65_global_v1',
        fixed_circuit_locator='baseline compiled skills only; not selected learned parameters',
        historical_metadata='native_preparation/actor metadata are retained provenance, not current binding'))
    base_inv=inventory(view);base_pin=canonical(out/'base_inventory.json',base_inv)
    curriculum=p.get('kind')=='local-fresh-mixed-curriculum-plan'
    profile='integer-hybrid-joint-mixed-teacher-buckets-v1' if curriculum else 'integer-hybrid-joint-mixed-buckets-v1'
    assert json.loads((out/'logical.json').read_text())['training_profile']==profile
    request=dict(version=2 if curriculum else 1,kind='native-fresh-latent-init-request',training_profile=profile,
        source_inventory_sha256=base_pin,source_cfg_sha256=base_inv['cfg.npy']['sha256'],
        logical_schedule_sha256=p['logical_sha256'],mapping_sha256=p['mapping_sha256'],data_profile_sha256=p['profile_sha256'],
        base_seed=20261108,latent_seed=0,layer=6,kmax=2,row_scale_q32=1<<24,norm_gain_q16=1<<16,fraction_bits=5,
        lr=p['numeric']['lr_proposal'],next_schedule_position=0,bucket_cursors=[0]*len(p['data_sources']))
    if curriculum:request['lr_peak']=p['numeric']['lr_peak']
    request_pin=canonical(out/'request.json',request)
    binary=repo/'.claude/worktrees/codex-stage1-fresh-latent-init/build/latent_fresh_init_native'
    binary_pin='c259d001aaca9fb9108858c14eeee06b55a3efb77f77885678be1f75ec47ed9f'
    if curriculum:
        binary=Path(p['init_binary']['path']);binary_pin=p['init_binary']['sha256']
    assert sha(binary)==binary_pin
    command=[str(binary),'fresh-latent-init-experimental',str(view),str(out/'request.json'),str(out/'logical.json'),
             str(out/'mapping.json'),str(out/'profile.json'),str(out/'base_inventory.json'),str(out/'delta'),base_pin,'enable_fresh_init=1']
    canonical(out/'init.command.json',command)
    result=dict(version=1,kind='local-unbound-base-input-receipt',pilot_sha256=pin,base_inventory_sha256=base_pin,
        source_STEP_inventory_sha256=step_pin,fixed_RUN_inventory_sha256=fixed_pin,input_origins_sha256=origins_pin,
        source_STEP=str(step),fixed_RUN=str(run),request_sha256=request_pin,base_files=len(base_inv),
        raw_STEP_files=len(step_inv),fresh_latent_present=False,source_bytes_written=False,old_BINDING_copied=False,
        ordinary_data_rng_continuation=False,serving_authority=False)
    canonical(out/'base.receipt.json',result);print(json.dumps(result))


def join(pilot,pin,out):
    assert sha(pilot/'pilot.json')==pin
    p=json.loads((pilot/'pilot.json').read_text());view=out/'input';delta=out/'delta'
    curriculum=p.get('kind')=='local-fresh-mixed-curriculum-plan'
    assert not (out/'mixed_input_inventory.json').exists()
    receipt=json.loads((delta/'native_init.json').read_text());parent=json.loads((out/'base.receipt.json').read_text())
    assert receipt['source_inventory_sha256']==parent['base_inventory_sha256'] and receipt['request_sha256']==parent['request_sha256']
    declared=validate_delta(delta,receipt)
    if curriculum:
        assert receipt['version']==2 and receipt['class_counts']==[0,0,0,0]
        assert receipt['logical_schedule_sha256']==p['logical_sha256']
    assert inventory(view)==json.loads((out/'base_inventory.json').read_text()),'prelatent source changed'
    for name in declared+['native_init.json']:link(delta/name,view/name)
    combined=inventory(view);combined_pin=canonical(out/'mixed_input_inventory.json',combined)
    assert not (view/'BOUND.sha256').exists() and not (view/'native_binding.json').exists()
    result=dict(version=1,kind='local-unbound-mixed-input-receipt',pilot_sha256=pin,
        base_inventory_sha256=parent['base_inventory_sha256'],mixed_input_inventory_sha256=combined_pin,
        fresh_init_receipt_sha256=sha(delta/'native_init.json'),fresh_latent_files={name:sha(view/'latent'/name) for name in LATENT},
        delta_output_inventory_sha256=receipt['output_inventory_sha256'],delta_exact_regular_files=len(declared)+1,
        initial_G=0,class_counts=receipt['class_counts'] if curriculum else [0,0,0],latent_U=0,
        source_base_clock=p['selected_source']['base_clock'] if curriculum else 314629,
        E_U=p['selected_source']['E_U_clock'] if curriculum else 314629,E_SRM=p['selected_source']['E_SRM_clock'] if curriculum else 0,
        original_cfg='preserved raw RUN bytes: B4/T512; execution B1/exact-N declared separately',
        serving_authority=False,ordinary_data_rng_continuation=False)
    canonical(out/'mixed_input.receipt.json',result)
    command=['build/latent_mixed_pilot','latent-mixed-experimental',str(view),str(out/'logical.json'),str(out/'mapping.json'),
        str(out/'train'),str(p['steps']),'enable_mixed=1','from_opt=1','profile='+str(out/'profile.json'),
        'source_inventory_sha256='+combined_pin,'etrit=1','base_seed=20261108','seed=0','ckpt_every='+str(p['checkpoint_every'] if curriculum else 100),
        'attn=recompute','attn_chunk=128','layer_recompute=1']
    if curriculum:
        command.extend(['lr_peak='+str(p['numeric']['lr_peak']),'ckpt_tokens='+str(p['checkpoint_tokens']),
                        'egamma=0.0005','etau=0.05','efrac=5','elr=0','require_gpu=1'])
    canonical(out/'train.command.json',command);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['base','join']);p.add_argument('pilot',type=Path)
    p.add_argument('--pilot-sha256',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path)
    a=p.parse_args()
    if a.mode=='base':base(a.pilot.resolve(),a.pilot_sha256,a.out.resolve(),a.repo.resolve())
    else:join(a.pilot.resolve(),a.pilot_sha256,a.out.resolve())
