"""Read-only ordinary-SFT rebinding preflight, never loader/job admission.

This produces a proposed copy plan, not a current-state seal or training proof.
Full-model hashing requires the external resource owner's explicit lease and
larger byte budget. Nothing writes, follows a candidate's borrowing pointer,
advertises a capability or changes legacy package validators.
"""
import json
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from tern import intref_hybrid as H
from tfs import native_binding as NB

FORMAT="tern-native-training-rebind-plan-v1"
PROPOSED_OUTER_FORMAT="tern-agent-bound-native-training-package-v1"
LOCAL_PROFILE="integer-hybrid-ordinary-sft-continuation-v1"
GRADIENT_PROFILE="ordinary_hybrid_session_v1"
SEALS={"native_binding.json","BOUND.sha256"}


def _json(path):
    def nonfinite(_):raise ValueError('nonfinite JSON metadata')
    return json.loads(C._text(path),object_pairs_hook=J._unique_object,parse_constant=nonfinite)


def _payload_sha(path):
    """Hash raw typed tensor payload only; never quantize or rewrite it."""
    with Path(path).open('rb') as stream:
        version=np.lib.format.read_magic(stream)
        P._require(version in ((1,0),(2,0)), 'unsupported NPY version')
        reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        reader(stream,max_header_size=65536)
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def _embedding_values(path):
    """Check every master value in bounded reads, without resident file mapping.

    Mapping a large embedding can make repeated whole-archive verification
    exceed the resource owner's RSS limit even when arithmetic uses small
    slices. Streaming preserves the same complete value check.
    """
    with Path(path).open('rb') as stream:
        version=np.lib.format.read_magic(stream)
        P._require(version in ((1,0),(2,0)), 'unsupported NPY version')
        reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dtype=reader(stream,max_header_size=65536)
        P._require(dtype==np.dtype('int16') and len(shape)==2 and not fortran,
                   'unsupported embedding master representation')
        remaining=shape[0]*shape[1]
        while remaining:
            count=min(remaining,1<<19)
            block=np.frombuffer(stream.read(count*2),dtype=dtype)
            P._require(len(block)==count and np.all((block==-256)|(block==0)|(block==256)),
                       'implicit embedding conversion is forbidden')
            remaining-=count
        P._require(stream.read(1)==b'','embedding master has trailing bytes')


def _settings(directory):
    path=Path(directory)/'E.tset.txt'
    P._require(path.stat().st_size<=4096,'bounded embedding settings required')
    result={}
    for line in path.read_text().splitlines():
        if not line:continue
        pair=line.split('=')
        P._require(len(pair)==2 and pair[0] in ('egamma','etau','efrac','elr') and pair[0] not in result,
                   'unsupported embedding settings')
        try:value=Decimal(pair[1])
        except InvalidOperation:raise ValueError('invalid embedding numeric setting')
        P._require(value.is_finite() and len(pair[1])<=64,'invalid embedding numeric setting')
        result[pair[0]]=value
    P._require(set(result)=={'egamma','etau','efrac','elr'} and result['egamma']>=0 and result['etau']>0
               and result['efrac']==5 and result['elr']==0,'unsupported embedding settings profile')
    return {k:str(v.normalize()) for k,v in result.items()}


def _base(directory,fixed_paths=None):
    """Complete fixed-shape base serializer; no latent/counter inference."""
    directory=Path(directory)
    fixed_paths=dict(fixed_paths or {})
    P._require(fixed_paths.keys()<={'cfg.npy','groups.npy'},'unsupported base metadata override')
    path=fixed_paths.get('cfg.npy',directory/'cfg.npy')
    P._require(path.stat().st_size<=1024,"bounded explicit base cfg required")
    cfg_array=np.load(path,allow_pickle=False)
    P._require(cfg_array.dtype==np.dtype('int64') and cfg_array.ndim==1 and 8<=len(cfg_array)<=24,
               "unsupported base cfg representation")
    C._header(path,"int64",cfg_array.shape)
    cfg=H.Cfg(*cfg_array.tolist())
    P._require(cfg.V>0 and cfg.D>0 and cfg.NL>0,"invalid base shape")
    roles={"cfg.npy":"protected"};counters={}
    def add(name,dtype,shape,role):
        C._header(fixed_paths.get(name,directory/name),dtype,shape);roles[name]=role
    for name,rows,cols in H.mat_names(cfg):
        add(name+'.npy','int16',(rows,cols),'learned')
        add(name+'.e.npy','int64',(rows,),'learned')
        add(name+'.m.npy','int16',(rows,cols),'optimizer')
        for suffix in ('.r2hi.npy','.r2lo.npy'):add(name+suffix,'int64',(rows,),'optimizer')
        add(name+'.ct.npy','int64',(2,),'optimizer')
        counters[name]=C._small(directory/(name+'.ct.npy'),'int64',(2,)).tolist()
    for name in H.gain_names(cfg):
        add(name+'.npy','int64',(cfg.D,),'learned')
        add(name+'.m.npy','int16',(1,cfg.D),'optimizer')
        for suffix in ('.r2hi.npy','.r2lo.npy'):add(name+suffix,'int64',(1,),'optimizer')
        add(name+'.ct.npy','int64',(2,),'optimizer')
        counters[name]=C._small(directory/(name+'.ct.npy'),'int64',(2,)).tolist()
    for bias,steps in counters.values():
        P._require(0<=bias<=2**32 and 0<=steps<=2**53-1,"base rule counter out of bounds")
    add('E.tacc.npy','int8',(cfg.V,cfg.D),'optimizer')
    add('E.tst.npy','int64',(7,),'optimizer')
    for name in ('E.tr2hi.npy','E.tr2lo.npy'):add(name,'int64',(1,),'optimizer')
    u=C._small(directory/'E.tst.npy','int64',(7,)).tolist()
    P._require(0<=u[0]<=2**53-1 and u[6]==5,"unsupported embedding-U profile")
    P._require((directory/'E.tset.txt').is_file(),'complete saved embedding settings required')
    roles['E.tset.txt']='continuation'
    if cfg.NG:add('groups.npy','int64',(cfg.V,),'protected')
    _embedding_values(directory/'E.npy')
    return dict(cfg=cfg_array.tolist(),roles=roles,base_rule_counters=counters,embedding_u_steps=u[0],
                embedding_settings=_settings(directory))


def _no_other_state(files):
    P._require(not any(n.startswith(('latent/','bucket.','schedule.')) or n in ('latent_origin.json','policy.meta.npy','policy.seeds.npy')
        or n=='lora.npy' or '/' not in n and n.endswith(('.tacc.npy','.tst.npy')) and not n.startswith('E.') for n in files),
        "local ordinary profile cannot import latent/bucket/adapter/other trit state")


def plan_local_sft_rebind(parent,candidate,*,expected_initial_binding_sha256,
                          expected_candidate_inventory_sha256,job_run=None,expected_run_files=None,
                          max_input_bytes=64<<20):
    """Authenticate bounded inputs and describe copies, without writing any output.

    Expected identities come from the operator, not an uploaded checkpoint.
    Selected RUN metadata must have separately supplied exact file pins. The
    plan does not certify the training invocation or its effective config.
    """
    parent,candidate=Path(parent),Path(candidate)
    P._disjoint(parent,candidate)
    for pin in (expected_initial_binding_sha256,expected_candidate_inventory_sha256):
        P._require(isinstance(pin,str) and P.SHA.fullmatch(pin),'independent source identities required')
    used=J._size_bound([parent,candidate],max_input_bytes)
    C._text(parent/'native_binding.json');C._text(parent/'BOUND.sha256')
    P._require(P.J.file_sha(parent/'native_binding.json')==expected_initial_binding_sha256,
               'initial native binding differs from trusted raw pin')
    binding=NB.verify(parent)
    P._require(type(binding['version']) is int and binding['version']==1 and binding['kind']=='self-contained-local-native-v3-checkpoint',
               'unsupported initial native binding')
    initial=binding['files']
    _no_other_state(initial)
    files=P._files(candidate)
    P._require(P.digest(files)==expected_candidate_inventory_sha256,'candidate inventory differs from external pin')
    _no_other_state(files)
    P._require(not SEALS & files.keys(),'raw candidate cannot reuse initial binding authority')
    P._require(files.keys()<=initial.keys(),'candidate contains undeclared files')
    old=_base(parent)
    run_files=dict(expected_run_files or {})
    P._require(len(run_files)<=32 and (job_run is not None or not run_files),'explicit bounded RUN metadata source required')
    if job_run is not None:
        job_run=Path(job_run);P._disjoint(parent,job_run)
        P._require(job_run.resolve()!=candidate.resolve(),'RUN scope must differ from checkpoint scope')
    for name,entry in run_files.items():
        P._relative(name)
        P._require('/' not in name and name in initial and old['roles'].get(name,'protected')=='protected'
                   and name not in SEALS and name!='native_bundle.json','RUN scope may supply fixed root metadata only')
        path=NB.regular(job_run,name)
        P._require(set(entry)=={'size','sha256'} and type(entry['size']) is int and entry['size']>=0
                   and isinstance(entry['sha256'],str) and P.SHA.fullmatch(entry['sha256']), 'invalid RUN metadata pin')
        used+=path.stat().st_size
        P._require(used<=max_input_bytes and path.stat().st_size==entry['size'],'RUN metadata budget/size differs')
        P._require(P.J.file_sha(path)==entry['sha256'] and (name=='cfg.npy' or entry['sha256']==initial[name]),
                   'RUN metadata differs from pinned fixed source')
        if name=='cfg.npy':
            P._require(path.stat().st_size<=1024 and C._small(path,'int64',(len(old['cfg']),)).tolist()==old['cfg'],
                       'RUN cfg values differ from fixed runtime profile')
    fixed_paths={};metadata_sources={}
    for name in ('cfg.npy','groups.npy'):
        if name not in old['roles']:continue
        if name in files:metadata_sources[name]=dict(source_scope='candidate',**files[name])
        else:
            P._require(name in run_files,'explicit pinned RUN metadata required for missing '+name)
            fixed_paths[name]=job_run/name
            metadata_sources[name]=dict(source_scope='job_run',**run_files[name])
    new=_base(candidate,fixed_paths)
    P._require(old['cfg']==new['cfg'] and old['roles']==new['roles'],'candidate model configuration changed')
    P._require(all(new['base_rule_counters'][name][1]>=old['base_rule_counters'][name][1]
                   for name in old['base_rule_counters']) and new['embedding_u_steps']>=old['embedding_u_steps'],
               'carried optimizer clocks cannot move backwards')
    P._require(_payload_sha(parent/'E.e.npy')==_payload_sha(candidate/'E.e.npy'),
               'ordinary profile requires frozen embedding row-scale values')
    P._require(old['roles'].keys()<=initial.keys(),'initial binding omits base serializer state')
    profile=_json(parent/'operator_profile.json')
    P._require(profile['profile']=='local-native-v3' and profile['profile_sha256']==binding['operator_profile_sha256'],
               'operator identity differs from initial binding')
    P._require(all(profile['runtime'][k] is False for k in ('actor_executor','latent_executor','common_adapter','live_io')),
               'unreviewed serving features cannot enter rebind plan')
    pointer=_json(parent/'native_bundle.json')
    P._require(pointer==dict(version=1,tool_weights='tool_sources') and type(pointer['version']) is int,
               'initial package is not the supported local layout')
    required={'tools.json','tokenizer.json','operator_profile.json','canonical_fs_profile.json',
              'native_session/manifest.json','native_calls/manifest.json','tool_sources/tools.json','native_bundle.json'}
    P._require(required<=initial.keys() and initial['tools.json']==initial['tool_sources/tools.json'],
               'initial package lacks canonical runtime/tool assets')
    operations=[];transitions=[]
    def copy(scope,name,pin,size,role,destination=None):
        operations.append(dict(source_scope=scope,source_name=name,destination=destination or 'checkpoint/'+name,
                               sha256=pin,size=size,role=role))
    for name,pin in sorted(initial.items()):
        role=old['roles'].get(name,'protected')
        if role in ('learned','optimizer','continuation'):
            P._require(name in files,'candidate omitted current state: '+name)
            copy('candidate',name,files[name]['sha256'],files[name]['size'],role)
        elif name=='cfg.npy':
            copy('parent',name,pin,(parent/name).stat().st_size,role)
            incoming=metadata_sources[name]
            if incoming['sha256']!=pin:
                transitions.append(dict(kind='cfg-identical-values-header-canonicalization-v1',name=name,
                    source_scope=incoming['source_scope'],incoming_sha256=incoming['sha256'],
                    outgoing_sha256=pin,all_cfg_values=new['cfg']))
        elif name=='native_bundle.json':
            copy('parent',name,pin,(parent/name).stat().st_size,role)
            if name in files and files[name]['sha256']!=pin:
                transitions.append(dict(kind='borrowed-pointer-to-pinned-local-layout-v1',name=name,
                    incoming_sha256=files[name]['sha256'],outgoing_sha256=pin))
        else:
            P._require(name not in files or files[name]['sha256']==pin,'candidate changed fixed metadata/asset: '+name)
            if name in files:copy('candidate',name,pin,files[name]['size'],role)
            elif name in run_files:copy('job_run',name,pin,run_files[name]['size'],role)
            else:copy('parent',name,pin,(parent/name).stat().st_size,role)
    for name,target in (('native_binding.json','provenance/initial-native-binding.json'),
                        ('BOUND.sha256','provenance/initial-BOUND.sha256')):
        path=parent/name;copy('parent',name,P.J.file_sha(path),path.stat().st_size,'provenance',target)
    # These are byte changes, not proof of effective quantized parameter change.
    changed={role:[n for n,r in new['roles'].items() if r==role and files[n]['sha256']!=initial[n]]
             for role in ('learned','optimizer','continuation')}
    body=dict(format=FORMAT,proposed_output_format=PROPOSED_OUTER_FORMAT,state_profile=LOCAL_PROFILE,
        gradient_counter_profile=GRADIENT_PROFILE,
        qualification='unqualified-read-only-plan',initial_binding_sha256=expected_initial_binding_sha256,
        candidate_inventory_sha256=expected_candidate_inventory_sha256,expected_run_files=run_files,
        fixed_metadata_sources=metadata_sources,
        copies=operations,metadata_transitions=transitions,serialized_state_changes=changed,
        parent_base_rule_counters=old['base_rule_counters'],current_base_rule_counters=new['base_rule_counters'],
        parent_embedding_u_steps=old['embedding_u_steps'],current_embedding_u_steps=new['embedding_u_steps'],
        parent_embedding_settings=old['embedding_settings'],current_embedding_settings=new['embedding_settings'],
        training_execution_verified=False,effective_training_config_verified=False,
        tensor_payload_changes_measured=False,current_package_written=False,quality_promotion=False,
        actor_executor=False,latent_executor=False,common_adapter=False,live_io=False)
    body['plan_sha256']=P.digest(body)
    return body
