"""Synthetic mechanics only: experimental mixed schema and native CPU resume.

Boolean fixture actor/zero-state declarations are not trusted producer receipts
and cannot authorize these fixtures for external training or donor admission.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tests.test_hybrid_latent_buckets import fixture as old_fixture, run as old_run
from tests.test_hybrid_latent_buckets import binary as positive_binary
from tern import intref_hybrid_decode as HD

ROOT=Path(__file__).resolve().parents[1]
SLOTS=['tokens.npy','targets.npy','ledger.npy','initial_z.npy','sft_metadata.jsonl','sft_manifest.json','phase_metadata.jsonl','phase_manifest.json']
PINS={name:digit*64 for name,digit in [('renderer_sha256','a'),('tokenizer_sha256','b'),('package_sha256','c'),('runtime_sha256','d'),('operator_sha256','e')]}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(p,obj):p.write_bytes(json.dumps(obj,sort_keys=True,separators=(',',':')).encode());return sha(p)


def inventory_line(path,name):
    p=path/name
    if not p.exists():return name+':absent\n'
    dtype='utf8';dims='-'
    if p.suffix=='.npy':
        a=np.load(p);dtype=a.dtype.str;dims=json.dumps(list(a.shape))
    return f'{name}:{dtype}:{dims}:{p.stat().st_size}:{sha(p)}\n'


def bucket_pin(path,kind):
    state='dense_committed' if kind=='actor_phase' else 'implicit_zero'
    text=f'phase-mixed-bucket-v1\nclass:{kind}\nstate_encoding:{state}\n'
    return hashlib.sha256((text+''.join(inventory_line(path,n) for n in SLOTS)).encode()).hexdigest()


def legacy_pin(path):
    return hashlib.sha256(('phase-bucket-v1\n'+''.join(inventory_line(path,n) for n in SLOTS[:4]+SLOTS[6:])).encode()).hexdigest()


def cont_pin(path):
    text='phase-continuation-v1\n'
    for name in ['bucket.meta.npy','bucket.cursors.npy','bucket.profiles.npy','bucket.order.npy','policy.seeds.npy','schedule.pin']:
        p=path/name;text+=f'{name}:{p.stat().st_size}:{sha(p)}\n'
    return hashlib.sha256(text.encode()).hexdigest()


def byte_inventory(path):
    return {str(p.relative_to(path)):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(path.rglob('*')) if p.is_file()}


@pytest.fixture(scope='module')
def mixed_binary(tmp_path_factory):
    p=tmp_path_factory.mktemp('mixedbin')/'mixed'
    r=subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'examples/latent_mixed_train.tern'),'-o',str(p)],
                     cwd=ROOT,text=True,capture_output=True,timeout=60)
    assert r.returncode==0,r.stdout+r.stderr
    return p


def make_data(tmp_path):
    base,old=old_fixture(tmp_path,True)
    cfg,_=HD.load_params(str(base))
    decoder=dict(query_levels=0,rope_int=1,trained_T0=0,yarn_length=0,probability_bits=15,KVQ=cfg.KVQ)
    legacy=json.loads(old.read_text())
    for e in legacy['buckets']:
        path=tmp_path/e['path']
        canonical(path/'phase_manifest.json',dict(version=2,kind='actor-authorized-phase-bucket',split='train',
            authorization_captured=True,source_profile_hidden_parity=True,full_other_buffer_parity=True,
            N=e['N'],K=e['K'],S=e['S'],D=cfg.D,decoder_profile=decoder))
        (path/'phase_metadata.jsonl').write_text('{"synthetic_numeric_fixture_only":true}\n')
        e['pin']=legacy_pin(path)
    canonical(old,legacy)
    entries=[];locations=[]
    for name,kind,n,s in [('language','language_sft',7,2),('skill','skill_sft',5,1)]:
        path=tmp_path/name;path.mkdir()
        source=np.array([0,5,69,12,12,40,3,7],np.int64)[:n+1]
        tok=np.repeat(source[None,:-1],s,axis=0)
        target=np.repeat(source[None,None,1:],s,axis=0);target[:,:,:2]=-1
        np.save(path/'tokens.npy',tok);np.save(path/'targets.npy',target)
        canonical(path/'sft_manifest.json',dict(version=1,kind='ordinary-zero-state-sft-bucket',split='train',
            **{'class':kind},N=n,K=0,S=s,D=cfg.D,V=cfg.V,state_encoding='implicit_zero',**PINS,
            source_sha256='f'*64,certified_zero_history=True,successful_latent_steps=0,latent_think_id=68,decoder_profile=decoder))
        # Agreed chat-v1-bos domain: move its one leading BOS0 to terminal EOT0,
        # then unsigned-u32 little-endian bytes; no ASCII hash prefix.
        document=np.concatenate([source[1:],np.array([0],np.int64)]).astype('<u4')
        rows=[dict(index=i,document_id='fixture'+str(i),document_sha256=hashlib.sha256(document.tobytes()).hexdigest(),
                   span=[0,n+1],origin=['prompt']*2+['policy']*(n-2),mask=[0]*2+[1]*(n-2),successful_latent_steps=0,initial_state='zero') for i in range(s)]
        (path/'sft_metadata.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows))
        entries.append(dict(id=name,**{'class':kind},state_encoding='implicit_zero',N=n,K=0,S=s,pin=bucket_pin(path,kind)))
        locations.append(dict(id=name,path=name))
    for i,e in enumerate(legacy['buckets']):
        entries.append(dict(id='actor'+str(i),**{'class':'actor_phase'},state_encoding='dense_committed',
                            N=e['N'],K=e['K'],S=e['S'],pin=bucket_pin(tmp_path/e['path'],'actor_phase')))
        locations.append(dict(id='actor'+str(i),path=e['path']))
    logical=tmp_path/'mixed.json'
    canonical(logical,dict(version=3,kind='exact-phase-mixed-schedule',training_profile='integer-hybrid-joint-mixed-buckets-v1',
                          gradient_counter_profile='phase_stride65_global_v1',dataset_canonical_sha256='f'*64,buckets=entries,order=[0,2,1,3,0]))
    mapping=tmp_path/'mapping.json'
    canonical(mapping,dict(version=1,kind='exact-phase-physical-mapping',logical_schedule_sha256=sha(logical),buckets=locations))
    profile=tmp_path/'profile.json'
    canonical(profile,dict(version=1,kind='exact-phase-mixed-data-profile',**PINS,latent_think_id=68))
    return base,old,logical,mapping,profile


def transition(source,logical,profile,path):
    counts=np.load(source/'bucket.meta.npy');cursors=np.load(source/'bucket.cursors.npy')
    inv=byte_inventory(source)
    identity=hashlib.sha256(json.dumps(inv,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    canonical(path,dict(version=1,kind='exact-phase-mixed-curriculum-transition',source_inventory_sha256=identity,
        source_schedule_sha256=sha(source/'schedule.json'),source_continuation_sha256=cont_pin(source),
        target_schedule_sha256=sha(logical),data_profile_sha256=sha(profile),audited_class_counts=[0,0,int(counts[1])],
        old_buckets=[dict(source_index=i,id='actor'+str(i),cursor=int(c)) for i,c in enumerate(cursors)],
        new_buckets=[dict(id='language',cursor=0),dict(id='skill',cursor=0)],next_schedule_position=0))
    return path,identity


def invoke(binary,source,logical,mapping,profile,out,count,inventory,receipt=None,cadence=100,expected=None,enable=True):
    command=[str(binary),'latent-mixed-experimental',str(source),str(logical),str(mapping),str(out),str(count),
             'profile='+str(profile),'enable_mixed='+str(int(enable)),'from_opt=1','source_inventory_sha256='+inventory,
             'etrit=1','egamma=0.05','ckpt_every='+str(cadence)]
    if receipt is not None:command.append('transition='+str(receipt))
    r=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=30,
                     env={**os.environ,'TERN_DEVICE':os.environ.get('TERN_MIXED_DEVICE','cpu'),'TERN_GC_MAX_MB':'512','TERN_THREADS':'4'})
    if expected:
        assert r.returncode!=0 and expected in r.stdout+r.stderr,r.stdout+r.stderr
        assert not list(out.glob('step_*'))
        return
    assert r.returncode==0,r.stdout+r.stderr
    return out/f'step_{int(np.load(source/"bucket.meta.npy")[1])+count}'


def equal(a,b):
    names={p.relative_to(a) for p in a.rglob('*.npy')}
    assert names=={p.relative_to(b) for p in b.rglob('*.npy')}
    for n in names:np.testing.assert_array_equal(np.load(a/n),np.load(b/n),err_msg=str(n))
    for n in ['latent_origin.json','latent/latent.json','dataset.profile.json']:
        assert (a/n).read_bytes()==(b/n).read_bytes()


def test_golden_inventory_exact_interpreter(tmp_path):
    vector=json.loads((ROOT/'tests/fixtures/phase_mixed_bucket_v1_golden.json').read_text())
    for name,entry in vector['files'].items():(tmp_path/name).write_bytes(bytes.fromhex(entry['bytes_hex']))
    assert bucket_pin(tmp_path,'language_sft')==vector['sha256']
    p=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/mixed_pin_probe.tern'),'mixed-pin',str(tmp_path),'language_sft','implicit_zero'],
                     cwd=ROOT,env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu'},text=True,capture_output=True,timeout=10)
    assert p.returncode==0,p.stdout+p.stderr
    assert p.stdout.strip()==vector['sha256']


def test_cpu_mixed_whole_sparse_dense_and_resume(mixed_binary,positive_binary,tmp_path):
    base,old,logical,mapping,profile=make_data(tmp_path)
    source=old_run(positive_binary,base,base,old,tmp_path/'source',3,etrit=True)
    before=byte_inventory(source)
    receipt,identity=transition(source,logical,profile,tmp_path/'transition.json')
    whole=invoke(mixed_binary,source,logical,mapping,profile,tmp_path/'whole',5,identity,receipt)
    dense=invoke(mixed_binary,source,logical,mapping,profile,tmp_path/'dense',5,identity,receipt,cadence=1)
    first=invoke(mixed_binary,source,logical,mapping,profile,tmp_path/'first',2,identity,receipt)
    nextinv=hashlib.sha256(json.dumps(byte_inventory(first),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    resume=invoke(mixed_binary,first,logical,mapping,profile,tmp_path/'resume',3,nextinv)
    equal(whole,dense);equal(whole,resume)
    assert byte_inventory(source)==before
    assert np.load(whole/'bucket.meta.npy').tolist()==[4,8,0,0,8589935,0,123,2,1,5]
    assert np.load(whole/'latent/trit.meta.npy')[0]==5
    assert np.load(whole/'E.tst.npy')[0]==8
    assert np.load(whole/'E.ct.npy').tolist()==[0,0]
    assert len(list(whole.parent.glob('step_*')))==1 and not list(whole.parent.glob('latent_cache_*'))
    visits=[json.loads(s) for s in (whole.parent/'metrics.jsonl').read_text().splitlines()]
    assert [(v['class'],v['K'],v['latent_before'],v['latent_after']) for v in visits]==[
        ('language_sft',0,3,3),('actor_phase',1,3,4),('skill_sft',0,4,4),('actor_phase',2,4,5),('language_sft',0,5,5)]
    for step,previous in [(4,source),(6,dense.parent/'step_5'),(8,dense.parent/'step_7')]:
        current=dense.parent/f'step_{step}'
        assert byte_inventory(current/'latent')==byte_inventory(previous/'latent')
    assert not (tmp_path/'language/ledger.npy').exists() and not (tmp_path/'skill/initial_z.npy').exists()


@pytest.mark.parametrize('change,expected',[('disabled','disabled'),('mask','policy/forced'),('zero','zero-history'),
    ('think','THINK'),('extra_state','absent dense'),('profile','producer/profile'),('cursor','cursor reset'),('inventory','parent inventory'),
    ('split','class/split/schema'),('span','document span'),('next_token','next-token alignment'),('missing_latent','complete carried latent')])
def test_mixed_rejections_before_update(mixed_binary,positive_binary,tmp_path,change,expected):
    base,old,logical,mapping,profile=make_data(tmp_path)
    source=old_run(positive_binary,base,base,old,tmp_path/'source',1,etrit=True)
    receipt,identity=transition(source,logical,profile,tmp_path/'transition.json')
    if change=='mask':
        p=tmp_path/'language/sft_metadata.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()];rows[0]['mask'][0]=1
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    elif change=='zero':
        p=tmp_path/'language/sft_manifest.json';obj=json.loads(p.read_text());obj['certified_zero_history']=False;canonical(p,obj)
    elif change=='think':
        p=tmp_path/'language/tokens.npy';a=np.load(p);a[0,0]=68;np.save(p,a)
    elif change=='extra_state':np.save(tmp_path/'language/ledger.npy',np.zeros((2,7,32),np.int32))
    elif change=='profile':
        p=tmp_path/'language/sft_manifest.json';obj=json.loads(p.read_text());obj['package_sha256']='b'*64;canonical(p,obj)
    elif change=='cursor':
        obj=json.loads(receipt.read_text());obj['old_buckets'][0]['cursor']=0;canonical(receipt,obj)
    elif change=='inventory':identity='a'*64
    elif change=='split':
        p=tmp_path/'language/sft_manifest.json';obj=json.loads(p.read_text());obj['split']='valid';canonical(p,obj)
    elif change=='span':
        p=tmp_path/'language/sft_metadata.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()];rows[0]['span'][1]-=1
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    elif change=='next_token':
        p=tmp_path/'language/targets.npy';a=np.load(p);a[0,0,2]=5;np.save(p,a)
    elif change=='missing_latent':(source/'latent/latent.json').unlink()
    invoke(mixed_binary,source,logical,mapping,profile,tmp_path/'bad',1,identity,receipt,expected=expected,enable=change!='disabled')


def test_old_positive_profiles_keep_rejecting_new_mixed(positive_binary,tmp_path):
    from crowd import agent_joint_schedule as S
    base,old,logical,mapping,profile=make_data(tmp_path)
    with pytest.raises(ValueError):S.validate_logical(logical.read_bytes(),expected_sha256=sha(logical))
    p=subprocess.run([str(positive_binary),'latent-buckets',str(base),str(base),str(logical),str(tmp_path/'bad'),'1',
                      'mapping='+str(mapping),'from_opt=0','etrit=1','allow_synthetic=1'],cwd=ROOT,
                     env={**os.environ,'TERN_DEVICE':'cpu','TERN_GC_MAX_MB':'512','TERN_THREADS':'4'},
                     text=True,capture_output=True,timeout=10)
    assert p.returncode!=0 and 'object keys' in p.stdout+p.stderr,p.stdout+p.stderr
    assert not list((tmp_path/'bad').glob('step_*'))


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit exclusive GPU lease')
def test_gpu_mixed_native_resume_and_cpu_replay(mixed_binary,positive_binary,tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_MIXED_DEVICE','gpu')
    test_cpu_mixed_whole_sparse_dense_and_resume(mixed_binary,positive_binary,tmp_path)
    source=tmp_path/'source/step_3'
    receipt=tmp_path/'transition.json'
    identity=json.loads(receipt.read_text())['source_inventory_sha256']
    monkeypatch.setenv('TERN_MIXED_DEVICE','cpu')
    cpu=invoke(mixed_binary,source,tmp_path/'mixed.json',tmp_path/'mapping.json',tmp_path/'profile.json',
               tmp_path/'cpu',5,identity,receipt)
    equal(tmp_path/'whole/step_8',cpu)
