"""Fresh dependent plans checked against independent protocol state machines."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
from tfs import tools,bignum
from tfs.actor_registry import catalog
from tfs.native_cases import Factory
from tfs.native_trace import Description,Trace
from tfs.workflow_variants import FAMILIES,recipe


@pytest.fixture(scope='module')
def factory(tmp_path_factory):
    directory=tmp_path_factory.mktemp('workflow-variants');codec=directory/'codec';codec.mkdir()
    letters=lambda text:[64+ord(c) for c in text]
    kinds=['fs','calc','json','echo','big','spell','sort','vm','sha','dictionary']
    ts=tools.Toolset.plan(512,kinds,configs={'dictionary':{'entries':[(letters('key'),letters('definition'))]}})
    reg=catalog();available=np.zeros(len(reg['capability_order']),np.int64)
    for kind in kinds:available[reg['component_capability'][kind]]=1
    spans=np.zeros((ts.V,2),np.int64);byte_ids=np.arange(64,320,dtype=np.int64)
    spans[byte_ids,0]=np.arange(256);spans[byte_ids,1]=1
    np.save(codec/'byte_token_ids.npy',byte_ids);np.save(codec/'token_piece_offsets.npy',spans)
    np.save(codec/'token_piece_bytes.npy',np.arange(256,dtype=np.uint8))
    (directory/'manifest.json').write_text(json.dumps(dict(version=2,path_bytes=64,vocabulary=ts.V,
        token_lo=ts.get('fs').lo,capability_id=0,component_id=0,payload_bytes=128)))
    d=Description(ts,reg,available=available,blocked_ranges=[],fs_profile=directory,max_calls=32,history=8192)
    class Encoder:
        encode_special_tokens=False
        def encode(self,text,add_special_tokens=False):return SimpleNamespace(ids=letters(text))
    tokenizer=SimpleNamespace(tok=Encoder(),decode=lambda ids:''.join(chr(t-64) for t in ids))
    return Factory(d,tokenizer)


def check_oracles(case,d):
    t=Trace(d,max_tokens=6000);t.feed(0)
    for call in case.calls:
        start=len(t.ids);t.put(call.tokens,trained=True)
        actual=[r['token'] for r in t.rows[start:] if r['role']==1];lay=d.ts.get(call.kind).lay
        if call.check=='tokens':assert actual==call.expected
        elif call.check=='big':assert lay.text(bignum.answer_of(lay,actual))==call.expected
        elif call.check=='sha':
            at=actual.index(lay.ANS);digest=bytes(lay.byte(x) for x in actual[at+1:at+33])
            assert digest.hex()==call.expected
            assert digest==hashlib.sha256(bytes(lay.byte(x) for x in call.tokens[1:-1])).digest()
        else:raise AssertionError('unvalidated oracle kind')
    assert len(t.finish()['calls'])==len(case.calls)
    assert all(c['status']==1 for c in t.calls)


@pytest.mark.parametrize('family',FAMILIES)
@pytest.mark.parametrize('count',(2,3,4,5))
def test_complete_retention_prefix_has_own_answer_and_valid_dependent_trace(factory,family,count):
    short=recipe(factory,family,np.random.default_rng(83),count)
    full=recipe(factory,family,np.random.default_rng(83),5)
    assert len(short.calls)==count and short.calls==full.calls[:count]
    assert short.arguments==full.arguments # full underlying plan remains inspectable
    assert f'exactly {count} tool calls' in short.question
    assert all(c.kind!='echo' for c in short.calls)
    if count<5:assert short.question!=full.question
    check_oracles(short,factory.d)


def test_variety_covers_available_operation_forms_without_copy_padding(factory):
    covered=set();vm=set();jsons=set();big_results=set()
    for seed in range(96):
        for family in FAMILIES:
            case=recipe(factory,family,np.random.default_rng(seed),5)
            for step in case.arguments['plan']:
                covered.add(step['family'])
                if step['family'].startswith('vm.'):vm.add(step['arguments']['variant'])
                if step['family'].startswith('json.'):jsons.add(step['arguments']['variant'])
            if family=='big_text_filesystem':big_results.add(case.calls[0].expected)
    assert {'calc.'+op for op in ('add','sub','mul','div')}<=covered
    assert {'big.'+op for op in ('add','sub','mul','div','cmp')}<=covered
    assert {'sort.'+op for op in ('sort','desc','rev','uniq','min','max','kth','count')}<=covered
    assert {'spell.'+op for op in ('spell','rev','at','len','count')}<=covered
    assert vm=={'sum','fact','fib','gcd'} and jsons=={'object','array','boolean'}
    assert {'lt','gt','same'}<=big_results
    assert {'fs.'+op for op in ('write','read','delete','list')}<=covered


def test_legacy_recipes_cannot_be_truncated_with_a_false_five_call_answer(factory):
    from tfs.workflow_curriculum import recipe as dispatch
    with pytest.raises(ValueError,match='short retention'):dispatch(factory,'numeric',np.random.default_rng(1),call_count=3)
    for count in (0,1,6):
        with pytest.raises(ValueError):recipe(factory,FAMILIES[0],np.random.default_rng(1),count)


def test_short_candidate_identity_excludes_unused_suffix(factory):
    import copy
    from tfs.workflow_curriculum import candidate_identity
    short=recipe(factory,'numeric_varied',np.random.default_rng(7),2)
    changed=copy.deepcopy(short);changed.arguments['plan'][-1]['arguments']['b']+=1
    assert candidate_identity('numeric_varied',short)==candidate_identity('numeric_varied',changed)
    changed.calls[-1].tokens[-2]+=1
    assert candidate_identity('numeric_varied',short)!=candidate_identity('numeric_varied',changed)


def test_overlap_inventory_normalizes_retired_expanded_bindings(tmp_path):
    from tfs.workflow_curriculum import exclusion_inventory,program_signature
    reg=catalog();cap=reg['capability_ids']['calc'];op=reg['operations']['calc']['add']
    native=[dict(capability=cap,operation=op,request_tokens=[10,11,12],forced_results=[13])]
    retired=[dict(capability='calc',operation='add',request_tokens=[10,11,12],results=[13],skeleton_tokens=[99])]
    assert program_signature(native)==program_signature(retired)
    path=tmp_path/'cases.json';path.write_text(json.dumps([dict(program=retired)]))
    signatures,sources=exclusion_inventory([path])
    assert program_signature(native) in signatures and sources[0]['cases']==1
    assert sources[0]['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert program_signature(native*2)!=program_signature(native)
    assert program_signature([{**native[0],'request_tokens':[10,11,14]}]) not in signatures


@pytest.mark.parametrize('family',FAMILIES)
def test_five_call_dependencies_use_prior_values_or_filesystem_state(factory,family):
    import math
    def calc(a):return {'add':lambda:a['a']+a['b'],'sub':lambda:a['a']-a['b'],
                         'mul':lambda:a['a']*a['b'],'div':lambda:a['a']//a['b']}[a['op']]()
    def listing(a):
        x=a['items'];op=a['op'];arg=a['arg']
        return {'sort':lambda:sorted(x),'desc':lambda:sorted(x,reverse=True),'rev':lambda:x[::-1],
                'uniq':lambda:sorted(set(x)),'min':lambda:min(x),'max':lambda:max(x),
                'count':lambda:x.count(arg),'kth':lambda:sorted(x,reverse=True)[arg-1]}[op]()
    for seed in range(8):
        case=recipe(factory,family,np.random.default_rng(seed),5);p=[x['arguments'] for x in case.arguments['plan']]
        if family=='numeric_varied':
            n=p[0]['args'][0];variant=p[0]['variant']
            a,b=0,1
            for _ in range(n):a,b=b,a+b
            value={'sum':n*(n+1)//2,'fact':math.factorial(n),'gcd':math.gcd(*p[0]['args']),'fib':a}[variant]
            assert p[1]['a']==value and p[2]['a']==calc(p[1])
            assert p[3]['items'][0]==p[3]['items'][2]==calc(p[2])
            assert p[4]['a']==listing(p[3])
        elif family=='list_chain':
            assert p[1]['items']==listing(p[0]) and p[2]['items']==listing(p[1])
            assert p[3]['a']==listing(p[2]) and p[4]['a']==calc(p[3])
        elif family=='spelling_varied':
            value=p[0]['word'][::-1] if p[0]['op']=='rev' else p[0]['word']
            assert p[1]['word']==value
            value=value[::-1] if p[1]['op']=='rev' else value[p[1]['arg']-1] if p[1]['op']=='at' else value
            assert p[2]['word']==value
            assert p[3]['a']==(len(value) if p[2]['op']=='len' else value.count(p[2]['arg']))
            assert p[4]['a']==calc(p[3])
        elif family=='sha_retention':
            for before,after in zip(p,p[1:]):assert bytes.fromhex(after['payload_hex'])==hashlib.sha256(bytes.fromhex(before['payload_hex'])).digest()
        elif family=='filesystem_varied':
            assert p[1]['entries']==[(0,p[0]['path'])] and p[2]['path']==p[0]['path']
            assert p[3]['path']==p[2]['path']+'x' and p[3]['text']==p[2]['text']==p[0]['text']
            assert p[4]['entries']==[(0,p[0]['path']),(1,p[3]['path'])]
        else:
            assert p[1]['path']==p[2]['path']==p[3]['path'] and p[1]['text']==p[2]['text']
            assert p[4]['entries']==[]
            if family=='big_text_filesystem':assert p[1]['text']==case.calls[0].expected
            if family=='dictionary_varied':assert p[1]['text']==factory.tokenizer.decode(case.calls[0].expected[:-1])
            if family=='json_varied':
                value=p[0]['value'];obj={value:True} if p[0]['variant']=='object' else value
                assert p[1]['text']==json.dumps(obj,separators=(',',':'))
