"""Independent protocol/source/mask expectations; no GPU or model allocations."""
import json

import numpy as np
import pytest

from tfs import tools
from tfs.native_trace import Description,Trace
from tfs.skill_manifest import digest
from tfs.native_cases import OrdinaryEncoder


def description(tmp_path):
    ts=tools.Toolset.plan(512,['fs','calc','json','echo'])
    order=['fs','calc','json','echo'];caps=dict(zip(order,range(len(order))))
    catalog=dict(capability_order=order,capability_ids=caps,component_capability=caps)
    catalog['sha256']=digest(catalog)
    profile=tmp_path/'profile';codec=profile/'codec';codec.mkdir(parents=True)
    byte_ids=np.arange(64,320,dtype=np.int64)
    spans=np.zeros((ts.V,2),np.int64)
    spans[byte_ids,0]=np.arange(256);spans[byte_ids,1]=1
    np.save(codec/'byte_token_ids.npy',byte_ids)
    np.save(codec/'token_piece_offsets.npy',spans)
    np.save(codec/'token_piece_bytes.npy',np.arange(256,dtype=np.uint8))
    (profile/'manifest.json').write_text(json.dumps(dict(version=2,path_bytes=64,vocabulary=ts.V,
        token_lo=ts.get('fs').lo,capability_id=0,component_id=ts.tools.index(ts.get('fs')),payload_bytes=128)))
    return Description(ts,catalog,available=[1]*4,blocked_ranges=[(450,451)],fs_profile=profile)


def test_fs_list_paths_are_control_enabled_but_read_payloads_are_opaque(tmp_path):
    d=description(tmp_path);t=Trace(d);l=t.fs.lay
    t.feed(0)
    t.put([l.WRITE,64+ord('k'),l.TEXT,64+ord('v'),l.END],trained=True)
    t.put([l.LIST,l.END],trained=True)
    t.put([l.READ,64+ord('k'),l.END],trained=True)
    assert [call['operation'] for call in t.finish()['calls']]==[0,2,1]
    physical=[(row,perm) for row,perm in t.fs.inputs if row==64+ord('k')]
    assert physical==[(64+ord('k'),0),(64+ord('k'),1),(64+ord('k'),0)]
    assert t.fs.inputs[0]==[0,1]
    payload=next(row for row in t.rows if row['role']==1 and row['token']==64+ord('v'))
    assert payload['current_copy']==1 and payload['current_actor_enable']==0
    list_path=next(row for row in t.rows if row['role']==1 and row['token']==64+ord('k'))
    assert list_path['current_copy']==0


def test_forbidden_and_forced_targets_cannot_be_policy_labels(tmp_path):
    d=description(tmp_path);t=Trace(d);t.feed(0)
    with pytest.raises(ValueError,match='unreachable'):t.feed(450,trained=True)
    l=d.ts.get('calc').lay
    t.put(l.call(3,'add',4)[:-1],trained=True)
    t.feed(l.EQ,trained=True)
    with pytest.raises(ValueError,match='pending'):t.feed(l.number(7)[0],trained=True)
    t.drain()
    assert t.finish()['forced_tokens']==2


def test_model_origin_can_be_opaque_without_clocking_a_tool_or_spending_a_call(tmp_path):
    d=description(tmp_path);t=Trace(d);t.feed(0)
    l=d.ts.get('calc').lay
    before={cap:len(rows) for cap,rows in t.inputs.items()}
    t.feed(l.CALC,role=0,outer=0)
    assert not t.calls and before=={cap:len(rows) for cap,rows in t.inputs.items()}
    assert not np.any(t.rows[-1]['clocks']) and t.rows[-1]['update']==0
    t.put(l.call(1,'add',2),trained=True)
    assert len(t.finish()['calls'])==1


def test_native_json_mask_rejects_unreachable_grammar_targets_and_counts_one_call(tmp_path):
    d=description(tmp_path);t=Trace(d);t.feed(0);l=d.ts.get('json').lay
    t.put([l.BEGIN],trained=True)
    with pytest.raises(ValueError,match='unreachable'):t.feed(l.COMMA,trained=True)
    t.put([l.TRUE,l.END],trained=True)
    assert t.finish()['forced_tokens']==0 and len(t.calls)==1


def test_fifth_opener_is_evaluation_input_not_a_positive_training_label(tmp_path):
    d=description(tmp_path);t=Trace(d);t.feed(0);l=d.ts.get('calc').lay
    for _ in range(4):t.put(l.call(1,'add',2),trained=True)
    before=len(t.inputs[1])
    with pytest.raises(ValueError,match='conformance-only'):t.feed(l.CALC,trained=True)
    assert len(t.inputs[1])==before and len(t.calls)==4


def test_literal_encoder_borrows_model_and_restores_special_recognition():
    from types import SimpleNamespace
    from tokenizers import Tokenizer,models
    text='<|actor|>'
    tokenizer=Tokenizer(models.BPE({c:i for i,c in enumerate(sorted(set(text)))},merges=[]))
    tokenizer.add_special_tokens([text])
    normal=tokenizer.encode(text).ids
    ordinary=OrdinaryEncoder(SimpleNamespace(tok=tokenizer))
    literal=ordinary.encode(text).ids
    assert literal!=normal and ''.join(tokenizer.id_to_token(i) for i in literal)==text
    assert not tokenizer.encode_special_tokens and tokenizer.encode(text).ids==normal
    with pytest.raises(TypeError):ordinary.encode(None)
    assert not tokenizer.encode_special_tokens and tokenizer.encode(text).ids==normal


def test_finite_program_and_json_argument_domains_are_reserved_before_sampling():
    from tfs.native_corpus import FINITE,JSON_ARRAYS
    for variant,parts in FINITE.items():
        train,valid,test=(set(parts[name]) for name in ('train','valid','test'))
        assert train and valid and test and not(train&valid or train&test or valid&test)
        assert train|valid|test==set(range(1,10 if variant in ('fact','divzero') else 20))
    assert len({str(values) for values in JSON_ARRAYS})==27
    from tfs.native_cases import Factory
    with pytest.raises(ValueError,match='frozen candidate operand bounds'):
        Factory.__new__(Factory).big('mul',1000000,2)


def test_sibling_clocks_follow_shared_capability_without_opaque_clocking(tmp_path):
    d=description(tmp_path)
    # A synthetic sibling isolates the bookkeeping from graph construction.
    # Current24's find_mask shares find's capability in the same manner.
    d.names.append('echo_copy');d.caps.append(d.caps[d.components[3]])
    t=Trace(d);t.feed(0)
    assert t.rows[-1]['clocks'][d.components[3]]==t.rows[-1]['clocks'][-1]==1
    t.feed(100,role=3,outer=0)
    assert not np.any(t.rows[-1]['clocks'])
    t.put([d.tools[3].lay.RES],trained=True)
    for row in t.rows[2:]:
        assert row['clocks'][d.components[3]]==row['clocks'][-1]==1


def test_candidate_replay_checks_arguments_and_forced_provenance(tmp_path):
    import copy
    from scripts.stage1_verify_workflow_candidates import trace_record
    d=description(tmp_path);t=Trace(d);t.feed(0,channel='prompt')
    tokens=d.ts.get('calc').lay.call(3,'add',4)
    t.put(tokens,trained=True)
    call=t.calls[0]
    record=dict(prompt=[0],teacher=t.ids[1:],teacher_mask=t.mask[1:],native_program=[dict(
        capability=call['capability'],operation=call['operation'],request_tokens=tokens,
        forced_results=[r['token'] for r in t.rows if r['role']==1])])
    assert trace_record(record,d).finish()['calls'][0]['status']==1
    bad=copy.deepcopy(record);bad['native_program'][0]['request_tokens']=[]
    with pytest.raises(ValueError,match='arguments differ'):trace_record(bad,d)
    bad=copy.deepcopy(record);bad['native_program'][0]['forced_results']=[]
    with pytest.raises(ValueError,match='forced result differs'):trace_record(bad,d)
    bad=copy.deepcopy(record);bad['teacher_mask'][0]=0
    with pytest.raises(ValueError,match='forced provenance'):trace_record(bad,d)
