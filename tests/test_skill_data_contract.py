import pytest
from tfs.skill_data_contract import Ledger

H = '0' * 64
F = '1' * 64


def source(**kw):
    return dict(profile_sha256=H, tokenizer_sha256=H, source_manifest_sha256=H,
                kind='skill', family_sha256=F, split_axis='dag', **kw)


def test_auxiliary_source_cannot_reintroduce_heldout_graphs():
    ledger = Ledger(H, H, heldout_families={F: 'test'})
    with pytest.raises(ValueError, match='held-out graph'):
        ledger.add('2'*64, 'train', source())
    ledger.add('2'*64, 'test', source())
    with pytest.raises(ValueError, match='duplicate'):
        ledger.add('2'*64, 'test', source())


def test_dictionary_aliases_and_composed_facts_follow_body_split():
    ledger = Ledger(H, H, entity_splits={'body7': 'test'})
    item = source(entity_ids=['body7']); item['split_axis'] = 'entity'
    ledger.add('2'*64, 'test', item)
    item = source(entity_ids=['body7'])  # A file/actor composition carrying the same fact.
    with pytest.raises(ValueError, match='body/alias'):
        ledger.add('3'*64, 'train', item)
    assert ledger.summary()['documents'] == 1


def test_native_actor_tokens_and_language_replay_are_explicit():
    ledger = Ledger(H, H)
    item = source(); item['kind'] = 'actor'; item['structured_event_witness'] = True
    with pytest.raises(ValueError, match='event witnesses'):
        ledger.add('2'*64, 'train', item)
    item.pop('structured_event_witness')
    with pytest.raises(ValueError, match='native token'):
        ledger.add('2'*64, 'train', item)
    item['native_token_replay'] = True
    ledger.add('2'*64, 'train', item)
    item = source(); item['kind'] = 'language'
    with pytest.raises(ValueError, match='synthetic'):
        ledger.add('3'*64, 'train', item)


def test_sealed_retention_documents_are_excluded_from_every_sft_split():
    ledger=Ledger(H,H,retention_manifest_sha256='9'*64,retention_document_hashes=['8'*64])
    for split in ('train','valid','test'):
        with pytest.raises(ValueError,match='sealed retention document'):
            ledger.add('8'*64,split,source())
    ledger.add('2'*64,'train',source())
    assert ledger.summary()['retention_excluded_documents']==1
    assert ledger.summary()['retention_manifest_sha256']=='9'*64
    with pytest.raises(ValueError,match='retention manifest'):
        Ledger(H,H,retention_document_hashes=['8'*64])


def test_second_evaluation_suite_and_original_source_identity_cannot_be_bypassed():
    ledger=Ledger(H,H,retention_manifest_sha256='9'*64,retention_document_hashes=['8'*64],
                  evaluation_manifests={'assistant_validation_v1':'7'*64},evaluation_document_hashes=['6'*64])
    for split in ('train','valid','test'):
        with pytest.raises(ValueError,match='sealed evaluation document'):
            ledger.add('6'*64,split,source())
        with pytest.raises(ValueError,match='source document'):
            ledger.add('5'*64,split,source(source_document_sha256='6'*64))
    assert ledger.summary()['total_excluded_documents']==2


def test_whole_document_exclusion_has_one_canonical_bos_eot_identity():
    from tfs.skill_data_contract import document_sha256
    assert document_sha256([11,12,0])==document_sha256([0,11,12],'chat-v1-bos')
    for values in ([11,12],[-1,12,0],[0,11,12,0]):
        with pytest.raises(ValueError):document_sha256(values)


def test_primitive_arguments_are_disjoint_while_composed_dag_holds_stay_mandatory():
    ledger=Ledger(H,H,heldout_families={'9'*64:'test'})
    item=source(argument_sha256='7'*64);item['split_axis']='argument'
    ledger.add('2'*64,'train',item)
    with pytest.raises(ValueError,match='arguments cross'):
        ledger.add('3'*64,'valid',item)
    item['argument_sha256']='8'*64
    ledger.add('3'*64,'valid',item)
    item['family_sha256']='9'*64
    with pytest.raises(ValueError,match='held-out graph'):
        ledger.add('4'*64,'train',item)


def test_every_composed_leaf_is_disjoint_from_primitive_and_auxiliary_sources():
    ledger=Ledger(H,H)
    primitive=source(argument_sha256='7'*64,leaf_argument_sha256s=['6'*64]);primitive['split_axis']='argument'
    ledger.add('2'*64,'train',primitive)
    composed=source(leaf_argument_sha256s=['5'*64,'6'*64])
    with pytest.raises(ValueError,match='composed leaf arguments cross'):
        ledger.add('3'*64,'test',composed)
    assert ledger.summary()['documents']==1 and ledger.summary()['leaf_argument_groups']==1


def test_canonical_document_hash_goldens_pin_exact_bytes_and_rejected_frames():
    import json
    from pathlib import Path
    import numpy as np
    from tfs.skill_data_contract import document_sha256
    fixtures=json.loads((Path(__file__).parents[1]/'docs/canonical_document_hash_v1.json').read_text())['fixtures']
    for row in fixtures:
        assert np.asarray(row['ids'],dtype='<u4').tobytes().hex()==row['input_uint32_le_hex']
        if row['accepted']:assert document_sha256(row['ids'],row['framing'])==row['sha256']
        else:
            with pytest.raises(ValueError):document_sha256(row['ids'],row['framing'])
