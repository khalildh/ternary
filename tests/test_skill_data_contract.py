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
