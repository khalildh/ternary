import json

import pytest

from scripts.research_dictionary import encyclopedia as E
from scripts.research_dictionary.measure import read_entries


def test_fixture_preserves_dictionary_and_aliases():
    rows=E.articles();combined=E.combined(rows)
    assert len(rows)==50 and len(combined)==150 and len(set(combined.values()))==100
    assert all(combined[w]==t for w,t in read_entries().items())
    for row in rows:
        assert 30<=len(row['text'].split())<=120
        assert combined[E.key(row['title'])]==row['text']
        for alias in row['aliases']: assert combined[E.key(alias)]==row['text']


def test_article_families_and_aliases_stay_together():
    rows=E.articles();splits=E.split_families(rows)
    assert splits==E.split_families(list(reversed(rows)))
    assert {k:len(v) for k,v in splits.items()}==dict(train=35,valid=5,test=10)
    assert not set(splits['train']).intersection(splits['test'])
    assert len(set(sum(splits.values(),[])))==50
    cases=E.policy_cases(dict(family_splits=splits))
    assert sum(c['heldout'] and not c['alias'] for c in cases)==20
    assert sum(c['heldout'] and c['alias'] for c in cases)==10
    assert sum(not c['heldout'] for c in cases)==6
    assert all(c['family'] in splits['test'] for c in cases if c['heldout'])


def test_duplicate_alias_or_id_is_rejected(tmp_path):
    a=dict(id='a',title='first',aliases=['shared'],text='A body.')
    for b in [dict(id='b',title='second',aliases=['shared'],text='Another body.'),
              dict(id='a',title='second',aliases=[],text='Another body.'),
              dict(id='b',title='second',aliases=[],text=' ')]:
        path=tmp_path/'bad.jsonl';path.write_text(json.dumps(a)+'\n'+json.dumps(b)+'\n')
        with pytest.raises(ValueError): E.articles(path)


def test_rendering_keeps_actual_selected_title_and_missing_result():
    class Tokens:
        names={'<|define|>':10,'<|dict_eq|>':11,'<|dict_done|>':12,'<|dict_none|>':13}
        def token_to_id(self,s):return self.names[s]
        def decode(self,ids,**_):return ''.join({1:' encyclopedia ',2:'wrong title',3:'Stored body.'}.get(i,'') for i in ids)
    tok=Tokens()
    answer=E.render_reply(tok,[10,1,2,11,3,12])
    assert answer==dict(title='wrong title',selected_key='encyclopedia wrong title',text='Stored body.',complete=True)
    assert E.render_reply(tok,[10,1,2,11,13])['text']=='Entry not found.'
    assert E.render_reply(tok,[10,1,2,11,3,12,10,2,11,13])['text']=='Stored body.'
    assert E.render_reply(tok,[10,1,2,11,3])['complete'] is False


def test_extension_rejects_other_skill_schemas_before_writing(tmp_path):
    source=tmp_path/'source';source.mkdir();out=tmp_path/'output'
    (source/'tools.json').write_text(json.dumps(dict(tools=[dict(kind='dictionary'),dict(kind='calc')])))
    with pytest.raises(ValueError,match='offset-aware'):
        E.prepare(source,out)
    assert not out.exists()
