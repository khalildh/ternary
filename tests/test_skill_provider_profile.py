import pytest

from tfs.skill_provider_profile import NETWORK_COMPONENTS,digest,proposal,STRICT_HTTP


def fixture():
    rows=[dict(kind=kind,lo=200+index*500,S=20,dir=kind,allow=[]) for index,kind in enumerate(NETWORK_COMPONENTS)]
    rows.append(dict(kind='fs',lo=70,S=139,dir='tfs'))
    return dict(v0=70,V=4096,padding=[4095],tools=rows)


def test_positive_http_proposal_is_explicit_unbound_and_keeps_ids():
    original=fixture()
    result=proposal(original,expected_metadata_sha256=digest(original))
    assert result['enabled_capabilities']==[]
    assert result['required_reexports']==[*NETWORK_COMPONENTS,'composition']
    assert result['proposed_metadata']['V']==original['V']
    for before,after in zip(original['tools'],result['proposed_metadata']['tools']):
        assert (before['kind'],before['lo'],before['S'])==(after['kind'],after['lo'],after['S'])
        if before['kind'] in NETWORK_COMPONENTS:
            assert before['allow']==[] and after['allow']==['http://example.com']
        else:
            assert before==after
    assert 'HTTPS/TLS handshake and certificate validation' in result['profile']['unsupported']


def test_stale_config_https_and_premature_enable_are_rejected():
    original=fixture()
    with pytest.raises(ValueError,match='approved snapshot'):
        proposal(original,expected_metadata_sha256='f'*64)
    for changes in (dict(origins=['https://example.com']),dict(status='enabled')):
        with pytest.raises(ValueError):
            proposal(original,expected_metadata_sha256=digest(original),profile={**STRICT_HTTP,**changes})
