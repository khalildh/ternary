import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('viewer_server',ROOT/'viewer/server.py');server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)


def test_request_allowlist():
    good=dict(tick=50,variant='baseline',node=674,element=488)
    assert server.validate_request(good)==good
    for change in ({'tick':0},{'tick':182},{'tick':True},{'node':878},{'element':-1},{'variant':'../source'},{'source':'evil.c'}):
        with pytest.raises(ValueError):server.validate_request({**good,**change})


def test_complete_recorded_three_backend_parity_and_intervention():
    root=ROOT/'viewer/public/traces/delegate';m=json.loads((root/'manifest.json').read_text())
    assert m['format']=='synchronized-computation-v1'
    assert m['coverage']['verified_ticks']==362
    assert m['first_divergence_tick']==50
    for name,digest in m['files'].items():
        assert server.digest(root/name)==digest
    differences=[]
    for t in range(1,182):
        pair=[json.loads((root/v/f'{t:04d}.json').read_text()) for v in ('baseline','intervention')]
        for value in pair:
            assert value['parity']['structured_lowered_native']
            assert value['parity']['raw_scalars']==171752
            for gate in value['details']:
                assert gate['lowered']==gate['native']
                if 'structured' in gate:assert gate['structured']==gate['native']
        if pair[0]['output_sha256']!=pair[1]['output_sha256']:differences.append(t)
    assert min(differences)==50
    assert m['summaries']['baseline']['answer']==m['summaries']['intervention']['answer']==['label27']
    assert m['summaries']['baseline']['skill_events'][0]['result']==26


def test_http_static_boundary_and_live_rejections():
    import threading
    import urllib.error
    import urllib.request
    http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
    http.live_config=None
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    root=f'http://127.0.0.1:{http.server_port}'
    try:
        with urllib.request.urlopen(root+'/api/status') as response:
            assert json.load(response)['live'] is False
        with urllib.request.urlopen(root+'/') as response:
            assert 'script-src' in response.headers['Content-Security-Policy']
            assert b'Computation Atlas' in response.read()
        for path in ('/traces/','/../server.py','/.private'):
            with pytest.raises(urllib.error.HTTPError) as e:urllib.request.urlopen(root+path)
            assert e.value.code==404
        request=urllib.request.Request(root+'/api/tick',data=b'{}')
        with pytest.raises(urllib.error.HTTPError) as e:urllib.request.urlopen(request)
        assert e.value.code==503
        http.live_config='not-used'
        with pytest.raises(urllib.error.HTTPError) as e:urllib.request.urlopen(request)
        assert e.value.code==400
        request=urllib.request.Request(root+'/api/tick',data=b'{}',headers={'Origin':'https://unrelated.invalid'})
        with pytest.raises(urllib.error.HTTPError) as e:urllib.request.urlopen(request)
        assert e.value.code==403
    finally:
        http.shutdown();http.server_close();thread.join()
