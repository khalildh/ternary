"""Compiled request capture from actual native roles; no provider I/O/model."""
import numpy as np
import pytest

from tfs import dns, fetch2
from tfs.provider_capture import export
from tfs.native_verify import Circuit


@pytest.fixture(scope='module')
def artifact(tmp_path_factory):
    out = tmp_path_factory.mktemp('provider_capture')/'capture'
    http = fetch2.Layout(449,395,[])
    resolver = dns.Layout(592,395,449)
    meta = export(out,resolver,http,929,maximum=64)
    return Circuit(out/'capture.npy',expected_sha256=meta['artifact_sha256']),meta,resolver,http


class Capture:
    def __init__(self, artifact):
        self.graph,self.meta,self.d,self.h = artifact
        self.state = np.zeros(self.meta['state_cells'],np.int64)
    def event(self, token=0, role=1, owner=7, ticket=1, actor=0, epoch=1,
              force=0, next_token=0, kind=1, delivered=0, delivered_ticket=0):
        row=np.r_[self.state,[kind,token,role,owner,ticket,actor,epoch,force,next_token,delivered,delivered_ticket]]
        output=self.graph.evaluate([row])[0]
        self.state=output[:-1].copy()
        return int(output[-1])


def test_dns_http_requests_preserve_bytes_scope_and_selected_address(artifact):
    c=Capture(artifact)
    assert c.event(c.d.Q4)==0
    query=b'\x00\x18query\xff'
    for i,b in enumerate(query):
        assert c.event(c.d.BYTE[b],force=int(i==len(query)-1),next_token=c.d.SEND)==0
    assert c.state[4]==1 and c.state[1]==len(query)
    assert bytes(map(int,c.state[8:8+len(query)]))==query
    pending=c.state.copy()
    c.event(kind=2,delivered=1,delivered_ticket=2)
    np.testing.assert_array_equal(c.state,pending)
    c.event(kind=2,delivered=1,delivered_ticket=1)
    assert c.state[4]==0
    c.event(c.d.IP4)
    for b in [93,184,216,34]:c.event(c.d.BYTE[b])
    c.event(c.d.GO)
    assert c.state[3]==1 and c.state[-4:].tolist()==[93,184,216,34]
    assert c.event(c.h.REQ)==0
    request=b'GET / HTTP/1.1\r\nHost: fixture.test\r\n\r\n'
    for i,b in enumerate(request):
        assert c.event(c.h.tid[b],force=int(i==len(request)-1),next_token=c.h.SEND)==0
    assert c.state[4]==2
    assert bytes(map(int,c.state[8:8+len(request)]))==request
    assert c.state[5:8].tolist()==[1,0,1]


def test_quoted_markers_wrong_actor_and_stale_address_do_not_capture(artifact):
    c=Capture(artifact)
    for role in [0,2,3,5]:
        c.event(c.d.Q4,role=role)
        assert not c.state.any()
    c.event(c.d.Q4)
    state=c.state.copy()
    c.event(c.d.Q4,actor=1)
    np.testing.assert_array_equal(c.state,state)
    c.event(c.d.BYTE[65],actor=1)
    np.testing.assert_array_equal(c.state,state)
    c.event(c.d.Q4,epoch=2)
    np.testing.assert_array_equal(c.state,state)
    assert c.event(c.h.REQ)==1  # no compiled public address has been observed
    assert c.event(c.d.IP6)==1  # IPv4-only fixture profile


def test_request_capacity_and_physical_delivery_are_bounded(artifact):
    c=Capture(artifact)
    c.event(c.d.Q4)
    for _ in range(64):assert c.event(c.d.BYTE[1])==0
    before=c.state.copy()
    assert c.event(c.d.BYTE[2])==1
    np.testing.assert_array_equal(c.state,before)
