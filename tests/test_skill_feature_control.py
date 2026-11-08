"""Feature control is part of serialized trit computation, including head inputs."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from tfs.feature_control import filesystem_controls
from tfs.native import export_net


def fixture():
    # Four token features, one positional feature, one constant and two outputs.
    return SimpleNamespace(TREAL=4, n=8, nb=2, fw=np.arange(4), fnames=['code0', 'code1', 'MARK', 'END'],
        pw=[4], pnames=['pos'], cw=[5], cv=[1], op_w=[6, 7], op_d=[1, 2],
        op_l=(np.array([0, 0, 1]), np.array([0, 2, 6]), np.array([1, 1, 1])),
        op_g=(np.array([0, 1]), np.array([5, 5]), np.array([1, 1])),
        out_w=[6], fire_w=7, notfire_w=5, names={'payload': 0}, heads=[],
        ftable=np.array([[-1,-1,0,0],[1,-1,1,0],[-1,1,1,1],[1,1,0,0]], np.int64),
        pos_features=lambda positions: np.asarray(positions).reshape(-1,1))


def values(path, token, control):
    a = np.load(path)
    x = np.zeros(a[1], np.int64)
    for i in range(a[13]):
        x[a[a[12]+2*i]] = a[a[12]+2*i+1]
    for i in range(a[5]):
        x[a[a[11]+i]] = a[a[14]+token*a[5]+i]
    for i, v in enumerate([token, control]):
        x[a[a[16]+i]] = v
    for depth in range(1, a[2]+1):
        for row in range(a[4]):
            p = a[10]+6*row
            if a[p] != depth:
                continue
            sums = []
            for ptr, length in ((a[p+2],a[p+3]),(a[p+4],a[p+5])):
                sums.append(sum(a[ptr+2*i+1]*x[a[ptr+2*i]] for i in range(length)))
            x[a[p+1]] = sums[0]*max(sums[1],0)
    return x


def test_permission_gates_controls_preserves_raw_token_code(tmp_path):
    net = fixture()
    p = tmp_path/'net.npy'
    meta = export_net(net,p,device_token=True,control_features=filesystem_controls(net),extra_outputs=['payload'])
    assert meta['interface']['control_input'] == 1
    assert meta['interface']['extra_outputs'] == {'payload': 3}
    assert json.loads(p.with_suffix('.json').read_text()) == meta
    for t in range(4):
        enabled, literal = values(p,t,1), values(p,t,0)
        np.testing.assert_array_equal(enabled[:4],net.ftable[t])
        np.testing.assert_array_equal(literal[:2],net.ftable[t,:2])
        np.testing.assert_array_equal(literal[2:4],0)
        assert literal[6] == net.ftable[t,0]
        assert enabled[6] == net.ftable[t,0]+net.ftable[t,2]


def test_coefficient_lowering_waits_for_guarded_feature(tmp_path):
    net = fixture()
    net.heads = [SimpleNamespace(depth=1,hd=1,q=([0],[2],[2]),k=([0],[3],[-3]),
                                  v=[0],o=[7],name='test')]
    path = tmp_path/'net.npy'
    export_net(net,path,device_token=True,control_features=filesystem_controls(net))
    a = np.load(path)
    # Head and every coefficient-lowering op follow the feature ReGLUs.
    assert a[a[9]] == 4
    assert min(a[a[10]+6*i] for i in range(a[4]) if a[a[10]+6*i+1] not in (2,3)) >= 2
    for i in range(a[4]):
        p = a[10]+6*i
        if a[p] == 1:
            assert a[p+1] in (2,3)


def test_control_declaration_rejects_raw_code_and_unknown_outputs(tmp_path):
    with pytest.raises(ValueError,match='raw token code'):
        export_net(fixture(),tmp_path/'bad.npy',control_features=['code0'])
    with pytest.raises(ValueError,match='absent'):
        export_net(fixture(),tmp_path/'bad.npy',extra_outputs=['missing'])
