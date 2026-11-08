import numpy as np
import pytest

from tfs.native import export_net,write_artifact
from tfs.native_verify import Circuit
from test_skill_feature_control import fixture,values


def test_normalized_guarded_features_use_exact_serialized_weights(tmp_path):
    path=tmp_path/'guarded.npy'
    meta=export_net(fixture(),path,device_token=True,control_features=['MARK','END'],extra_outputs=['payload'])
    net=Circuit(path,expected_sha256=meta['sha256'])
    a=np.load(path);outputs=a[a[18]:a[18]+a[19]]
    for permission in (0,1):
        rows=np.array([[token,permission] for token in range(4)],np.int64)
        expected=np.array([values(path,token,permission)[outputs] for token,permission in rows])
        np.testing.assert_array_equal(net.evaluate(rows),expected)
    with pytest.raises(ValueError,match='hash differs'):
        Circuit(path,expected_sha256='0'*64)


def test_batched_attention_matches_original_compiled_calculator(tmp_path):
    from tfs import tools
    tool=tools.Toolset.plan(70,['calc']).get('calc')
    source=tmp_path/'calc';tool.export(source);tool.load(source)
    path=tmp_path/'calc.npy'
    meta=export_net(tool.net,path,capacity=128,device_token=True,
                    control_features=[name for name in tool.net.fnames if not name.startswith('code')])
    lay=tool.lay
    tokens=[0,*lay.call(12,'add',34),*lay.number(46),lay.DONE]
    reference=tool.net.forward(tokens)
    expected=np.column_stack([reference['code'],reference['fire'],reference['notfire']])
    normalized=Circuit(path,expected_sha256=meta['sha256'],code_bits=tool.net.nb)
    np.testing.assert_array_equal(normalized.evaluate(np.column_stack([tokens,np.ones(len(tokens),np.int64)])),expected)
    normalized.term_chunk=1
    np.testing.assert_array_equal(normalized.evaluate(np.column_stack([tokens,np.ones(len(tokens),np.int64)])),expected)


def test_sparse_integer_attention_matches_dense_reference_with_soft_ties(tmp_path):
    pytest.importorskip('scipy')
    from types import SimpleNamespace
    from tfs import net as N
    path=tmp_path/'dummy.npy';meta=write_artifact(path,wires=2,constants=[(0,1)],inputs=[1],outputs=[0,0],capacity=1)
    circuit=Circuit(path,expected_sha256=meta['sha256'])
    rng=np.random.default_rng(9);T=67
    q=np.zeros((T,256),np.int64);k=np.zeros_like(q)
    q[:,:5]=rng.integers(-3,4,(T,5));k[:,:5]=rng.integers(-3,4,(T,5))
    v=rng.integers(-4,5,(T,7));mask=np.tril(np.ones((T,T),bool))
    head=SimpleNamespace(hd=256,scale=1024)
    actual=circuit.attend(head,q,k,v,mask)
    expected=N.Net.attend(circuit,head,q,k,v,mask)
    for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)


def test_large_reused_wire_workspace_preserves_cross_record_values(tmp_path):
    path=tmp_path/'reuse.npy'
    meta=write_artifact(path,wires=20000,constants=[(0,7)],inputs=[1],outputs=[0,1],capacity=1)
    circuit=Circuit(path,expected_sha256=meta['sha256'])
    for count,value in ((65,11),(91,19),(67,23)):
        rows=np.full((count,1),value,np.int64)
        np.testing.assert_array_equal(circuit.evaluate(rows),np.column_stack([np.full(count,7),rows[:,0]]))


def test_large_readout_is_selected_and_allocation_bounds_precede_work(tmp_path):
    path=tmp_path/'large-output.npy'
    meta=write_artifact(path,wires=2,constants=[(0,7)],inputs=[1],outputs=[0]*1000,capacity=1)
    circuit=Circuit(path,expected_sha256=meta['sha256'],max_work_bytes=4096)
    inputs=np.zeros((4,1),np.int64)
    with pytest.raises(ValueError,match='output map requires explicit'):
        circuit.evaluate(inputs)
    np.testing.assert_array_equal(circuit.evaluate(inputs,output_indices=[3,9]),np.full((4,2),7))
    np.testing.assert_array_equal(circuit.evaluate(np.zeros((100,1),np.int64),output_indices=[3]),np.full((100,1),7))
    np.testing.assert_array_equal(circuit.evaluate(np.zeros((300,1),np.int64),output_indices=[3]),np.full((300,1),7))
    with pytest.raises(ValueError,match='work budget exceeded'):
        circuit.inputs(np.zeros((300,1),np.int64))
