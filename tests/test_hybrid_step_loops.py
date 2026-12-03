import numpy as np
from triadic.step_loops import GraphTrainer, structured_batch, integer_matmuls, state_hash
from triadic.hybrid_step_loops import hybrid_predictions, internal_predictions, HybridTrainer


def test_uninterrupted_and_long_chunk_match_direct_forward():
    tr=GraphTrainer(9,iterations=4,batch=2,trace=False)
    x,y,z,_,_=structured_batch(np.random.default_rng(4),batch=2,iterations=4)
    before=state_hash(tr)
    with integer_matmuls():
        f=tr.forward_trace(x,y,z)
        expected=np.stack([h['logits'].reshape(2,17,16)[:,-1].argmax(-1) for h in f['heads']])
        for interval in (0,4,8):
            np.testing.assert_array_equal(hybrid_predictions(tr,x,y,z,interval=interval),expected)
    assert state_hash(tr)==before
    assert tr.iterations==4 and tr.alpha==32768


def test_resets_use_predictions_not_labels_and_preserve_input():
    tr=GraphTrainer(2,iterations=4,batch=2,trace=False)
    x,y,z,_,_=structured_batch(np.random.default_rng(3),batch=2,iterations=7)
    original=x.copy();bad=y.copy();keep=bad>=0;bad[keep]=(bad[keep]+5)%16
    with integer_matmuls():
        for interval in (1,2,4,8):
            a=hybrid_predictions(tr,x,y,z,interval=interval)
            b=hybrid_predictions(tr,x,bad,z,interval=interval)
            np.testing.assert_array_equal(a,b)
        tr.iterations=1;current=x.copy();manual=[]
        for r in range(7):
            f=tr.forward_trace(current,y[r:r+1],z)
            pred=f['logits'].reshape(2,17,16)[:,-1].argmax(-1)
            manual.append(pred);current.reshape(2,17)[:,-1]=pred
        tr.iterations=4
        np.testing.assert_array_equal(hybrid_predictions(tr,x,y,z,interval=1),np.stack(manual))
    np.testing.assert_array_equal(original,x)
    assert tr.alpha==32768 and tr.iterations==4


def test_internal_resets_match_external_chunk_boundaries_without_label_leakage():
    tr=HybridTrainer(3,iterations=4,batch=2,trace=False)
    x,y,z,_,_=structured_batch(np.random.default_rng(6),batch=2,iterations=13)
    bad=y.copy();keep=bad>=0;bad[keep]=(bad[keep]+1)%16
    before=state_hash(tr)
    with integer_matmuls():
        for interval in (0,1,2,4,8):
            external=hybrid_predictions(tr,x,y,z,interval=interval)
            internal=internal_predictions(tr,x,y,z,interval=interval)
            wrong_labels=internal_predictions(tr,x,bad,z,interval=interval)
            np.testing.assert_array_equal(internal,external)
            np.testing.assert_array_equal(internal,wrong_labels)
    assert state_hash(tr)==before and tr.reset_interval==0 and tr.iterations==4
