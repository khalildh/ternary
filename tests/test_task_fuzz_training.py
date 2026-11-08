"""Full-vocabulary integration keeps PR289's narrow compiled scope explicit."""
import numpy as np
import pytest
from tfs import task_fuzz as F,tools as TL
from tfs.native import export_composition
from tfs.task_fuzz_training import FullToolsetVerifier,CompositionVerifier


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    step=tmp_path_factory.mktemp('fuzzer-full')
    ts=TL.Toolset.plan(300,['fs','calc','sort','json'])
    ts.export(step,log=lambda *_:None)
    ts.get('json').load(step/ts.get('json').dirname)
    comp=step/'composition.npy';export_composition(ts,comp,capacity=512)
    return ts,step,comp


def test_batched_graphs_match_incremental_and_full_routing(full):
    ts,step,comp=full
    batch=FullToolsetVerifier(ts,step,composition=comp)
    incremental=FullToolsetVerifier(ts,step,composition=comp,vectorized=False)
    encode=lambda text:[b+1 for b in text.encode()]
    for split in F.SPLITS:
        case=next(c for c in F.generate(12,split,seed=7) if c['mode']!='delegated')
        a=F.execute(case,ts,encode,batch);b=F.execute(case,ts,encode,incremental)
        assert a['document']==b['document']
        assert a['verification']['compiled_arbitration_routing_checked']
        assert a['verification']['compiled_components']==['calc','sort']
        assert not a['verification']['passive_compiled_graphs_replayed']
        assert a['verification']['full_mask_reference_guard']


def test_full_guard_rejects_passive_controls_and_bad_supervision(full):
    ts,step,comp=full;verifier=FullToolsetVerifier(ts,step,composition=comp)
    w=F.WitnessWriter(ts);w.put([0]);w.put([ts.get('fs').lay.READ,1,ts.get('fs').lay.END],True)
    with pytest.raises(AssertionError,match='passive component control'):
        verifier.verify(w)
    w=F.WitnessWriter(ts);w.put([0]);w.put(ts.get('calc').lay.call(1,'add',2),True)
    forced=next(i for i in range(1,len(w.ids)) if w.expected[i-1] is not None)
    w.mask[forced]=1
    with pytest.raises(AssertionError,match='forced token marked'):
        verifier.verify(w)
    w.mask[forced]=0;w.expected[-2]=123
    with pytest.raises(AssertionError,match='oracle witness differs'):
        verifier.verify(w)


def test_original_full_toolset_guard_is_not_weakened(full,tmp_path):
    ts,_,_=full
    with pytest.raises(ValueError,match='silently omitted'):
        F.CompiledVerifier(ts,tmp_path)
