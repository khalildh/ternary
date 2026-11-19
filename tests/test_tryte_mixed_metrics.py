import numpy as np
from experiments.tryte_hnet.mixed_metrics import workflow_metrics


def fixture(tmp_path):
    data=tmp_path/'data';out=tmp_path/'out';data.mkdir();out.mkdir()
    # A supplied prompt followed by one model frame, one exact forced result,
    # one prose byte, then actual END. The scoring fixture never runs a model.
    arrays={'documents':[[0,5,0,25]],'prompt_end':[1], 'legacy_ids':[0,6,7,8,4],
        'native_mode':[1,1,1,0,1],'source_roles':[0,0,1,0,0],
        'legacy_offsets':[0,5,10,15,16,21],
        'symbols':[257,259,259,259,258,257,265,259,259,258,257,266,259,259,258,97,257,263,259,259,258],
        'controls':[1]*9}
    for name,value in arrays.items():np.save(data/(name+'.npy'),np.array(value,np.int64))
    trace=np.zeros((3,24),np.int64);trace[:,:2]=[[6,0],[7,1],[4,0]]
    np.save(out/'trace_0.npy',trace);np.save(out/'cases.npy',[[0,1,3,3,1,1,0,.1,.2,21,3,1]])
    np.save(out/'ledger_0.npy',[1,1,0,1,0,1,1,0,2]);np.save(out/'prose_0.npy',[[97,0,0,2,15]])
    np.save(out/'symbols_0.npy',[[257,265,259,259,258],[257,266,259,259,258],[257,263,259,259,258]])
    np.save(out/'rejected_0.npy',[-1]*5)
    return data,out


def test_exact_native_prose_and_actual_stop(tmp_path):
    data,out=fixture(tmp_path);case=workflow_metrics(data,out)['cases'][0]
    assert case['strict_complete_reference'] and case['successful_compiled_tickets']==1
    assert case['consumed_model_frames']==2 and case['consumed_forced_frames']==1
    assert case['structurally_valid_assembled_frames']==3 and case['exact_native_prefix_events']==3
    values=np.load(out/'cases.npy');values[0,5]=0;np.save(out/'cases.npy',values)
    assert not workflow_metrics(data,out)['cases'][0]['strict_complete_reference']


def test_malformed_or_wrong_result_is_not_success(tmp_path):
    data,out=fixture(tmp_path);trace=np.load(out/'trace_0.npy');trace[1,0]=6;np.save(out/'trace_0.npy',trace)
    frames=np.load(out/'symbols_0.npy');frames[0,4]=259;np.save(out/'symbols_0.npy',frames)
    case=workflow_metrics(data,out)['cases'][0]
    assert not case['strict_complete_reference'] and case['exact_native_prefix_events']==1
    assert case['structurally_valid_assembled_frames']==2
