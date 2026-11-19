"""Check every framed corpus ID against the runtime wire layout, without a model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(data):
    ids=np.load(data/'legacy_ids.npy');mode=np.load(data/'native_mode.npy')
    roles=np.load(data/'source_roles.npy');offsets=np.load(data/'legacy_offsets.npy')
    symbols=np.load(data/'symbols.npy');labels=np.load(data/'labels.npy');controls=np.load(data/'controls.npy')
    native=np.flatnonzero(mode==1);values=ids[native];starts=offsets[native]
    np.testing.assert_array_equal(offsets[native+1]-starts,np.full(len(native),5))
    expected=np.column_stack((256+(controls[values]!=0),259+values%256,259+(values//256)%256,259+values//65536,np.full(len(native),258)))
    actual=symbols[starts[:,None]+np.arange(5)]
    np.testing.assert_array_equal(actual,expected)
    forced=native[roles[native]==1]
    assert (labels[offsets[forced,None]+np.arange(5)]==-1).all()
    docs=np.load(data/'documents.npy');ends=np.load(data/'prompt_end.npy')
    for doc,end in zip(docs,ends):
        begin=int(doc[0]);end=int(end)
        assert ids[begin]==0 and ids[begin+1]==2 and ids[end-2]==4 and ids[end-1]==3
        # Runtime starts at collapsed BOS515, then feeds every actual prompt
        # piece. Alignment windows collapse the same initial five-symbol BOS.
        runtime=np.r_[515,np.concatenate([symbols[offsets[i]:offsets[i+1]] for i in range(begin+1,end)])]
        teacher=np.r_[515,symbols[int(doc[2])+5:offsets[end]]]
        np.testing.assert_array_equal(runtime,teacher)
    return dict(path=str(data),legacy_ids=len(ids),frames=len(native),forced_frames=len(forced),
        all_wire_frames_exact=True,all_forced_frame_labels_masked=True,
        prompt_prefixes_equal=len(docs),
        input_sha256={name:hashlib.sha256((data/name).read_bytes()).hexdigest() for name in
                      ['legacy_ids.npy','native_mode.npy','source_roles.npy','legacy_offsets.npy','symbols.npy','labels.npy','controls.npy','documents.npy','prompt_end.npy']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('plan',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    plan=json.loads(a.plan.read_text());valid=Path(plan['mixed_valid'])
    ids=np.load(valid/'legacy_ids.npy');ends=np.load(valid/'prompt_end.npy');offsets=np.load(valid/'legacy_offsets.npy');symbols=np.load(valid/'symbols.npy')
    i=int(ends[plan['workflow_offset']]);token=int(ids[i])
    report=dict(corpora=[audit(Path(plan[key])) for key in ['mixed','mixed_valid']],
        first_reference_native_id=token,first_reference_frame=symbols[offsets[i]:offsets[i+1]].tolist(),
        actual_generated_frame=[257,261,258,257,261],
        violations=[dict(slot=2,actual=258,expected='ID digit259..514'),
                    dict(slot=3,actual=257,expected='ID digit259..514'),dict(slot=4,actual=261,expected='terminator258')],
        scope='CPU wire-layout/provenance audit; no model, native skill execution or constrained generation')
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='corpora'}))


if __name__=='__main__':main()
