"""Whole-conversation checks of all regenerated modes against tensor and legacy execution."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .packed_reglu import PackedNetwork
from .tensor_recurrence import Graph
from .recurrent_actor import Run
from . import actor_mid_data as D
from .reglu_weights import ensure, WEIGHTS, _sha256


def validate(root):
    root = Path(root)
    legacy = ensure(root/'legacy40', manifest_path=WEIGHTS/'manifest-round40.json')
    rows = []
    for mode in ('inline','token','zero'):
        old = PackedNetwork.load(legacy/(mode+'.npz'))
        graph = Graph.load(root/'graphs'/mode)
        class Checked(PackedNetwork):
            def step(self, flat):
                actual = super().step(flat)
                np.testing.assert_array_equal(actual, old.step(flat), err_msg='legacy '+mode)
                state = {k:flat[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape'])
                         for k,v in self.layout.items()}
                state, observers = graph(state)
                expected = np.concatenate([np.asarray(state[k],np.int64).ravel() for k in self.layout]+
                    [np.asarray(observers[k],np.int64).ravel() for k in self.observer_layout])
                np.testing.assert_array_equal(actual, expected, err_msg='structured '+mode)
                self.checked += len(actual); self.digest.update(actual.astype('<i8').tobytes())
                return actual
        net = Checked.load(root/(mode+'.npz'))
        for k,v in old.fresh().items():
            np.testing.assert_array_equal(v, net.fresh()[k])
        jobs = [(('leaf',2,3,0),0),(('chain',2,3,0,4),0),(('siblings',4,7,1,2,9),0)]
        if mode != 'zero': jobs.append((('chain',2,3,0,4),1))
        for case, delta in jobs:
            net.checked=0; net.digest=hashlib.sha256()
            run=Run(net);run.state['intervention_delta'][:]=delta
            run.run(D.prompt(case), net.meta['capacity'])
            if not run.regs['halt'] or int(run.state['fault'][0]):
                raise RuntimeError('release conversation did not halt cleanly')
            row=dict(mode=mode,case=case,delta=delta,ticks=run.ticks,raw_scalars=net.checked,
                exact_legacy=True,exact_structured=True,answer=run.public_answer(),
                halted=True,fault=0,raw_sha256=net.digest.hexdigest())
            rows.append(row);print(json.dumps(row),flush=True)
            (root/'validation.json').write_text(json.dumps(dict(runs=rows,
                all_exact=True,complete=len(rows)==11),indent=2)+'\n')
    report=json.loads((root/'validation.json').read_text())
    report['artifacts']={m:_sha256(root/(m+'.npz')) for m in ('inline','token','zero')}
    report['ticks']=sum(r['ticks'] for r in rows)
    report['raw_scalars']=sum(r['raw_scalars'] for r in rows)
    report['scope']='CPU structured/packed/legacy40 parity on three task families in all modes and a skill-result intervention in inline/token; no new GPU or STARK claim.'
    (root/'validation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    validate(parser.parse_args().root)
