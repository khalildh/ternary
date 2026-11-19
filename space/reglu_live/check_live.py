"""The live viewer's executor against the packed CPU reference, microtick by microtick.

For each case it runs the conversation
  reference  tfs.packed_reglu.PackedNetwork (packed_reglu_cpu.c: every gate every microtick) through tfs.recurrent_actor
             Run, hashing after every microtick the whole state (every port as int64, layout order) and the observers
  live       space/reglu_live/check_live.mjs under node: the page's own code (live.js, toy.js) on host_live.c + the
             incremental executor compiled to WebAssembly, once with the viewer's counters on and once with them off
and asserts: the per-microtick state and observer hashes of all three are equal, and so are the records, skill events,
tokens and answer. check_live.mjs itself asserts, every microtick of the counted run, that the per-node counts sum to
the executor's evaluated count, that the nonzero counts equal a recount over the wire bank, and that the probe wires
equal the observers reading the same tensors; and the kept counts (the selectors' kept analysis) equal the native
executor's at every microtick.

    uv run python space/reglu_live/check_live.py [--site build/reglu_live/site] [--modes inline token] [--out r.json]

Python, not tern: it drives the Python reference executor and node (a process), which tern can't.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from ternary.paths import ROOT, BUILD  # noqa: E402
from tfs import actor_mid_data as D  # noqa: E402
from tfs.packed_reglu import PackedNetwork  # noqa: E402
from tfs.packed_reglu_fast import IncrementalPackedNetwork  # noqa: E402
from tfs.recurrent_actor import Run  # noqa: E402

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
# two conversations per mode: one child (a copy out and back) and two siblings (two children, two skill calls)
CASES = [(('delegate', 4, 9, 0), 0), (('siblings', 2, 3, 1, 5, 6), 0)]


class Hashed(Run):
    """Run with a SHA-256 of the state and of the observers after every microtick."""

    def __init__(self, graph):
        super().__init__(graph)
        self.order = sorted(graph.layout, key=lambda k: graph.layout[k]['start'])
        self.obs_order = sorted(graph.observer_layout, key=lambda k: graph.observer_layout[k]['start'])
        self.hashes, self.obs_hashes = [], []

    def tick(self):
        obs = super().tick()
        flat = np.concatenate([np.asarray(self.state[k]).astype('<i8').ravel() for k in self.order])
        self.hashes.append(hashlib.sha256(flat.tobytes()).hexdigest())
        o = np.concatenate([np.asarray(obs[k]).astype('<i8').ravel() for k in self.obs_order])
        self.obs_hashes.append(hashlib.sha256(o.tobytes()).hexdigest())
        return obs


class KeptCounts(IncrementalPackedNetwork):
    """The native executor with the viewer's counters and kept analysis: a SHA-256 of the kept counts per microtick."""

    def step(self, flat):
        out = super().step(flat)
        k = np.concatenate([self.counts['keep'], self.counts['keepo'], self.counts['chkeep']]).astype('<u4')
        self.kept.append(hashlib.sha256(k.tobytes()).hexdigest())
        return out


def native_kept(archive, case, delta, N):
    from check_kept import groups_of
    net = KeptCounts.load(archive)
    groups, pack = groups_of(net)
    net.counters(groups, len(pack['nodes']))
    net.kept = []
    r = Run(net)
    r.state['intervention_delta'][:] = delta
    r.run(D.prompt(case), N)
    net.close()
    return net.kept


def live_runs(site, mode, jobs, limit):
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / 'cases.json'
        spec.write_text(json.dumps([dict(prompt=D.prompt(c), delta=d, limit=limit) for c, d in jobs]))
        out = subprocess.run(['node', str(HERE / 'check_live.mjs'), str(site), mode, str(spec)], check=True,
                             capture_output=True, text=True)
    return [json.loads(line) for line in out.stdout.splitlines()]


def check(site, mode, jobs=CASES):
    archive = WEIGHTS / f'{mode}.npz'
    packed = PackedNetwork.load(archive)
    N = packed.meta['capacity']
    rows = []
    for (case, delta), w in zip(jobs, live_runs(site, mode, jobs, N)):
        ref = Hashed(packed)
        ref.state['intervention_delta'][:] = delta
        t = time.perf_counter()
        ref.run(D.prompt(case), N)
        seconds = time.perf_counter() - t
        on, off = w['on'], w['off']
        assert on['error'] is None and off['error'] is None, (on['error'], off['error'])
        assert w['instrumented_equals_plain'], 'counters changed the executor'
        assert on['state'] == off['state'] and on['obs'] == off['obs']
        assert len(on['state']) == ref.ticks == on['ticks'], (len(on['state']), ref.ticks)
        assert on['state'] == ref.hashes, 'state differs at microtick %d' % next(
            i + 1 for i, (a, b) in enumerate(zip(on['state'], ref.hashes)) if a != b)
        assert on['obs'] == ref.obs_hashes, 'observers differ at microtick %d' % next(
            i + 1 for i, (a, b) in enumerate(zip(on['obs'], ref.obs_hashes)) if a != b)
        kept = native_kept(archive, case, delta, N)
        assert on['kept'] == kept, 'kept counts differ from the native executor at microtick %d' % next(
            i + 1 for i, (a, b) in enumerate(zip(on['kept'], kept)) if a != b)
        strip = lambda rows: [{k: v for k, v in r.items() if k not in ('tick', 'logit_sha256')} for r in rows]
        assert strip(ref.records) == strip(on['records']) and ref.events == on['events']
        assert ref.tokens == on['tokens'] and ref.public_answer() == on['answer']
        expected = D.teacher(case, mode)[3]
        rows.append(dict(mode=mode, case=list(case), delta=delta, microticks=ref.ticks, exact=True,
                         counted_checks=on['checks'], answer=on['answer'], expected=expected,
                         correct=on['answer'] == expected, final_state_sha256=ref.hashes[-1],
                         reference_seconds=round(seconds, 2), live_seconds=round(w['seconds_on'], 2),
                         plain_seconds=round(w['seconds_off'], 2)))
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--site', type=Path, default=BUILD / 'reglu_live' / 'site')
    p.add_argument('--modes', nargs='+', default=['inline', 'token'], choices=['inline', 'token'])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    rows = [r for m in a.modes for r in check(a.site, m)]
    if a.out:
        a.out.write_text(json.dumps(rows, indent=2) + '\n')
    print(f'{sum(r["exact"] for r in rows)}/{len(rows)} conversations exact at every microtick')
