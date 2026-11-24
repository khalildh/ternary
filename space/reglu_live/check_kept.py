"""Soundness of the live viewer's kept / discarded split (tfs/packed_reglu_fast.c inc_keep, docs/reglu_live_viewer.md).

A gate is discarded on a microtick when no live edge leads from it to the next state under that tick's values (the
selectors block it). The claim: changing a discarded gate's value mid-tick leaves the next state bit-identical
(and, for gates kept for neither the state nor the observers, the observers too). Per conversation and microtick it:
  1. runs Run on IncrementalPackedNetwork with the kept analysis on, recording the input state and the kept bits of
     the sampled microticks;
  2. replays each sampled microtick on the patching executor (tfs/reglu_lens.py LensNetwork, every gate evaluated) with
     one gate's output overridden by value + 1 and value + 2^20, and compares the next state (and the observers) with
     the unpatched replay, which must equal the run's own output.
Discarded gates: any change is a violation (must be 0). Kept gates: it reports how many change the next state (kept is
allowed to over-approximate). A perturbation that overflows the checked int64 arithmetic somewhere (the executor
faults instead of producing a state) is counted apart, as a fault: the kept analysis is about values reaching the state,
and checked arithmetic faults on any gate, kept or not.

    uv run python space/reglu_live/check_kept.py [--per-tick 40] [--out r.json]

Python, not tern: it drives the native executors through ctypes (numpy arrays), which tern can't.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ternary.paths import ROOT  # noqa: E402
from tfs import actor_mid_data as D  # noqa: E402
from tfs.packed_reglu_fast import IncrementalPackedNetwork  # noqa: E402
from tfs.recurrent_actor import Run  # noqa: E402
from tfs.reglu_lens import LensNetwork  # noqa: E402

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
DELTAS = (1, 1 << 20)
# conversations and the positions whose six microticks (begin, blocks 1-4, finish) are sampled: a prompt position, a
# controller copy into the child, the skill's position, a late model token
CASES = [(('delegate', 4, 9, 0), (3, 9, 20, 27)), (('siblings', 2, 3, 1, 5, 6), (5, 14, 30, 50))]


class Recording(IncrementalPackedNetwork):
    """Records (input state, kept bits) on the microticks in `want` (1-based)."""

    def step(self, flat):
        self.tick = getattr(self, 'tick', 0) + 1
        out = super().step(flat)
        if self.tick in self.want:
            self.taken[self.tick] = (np.array(flat, np.int64), self.live(), out.copy())
        return out


def groups_of(net):
    """The provenance node of every gate (the viewer's groups), from prepare.py's pack."""
    sys.path.insert(0, str(HERE))
    import prepare
    pack = json.loads(prepare.cached_pack(net.meta['mode'], prepare.BUILD / 'reglu_live').read_text())
    g = np.zeros(len(net.packed['ow']), np.uint16)
    runs = pack['runs']
    for k, (start, node) in enumerate(runs):
        g[start:runs[k + 1][0] if k + 1 < len(runs) else len(g)] = node
    return g, pack


def check(mode, cases=CASES, per_tick=40, seed=0):
    archive = WEIGHTS / f'{mode}.npz'
    lens = LensNetwork.load(archive)
    rng = np.random.default_rng(seed)
    rows = []
    for case, positions in cases:
        net = Recording.load(archive)
        groups, pack = groups_of(net)
        net.counters(groups, len(pack['nodes']))
        net.want = {6 * p + 1 + r for p in positions for r in range(6)}
        net.taken = {}
        Run(net).run(D.prompt(case), net.meta['capacity'])
        ow = net.packed['ow'].astype(np.int64)
        yw = net.packed['yw'].astype(np.int64)
        nf = len(net.packed['fw'])
        stats = dict(mode=mode, case=list(case), ticks=len(net.taken), discarded_tested=0, discarded_violations=0,
                     unseen_tested=0, unseen_violations=0, kept_tested=0, kept_changed_state=0, faults_discarded=0,
                     faults_kept=0,
                     kept_fraction=[], seconds=0.0)
        t0 = time.perf_counter()
        for tick, (flat, live, out) in sorted(net.taken.items()):
            bank = lens.evaluate(flat).copy()
            if not np.array_equal(bank[yw], out):
                raise AssertionError(f'tick {tick}: the replay differs from the run')
            kept = live[ow]
            stats['kept_fraction'].append(round(float(np.mean(kept & 1 != 0)), 4))
            disc = np.flatnonzero((kept & 1) == 0)
            keep = np.flatnonzero(kept & 1)
            for kind, pool in (('discarded', disc), ('kept', keep)):
                for i in rng.choice(pool, min(per_tick, len(pool)), replace=False):
                    w = int(ow[i])
                    changed_state = changed_obs = False
                    for d in DELTAS:
                        try:
                            b = lens.evaluate(flat, patches=[(w, int(bank[w]) + d)])
                        except ArithmeticError:
                            stats['faults_' + kind] += 1
                            continue
                        changed_state |= not np.array_equal(b[yw[:nf]], bank[yw[:nf]])
                        changed_obs |= not np.array_equal(b[yw[nf:]], bank[yw[nf:]])
                    if kind == 'discarded':
                        stats['discarded_tested'] += 1
                        stats['discarded_violations'] += changed_state
                        if kept[i] == 0:  # kept for neither the state nor the observers
                            stats['unseen_tested'] += 1
                            stats['unseen_violations'] += changed_state or changed_obs
                    else:
                        stats['kept_tested'] += 1
                        stats['kept_changed_state'] += changed_state
        stats['seconds'] = round(time.perf_counter() - t0, 1)
        rows.append(stats)
        print(json.dumps(stats), flush=True)
        net.close()
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--modes', nargs='+', default=['inline', 'token'], choices=['inline', 'token'])
    p.add_argument('--per-tick', type=int, default=40)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    rows = [r for m in a.modes for r in check(m, per_tick=a.per_tick)]
    v = sum(r['discarded_violations'] + r['unseen_violations'] for r in rows)
    print(f"discarded gates perturbed: {sum(r['discarded_tested'] for r in rows)}, violations: {v}; kept gates perturbed: "
          f"{sum(r['kept_tested'] for r in rows)}, of which changed the next state: {sum(r['kept_changed_state'] for r in rows)}; "
          f"overflow faults (discarded / kept perturbations): {sum(r['faults_discarded'] for r in rows)} / {sum(r['faults_kept'] for r in rows)}")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=2) + '\n')
    sys.exit(1 if v else 0)
