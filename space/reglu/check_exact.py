"""The ternary-reglu Space's WebAssembly executor against the native ones, conversation by conversation.

For each case and mode it runs the same archive (examples/weights/recurrent_reglu) three ways:
  packed       tfs.packed_reglu.PackedNetwork (packed_reglu_cpu.c, every gate every microtick), the reference
  incremental  tfs.packed_reglu_fast.IncrementalPackedNetwork (packed_reglu_fast.c, natively)
  wasm         space/reglu/check.mjs under node: host.c + packed_reglu_fast.c compiled by emscripten, with the page's
               own JavaScript Run shell and archive loader (static/toy.js)
and asserts tfs.lower_arithmetic.compare_runs (every record, skill event, counter and final state tensor, dtype
included) for incremental and wasm against packed, plus the per-microtick phase trace for wasm.

    uv run python space/reglu/check_exact.py [--cases last|ends] [--modes inline token] [--out report.json]

Python, not tern: it drives the Python reference executors and node (a process), which tern can't.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ternary.paths import ROOT
from tfs import actor_mid_data as D
from tfs.lower_arithmetic import compare_runs
from tfs.packed_reglu import PackedNetwork
from tfs.packed_reglu_fast import IncrementalPackedNetwork
from tfs.recurrent_actor import Run

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights; _ensure_weights(WEIGHTS)   # fetched from Hugging Face when missing
STATIC = Path(__file__).resolve().parent / 'static'


def selected(which):
    _, catalog = D.cases()
    if which == 'last':  # the GPU / incremental evaluators' cases: the last held-out case of each family
        return [cs[-1] for cs in catalog.values()]
    return [c for cs in catalog.values() for c in (cs[0], cs[-1])]


def wasm_runs(static, archive, jobs, limit):
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / 'cases.json'
        spec.write_text(json.dumps([dict(prompt=D.prompt(c), delta=delta) for c, delta in jobs]))
        out = subprocess.run(['node', str(Path(__file__).with_name('check.mjs')), str(static), str(archive), str(spec),
                              '--limit', str(limit)], check=True, capture_output=True, text=True)
    print(out.stderr.strip(), flush=True)
    runs = []
    for line in out.stdout.splitlines():
        d = json.loads(line)
        if d['error']:
            raise AssertionError('wasm run failed: ' + d['error'])
        strip = lambda rows: [{k: v for k, v in r.items() if k != 'tick'} for r in rows]
        state = {k: np.frombuffer(base64.b64decode(v['int64']), '<i8').astype(v['dtype']).reshape(v['shape'])
                 for k, v in d['state'].items()}
        runs.append(SimpleNamespace(records=strip(d['records']), events=strip(d['events']), ticks=d['ticks'],
                                    skill_calls=d['skill_calls'], layer_checks=d['layer_checks'],
                                    forbidden_nonzero=d['forbidden_nonzero'], state=state, trace=False,
                                    phases=d['phases'], answer=d['answer'], tokens=d['tokens'], seconds=d['seconds'],
                                    evaluated=d['evaluated'], gates=d['gates']))
    return runs


def main(a):
    cases = selected(a.cases)
    rows, summary = [], {}
    for mode in a.modes:
        archive = WEIGHTS / (mode + '.npz')
        packed = PackedNetwork.load(archive)
        inc = IncrementalPackedNetwork(packed.packed)
        N = packed.meta['capacity']
        # every case, plus the README's counterfactual: the chain with the targeted skill result changed by one
        jobs = [(c, 0) for c in cases] + [(('chain', 2, 3, 0, 4), 1)]
        wasm = wasm_runs(a.static, archive, jobs, N)
        for (case, delta), w in zip(jobs, wasm):
            runs, seconds = {}, {}
            for kind, net in (('packed', packed), ('incremental', inc)):
                r = Run(net, trace=kind == 'packed')
                r.state['intervention_delta'][:] = delta
                t = time.perf_counter()
                r.run(D.prompt(case), N)
                seconds[kind] = time.perf_counter() - t
                runs[kind] = r
            ref = runs['packed']
            compare_runs(ref, runs['incremental'])
            compare_runs(ref, w)
            assert ref.phases == w.phases
            assert ref.tokens == w.tokens and ref.public_answer() == w.answer
            expected = D.teacher(case, mode)[3]
            row = dict(mode=mode, case=list(case), delta=delta, exact=True, microticks=ref.ticks, answer=w.answer,
                       expected=expected if not delta else None, correct=w.answer == expected if not delta else None,
                       packed_seconds=seconds['packed'], incremental_seconds=seconds['incremental'],
                       wasm_seconds=w.seconds, wasm_gate_fraction=float(np.mean(w.evaluated[1:])) / w.gates)
            rows.append(row)
            print(json.dumps(row), flush=True)
        group = [r for r in rows if r['mode'] == mode]
        summary[mode] = dict(conversations=len(group), exact=sum(r['exact'] for r in group),
                             correct=sum(bool(r['correct']) for r in group if r['delta'] == 0),
                             cases=sum(r['delta'] == 0 for r in group),
                             **{k + '_seconds': sum(r[k + '_seconds'] for r in group) for k in ('packed', 'incremental', 'wasm')},
                             wasm_gate_fraction=float(np.mean([r['wasm_gate_fraction'] for r in group])))
        inc.close()
    report = dict(summary=summary, rows=rows, system=platform.platform(), node=subprocess.run(
        ['node', '--version'], capture_output=True, text=True).stdout.strip(), load=os.getloadavg())
    print(json.dumps(summary, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cases', choices=['last', 'ends'], default='last')
    p.add_argument('--modes', nargs='+', default=['inline', 'token'], choices=['inline', 'token', 'zero'])
    p.add_argument('--static', type=Path, default=STATIC)
    p.add_argument('--out', type=Path)
    main(p.parse_args())
