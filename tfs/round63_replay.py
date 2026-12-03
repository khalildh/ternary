"""Isolated rebuild and replay of archived 40-bit rounding-domain violations."""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ternary.paths import ROOT


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2)+'\n')


def build(root):
    from .arithmetic_circuits import export, load
    from .reglu_lens import rebuild, write_provenance, program_digest
    from .lower_reglu import lower
    from .packed_reglu import pack, save
    from .reglu_export import export as export_c
    root.mkdir(parents=True, exist_ok=True)
    if (root/'inline.npz').exists() and (root/'inline.npz').stat().st_size:
        raise ValueError('Refusing to overwrite an existing packed artifact')
    export(root/'arithmetic', round_bits=63)
    os.environ['REGLU_LENS_ARITHMETIC'] = str(root/'arithmetic')
    base, arith, labels = rebuild()
    base.save(root/'graph'); arith.save(root/'arithmetic-graph')
    prov = {}
    net = lower(arith, load(root/'arithmetic')['div63'].program, progress=True, provenance=prov)
    net.meta['round32_input_bits'] = 63
    from .packed_reglu import PackedNetwork, unpack
    packed = PackedNetwork(pack(net)); save(packed, root/'inline.npz')
    # Verify the packed roundtrip before using its digest to bind new provenance.
    restored = unpack(PackedNetwork.load(root/'inline.npz'))
    digest = program_digest(restored.program)
    write_provenance(net, arith, labels, prov, root/'provenance', mode='inline', expected_digest=digest)
    del net, packed, restored, prov, base, arith; gc.collect()
    report = export_c(root/'inline.npz', root/'plain')
    write(root/'export.json', report)
    build_native(root)


def build_native(root):
    from .native_interaction_setup import prepare
    # This is a correctness experiment, not a throughput comparison. Avoid the
    # long compiler optimization pass over millions of explicit C assignments.
    subprocess.run([sys.executable, str(root/'plain/build.py'), '--jobs', '2', '-O', '0'], check=True)
    if not (root/'study/native/manifest.json').exists():
        prepare(root/'study',root/'plain',root/'arithmetic-graph',root/'provenance',root/'inline.npz')
    subprocess.run([sys.executable,str(root/'study/native/build.py'),'--jobs','2','-O','0'],check=True)
    print('BUILD COMPLETE',flush=True)


def replay(root, out):
    from .native_interaction_study import Network, baseline, clean_row
    from .native_interaction_validate import structured
    from .native_agent_discovery import case_key, decode, execute
    from .native_agent_discovery_report import book_margin
    from .reglu_lens import LensNetwork
    from .tensor_recurrence import Graph
    from .reglu_export_runtime import sha

    graph = Graph.load(root/'graph')
    lower = LensNetwork.load(root/'inline.npz')

    class CheckedNetwork(Network):
        def configure(self, *args, **kwargs):
            super().configure(*args, **kwargs)
            self.verification = dict(ticks=0, raw_scalars=0, captured_scalars=0,
                                     all_three_exact=True, first_mismatches=[], rounding_inputs=[])

        def step(self, flat):
            active = (self.tick+1 in self.exp.get('ticks', []) and
                      self.scalar(flat, 'phase') == self.exp.get('phase', 1))
            patches = self.exp.get('patches', []) if active else []
            replacement = [v for _, v in patches] if active else None
            if active:
                assert [w for w, _ in patches] == self.boundaries['groups']['qmax']['wires']
            native = super().step(flat)
            bank = lower.evaluate(flat, patches)
            expected, vals = structured(graph, self, decode(self, flat), 'N',
                                        'qmax' if active else None, replacement)
            lowered = bank[lower.packed['yw']]
            v = self.verification
            v['ticks'] += 1; v['raw_scalars'] += len(native)
            exact = np.array_equal(native, lowered) and np.array_equal(native, expected)
            v['all_three_exact'] &= exact
            if exact:
                self.raw_checked += len(native)
            elif len(v['first_mismatches']) < 5:
                ids = np.flatnonzero((native != lowered) | (native != expected))[:10]
                v['first_mismatches'].append(dict(tick=self.tick, positions=ids.tolist(),
                    native=native[ids].tolist(), lowered=lowered[ids].tolist(), structured=expected[ids].tolist()))
            if self.tick in self.capture_ticks:
                np.testing.assert_array_equal(self.program.captured_values, bank[self.capture_ids])
                v['captured_scalars'] += len(self.capture_ids)
            if active:
                maximum = max(abs(int(x)) for x in vals['n559'].flat)
                padded = maximum*((127<<32)//max(1, replacement[0]))+(1<<31)
                v['rounding_inputs'].append(dict(tick=self.tick, input_max=padded,
                    exclusive_bound=1<<63, valid=0 <= padded < 1<<63,
                    exceeds_original_bound=padded >= 1<<40))
                if not 0 <= padded < 1<<63:
                    raise ArithmeticError('round32 input outside widened domain')
            if self.tick % 50 == 0:
                print('checked tick', self.tick, 'three-way exact', v['all_three_exact'], flush=True)
            return native

    archive = ROOT/'docs/results/native_interaction_rescue'
    old_summary = json.loads((archive/'summary.json').read_text())
    originals = {r['path']:r['result'] for r in json.loads(gzip.decompress((archive/'runs.json.gz').read_bytes()))}
    old_baselines = {case_key(r['case']):r['result'] for r in json.loads(gzip.decompress((archive/'baselines.json.gz').read_bytes()))}
    selected = [dict(path=r['path'], old=originals[r['path']]) for r in old_summary['domain_violations']]
    net = CheckedNetwork(root/'study/native', root/'study/boundaries.json')
    traces = {}; baselines = []; rows = []
    for item in selected:
        old = item['old']; case = old['case']; key = case_key(case)
        if key not in traces:
            print('BASELINE', case, flush=True)
            net.set_query(old['query'])
            trace = baseline(net, case, root/'study/traces'/key, None)
            prior = old_baselines[key]
            # Compare the complete raw trajectory, not merely the final answer.
            same = all(trace.result[k] == prior[k] for k in ('raw_output_sha256','final_state_sha256','answer','ticks'))
            assert same, ('natural baseline changed', case)
            assert trace.result['raw_values_checked'] == trace.T*len(lower.packed['yw'])
            baselines.append(dict(case=case, ticks=trace.T, raw_scalars=trace.result['raw_values_checked'],
                all_three_exact=True, matches_original_40bit_trajectory=True, result=trace.result))
            traces[key] = trace
            write(out/'baselines.json', baselines)
        trace = traces[key]; net.set_query(trace.query)
        exp = dict(old['experiment'])
        assert len(exp['patches']) == 1
        exp['patches'] = [[net.boundaries['groups']['qmax']['wires'][0], exp['patches'][0][1]]]
        print('REPLAY', item['path'], exp['patches'], flush=True)
        row = clean_row(execute(net, trace, None, exp, convergence=False))
        row.update(captures=net.captures, verification=net.verification, query=trace.query,
                   book_margin=book_margin(row, trace.query['at']))
        comparison = dict(path=item['path'], case=case, replacement=exp['patches'][0][1],
            old_answer=old['answer'], new_answer=row['answer'], old_book_margin=old['book_margin'],
            new_book_margin=row['book_margin'], correct=row['correct'], error=row['error'],
            halted=row['halted'], fault=row['fault'],
            answer_changed=row['answer'] != old['answer'],
            final_state_changed=row['final_state_sha256'] != old['final_state_sha256'],
            verification=net.verification)
        rows.append(dict(comparison=comparison, result=row))
        write(out/'runs.json', rows)
        print(json.dumps(comparison), flush=True)
    summary = dict(scope='The five archived round32 domain violations, four natural controls, CPU only; same trained toy checkpoint.',
        width=63, rounding_domain='0 <= a and a + 2**31 < 2**63; checked int64 arithmetic.',
        baselines=[{k:v for k,v in b.items() if k != 'result'} for b in baselines],
        runs=[r['comparison'] for r in rows],
        all_three_exact=all(not r['result']['error'] and
            r['comparison']['verification']['all_three_exact'] and
            r['comparison']['verification']['ticks'] == r['result']['executed_ticks'] for r in rows),
        artifact=dict(archive_sha256=sha(root/'inline.npz'),
            native_manifest_sha256=sha(root/'study/native/manifest.json'),
            native_library_sha256=sha(root/'study/native/program.so'),
            replay_source_sha256=sha(__file__),
            compiler_flags=json.loads((root/'study/native/build.json').read_text())['flags'],
            program_sha256=json.loads((root/'provenance/nodes.json').read_text())['summary']['program_sha256']),
        source_archives={n:sha(archive/n) for n in ('summary.json','runs.json.gz','baselines.json.gz')},
        limits='Widening round32 does not prove all interventions are safe: other arithmetic, casts and int64 bounds remain. Exactness is checked stepwise on every executed suffix tick; only the verified unchanged prefix is reused. This is not retraining.')
    write(out/'summary.json', summary)
    print('REPLAY COMPLETE', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','native','replay'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.action == 'build': build(a.root.resolve())
    elif a.action == 'native': build_native(a.root.resolve())
    else: replay(a.root.resolve(), (a.out or a.root/'results').resolve())
