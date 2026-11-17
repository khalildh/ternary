"""CPU-only exact export audit: complete toy trajectories, paired timing and RSS.

Run after ``python -m tfs.reglu_export ARCHIVE EXPORT`` and EXPORT/build.py.
No model training, teacher forcing or graph simplification happens here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from ternary.paths import ROOT

from . import actor_mid_data as D
from .actor_mid_eval import flat_teacher
from .exported_reglu import ExportedNetwork
from .lower_arithmetic import compare_runs
from .packed_reglu import PackedNetwork, kernel
from .packed_reglu_fast import IncrementalPackedNetwork, library as incremental_library
from .recurrent_actor import Run
from .recurrent_actor_eval import state_hash
from .reglu_export_runtime import sha


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def rss():
    return int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())], text=True))*1024


def peak():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform == 'darwin' else 1024)


def load(kind, source, exported):
    if kind == 'exported':
        return ExportedNetwork(exported)
    return (PackedNetwork if kind == 'packed' else IncrementalPackedNetwork).load(source)


def memory(kind, source, exported, out):
    # Match imports in both children; neither format is loaded in their parent.
    baseline, baseline_peak = rss(), peak()
    if kind == 'packed':
        kernel()  # compilation is not included in archive load time
    elif kind == 'incremental':
        incremental_library()
    started = time.perf_counter()
    net = load(kind, source, exported)
    load_seconds = time.perf_counter()-started
    loaded, load_peak = rss(), peak()
    seconds = []
    case = ('chain', 2, 3, 0, 4)
    for _ in range(2):
        run = Run(net)
        started = time.perf_counter()
        run.run(D.prompt(case), net.meta['capacity'])
        seconds.append(time.perf_counter()-started)
        assert run.regs['halt'] and run.public_answer() == D.teacher(case, 'inline')[3]
    report = dict(kind=kind, baseline_rss_bytes=baseline, baseline_peak_bytes=baseline_peak,
        loaded_rss_bytes=loaded, load_peak_rss_bytes=load_peak, after_run_rss_bytes=rss(),
        peak_rss_bytes=peak(), load_seconds=load_seconds, diagnostic_seconds=seconds,
        program_array_bytes=sum(a.nbytes for a in net.packed.values()) if kind != 'exported' else 0,
        persistent_executor_bytes=getattr(net, 'state_bytes', 0),
        library_bytes=Path(exported, 'program.so').stat().st_size if kind == 'exported' else
            (Path(incremental_library()._name).stat().st_size if kind == 'incremental' else
             (ROOT/'build/packed_reglu_cpu'/(sha(Path(__file__).with_name('packed_reglu_cpu.c'))[:16]+'.so')).stat().st_size),
        microticks=run.ticks, answer=run.public_answer(), final_state_sha256=state_hash(run.state),
        method='Fresh process, same imports, load then two complete conversations. RSS via ps; high-water mark via getrusage. Loaded RSS may exclude executable pages not yet faulted in. Peak includes validation/load transients. No subtraction of baseline from reported totals.')
    write(out, report)
    return report


def flatten(state):
    return np.concatenate([np.asarray(v, np.int64).ravel() for v in state.values()])


def decode(flat, layout):
    return {k: flat[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k, v in layout.items()}


def trajectory(a, b, case, budget, delta=0, freeze=0):
    state = a.fresh()
    prompt = D.prompt(case) if budget else []
    state['p'][:len(prompt)] = prompt
    state['prompt_length'][:] = len(prompt)
    state['budget'][:] = budget
    state['intervention_delta'][:] = delta
    x = flatten(state); y = x.copy(); initial = x.copy()
    digest = hashlib.sha256(); count = 0
    for _ in range(budget*a.meta['ticks_per_token']+1):
        ax, by = a.step(x), b.step(y)
        np.testing.assert_array_equal(ax, by, err_msg=f'raw tick {count}, case {case}, delta {delta}')
        digest.update(ax.astype('<i8', copy=False).tobytes()); count += 1
        x = flatten(decode(ax, a.layout)); y = flatten(decode(by, b.layout))
        if ax[a.observer_layout['stopped']['start']]:
            break
    else:
        raise AssertionError('no stopped handshake within bound')
    stopped_output = ax.copy()
    frozen = x.copy()
    for _ in range(freeze):
        ax, by = a.step(x), b.step(y)
        np.testing.assert_array_equal(ax, by)
        x = flatten(decode(ax, a.layout)); y = flatten(decode(by, b.layout))
        np.testing.assert_array_equal(x, frozen)
        digest.update(ax.astype('<i8', copy=False).tobytes()); count += 1
    run = Run(a); run.state = decode(x, a.layout)
    result = dict(case=case, budget=budget, delta=delta, microticks=count, frozen_ticks=freeze,
        raw_values_compared=count*len(stopped_output), raw_trajectory_sha256=digest.hexdigest(),
        final_state_sha256=state_hash(run.state), halt=bool(run.regs['halt']),
        fault=int(run.state['fault'][0]), answer=run.public_answer(), exact=True)
    return result, initial, stopped_output


def standalone(exported, initial, expected, ticks):
    with tempfile.TemporaryDirectory(prefix='reglu-standalone-') as temp:
        root = Path(temp)
        for name in ('program.py', 'program.so', 'manifest.json', 'build.json'):
            shutil.copyfile(exported/name, root/name)
        initial.astype('<i8').tofile(root/'input.bin')
        process = subprocess.run([sys.executable, '-I', '-S', str(root/'program.py'),
            '--input', str(root/'input.bin'), '--output', str(root/'output.bin'),
            '--ticks', str(ticks), '--until-stop'], cwd=root, check=True, capture_output=True, text=True)
        np.testing.assert_array_equal(np.fromfile(root/'output.bin', dtype='<i8'), expected)
        result = json.loads(process.stdout)
        assert result['ticks'] == ticks
        return dict(**result, exact=True, isolated=True, site_packages=False,
            archive_present=False, repository_imports=False,
            files=['program.py', 'program.so', 'manifest.json', 'build.json'])


def paired(a, b, c, case, order):
    runs = [Run(a), Run(b), Run(c)]; seconds = [0., 0., 0.]
    cpu_seconds = [0., 0., 0.]
    for i in order:
        cpu_started = time.process_time()
        started = time.perf_counter()
        runs[i].run(D.prompt(case), a.meta['capacity'])
        seconds[i] = time.perf_counter()-started
        cpu_seconds[i] = time.process_time()-cpu_started
    compare_runs(runs[0], runs[1])  # outside timing: records, events, masks and full final state
    compare_runs(runs[0], runs[2])
    return runs[1], seconds, cpu_seconds


def evaluate(source, exported, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((exported/'manifest.json').read_text())
    if sha(source) != manifest['source_sha256']:
        raise ValueError('export does not originate from comparison archive')
    if manifest['meta']['mode'] != 'inline':
        raise ValueError('this evaluation targets the full inline toy')
    memory_results = {}
    for kind in ('packed', 'exported', 'incremental'):
        path = out/f'memory-{kind}.json'
        subprocess.run([sys.executable, '-m', 'tfs.reglu_export_eval', '--source', str(source),
            '--exported', str(exported), '--out', str(path), '--memory-only', kind], check=True)
        memory_results[kind] = json.loads(path.read_text())
        print('Memory probe complete:', kind, flush=True)
    kernel()
    a, b = PackedNetwork.load(source), ExportedNetwork(exported)
    assert a.layout == b.layout and a.observer_layout == b.observer_layout and a.meta == b.meta
    for k in a.initial:
        np.testing.assert_array_equal(a.initial[k], b.initial[k])
    _, tasks = D.cases()
    jobs = [(family, index, cases[index]) for family, cases in tasks.items() for index in (0, len(cases)-1)]
    audits = []
    with (out/'trajectories.jsonl').open('w') as log:
        for family, index, case in jobs:
            row, _, _ = trajectory(a, b, case, a.meta['capacity'])
            row.update(family=family, index=index,
                correct=row['halt'] and not row['fault'] and row['answer'] == D.teacher(case, 'inline')[3])
            audits.append(row); log.write(json.dumps(row)+'\n'); log.flush()
            print(f'Raw tick parity: {family}[{index}], {row["microticks"]} ticks', flush=True)
        chain = ('chain', 2, 3, 0, 4)
        for budget, delta, freeze in ((80, 0, 7), (80, 1, 7), (80, 100, 7), (0, 0, 7), (17, 0, 7)):
            row, initial, expected = trajectory(a, b, chain, budget, delta, freeze)
            if budget == 80 and delta in (0, 1):
                assert row['halt'] and not row['fault'] and row['answer'] == [D.encoded(9+delta, 0)]
            if delta == 100:
                assert row['fault']
            if budget in (0, 17):
                assert not row['halt']
            audits.append(row); log.write(json.dumps(row)+'\n'); log.flush()
            if budget == 80 and delta == 1:
                isolated = standalone(exported, initial, expected, row['microticks']-freeze)
            print(f'Edge trajectory exact: budget={budget}, delta={delta}, frozen={freeze}', flush=True)
    write(out/'validation.json', dict(trajectories=audits, standalone=isolated))
    # Raw parity trajectories above have warmed both executable and data pages.
    c = IncrementalPackedNetwork(a.packed)
    warm = Run(c); warm.run(D.prompt(('chain', 2, 3, 0, 4)), a.meta['capacity'])
    rng = np.random.default_rng(92104)
    initial_order = {j: list(map(int, rng.permutation(3))) for j in range(len(jobs))}
    kinds = ('packed', 'exported', 'incremental')
    rows = []; load_before = os.getloadavg(); started_unix = time.time()
    with (out/'pairs.jsonl').open('w') as log:
        for repeat in range(2):
            for j in rng.permutation(len(jobs)):
                family, index, case = jobs[j]
                order = initial_order[int(j)][::1 if repeat == 0 else -1]
                run, seconds, cpu_seconds = paired(a, b, c, case, order)
                correct = run.public_answer() == D.teacher(case, 'inline')[3] and bool(run.regs['halt'])
                row = dict(repeat=repeat, family=family, index=index, case=case,
                    order=[kinds[i] for i in order], incremental_seconds=seconds[2],
                    packed_seconds=seconds[0], exported_seconds=seconds[1], exact=True, correct=correct,
                    exact_teacher_execution=run.tokens == flat_teacher(case, 'inline'),
                    cpu_seconds={kind: cpu_seconds[i] for i, kind in enumerate(kinds)},
                    microticks=run.ticks, tokens=run.at, answer=run.public_answer(),
                    forbidden_attention_nonzero=run.forbidden_nonzero, final_state_sha256=state_hash(run.state))
                rows.append(row); log.write(json.dumps(row)+'\n'); log.flush()
                print(f'{len(rows)}/{2*len(jobs)} complete conversation triples exact', flush=True)
    def summarize(group):
        result = {kind: dict(total_seconds=sum(r[kind+'_seconds'] for r in group),
            median_seconds=float(np.median([r[kind+'_seconds'] for r in group])),
            total_cpu_seconds=sum(r['cpu_seconds'][kind] for r in group),
            median_cpu_seconds=float(np.median([r['cpu_seconds'][kind] for r in group]))) for kind in kinds}
        result['speedup'] = result['packed']['total_seconds']/result['exported']['total_seconds']
        result['speedup_vs_incremental'] = result['incremental']['total_seconds']/result['exported']['total_seconds']
        result['cpu_speedup'] = result['packed']['total_cpu_seconds']/result['exported']['total_cpu_seconds']
        result['cpu_speedup_vs_incremental'] = result['incremental']['total_cpu_seconds']/result['exported']['total_cpu_seconds']
        result['pairs'] = len(group)
        result['correct_pairs'] = sum(r['correct'] for r in group)
        return result
    report = dict(device='cpu', gpu_used=False, training_updates=0, source_sha256=sha(source),
        export={k: v for k, v in manifest.items() if k not in ('files', 'layout', 'observers')},
        build=json.loads((exported/'build.json').read_text()), memory=memory_results,
        validation=dict(trajectories=len(audits), raw_microticks=sum(r['microticks'] for r in audits),
            raw_scalar_values_compared=sum(r['raw_values_compared'] for r in audits),
            all_exact=True, standalone=isolated),
        summary=summarize(rows), families={f: summarize([r for r in rows if r['family']==f]) for f in tasks},
        timing=dict(seed=92104, repeats=2, distinct_cases=len(jobs), paired_conversations=len(rows),
            backends=list(kinds), available_cases=sum(map(len, tasks.values())), started_unix=started_unix,
            load_before=load_before, load_after=os.getloadavg(), platform=platform.platform(),
            threads={k: os.environ.get(k) for k in ('TERN_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
            method='Warm full free-generation conversations, seven families, first and last cases; randomized case order, counterbalanced executor order. Construction, load, export, build and comparisons excluded. Identical Run diagnostics. Single CPU thread per executor. Wall time via perf_counter; process CPU time via process_time. Shared workstation with active unrelated workloads.'),
        baseline_kernel_sha256=sha(Path(__file__).with_name('packed_reglu_cpu.c')),
        incremental_kernel_sha256=sha(Path(__file__).with_name('packed_reglu_fast.c')),
        evaluation_sha256=sha(__file__), case_catalog_sha256=hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
        limitations=['Full shipped bounded inline toy: four layers, width 128, one addition skill and actors; not M5c or the full skill inventory.',
            'Literal gate-to-code export, not recovery of high-level symbolic knowledge or learned semantic rules.',
            'Observed equality on finite trajectories and boundary tests is not a formal proof for all int64 states.',
            'Native CPU arithmetic and an external recurrence invocation loop remain; no graph tables or weight archive are loaded by the generated program.',
            'Packed production executor is compiled at -O3; direct source uses -O1 with no inlining to keep compilation practical.',
            'Single machine; process RSS includes Python and load transients. Executable code occupies RAM and disk; zero program arrays does not mean zero model memory.'])
    write(out/'report.json', report)
    c.close()
    print(json.dumps(dict(summary=report['summary'], validation=report['validation']), indent=2), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--exported', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--memory-only', choices=['packed', 'exported', 'incremental'])
    args = p.parse_args()
    if os.environ.get('TERN_DEVICE') != 'cpu' or os.environ.get('TERN_NO_GPU') != '1':
        raise ValueError('Set TERN_DEVICE=cpu TERN_NO_GPU=1')
    if args.memory_only:
        memory(args.memory_only, args.source.resolve(), args.exported.resolve(), args.out.resolve())
    else:
        evaluate(args.source.resolve(), args.exported.resolve(), args.out.resolve())
