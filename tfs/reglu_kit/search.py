"""Search without hand-chosen sites (docs/reglu_kit.md): screen every unit of a class by its exact effect over a
task split, confirm the top ones on a held-out split, and a joint search for pairs that matter only together.

Python drives the circuit (each effect is an exact replay, tfs/reglu_kit/core.py); the decisions (ranking, the
confirmation rule, which pairs fit the budget, the joint scoring) are tern: tfs/reglu_kit/kit.tern, compiled once
per source change into build/reglu_kit/bin (the interpreter where compiled programs don't run).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from ternary.paths import ROOT
from .core import Task, KitError, task_set, donor_of, unit_class, tick_of, role_of, PHASES, TPT

KIT_TERN = Path(__file__).with_name('kit.tern')
OUT = ROOT / 'build' / 'reglu_kit'


def _tern_cmd():
    src = KIT_TERN.read_bytes()
    tag = hashlib.sha256(src).hexdigest()[:16]
    exe = OUT / 'bin' / f'kit-{tag}'
    if exe.exists():
        return [str(exe)]
    try:
        from tern import target
        compiled = target.RUNS_COMPILED and os.environ.get('REGLU_KIT_TERN') != 'interp'
    except Exception:
        compiled = False
    if compiled:
        from tern.compiler import build
        exe.parent.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_suffix('.tmp')
        build(KIT_TERN.read_text(), str(tmp), str(KIT_TERN))
        tmp.replace(exe)
        return [str(exe)]
    return [sys.executable, '-m', 'tern', str(KIT_TERN)]


def tern(*args):
    """Run kit.tern; returns its output lines split on tabs."""
    r = subprocess.run([*_tern_cmd(), *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise KitError(f'kit.tern {args[0]}: {r.stdout.strip()} {r.stderr.strip()[-400:]}')
    return [l.split('\t') for l in r.stdout.splitlines() if l]


def effect_row(e, split, unit=None):
    return '\t'.join(map(str, [unit or e['unit'], e['task'], split, int(e['changed']), int(e.get('donor_hit', False)),
                               e['dmargin'], e['state_diff']]))


class Plan:
    """Where and how a class is patched in each task: the tick (from the task's position --pos, or the readout's
    position minus --back, and a phase), the mode and the donor rule."""

    def __init__(self, phase='begin', pos=None, back=1, tick=None, mode='resample', donor='other-book', value=None):
        self.phase, self.pos, self.back, self.tick = phase, pos, back, tick
        self.mode, self.donor, self.value = mode, donor, value

    def tick_for(self, kit, task, unit=None):
        if self.tick is not None:
            return self.tick
        tr = kit.trace(task)
        pos = self.pos if self.pos is not None else tr.answer_position() - self.back
        phase = self.phase
        if unit is not None and '@' in unit:      # a unit's own phase (a pair: its first part's)
            phase = unit.split('@', 1)[1].split('+')[0]
        return tick_of(pos, phase)

    def position(self, kit, task):
        return self.pos if self.pos is not None else kit.trace(task).answer_position() - self.back


def measure(kit, units, tasks, plan, split, rows, log=None, budget=None, all_tasks=None):
    """Effects of every unit on every task (appended to rows as TSV lines); returns the number of runs."""
    runs = 0
    for task in tasks:
        donor = donor_of(task, plan.donor, all_tasks or tasks) if plan.mode == 'resample' else None
        for u in units:
            if budget is not None and runs >= budget:
                return runs
            e = kit.effect(task, plan.tick_for(kit, task, u), u, plan.mode, donor, plan.value)
            rows.append(effect_row(e, split))
            runs += 1
        if log:
            log(f'  {split} {task.key}: {len(units)} units, {runs} runs')
    return runs


def split_tasks(tasks, confirm=None):
    """(screen, confirm): every other task, or the given confirm set."""
    if confirm is not None:
        return tasks, confirm
    return tasks[0::2], tasks[1::2]


def screen(kit, cls, tasks, plan, metric='donor', top=8, min_rate=50, confirm_tasks=None, out=None, log=print,
           max_runs=None):
    """Rank every unit of class `cls` by its exact effect on the screen split, then re-measure the top ones on the
    held-out confirm split. Returns a report (and writes effects.tsv / screen.json into `out`)."""
    t0 = time.time()
    tasks = [Task.parse(t) for t in tasks]
    s_tasks, c_tasks = split_tasks(tasks, [Task.parse(t) for t in confirm_tasks] if confirm_tasks else None)
    if not s_tasks or not c_tasks:
        raise KitError('a screen needs at least one screen task and one confirm task')
    pos = plan.position(kit, s_tasks[0])
    units = unit_class(kit, cls, pos) if isinstance(cls, str) else list(cls)
    out = Path(out or OUT / 'screen')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    n = measure(kit, units, s_tasks, plan, 'screen', rows, log, max_runs, tasks)
    eff = out / 'effects.tsv'
    eff.write_text('\n'.join(rows) + '\n')
    ranked = tern('rank', eff, metric, 0)
    best = [r[2] for r in ranked[:top]]
    n += measure(kit, best, c_tasks, plan, 'confirm', rows, log, None, tasks)
    eff.write_text('\n'.join(rows) + '\n')
    conf = {r[1]: r for r in tern('confirm', eff, metric, min_rate)}
    rep = dict(cls=cls if isinstance(cls, str) else 'custom', units=len(units), metric=metric, min_rate=min_rate,
               plan=vars(plan), screen_tasks=[t.key for t in s_tasks], confirm_tasks=[t.key for t in c_tasks],
               runs=n, seconds=round(time.time() - t0, 1),
               ranking=[dict(rank=int(r[1]), unit=r[2], n=int(r[3]), changed=int(r[4]), donor=int(r[5]),
                             dmargin=int(r[6]), abs_dmargin=int(r[7]), score=int(r[8])) for r in ranked],
               confirmed=[dict(unit=u, screen_n=int(c[2]), screen_score=int(c[3]), confirm_n=int(c[5]),
                               confirm_score=int(c[6]), confirm_dmargin=int(c[7]), confirmed=c[8] == '1')
                          for u, c in ((u, conf[u]) for u in best if u in conf)])
    (out / 'screen.json').write_text(json.dumps(rep, indent=1) + '\n')
    return rep


def joint(kit, cls, tasks, plan, metric='donor', candidates=8, budget=400, out=None, log=print, singles=None,
          residual=None):
    """Pairs of units that matter together: singles on every task, then pairs of the `candidates` best singles (by
    |dmargin|, so units that never flip a token alone still qualify), best rank sums first, within `budget` runs in
    all. A pair 'matters only together' on a task when the pair changes the readout (metric) and neither unit does.
    residual=UNIT: search only the tasks on which UNIT alone does not change the readout (the cases a screen's best
    single unit leaves unexplained)."""
    t0 = time.time()
    tasks = [Task.parse(t) for t in tasks]
    all_tasks = tasks
    if residual:
        rows = []
        measure(kit, [residual], tasks, plan, 'screen', rows, None, None, tasks)
        col = 4 if metric == 'donor' else 3
        missed = {r.split('\t')[1] for r in rows if r.split('\t')[col] == '0'}
        tasks = [t for t in tasks if t.key in missed]
        if log:
            log(f'  {residual} alone misses {len(tasks)} of {len(all_tasks)} tasks: searching those')
        if not tasks:
            raise KitError(f'{residual} alone changes the readout on every task: nothing left to explain')
    pos = plan.position(kit, tasks[0])
    units = unit_class(kit, cls, pos) if isinstance(cls, str) else list(cls)
    out = Path(out or OUT / 'joint')
    out.mkdir(parents=True, exist_ok=True)
    rows = list(singles or [])
    runs = 0
    if not singles:
        runs = measure(kit, units, tasks, plan, 'screen', rows, log, budget, all_tasks)
    eff = out / 'effects.tsv'
    eff.write_text('\n'.join(rows) + '\n')
    ranked = tern('rank', eff, 'margin', candidates)
    rk = out / 'ranked.tsv'
    rk.write_text('\n'.join(f'{r[2]}\t{r[8]}' for r in ranked) + '\n')
    left = max(budget - runs, 0)
    pairs = tern('pairs', rk, left, len(tasks))
    pair_units = [f'{a}+{b}' for a, b in pairs]
    runs += measure(kit, pair_units, tasks, plan, 'screen', rows, log, left, all_tasks)
    eff.write_text('\n'.join(rows) + '\n')
    res = tern('joint', eff, metric)
    rep = dict(cls=cls if isinstance(cls, str) else 'custom', units=len(units), metric=metric, budget=budget, runs=runs,
               candidates=[r[2] for r in ranked], pairs_tried=len(pair_units), tasks=[t.key for t in tasks],
               residual=residual,
               plan=vars(plan), seconds=round(time.time() - t0, 1),
               pairs=[dict(pair=r[1], n=int(r[2]), joint=int(r[3]), single_a=int(r[4]), single_b=int(r[5]),
                           only_together=int(r[6]), synergy=int(r[7]), interaction_dmargin=int(r[8])) for r in res])
    (out / 'joint.json').write_text(json.dumps(rep, indent=1) + '\n')
    return rep
