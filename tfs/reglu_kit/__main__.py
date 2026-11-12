"""python -m tfs.reglu_kit: the ReGLU kit's command line (docs/reglu_kit.md).

    list ops | classes | phases | tasks SPLIT | units CLASS [--pos P]
    read TASK UNIT --tick T                              values of a unit (wire units: that tick's bank; state: S_{T-1})
    effect TASK UNIT (--tick T | --pos P [--phase PH]) [--mode resample|zero|set|add] [--donor TASK|other-book]
                     [--value V] [--footprint] [--to-end]
    attribute TASK UNIT --tick T [--by kind|component|element] [--stop final.norm,...]
    describe WIRE [--task TASK --tick T]                 a gate's provenance, source line, inputs and value
    diff TASK_A TASK_B --tick T                          gates that differ between two runs, by kind and source op
    screen CLASS --tasks SPLIT [--confirm-tasks SPLIT] [--pos P | --back K] [--phase PH] [--metric donor|changed|margin]
                     [--top 8] [--min-rate 50] [--limit N] [--max-runs N]
    joint CLASS --tasks SPLIT [--candidates 8] [--budget 400] [--residual UNIT] ...
    prove TASK UNIT --tick T [--ticks 2] [--rprog P --widths W --setup S] [--dry] [--threads 4] [--no-control]
    reproduce [--quick]                                  the worked examples of docs/reglu_kit.md, checked
    serve [--port 8765]                                  the viewer, on 127.0.0.1 only

TASK: leaf:a,b,book | nested:a,b,book@P | '["chain",2,3,0,4]'. SPLIT: leaf-test, leaf-train, ood-nested, <kind>-test,
or TASK;TASK;... UNIT: see `python -m tfs.reglu_kit list classes` and tfs/reglu_kit/core.py.
"""
import argparse
import json
import sys
from .core import Kit, Task, KitError, task_set, donor_of, unit_class, tick_of, PHASES


def _tick(a, kit, task, unit=None):
    if a.tick is not None:
        return a.tick
    if a.pos is None:
        raise KitError('give --tick T, or --pos P (with --phase or a unit@phase)')
    phase = a.phase
    if unit and '@' in unit:
        phase = unit.split('@', 1)[1].split('+')[0]
    return tick_of(a.pos, phase)


def _donor(a, task):
    if a.mode != 'resample':
        return None
    if a.donor is None:
        raise KitError('resample needs --donor (a task, or other-book)')
    return donor_of(task, a.donor, [task])


def _value(a):
    if a.value is None:
        return None
    return [int(x) for x in a.value.split(',')] if ',' in a.value else int(a.value)


def _print(x):
    print(json.dumps(x, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m tfs.reglu_kit', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd')
    p.add_argument('args', nargs='*')
    p.add_argument('--tick', type=int)
    p.add_argument('--pos', type=int)
    p.add_argument('--back', type=int, default=1, help='screen: patch at the readout position minus K (default 1)')
    p.add_argument('--phase', default='begin', choices=PHASES)
    p.add_argument('--mode', default='resample', choices=['resample', 'zero', 'set', 'add'])
    p.add_argument('--donor')
    p.add_argument('--value')
    p.add_argument('--footprint', action='store_true')
    p.add_argument('--to-end', action='store_true')
    p.add_argument('--by', default='kind', choices=['kind', 'component', 'element'])
    p.add_argument('--stop')
    p.add_argument('--task')
    p.add_argument('--tasks')
    p.add_argument('--confirm-tasks')
    p.add_argument('--limit', type=int, help='use only the first N tasks of --tasks')
    p.add_argument('--metric', default='donor', choices=['donor', 'changed', 'margin'])
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--min-rate', type=int, default=50)
    p.add_argument('--max-runs', type=int)
    p.add_argument('--candidates', type=int, default=8)
    p.add_argument('--budget', type=int, default=400)
    p.add_argument('--residual', help='joint: only the tasks on which this unit alone does not change the readout')
    p.add_argument('--ticks', type=int, default=2)
    p.add_argument('--rprog')
    p.add_argument('--widths')
    p.add_argument('--setup')
    p.add_argument('--out')
    p.add_argument('--dry', action='store_true', help='prove: states, commitments and the widths check only')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--no-control', action='store_true')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args(argv)
    kit = Kit(ops=a.cmd == 'serve')
    try:
        return run(a, kit)
    except KitError as e:
        print(f'reglu_kit: {e}', file=sys.stderr)
        return 2


def run(a, kit):
    cmd, args = a.cmd, a.args
    if cmd == 'list':
        what = args[0] if args else 'classes'
        if what == 'ops':
            _print(kit.prov.components)
        elif what == 'phases':
            _print(list(PHASES))
        elif what == 'classes':
            _print(['heads', 'ffn', 'pairs', 'kinds', 'ops', 'cache', 'cache-heads', 'cache-kv', 'mem', 'regs'])
        elif what == 'tasks':
            _print([t.key for t in task_set(args[1])])
        elif what == 'units':
            _print(unit_class(kit, args[1], a.pos))
        return 0
    if cmd == 'read':
        task = Task.parse(args[0])
        _print(kit.read(task, _tick(a, kit, task, args[1]), args[1]))
        return 0
    if cmd == 'effect':
        task = Task.parse(args[0])
        _print(kit.effect(task, _tick(a, kit, task, args[1]), args[1], a.mode, _donor(a, task), _value(a),
                          footprint=a.footprint, to_end=a.to_end))
        return 0
    if cmd == 'attribute':
        task = Task.parse(args[0])
        _print(kit.attribute(task, _tick(a, kit, task, args[1]), args[1], by=a.by,
                             stop=a.stop.split(',') if a.stop else None))
        return 0
    if cmd == 'describe':
        _print(kit.describe(int(args[0]), Task.parse(a.task) if a.task else None, a.tick))
        return 0
    if cmd == 'diff':
        d = kit.diff(Task.parse(args[0]), Task.parse(args[1]), a.tick)
        d.pop('wires')
        _print(d)
        return 0
    if cmd in ('screen', 'joint'):
        from .search import Plan, screen, joint
        tasks = task_set(a.tasks)[:a.limit] if a.limit else task_set(a.tasks)
        plan = Plan(a.phase, a.pos, a.back, a.tick, a.mode, a.donor or 'other-book', _value(a))
        if cmd == 'screen':
            conf = task_set(a.confirm_tasks) if a.confirm_tasks else None
            _print(screen(kit, args[0], tasks, plan, a.metric, a.top, a.min_rate, conf, a.out, max_runs=a.max_runs,
                          log=lambda m: print(m, file=sys.stderr)))
        else:
            _print(joint(kit, args[0], tasks, plan, a.metric, a.candidates, a.budget, a.out,
                         log=lambda m: print(m, file=sys.stderr), residual=a.residual))
        return 0
    if cmd == 'prove':
        from .prove import prove_patch
        task = Task.parse(args[0])
        _print(prove_patch(kit, task, _tick(a, kit, task, args[1]), args[1], a.mode, _donor(a, task), _value(a),
                           ticks=a.ticks, out=a.out, rprog=a.rprog, widths=a.widths, setup=a.setup, threads=a.threads,
                           prove=not a.dry, control=not a.no_control, log=lambda m: print(m, file=sys.stderr)))
        return 0
    if cmd == 'reproduce':
        from .examples import reproduce
        rep = reproduce(kit, quick=a.quick, log=lambda m: print(m, file=sys.stderr))
        _print(rep)
        return 0 if rep['all_match'] else 1
    if cmd == 'serve':
        from .server import serve
        serve(kit, a.port)
        return 0
    raise KitError(f'unknown command {cmd!r} (python -m tfs.reglu_kit --help)')


if __name__ == '__main__':
    sys.exit(main())
