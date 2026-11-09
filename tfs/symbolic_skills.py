"""Offline bridge from the Tern symbolic pass to existing PR289 skill semantics.

Never imports a model or changes a training job. The default byte-codec documents
are fixtures, not checkpoint-compatible training data or GPU certification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import task_fuzz as F, tools as TL

ROOT = Path(__file__).resolve().parents[1]


def node(name, skill, op, args, after=()):
    return dict(id=name, skill=skill, op=op, args=args, after=list(after))


def demo(effects=False):
    nodes = [node('a', 'calc', 'add', [6, 7]),
             node('duplicate', 'calc', 'add', [6, 7]),
             node('dead', 'calc', 'mul', [4, 9]),
             node('double', 'calc', 'mul', [F.ref('duplicate'), 2]),
             node('same_double', 'calc', 'mul', [F.ref('a'), 2]),
             node('answer', 'calc', 'add', [F.ref('double'), F.ref('same_double')])]
    if effects:
        nodes += [node('sent1', 'event', 'emit', [F.ref('answer')]),
                  node('sent2', 'event', 'emit', [F.ref('answer')], ['sent1'])]
    return dict(nodes=nodes, outputs=['answer'])


def execute(graph):
    """Observable meaning: explicit outputs plus ordered local event emissions.

    Existing PR289 oracle enforces concrete operand bounds. Every original node,
    including a dead node, is checked before admitting an optimized execution.
    Events are a local trace sink, not actor message delivery or external I/O.
    """
    values, calls, events = {}, [], []
    for n in graph['nodes']:
        args = F.resolve(n['args'], values)
        if n['skill'] == 'event':
            value = args[0]
            if type(value) is not int and not (isinstance(value, list) and all(type(x) is int for x in value)):
                raise ValueError('event payload requires integer or integer list')
            events.append(dict(node=n['id'], payload=value))
        else:
            value = F.oracle(n['skill'], n['op'], args)
        values[n['id']] = value
        calls.append(dict(node=n['id'], skill=n['skill'], op=n['op'], arguments=args, result=value))
    return dict(outputs=[values[x] for x in graph['outputs']], events=events, calls=calls)


def optimize(path, binary=None):
    command = [str(Path(binary).resolve())] if binary else [sys.executable, '-m', 'tern', 'examples/symbolic_skills.tern']
    env = {**os.environ, 'TERN_DEVICE': 'cpu', 'TERN_NO_GPU': '1', 'TERN_THREADS': '1',
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TERN_GC_MAX_MB': '128'}
    result = subprocess.run([*command, str(Path(path).resolve())], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('Tern graph rejection: ' + result.stderr.strip())
    return json.loads(result.stdout)


class ReferenceTraceVerifier:
    def verify(self, writer):
        for i in range(1, len(writer.ids)):
            expected = writer.expected[i-1]
            if expected is not None and (writer.ids[i] != expected or writer.mask[i] != 0):
                raise AssertionError('reference forced-token/mask disagreement')
        return dict(backend='existing-skill-reference-specs', compiled_weights=False,
                    gpu=False, forced_tokens_and_masks_checked=True)


def token_example(graph, question, verifier=None, toolset=None):
    if any(n['skill'] == 'event' for n in graph['nodes']):
        raise ValueError('event traces are not native actor token SFT')
    if len(graph['outputs']) != 1:
        raise ValueError('native fixture export requires one result')
    task = dict(pattern='symbolic', nodes=[{k: n[k] for k in ('id', 'skill', 'op', 'args')}
                                          for n in graph['nodes']], result=graph['outputs'][0])
    case = dict(id=F.fingerprint(task), family=F.family(task), task=task, mode='direct', question=question)
    return F.execute(case, toolset or TL.Toolset.plan(300, ['calc', 'sort']),
                     lambda s: [x+1 for x in s.encode()], verifier or ReferenceTraceVerifier())


def build(path, out, binary=None, compiled_cache=None):
    path, out = Path(path), Path(out)
    if out.exists():
        raise FileExistsError('output directory must be new')
    # Validate and execute the same byte snapshot even if the input is edited.
    with path.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('graph file limit')
    with tempfile.TemporaryDirectory(prefix='tern-symbolic-') as folder:
        snapshot = Path(folder)/'graph.json'
        snapshot.write_bytes(raw)
        optimized = optimize(snapshot, binary)
    original = json.loads(raw)
    before, after = execute(original), execute(optimized['graph'])
    if (before['outputs'], before['events']) != (after['outputs'], after['events']):
        raise AssertionError('observable behavior changed')
    ts, verifier = None, None
    if compiled_cache is not None:
        if any(n['skill'] == 'event' for n in original['nodes']):
            raise ValueError('compiled calc/sort certification excludes events')
        ts = TL.Toolset.plan(300, ['calc', 'sort'])
        verifier = F.CompiledVerifier(ts, Path(compiled_cache))
    training = dict(kind='symbolic-plan-example-v1', input_graph=original,
                    target_graph=optimized['graph'], expected_outputs=after['outputs'],
                    event_trace=after['events'], verification='closed-graph reference replay + symbolic rewrite')
    document = None
    if not any(n['skill'] == 'event' for n in original['nodes']) and len(original['outputs']) == 1:
        # Same original request; labels contain the shorter verified plan.
        question = 'Execute graph ' + F.canonical(original)
        token_example(original, question, verifier, ts)
        document = token_example(optimized['graph'], question, verifier, ts)
    report = dict(version=1, input_sha256=F.fingerprint(original),
                  producer_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (ROOT/'examples/symbolic_skills.tern', Path(__file__), ROOT/'tfs/task_fuzz.py')},
                  optimizer_binary_sha256=None if binary is None else hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                  optimized_sha256=F.fingerprint(optimized['graph']),
                  original_calls=len(before['calls']), optimized_calls=len(after['calls']),
                  symbolic=optimized, original_execution=before, optimized_execution=after,
                  observable_equivalence=True,
                  cost_metric='number of executed nodes; not measured GPU time',
                  execution_backend='reference oracle; local event sink',
                  token_verification=None if document is None else document['verification'],
                  training_scope='offline graph-example and optional byte-codec native-token fixture; no model trained')
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'example.jsonl').write_text(json.dumps(training)+'\n')
    if document is not None:
        (out/'native_fixture.json').write_text(json.dumps(document)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--optimizer', type=Path, help='compiled symbolic_skills Tern binary')
    parser.add_argument('--compiled-cache', type=Path, help='opt-in calc/sort circuit export and CPU replay')
    args = parser.parse_args()
    result = build(args.graph, args.out, args.optimizer, args.compiled_cache)
    print(json.dumps({k: result[k] for k in ('original_calls', 'optimized_calls', 'observable_equivalence', 'token_verification')}))


if __name__ == '__main__':
    main()
