"""Actual latent/discrete graph recurrence driving compiled actor tool chains.

Frozen graph-transition weights select instructions in a randomly addressed
program. A fixed serializer supplies their arguments using the LAST ACTUAL
child return. The existing learned child decoder publishes compiled results.
This is structured program execution, not learned request-token generation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tern import intref_hybrid_decode as HD
from triadic.hybrid_step_loops import HybridTrainer
from triadic.query_loop import query_steps
from triadic.sparse_integer import sparse_integer_matmuls
from . import actor_mid_data as D
from .actor_graph_curriculum import V, leaf, prompt
from .actor_graph_eval import outcome
from .actor_long_chains import checkpoint_hash
from .actor_mid import Clock, Skill
from .region import Nets


def program(case, seed, names=128):
    """Public input only. No expected results or filesystem oracle in payloads."""
    order = np.random.default_rng(seed).permutation(names)
    if case['length'] + 2 > names:
        raise ValueError('program exceeds node vocabulary')
    graph = np.empty(names, np.int64)
    graph[order] = np.roll(order, -1)
    tok = np.r_[graph, order[0]]
    anchor = np.zeros((names + 1, 2 * names), np.int64)
    anchor[np.arange(names), np.arange(names)] = 65536
    instructions = {int(order[i + 1]): (int(s['token']), int(s['right']))
                    for i, s in enumerate(case['steps'])}
    return dict(tok=tok, anchor=anchor, instructions=instructions,
                stop=int(order[case['length'] + 1]),
                expected_nodes=order[1:case['length'] + 2].tolist())


def actor_digest(clock):
    """State that a latent reset must never mutate (including decoder caches)."""
    h = hashlib.sha256()
    h.update(json.dumps([clock.state, clock.tokens, clock.owners,
                         clock.positions, clock.pending], sort_keys=True).encode())
    h.update(clock.skill_state.tobytes())
    # Decoder cache arrays live directly on the decoder; include all arrays,
    # not the shared parameter dictionary.
    for name, value in sorted(vars(clock.base).items()):
        if isinstance(value, np.ndarray):
            h.update(name.encode()); h.update(value.tobytes())
    return h.hexdigest()


def run(tr, cfg, params, actors, skill, case, layout_seed, interval,
        *, override_node=None, exact_child=False, override_result=None, request_policy=None,
        transition=None):
    p = program(case, layout_seed, tr.cfg.V)
    clock = Clock(cfg, params, actors, skill, 'token', capacity=1024, registry=False,
                  override=override_result)
    clock.feed(prompt(case))
    # No target nodes, target skill results, or oracle files enter this stream.
    stream = query_steps(tr, p['tok'], p['anchor'], depth=33, interval=interval,
                         transition=transition)
    value = case['start']; selected = []; latent_hashes = []; error = None
    preserved = 0; resets = 0; root_generations = []
    try:
        for index in range(33):
            before = actor_digest(clock)
            logits, latent = next(stream)
            assert actor_digest(clock) == before, 'latent transition mutated explicit actor state'
            preserved += 1
            if index and interval and index % interval == 0:
                resets += 1
            node = int(logits[0].argmax())
            if override_node is not None:
                node = int(override_node(index, node, p))
            selected.append(node)
            latent_hashes.append(hashlib.sha256(latent.tobytes()).hexdigest())
            if request_policy is None:
                if node == p['stop']:
                    clock.feed([D.PUBLISH, D.encoded(value, case['book']), D.RET])
                    break
                if node not in p['instructions']:
                    raise ValueError('predicted node is not an executable instruction')
                op, right = p['instructions'][node]
                clock.feed([D.ASK, *leaf(value, op, right, 2), D.GO])
            else:
                # Learned mode never indexes the instruction payload, checks
                # the marked terminal, or formats a request/final answer here.
                before = actor_digest(clock)
                emitted = request_policy(node, value, case['book'])
                assert actor_digest(clock) == before
                root_generations.append(list(emitted))
                for token in emitted:
                    clock.append(token)
                    if clock.state['halt']: break
                if clock.state['halt']: break
            clock.drain()
            if clock.state['owner'] == 0:
                raise ValueError('neural request did not spawn a child or halt')
            if exact_child:
                # Infrastructure control: publishes the actual circuit result,
                # never a dataset target. Main results use learned publication.
                reply = clock.tokens[-1]
                if not D.NUM <= reply < D.NUM + 31:
                    raise ValueError('compiled child produced no numeric result')
                clock.feed([D.PUBLISH, reply, D.RET])
                clock.drain()
            else:
                for _ in range(32):
                    if clock.state['owner'] == 0 and clock.state['mode'] == 0:
                        break
                    forced = clock.readout()
                    clock.append(int(clock.logits.argmax()) if forced is None else forced)
                else:
                    raise ValueError('child did not return within 32 tokens')
            root = [t for t, owner in zip(clock.tokens, clock.owners) if owner == 0]
            if root[-3] != D.RESULT or root[-1] != D.DONE or not D.NUM <= root[-2] < D.NUM + 31:
                raise ValueError('child returned malformed numeric payload')
            value = root[-2] - D.NUM
        else:
            raise ValueError('no predicted halt within 33 transitions')
    except ValueError as exc:
        error = str(exc)
    # Judge only after execution. The original judge expects a codebook on the
    # last CHILD request; this executor uses raw child replies throughout.
    row = outcome(clock, case, 'token', error)
    want = []; actual_value = case['start']
    for s in case['steps']:
        want.append(leaf(actual_value, s['token'], s['right'], 2))
        actual_value = s['value']
    row['correct_ordered_requests'] = row['actual_requests'] == want
    row['correct_call_prefix'] = 0
    for a, b in zip(row['actual_requests'], want):
        if a != b: break
        row['correct_call_prefix'] += 1
    row['complete_chain'] = bool(row['correct_ordered_requests'] and row['answer_correct']
        and row['filesystem_correct'] and row['halted'] and error is None
        and len(clock.events) == case['length']
        and all(e['result'] == s['value'] for e, s in zip(clock.events, case['steps'])))
    row.pop('exact_execution')
    row.update(selected_nodes=selected, expected_nodes=p['expected_nodes'],
               transition_correct=selected == p['expected_nodes'],
               latent_hashes=latent_hashes, explicit_state_checks=preserved,
               query_resets=resets, reset_interval=interval, exact_child=exact_child,
               neural_requests=request_policy is not None, root_generations=root_generations)
    return row


def evaluate(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    data = Path(args.data)
    groups = json.loads((data / 'manifest.json').read_text())['test_tasks']
    cfg, params = HD.load_params(args.child)
    actors = Nets(data / 'actors', V); skill = Skill(data)
    actors.control.fast = actors.permission.fast = True
    child_hash = checkpoint_hash(Path(args.child)); rows = []; summaries = []
    sources = {}
    request_hash = None
    if getattr(args, 'request', None):
        from . import neural_request_head as NR
        request_cfg, request_params = HD.load_params(args.request)
        request_hash = checkpoint_hash(Path(args.request))
    with sparse_integer_matmuls() as counts, (out / 'episodes.jsonl').open('w') as f:
        for seed in args.seeds:
            path = Path(args.checkpoints) / f'block-s{seed}.npz'
            sources[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as saved:
                tr = HybridTrainer(seed, names=128, batch=1, iterations=4,
                                   params={n: saved[n] for n in saved.files}, steps=2000)
            for interval in args.intervals:
                for length, group in groups.items():
                    start = time.perf_counter(); batch = []
                    for i, case in enumerate(group[:args.count]):
                        layout = 880000 + 1000 * int(length) + i
                        policy = None; reads = []
                        if request_hash:
                            if getattr(args,'payload_reader',False):
                                memory=NR.payload_memory(program(case,layout))
                                policy=lambda node,value,book:NR.payload_generate(
                                    request_cfg,request_params,tr,memory,node,value,book,trace=reads)
                            else:
                                memory = NR.table(program(case, layout), layout ^ 713)
                                policy = lambda node, value, book: NR.generate(
                                    request_cfg, request_params, memory, node, value, book)
                        row = run(tr, cfg, params, actors, skill, case,
                                  layout, interval, exact_child=args.exact_child,
                                  request_policy=policy)
                        row.update(seed=seed, index=i)
                        if getattr(args,'payload_reader',False):
                            row['neural_reads']=reads
                            row['all_fields_correct']=reads==[
                                *[[s['token'],s['right']] for s in case['steps']], [D.RET,0]]
                        rows.append(row); batch.append(row)
                        f.write(json.dumps(row) + '\n'); f.flush()
                    summary = dict(seed=seed, interval=interval, calls=int(length),
                        examples=len(batch), complete=sum(r['complete_chain'] for r in batch),
                        transitions=sum(r['transition_correct'] for r in batch),
                        ordered_calls=sum(r['correct_ordered_requests'] for r in batch),
                        seconds=time.perf_counter()-start)
                    summaries.append(summary); print(json.dumps(summary), flush=True)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sources[str(seed)]
        assert checkpoint_hash(Path(args.child)) == child_hash
        if request_hash: assert checkpoint_hash(Path(args.request)) == request_hash
        result = dict(summary=summaries, checkpoint_hashes=sources,
            child_checkpoint_sha256=child_hash, checkpoints_unchanged=True,
            request_checkpoint_sha256=request_hash,
            request_mode=('neural_payload_reader' if getattr(args,'payload_reader',False)
                          else 'neural_token_table' if request_hash else 'fixed_serializer'),
            arithmetic='integer CPU', integer_operations=dict(counts),
            exact_child=args.exact_child, training_updates=0,
            explicit_state_checks=sum(r['explicit_state_checks'] for r in rows),
            query_resets=sum(r['query_resets'] for r in rows),
            forbidden_attention=sum(r['forbidden_attention'] for r in rows))
    (out / 'report.json').write_text(json.dumps(result, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='build/actor-graph-curriculum-v2')
    p.add_argument('--child', default='build/actor-graph-shared-s0/step_06000')
    p.add_argument('--checkpoints', default='build/step-loops-128')
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=64)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--intervals', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--exact-child', action='store_true')
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
