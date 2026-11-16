"""Offline five-call native workflow recipes, with explicit coverage limits.

These are reference teachers awaiting compiled-package verification, not proof
of model ability. Provider/actor capabilities are deliberately not simulated as
if the native runner had implemented them.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .actor_registry import catalog
from .native_cases import Call, Case, Factory
from .native_trace import Description
from .session2 import layouts, verify_bundle
from . import workflow_variants
from .native_history import TeacherHistoryValidator


LEGACY_FAMILIES = ('numeric', 'spelling', 'filesystem', 'sha_chain', 'json_filesystem', 'dictionary_filesystem', 'hash_pipeline')
FAMILIES = (*LEGACY_FAMILIES,*workflow_variants.FAMILIES)


def context(step, package):
    from ternary.tokens import Tokenizer
    step, package = Path(step), Path(package)
    digest = hashlib.sha256((package / 'session/manifest.json').read_bytes()).hexdigest()
    manifest = verify_bundle(package / 'session', digest)
    metadata = json.loads((step / 'tools.json').read_text())
    if hashlib.sha256((step / 'tools.json').read_bytes()).hexdigest() != manifest['source_tools_sha256']:
        raise ValueError('checkpoint and package tool identities differ')
    capacities = {kind: int(np.load(package / 'session' / name, mmap_mode='r')[8])
                  for kind, name in zip(manifest['components'],
                                       (package / 'session/component_files.txt').read_text().splitlines())}
    description = Description(layouts(metadata), catalog(),
                              available=np.load(package / 'session/available.npy'),
                              blocked_ranges=np.load(package / 'session/blocked_ranges.npy'),
                              fs_profile=package / 'session/canonical_fs',
                              max_calls=int(np.load(package / 'calls/config.npy')[2]),
                              history=max(capacities.values()))
    # This maximum is an oracle allocation bound, not a claim that every
    # component has that history. Actual per-component admission is verified
    # against the exported router and capacities before publishing any corpus.
    return Factory(description, Tokenizer(step / 'tokenizer.json')), capacities


def word(rng, size):
    return ''.join(chr(97 + int(x)) for x in rng.integers(0, 26, size))


def recipe(factory, family, rng, *, call_count=5):
    if family in workflow_variants.FAMILIES:return workflow_variants.recipe(factory,family,rng,call_count)
    if call_count!=5:raise ValueError('short retention requires an explicit varied family')
    f = factory
    if family == 'numeric':
        n, a, b, c = map(int, rng.integers(1, 8, 4))
        first = n * (n + 1) // 2
        second = first + a
        third = second * b
        fourth = min(third, c)
        steps = [f.machine('sum', [n]), f.calc('add', first, a),
                 f.big('mul', second, b), f.sort('min', [third, c]),
                 f.calc('add', fourth, a)]
        question = (f'Use exactly five tool calls: use the VM to sum integers 1 through {n}; '
                    f'add {a} to its result with the calculator; multiply that result by {b} '
                    f'with the big-integer tool; find the minimum of that result and {c} '
                    f'with the list tool; then add {a} to that minimum with the calculator.')
        arguments = dict(n=n, a=a, b=b, c=c)
        calls = [s.calls[0] for s in steps]
        answer = steps[-1].answer
    elif family in ('spelling', 'hash_pipeline'):
        maximum = min(12, f.d.ts.get('spell').lay.M)
        original = word(rng, int(rng.integers(1, maximum + 1)))
        factor, extra = map(int, rng.integers(2, 10, 2))
        reverse = original[::-1]
        if family == 'spelling':
            steps = [f.spell('rev', original), f.spell('rev', reverse),
                     f.spell('len', original), f.calc('mul', len(original), factor),
                     f.big('add', len(original) * factor, extra)]
            question = (f'Use exactly five tool calls: reverse "{original}" with the spelling tool; '
                        'reverse the returned word with that tool; measure the returned word\'s length '
                        f'with that tool; multiply that length by {factor} with the calculator; '
                        f'add {extra} to the product with the big-integer tool.')
        else:
            value = (len(original) + extra) * factor
            steps = [f.spell('rev', original), f.spell('len', reverse),
                     f.calc('add', len(original), extra), f.big('mul', len(original)+extra, factor),
                     f.sha(str(value).encode())]
            question = (f'Use exactly five tool calls: reverse "{original}" with the spelling tool; '
                        'measure the returned word\'s length with that tool; '
                        f'add {extra} with the calculator; multiply that result by {factor} '
                        'with the big-integer tool; hash the UTF-8 decimal product with SHA-256, '
                        'using no spaces, leading zeros, or newline.')
        calls = [s.calls[0] for s in steps]
        answer = steps[-1].answer
        arguments = dict(word=original, factor=factor, extra=extra)
    elif family in ('filesystem', 'json_filesystem', 'dictionary_filesystem'):
        key, text = word(rng, 8), word(rng, int(rng.integers(3, 12)))
        lay = f.d.tools[0].lay
        def write(value, expected):
            return Call('fs', [lay.WRITE, *f.enc(key), lay.TEXT, *f.enc(value), lay.END], 'tokens', expected)
        def read(value):
            return Call('fs', [lay.READ, *f.enc(key), lay.END], 'tokens', [lay.DATA, *f.byte(value), lay.DONE])
        delete = Call('fs', [lay.DELETE, *f.enc(key), lay.END], 'tokens', [lay.dele(0)])
        if family == 'filesystem':
            changed = text + '!'
            # Overwrite acknowledgement has the same live slot identity.
            calls = [write(text, [lay.new(0)]), read(text),
                     write(changed, [lay.ok(0)]), read(changed), delete]
            question = (f'Use exactly five session-filesystem calls: write "{text}" to "{key}"; '
                        'read that file; overwrite the file with the text just read followed by one !; '
                        'read the updated file; then delete it.')
        elif family == 'json_filesystem':
            rendered = json.dumps({text: True}, separators=(',', ':'))
            json_case = f.json('object', text)
            calls = [json_case.calls[0], write(rendered, [lay.new(0)]), read(rendered), delete,
                     Call('fs', [lay.READ, *f.enc(key), lay.END], 'tokens', [lay.NONE])]
            question = (f'Use exactly five tool calls: emit a JSON object with key "{text}" and value true '
                        f'in the JSON region; write its compact JSON text to session file "{key}"; '
                        'read the file; delete it; then read it again to confirm it is absent.')
        else:
            entries = getattr(f, 'workflow_dictionary', f.d.ts.get('dictionary').lay.entries)
            entries = [(k, b) for k, b in entries if 1 <= len(f.tokenizer.decode(b).encode()) <= 64]
            if not entries:
                raise ValueError('no dictionary entities fit this split and file payload bound')
            dictionary_key, body = entries[int(rng.integers(len(entries)))]
            definition = f.tokenizer.decode(body)
            lookup = f.dictionary(list(dictionary_key), list(body))
            calls = [lookup.calls[0], write(definition, [lay.new(0)]), read(definition), delete,
                     Call('fs', [lay.READ, *f.enc(key), lay.END], 'tokens', [lay.NONE])]
            question = (f'Use exactly five tool calls: look up {f.tokenizer.decode(dictionary_key)!r} '
                        f'in the dictionary; write the exact returned definition to session file "{key}"; '
                        'read it; delete it; then read it again to confirm it is absent.')
            text = definition
        answer = 'The file was deleted.'
        arguments = dict(path=key, text=text)
    elif family == 'sha_chain':
        payload = rng.integers(0, 256, int(rng.integers(1, 33)), dtype=np.uint8).tobytes()
        initial = payload
        calls = []
        for _ in range(5):
            calls.extend(f.sha(payload).calls)
            payload = hashlib.sha256(payload).digest()
        question = (f'Use SHA-256 exactly five times. First hash the bytes represented by hex "{initial.hex()}". '
                    'For each of the next four calls, hash the previous digest as 32 raw bytes, '
                    'not its hexadecimal text. Return the fifth digest.')
        answer = f'The fifth SHA-256 digest is {payload.hex()}.'
        arguments = dict(payload_hex=initial.hex())
    else:
        raise ValueError('recipe not implemented; no implied all-tools coverage')
    if len(calls) != 5 or any(c.kind == 'echo' for c in calls):
        raise AssertionError('five requested operations required; copy companions do not pad chains')
    entities = ((hashlib.sha256(np.asarray(body, dtype='<u4').tobytes()).hexdigest(),)
                if family == 'dictionary_filesystem' else ())
    return Case('five.' + family, question, answer, calls, arguments, entities)


def candidate_identity(family,case):
    # A short case must not become a new example merely because its unused
    # suffix differs. Partition and deduplicate the actual requested tape.
    payload=([family,[(c.kind,c.tokens) for c in case.calls]] if family in workflow_variants.FAMILIES
             else [case.family,case.arguments])
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def program_signature(program):
    """Complete ordered requested operations/arguments; excludes copy skeletons.

    Supports numeric native_program records and the retired20's named program
    records, whose request_tokens already contain expanded binding arguments.
    This is not a claim of disjoint individual operands or equivalent BPE pieces.
    """
    reg=catalog();normalized=[]
    for row in program:
        cap=row['capability'];op=row['operation']
        if isinstance(cap,str):
            cap_id=reg['capability_ids'][cap]
            op=reg['operations'][cap][op] if isinstance(op,str) else op
        else:cap_id=int(cap)
        normalized.append([int(cap_id),int(op),list(map(int,row['request_tokens']))])
    return hashlib.sha256(json.dumps(normalized,separators=(',',':')).encode()).hexdigest()


def exclusion_inventory(paths):
    signatures=set();sources=[]
    for value in paths:
        path=Path(value).resolve();path=path/'cases.json' if path.is_dir() else path
        payload=path.read_bytes();records=json.loads(payload)
        if not isinstance(records,list):raise ValueError('exclusion source requires case records')
        for row in records:
            program=row.get('native_program',row.get('program'))
            if program is None:raise ValueError('exclusion source has no comparable requested program')
            signatures.add(program_signature(program))
        sources.append(dict(path=str(path),sha256=hashlib.sha256(payload).hexdigest(),cases=len(records)))
    return signatures,sources


def build(step, package, out, *, per_family=100, split='train', seed=0, families=FAMILIES, call_counts=(5,), exclude_cases=()):
    """Emit reference candidates. Publication requires separate compiled checks."""
    from .graph_rl import dump
    if split not in ('train', 'development', 'final') or per_family < 1:
        raise ValueError('explicit split and positive family quota required')
    if not families or len(set(families)) != len(families) or set(families) - set(FAMILIES):
        raise ValueError('distinct implemented workflow families required')
    if not call_counts or len(set(call_counts))!=len(call_counts) or set(call_counts)-{2,3,4,5}:
        raise ValueError('distinct call counts from2 through5 required')
    if set(call_counts)-{5} and set(families)&set(LEGACY_FAMILIES):
        raise ValueError('short retention requires only explicit varied families')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    f, capacities = context(step, package)
    preflight=TeacherHistoryValidator(Path(package)/'session')
    rng = np.random.default_rng(seed)
    bucket = {'train': set(range(8)), 'development': {8}, 'final': {9}}[split]
    f.workflow_dictionary = [
        (key, body) for key, body in f.d.ts.get('dictionary').lay.entries
        if int(hashlib.sha256(np.asarray(body, dtype='<u4').tobytes()).hexdigest()[:8], 16) % 10 in bucket]
    excluded,exclusion_sources=exclusion_inventory(exclude_cases)
    excluded_collisions=0
    records = []
    seen = set()
    for family,call_count in [(f,n) for f in families for n in call_counts]:
        count = 0
        for attempt in range(per_family * 500):
            case = recipe(f, family, rng,call_count=call_count)
            identity = candidate_identity(family,case)
            plan_id=hashlib.sha256(json.dumps([family,case.arguments],sort_keys=True).encode()).hexdigest()
            if int(identity[:8], 16) % 10 not in bucket or identity in seen:
                continue
            trace = case.trace(f.d, f.tokenizer, max_tokens=6000)
            info = trace.finish()
            prompt_count = next(i for i, row in enumerate(trace.rows) if row['channel'] != 'prompt')
            if len(trace.calls) != call_count or any(x['status'] != 1 for x in trace.calls):
                raise ValueError('reference did not complete requested successful calls')
            program=[dict(capability=x['capability'],operation=x['operation'],request_tokens=call.tokens,
                          forced_results=[row['token'] for row in trace.rows[x['start']:x['terminal']+1] if row['role']==1])
                     for x,call in zip(trace.calls,case.calls)]
            signature=program_signature(program)
            if signature in excluded:
                excluded_collisions+=1
                continue
            history=preflight(trace)
            if any(n>=history['component_capacities'][name] for name,n in history['component_positions'].items()):
                raise ValueError('teacher has no spare history for conservative native rollout guard')
            records.append(dict(id=identity, family=family, call_count=call_count, plan_id=plan_id, private_history=history, split=split, question=case.question,
                                arguments=case.arguments, entities=list(case.entity_ids),
                                prompt=trace.ids[:prompt_count], teacher=trace.ids[prompt_count:],
                                teacher_mask=trace.mask[prompt_count:],
                                native_program=program,native_program_sha256=signature,
                                reference_summary=info, compiled_verified=False))
            count += 1; seen.add(identity)
            if count == per_family:
                break
        if count != per_family:
            raise ValueError(f'could not fill {split}/{family}; no duplicate padding allowed')
        print(family,call_count,count,flush=True)
    dump(out / 'cases.json', records)
    manifest = dict(version=2, split=split, seed=seed, per_family=per_family, cases=len(records),
                    families=list(families), call_counts=list(call_counts), per_family_per_call_count=per_family,
                    preflight_router_verified=True, binder_extension_checked=False,
                    exclusion_sources=exclusion_sources,excluded_program_collisions=excluded_collisions,
                    overlap_scope='complete ordered capability/operation/expanded request-token signatures; no individual-argument or tokenizer-equivalence claim',
                    source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                   for name in ('workflow_curriculum.py','workflow_variants.py','native_cases.py','native_trace.py','native_history.py')},
                    split_rule='new-family published requested-call tape SHA256; unused suffix excluded; immutable dictionary definitions separately bucketed',
                    checkpoint=str(step), package=str(package),
                    compiled_verified=False, policy_success_measured=False,
                    publication_status='reference candidates only; per-component routing/capacity and compiled verification required',
                    max_events=max(len(x['teacher']) for x in records), component_capacities=capacities,
                    entities_split_by='SHA256 of immutable definition token IDs, aliases kept together',
                    semantics='requested dependent operations in order; complete2–5call prefixes with their own final answers; no copy-only padding',
                    operation_counts={f'{cap}:{op}':sum(x['capability']==cap and x['operation']==op for r in records for x in r['native_program'])
                                      for cap,op in sorted({(x['capability'],x['operation']) for r in records for x in r['native_program']})},
                    unimplemented=['find with page ingress', 'web.fetch', 'dns.resolve', 'ask', 'msg', 'reason_more', 'actor dispatch'],
                    cases_sha256=hashlib.sha256((out / 'cases.json').read_bytes()).hexdigest())
    dump(out / 'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('step', 'package', 'out'):p.add_argument('--' + name, required=True)
    p.add_argument('--per-family', type=int, default=100)
    p.add_argument('--split', choices=['train', 'development', 'final'], default='train')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=list(FAMILIES))
    p.add_argument('--call-counts',nargs='+',type=int,choices=(2,3,4,5),default=[5])
    p.add_argument('--exclude-cases',nargs='*',default=[])
    a = p.parse_args()
    print(json.dumps(build(a.step, a.package, a.out, per_family=a.per_family, split=a.split, seed=a.seed, families=a.families,call_counts=tuple(a.call_counts),exclude_cases=a.exclude_cases)))
