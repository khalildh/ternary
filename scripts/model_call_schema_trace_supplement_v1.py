"""POST-HOC read-only trace detail; never revises registered diagnostic scores.

Added after initial episodes exposed argument-only output with a correct leading
map but invalid surrounding text, and duplicate-key CALLs. Raw occurrences are
not valid bindings and receive no execution, strict-probe or chain credit.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_schema_diagnostic_v1 as Study
from tfs.native_capability import file_hash


class Pairs(list):
    pass


DECODER = json.JSONDecoder(object_pairs_hook=Pairs)


def raw_map(text, values, probe=False):
    pairs = None; error = None; source = None; ambiguous = False
    if probe:
        # Examine only the first object, not a later corrected attempt. Ignore
        # any preceding CALL marker for this supplemental content inspection.
        start = text.find('{')
        try:
            obj, _ = DECODER.raw_decode(text[start:]) if start >= 0 else (None, 0)
            if isinstance(obj, Pairs):
                wrappers = [v for k, v in obj if k == 'arguments']
                ambiguous = len(wrappers) > 1
                pairs = wrappers[0] if len(wrappers) == 1 else (obj if not wrappers else None)
                source = 'first_object_arguments_wrapper' if wrappers else 'first_bare_object'
        except ValueError as exc: error = str(exc)
    else:
        fields = list(re.finditer(r'"arguments"\s*:\s*', text))
        ambiguous = len(fields) != 1
        if len(fields) == 1:
            try:
                pairs, _ = DECODER.raw_decode(text[fields[0].end():]); source = 'first_attempt_arguments_object'
            except ValueError as exc: error = str(exc)
    if not isinstance(pairs, Pairs): pairs = None
    occurrences = [(k, v) for k, v in (pairs or []) if k in tuple('abcde') and type(v) is int]
    names = Counter(k for k, _ in (pairs or [])); duplicate_keys = sorted(k for k, n in names.items() if n > 1)
    wanted, actual = Counter(values), Counter(v for _, v in occurrences)
    exact_map = bool(pairs is not None and not duplicate_keys and not ambiguous
                     and all(k in tuple('abcde') and type(v) is int for k, v in pairs)
                     and dict(pairs) == dict(zip('abcde', values)))
    return dict(source=source, parse_error=error, raw_pairs=pairs, ambiguous_arguments_field=ambiguous,
        duplicate_keys=duplicate_keys, integer_field_occurrences=occurrences,
        raw_all_values_present=bool(pairs is not None and not (wanted - actual)),
        raw_missing_values=sorted((wanted - actual).elements()), raw_extra_values=sorted((actual - wanted).elements()),
        unique_field_map_exact=exact_map,
        scope='Raw content only. Duplicate bindings and invalid surrounding text remain invalid; no registered-score or execution credit.')


def report(out, portable):
    plan = Study.verify(out); original = D.read(out / 'result.json'); rows = []
    assert original['plan_sha256'] == file_hash(out / 'plan.json')
    for result in original['rows']:
        probe = result['condition'] == 'arguments_only'
        text = result['policy_text'] if probe else (result['attempts'][0]['text'] if result['attempts'] else '')
        extra = raw_map(text, result['values'], probe)
        rows.append(dict(case=result['case'], checkpoint=result['checkpoint'], condition=result['condition'], length=result['length'],
                         registered_probe_pass=result['argument_probe']['pass'] if probe else None,
                         registered_all_operands=result['first_all_operands_even_if_invalid'], **extra))
    summary = {}
    for checkpoint in plan['checkpoints']:
        summary[checkpoint] = {}
        for condition in Study.CONDITIONS:
            selected = [r for r in rows if r['checkpoint'] == checkpoint and r['condition'] == condition]
            summary[checkpoint][condition] = dict(cases=len(selected),
                raw_all_values_present=sum(r['raw_all_values_present'] for r in selected),
                unique_field_map_exact=sum(r['unique_field_map_exact'] for r in selected),
                duplicate_key_objects=sum(bool(r['duplicate_keys']) for r in selected))
    supplement = dict(format='POST-HOC-schema-operand-trace-detail-v1',
        reason='Initial episodes showed that strict format failure can coexist with a correct leading argument map, and duplicate keys can hide partial raw value presence.',
        result_sha256=file_hash(out / 'result.json'), plan_sha256=file_hash(out / 'plan.json'),
        code_sha256=file_hash(Path(__file__)), summary=summary, rows=rows,
        primary_scores_unchanged=True, additional_episodes=0, training_started=False, promoted=False,
        limitation='Exploratory content inspection added after observing initial outcomes. Not preregistered, not an acceptance test, and not evidence of valid execution.')
    D.save(out / 'posthoc_trace_detail.json', supplement); D.save(portable, supplement)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True, type=Path); p.add_argument('--portable', required=True, type=Path)
    a = p.parse_args(); report(a.out, a.portable)
