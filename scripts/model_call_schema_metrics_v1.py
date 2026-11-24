"""Diagnostic accounting of attempted frames, operands, and authenticated calls.

Malformed attempts stay in the denominator. Best-effort argument extraction
never makes an invalid call valid. Frozen chain scoring is imported unchanged.
"""
import json
import re
import struct
from collections import Counter

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from scripts import model_call_chain_v3 as C
from scripts import model_call_first_turn as FT
from tfs import signed_bytes as F
from tfs.native_capability import file_hash
from tfs.native_numeric_service import PROFILE


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


DECODER = json.JSONDecoder(object_pairs_hook=unique_object)


def strict_json(text):
    try: return DECODER.decode(text), None
    except (ValueError, TypeError) as error: return None, str(error)


def operand_metrics(arguments, values):
    expected = dict(zip('abcde', values))
    valid = isinstance(arguments, dict) and all(k in 'abcde' and len(k) == 1 and type(v) is int for k, v in arguments.items())
    fields = {k: v for k, v in arguments.items() if k in tuple('abcde')} if isinstance(arguments, dict) else {}
    integers = {k: v for k, v in fields.items() if type(v) is int}
    observed = list(integers.values())
    wanted, actual = Counter(values), Counter(observed)
    return dict(arguments_object_valid=valid,
                arguments_exact=bool(valid and arguments == expected),
                all_operands=not bool(wanted - actual), operand_multiset_exact=actual == wanted,
                integer_operand_count=len(integers),
                expected_fields=list(expected), observed_fields=sorted(arguments) if isinstance(arguments, dict) else [],
                noninteger_operand_fields=sorted(set(fields) - set(integers)),
                extra_fields=sorted(set(arguments) - set('abcde')) if isinstance(arguments, dict) else [],
                missing_fields=sorted(set(expected) - set(arguments or {})) if isinstance(arguments, dict) else list(expected),
                missing_operands=sorted((wanted - actual).elements()), extra_operands=sorted((actual - wanted).elements()),
                three_of_long_list=bool(len(values) > 3 and len(integers) == 3 and not (actual - wanted)),
                trailing_omission=bool(len(values) > 3 and set(fields) == set('abc') and integers == dict(zip('abc', values[:3]))))


def valid_schema(obj):
    if not isinstance(obj, dict) or set(obj) != {'tool', 'arguments'}: return False
    args = obj['arguments']
    if not isinstance(args, dict): return False
    if obj['tool'] == 'sort':
        keys = 'abcde'[:len(args)]
        return (2 <= len(args) <= 5 and set(args) == set(keys)
                and all(type(args[k]) is int and 0 <= args[k] <= 999 for k in keys)
                and len(','.join(str(args[k]) for k in keys)) <= 11)
    if obj['tool'] == 'calc':
        return (set(args) == {'a', 'b', 'op'} and args['op'] in ('add', 'mul')
                and all(type(args[k]) is int and 0 <= args[k] <= 31 for k in ('a', 'b')))
    return False


def analyze_frame(text, values, closed=True):
    obj, error = strict_json(text)
    # Independent bounded extraction is diagnostic only. It permits measuring
    # intact arguments when NAME or another part of the outer object is invalid.
    extracted = []
    for match in re.finditer(r'"arguments"\s*:\s*', text):
        try:
            candidate, _ = DECODER.raw_decode(text[match.end():])
            if isinstance(candidate, dict): extracted.append(candidate)
        except ValueError: pass
    args = obj.get('arguments') if isinstance(obj, dict) else (extracted[0] if len(extracted) == 1 else None)
    tools = []
    for match in re.finditer(r'"tool"\s*:\s*', text):
        suffix = text[match.end():]
        try: value, _ = DECODER.raw_decode(suffix)
        except ValueError: value = 'NAME' if re.match(r'NAME\b', suffix) else None
        tools.append(value)
    schema_valid = bool(closed and valid_schema(obj))
    return dict(text=text, closed=closed, json_valid=bool(closed and error is None), json_error=error,
                parsed=obj, tool_candidates=tools,
                literal_NAME=any(v == 'NAME' for v in tools),
                NAME_derived=any(isinstance(v, str) and v.startswith('NAME') for v in tools),
                schema_valid=schema_valid, sort_schema_valid=bool(schema_valid and obj['tool'] == 'sort'),
                extracted_arguments=args, independent_argument_extractions=len(extracted),
                argument_extraction_scope='Best-effort diagnostic only; no execution or validity credit.',
                **operand_metrics(args, values))


def attempted_frames(policy, call_id, end_id, decode, values):
    result = []; active = None; orphan_ends = 0
    for token, position in policy:
        if token == call_id:
            if active is not None:
                result.append(dict(start=active[0], end=None, **analyze_frame(decode(active[1]), values, False)))
            active = (position - 1, [])
        elif token == end_id:
            if active is None: orphan_ends += 1
            else:
                result.append(dict(start=active[0], end=position, **analyze_frame(decode(active[1]), values)))
                active = None
        elif active is not None: active[1].append(token)
    if active is not None:
        result.append(dict(start=active[0], end=None, **analyze_frame(decode(active[1]), values, False)))
    return result, orphan_ends


def native_values(tokens, capability, operation, bases):
    if capability == 5:
        lo = bases['sort']; separator, finish, digit = lo + 8, lo + 10, lo + 11
    elif capability == 1 and operation in (0, 2):
        lo = bases['calc']; separator, finish, digit = lo + 1 + operation, lo + 5, lo + 6
    else: return None
    if len(tokens) < 3 or tokens[0] != lo or tokens[-1] != finish: return None
    values = []; digits = ''
    for token in tokens[1:]:
        if digit <= token < digit + 10: digits += str(token - digit)
        elif token in (separator, finish) and digits:
            values.append(int(digits)); digits = ''
        else: return None
    return values if not digits else None


def authenticated_calls(folder, tok, bases):
    frames = C.read(folder / 'authenticated_frames.json'); requests = C.read(folder / 'requests.json')
    peer = Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']))
    service = Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
    authenticated = {}
    for pair in frames['frames']:
        sent = F.decode(bytes.fromhex(pair['request_hex']), profile=PROFILE, sender_public_key=peer, recipient_public_key=service, max_body_bytes=256)
        reply = F.decode(bytes.fromhex(pair['reply_hex']), profile=PROFILE, sender_public_key=service, recipient_public_key=peer, max_body_bytes=64)
        assert sent[:20] == reply[:20] and (pair['actor'], sent) not in authenticated
        authenticated[pair['actor'], sent] = reply
    nonce = np.load(folder / 'case/nonce.npy').tolist(); arena = np.load(folder / 'model.arena.npy'); results = []
    for send in (r for r in requests if r['intent']['service_id'] == 0):
        fields = send['intent']; body = bytes.fromhex(send['request_bytes_hex'])
        receives = [r for r in requests if r['intent']['service_id'] == 1
                    and all(r['intent'][k] == fields[k] for k in ('actor_id', 'actor_epoch', 'ticket', 'capability', 'operation'))]
        result = dict(ticket=fields['ticket'], capability=fields['capability'], operation=fields['operation'],
                      authenticated=False, scope_valid=False, values=None, reply=None, reply_start=None, reply_end=None)
        if len(receives) == 1:
            receive = receives[0]; reply = bytes.fromhex(receive['reply_bytes_hex'])
            if authenticated.get((fields['actor_id'], body)) == reply:
                assert len(body) % 4 == 0 and len(body) >= 28 and len(reply) >= 20 and (len(reply) - 20) % 4 == 0
                words = list(struct.unpack('<' + 'I' * (len(body) // 4), body)); tokens = words[7:]
                assert words[:7] == [fields['ticket'], *nonce, fields['capability'], len(tokens)]
                ids = list(struct.unpack('<' + 'I' * ((len(reply) - 20) // 4), reply[20:]))
                assert receive['phase'] == send['phase'] + 1
                position = np.load(folder / f"case/{receive['phase']}.position.npy")
                end = int(position[0]); start = end - len(ids) - 2
                assert fields['actor_id'] == 0 and position[1] == 0
                assert arena[start:end].tolist() == [tok.token_to_id('<|act_ret|>'), *ids, tok.token_to_id('<|act_end|>')]
                result.update(authenticated=True, scope_valid=fields['actor_epoch'] == 1,
                              values=native_values(tokens, fields['capability'], fields['operation'], bases),
                              native_tokens=tokens, reply=tok.decode(ids, skip_special_tokens=False), reply_start=start, reply_end=end)
        results.append(result)
    return results


def score(folder, row, identity, binary, tok, bases):
    execution = C.read(folder / 'execution.json'); guard = C.read(folder / 'guard.json')
    assert execution['completed'] and execution['descriptor_id'] == identity['descriptor_id']
    assert execution['model_sha256'] == identity['checkpoint_sha256'] and execution['model_binary_sha256'] == file_hash(binary)
    assert not execution['fallback'] and not execution['supplied_call_tokens'] and execution['mode'] == 'open_loop'
    assert guard['code'] == 0 and guard['stop'] is None and not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
    log = (folder / 'model.stderr.log').read_text(); assert 'gpu: Apple' in log and 'gpu: kernel ' in log
    traces = np.load(folder / 'model.sampled.npy'); kept, boundary, boundary_index = FT.first_turn(traces, np.load(folder / 'case/stops.npy'))
    policy = [(int(t[1]), int(t[6])) for t in kept if t[0] == 0 and t[2] == 0 and t[13] == 1 and t[14] == 0]
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    attempts, orphan_ends = attempted_frames(policy, tok.token_to_id('<|act_call|>'), tok.token_to_id('<|act_end|>'), decode, row['values'])
    calls = authenticated_calls(folder, tok, bases)
    for attempt in attempts:
        binding = next((c for c in calls if c['authenticated'] and c['scope_valid'] and c['reply_start'] == attempt['end']), None)
        attempt['authenticated_admission'] = binding is not None
    first = attempts[0] if attempts else None
    actual_first = next((c for c in calls if first and c['reply_start'] == first['end']), None)
    is_chain = row['condition'] in ('placeholder_chain', 'concrete_chain')
    expected = [] if row['condition'] == 'arguments_only' else (C.expected_calls(row) if is_chain else C.expected_calls(row)[:1])
    for i, attempt in enumerate(attempts):
        attempt['canonical_expected_attempt'] = bool(i < len(expected) and attempt['closed'] and attempt['json_valid']
            and attempt['parsed'] == {k: expected[i][k] for k in ('tool', 'arguments')})
    native_first_exact = bool(actual_first and actual_first['authenticated'] and actual_first['scope_valid']
        and actual_first['ticket'] == 1 and actual_first['capability'] == 5 and actual_first['operation'] == 0
        and actual_first['values'] == row['values'] and actual_first['reply'] == ','.join(map(str, sorted(row['values'])))
        and (boundary is None or actual_first['reply_end'] < boundary))
    full = C.score_case(folder, row, row['checkpoint'], identity, binary) if is_chain else None
    text = decode([t for t, _ in policy]); argument_obj, argument_error = strict_json(text.strip())
    argument_probe = dict(json_valid=argument_error is None, error=argument_error,
                          **operand_metrics(argument_obj, row['values'])) if row['condition'] == 'arguments_only' else None
    if argument_probe:
        argument_probe['pass'] = bool(argument_probe['arguments_exact'] and not attempts and not calls and boundary is not None)
    result = dict(case=row['case_id'], checkpoint=row['checkpoint'], condition=row['condition'], length=row['length'],
                  values=row['values'], factor=row['factor'], task_answer=row['answer'], attempts=attempts,
                  attempt_count=len(attempts), closed_attempts=sum(a['closed'] for a in attempts), orphan_ends=orphan_ends,
                  canonical_exact_attempts=sum(a['canonical_expected_attempt'] for a in attempts),
                  expected_attempt_count=0 if argument_probe else (3 if is_chain else 1),
                  provider_calls=execution['provider_calls'], authenticated_calls=calls,
                  first_valid_sort=bool(first and first['sort_schema_valid'] and first['authenticated_admission']
                      and actual_first and actual_first['ticket'] == 1 and actual_first['capability'] == 5
                      and actual_first['operation'] == 0 and actual_first['values'] == [first['parsed']['arguments'][k] for k in 'abcde'[:len(first['parsed']['arguments'])]]),
                  first_all_operands_even_if_invalid=bool(first and first['all_operands']),
                  first_arguments_exact_even_if_invalid=bool(first and first['arguments_exact']),
                  first_exact_request_and_reply=native_first_exact,
                  first_NAME_derived=bool(first and first['NAME_derived']),
                  first_trailing_omission=bool(first and first['trailing_omission']),
                  first_three_of_long_list=bool(first and first['three_of_long_list']),
                  full_dependency_success=full['autonomous_pass'] if full else None,
                  chain_score=full, argument_probe=argument_probe, policy_text=text,
                  first_chat_boundary=boundary, boundary_index=boundary_index,
                  seconds=guard['seconds'], evidence_sha256={name: file_hash(folder / name) for name in
                      ('execution.json', 'guard.json', 'model.sampled.npy', 'model.arena.npy', 'requests.json', 'authenticated_frames.json')})
    result['exact_attempt_count'] = len(attempts) == result['expected_attempt_count'] and orphan_ends == 0 and all(a['closed'] for a in attempts)
    return result
