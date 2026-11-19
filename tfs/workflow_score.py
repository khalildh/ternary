"""Score native workflow calls from executed traces, never from supplied answers.

Numeric/text requests are compared to independently generated request targets;
FS fields compare UTF8 bytes across equivalent tokenizations. Free-form English
is not scored. Successful output-copy companions cannot pad requested chains.
"""
import numpy as np

from .actor_registry import CAPABILITY_ORDER, OPERATIONS
from .skill_control import local_config
from .skill_manifest import DECLARATIONS


def extract(trace, ledger, tools):
    count = int(ledger[1])
    if count < 0 or len(ledger) < 3 + 6 * count:
        raise ValueError('malformed call ledger')
    records = ledger[3:3+6*count].reshape(-1, 6)
    starts = np.flatnonzero(np.diff(np.r_[0, trace[:, 16]]) > 0) if len(trace) else []
    if len(starts) != count:
        raise ValueError('ledger grants and executed trace disagree')
    result = []
    for i, record in enumerate(records):
        ticket, actor, epoch, cap, op, status = map(int, record)
        if not 0 <= cap < len(CAPABILITY_ORDER):
            raise ValueError('unknown capability in ledger')
        name = CAPABILITY_ORDER[cap]
        kind = {'vm.execute': 'vm', 'dictionary.lookup': 'dictionary'}.get(name, name)
        tool = tools.get(kind)
        row = dict(ticket=ticket, actor=actor, epoch=epoch, capability=cap, operation=op,
                   status=status, request_tokens=None, forced_results=[], terminal_observed=False)
        result.append(row)
        if tool is None or name not in DECLARATIONS:
            continue
        rows = trace[int(starts[i]):int(starts[i+1]) if i+1 < count else len(trace)]
        at, source = 0, 0
        if rows[0, 18] == 1:
            bind = tools.get('bind')
            go = np.flatnonzero((rows[:, 0] == bind.lay.GO) & (rows[:, 1] == 1))
            if not len(go):
                continue
            at, source = int(go[0])+1, 1
        if kind == 'fs':
            close = tool.lay.END
        elif kind == 'echo':
            close = tool.lay.RES
        else:
            close = local_config(tool, cap, DECLARATIONS[name]['operations'])['close']
        endings = np.flatnonzero((rows[at:, 0] == close) & (rows[at:, 1] == source))
        if not len(endings):
            continue
        close_at = at + int(endings[0])
        if not np.all(rows[at:close_at+1, 1] == source):
            continue
        row['request_tokens'] = rows[at:close_at+1, 0].astype(int).tolist()
        # JSON completes on its MODEL close, whereas forcing tools complete on
        # a consumed forced terminal. Both must match the charged capability.
        ends = np.flatnonzero((rows[close_at:, 7] == cap) & (rows[close_at:, 8] > 0))
        if len(ends):
            end = close_at + int(ends[0])
            row['terminal_observed'] = True
            row['terminal_status'] = int(rows[end, 8])
            row['result_span_all_forced'] = bool(np.all(rows[close_at+1:end+1, 1] == 1))
            row['forced_results'] = rows[close_at+1:end+1][rows[close_at+1:end+1, 1] == 1, 0].astype(int).tolist()
    return result


def normalized_request(action, tools, pieces):
    tokens = action['request_tokens']
    if tokens is None:
        return None
    if CAPABILITY_ORDER[action['capability']] != 'fs':
        return tokens
    lay = tools.get('fs').lay
    if not tokens or tokens[-1] != lay.END:
        return None
    body = tokens[1:-1]
    def decode(values):
        return b''.join(pieces(token) for token in values)
    if tokens[0] == lay.WRITE:
        if body.count(lay.TEXT) != 1:
            return None
        sep = body.index(lay.TEXT)
        return [tokens[0], decode(body[:sep]), decode(body[sep+1:])]
    return [tokens[0], decode(body)]


def outcome(case, sample, tools, pieces, *, call_limit=32):
    trace = np.load(sample['trace'], allow_pickle=False)
    ledger = np.load(sample['ledger'], allow_pickle=False)
    actual = extract(trace, ledger, tools)
    expected = case['native_program']
    echo = CAPABILITY_ORDER.index('echo')
    if not any(x['capability'] == echo for x in expected):
        actual_requested = [x for x in actual if not (
            x['capability'] == echo and x['operation'] == OPERATIONS['echo']['copy_latest'] and
            x['status'] == 2 and x['terminal_observed'] and x.get('terminal_status') == 1 and
            x.get('result_span_all_forced') and
            x['request_tokens'] == [tools.get('echo').lay.RES] and
            x['forced_results'] and x['forced_results'][-1] == tools.get('echo').lay.END)]
    else:
        actual_requested = actual
    def matches(want, got):
        return (want['capability'] == got['capability'] and want['operation'] == got['operation'] and
                normalized_request(want, tools, pieces) == normalized_request(got, tools, pieces) and
                got['terminal_observed'] and got['status'] == 2 and
                want['forced_results'] == got['forced_results'])
    prefix = 0
    for want, got in zip(expected, actual_requested):
        if not matches(want, got):
            break
        prefix += 1
    exact = prefix == len(expected) == len(actual_requested)
    valid = not sample['invalid'] and int(ledger[1]) <= call_limit and all(x['status'] == 2 for x in actual)
    stopped = bool(sample['stopped'] and sample['reply'] and sample['written'][-1] and sample['reply'][-1] == 4)
    success = valid and stopped and exact
    reward = 65536 if success else (65536 // 5) * prefix // max(1, len(expected)) if valid else 0
    return dict(success=success, reward=reward, prefix=prefix, call_exact=exact,
                stopped=stopped, invalid=not valid, requested_calls=len(expected),
                actual_requested_calls=len(actual_requested), raw_charged_calls=len(actual),
                natural_language_answer_checked=False, actual_actions=actual)
