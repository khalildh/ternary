from types import SimpleNamespace as NS

import numpy as np

from tfs.actor_registry import CAPABILITY_ORDER
from tfs.workflow_score import outcome, normalized_request


JSON, ECHO = map(CAPABILITY_ORDER.index, ('json', 'echo'))


def fixtures(tmp_path, *, companion=False, extra=False):
    tools_by_name = dict(json=NS(kind='json', lo=100, S=10, V=500, lay=NS(BEGIN=100, END=101)),
                         echo=NS(lay=NS(RES=400, END=401)))
    tools = NS(get=tools_by_name.get)
    expected = [dict(capability=JSON, operation=0, request_tokens=[100, 102+i, 101], forced_results=[])
                for i in range(5)]
    calls = expected + ([dict(capability=JSON, operation=0, request_tokens=[100, 102, 101], forced_results=[])] if extra else [])
    if companion:
        calls += [dict(capability=ECHO, operation=0, request_tokens=[400], forced_results=[105, 401])]
    rows, ledger = [], [1, len(calls), len(calls)+1]
    for index, call in enumerate(calls, 1):
        tokens = call['request_tokens'] + call['forced_results']
        for i, token in enumerate(tokens):
            row = np.full(24, -1, np.int64)
            row[0:2] = [token, int(i >= len(call['request_tokens']))]
            row[16] = index; row[18] = 0
            if i == len(tokens)-1:row[7:9] = [call['capability'], 1]
            rows.append(row)
        ledger += [index, 0, 1, call['capability'], call['operation'], 2]
    row = np.full(24, -1, np.int64); row[0:2] = [4, 0]; row[16] = len(calls); row[18] = 0; rows.append(row)
    trace = np.array(rows); np.save(tmp_path/'trace.npy', trace); np.save(tmp_path/'ledger.npy', np.array(ledger))
    sample = dict(trace=str(tmp_path/'trace.npy'), ledger=str(tmp_path/'ledger.npy'),
                  reply=trace[:, 0].tolist(), written=(trace[:, 1] == 0).tolist(), invalid=False, stopped=True)
    return {'native_program':expected}, sample, tools


def test_five_json_regions_complete_on_model_terminals_without_forced_results(tmp_path):
    case, sample, tools = fixtures(tmp_path)
    result = outcome(case, sample, tools, lambda _: b'')
    assert result['success'] and result['requested_calls'] == 5 and result['reward'] == 65536
    assert not result['natural_language_answer_checked']
    trace = np.load(sample['trace']); trace[4, 0] = 109; np.save(sample['trace'], trace)
    result = outcome(case, sample, tools, lambda _: b'')
    assert not result['success'] and result['prefix'] == 1 and result['reward'] < 65536


def test_copy_companion_keeps_raw_call_budget_and_does_not_pad_requested_calls(tmp_path):
    case, sample, tools = fixtures(tmp_path, companion=True)
    result = outcome(case, sample, tools, lambda _: b'')
    assert result['success'] and result['actual_requested_calls'] == 5 and result['raw_charged_calls'] == 6
    assert not outcome(case, sample, tools, lambda _: b'', call_limit=5)['success']
    ledger = np.load(sample['ledger']); ledger[3+6*5+5] = 3; np.save(sample['ledger'], ledger)
    assert not outcome(case, sample, tools, lambda _: b'')['success']


def test_extra_real_call_and_missing_terminal_do_not_pass(tmp_path):
    case, sample, tools = fixtures(tmp_path, extra=True)
    assert not outcome(case, sample, tools, lambda _: b'')['success']
    case, sample, tools = fixtures(tmp_path)
    trace = np.load(sample['trace']); trace[14, 7:9] = -1; np.save(sample['trace'], trace)
    assert not outcome(case, sample, tools, lambda _: b'')['success']


def test_filesystem_arguments_compare_bytes_not_bpe_segmentation():
    tools = NS(get=lambda _:NS(lay=NS(WRITE=80,TEXT=81,END=82)))
    pieces = {1:b'ab',2:b'a',3:b'b',4:b'v'}.__getitem__
    fs = CAPABILITY_ORDER.index('fs')
    a = dict(capability=fs,request_tokens=[80,1,81,4,82])
    b = dict(capability=fs,request_tokens=[80,2,3,81,4,82])
    assert normalized_request(a,tools,pieces) == normalized_request(b,tools,pieces)
