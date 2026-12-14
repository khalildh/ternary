import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tern import intref_hybrid as H
from triadic.hybrid_step_loops import HybridTrainer
from triadic.looped_ffn import integer_init
from triadic.query_loop import query_steps
from triadic.step_loops import integer_matmuls, structured_batch
from tfs import latent_actor_chains as L, actor_mid_data as D
from tfs.actor_mid import Skill
from tfs.region import Nets
from tfs.shared_actor import tied_parameters


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    data = Path('build/actor-graph-curriculum-v2')
    if not data.exists():
        from tfs.actor_graph_curriculum import build
        data = tmp_path_factory.mktemp('latent_actor') / 'data'
        build(data, per_length=8, test_count=4)
    cfg = H.Cfg(*np.load(data/'cfg.npy').tolist())
    par = tied_parameters(integer_init(cfg, 0))
    actors = Nets(data/'actors', 94)
    actors.control.fast = actors.permission.fast = True
    return cfg, par, actors, Skill(data), json.loads((data/'manifest.json').read_text())


def test_payload_has_no_oracle_results(setup):
    case = setup[-1]['test_tasks']['4'][0]
    altered = copy.deepcopy(case)
    for step in altered['steps']:
        step['value'] = -999
        step['fs_before'] = [['forged', 999]]
    a, b = L.program(case, 1), L.program(altered, 1)
    assert a['instructions'] == b['instructions']
    np.testing.assert_array_equal(a['tok'], b['tok'])
    np.testing.assert_array_equal(a['anchor'], b['anchor'])


@pytest.mark.parametrize('interval', [0, 1, 2])
def test_interleaved_stream_matches_full_forward(interval):
    tr = HybridTrainer(0, names=16, batch=1, iterations=4, steps=10)
    tok, targets, anchor, *_ = structured_batch(np.random.default_rng(1),
        names=16, dim=32, batch=1, iterations=8)
    with integer_matmuls():
        tr.iterations = 8; tr.reset_interval = interval
        ref = tr.forward_trace(tok, targets, anchor)
        stream = query_steps(tr, tok, anchor, depth=8, interval=interval)
        # Arbitrary unrelated tool state updates between next() calls must not
        # disturb latent recurrence. Full reference checks reset semantics.
        files = {}
        for i in range(8):
            logits, latent = next(stream)
            np.testing.assert_array_equal(logits, ref['heads'][i]['logits'][-1:])
            assert latent.dtype == np.int64
            files[i] = i*i
        assert len(files) == 8


@pytest.mark.parametrize('interval', [0, 1, 2])
def test_compiled_actor_and_fs_survive_latent_updates(setup, interval):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['16'][0]
    with integer_matmuls():
        row = L.run(tr, cfg, par, actors, skill, case, 33, interval,
            override_node=lambda i, n, p: p['expected_nodes'][i], exact_child=True)
    # SUPPLIED node trace and exact publisher: infrastructure, not learning.
    assert row['complete_chain'] and row['filesystem_correct']
    assert row['explicit_state_checks'] == 17
    assert row['query_resets'] == (16//interval if interval else 0)
    assert row['forbidden_attention'] == 0
    if interval == 2:
        p = L.program(case, 33)
        tr.iterations = 17; tr.reset_interval = 2
        with integer_matmuls():
            full = tr.forward_trace(p['tok'], np.full((17, 129), -1, np.int64), p['anchor'])
        reference_hashes = [hashlib.sha256(h['x'][-1:].tobytes()).hexdigest()
                            for h in full['heads']]
        assert row['latent_hashes'] == reference_hashes


def test_wrong_prediction_is_executed_not_repaired(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    with integer_matmuls():
        row = L.run(tr, cfg, par, actors, skill, case, 33, 2,
            override_node=lambda i, n, p: p['stop'], exact_child=True)
    assert row['children'] == 0 and row['halted']
    assert not row['complete_chain'] and not row['transition_correct']


def test_next_argument_uses_actual_return(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    changed = (case['steps'][0]['value'] + 1) % 10
    with integer_matmuls():
        row = L.run(tr, cfg, par, actors, skill, case, 33, 2,
            override_node=lambda i, n, p: p['expected_nodes'][i], exact_child=True,
            override_result=lambda owner, value: changed if owner == 1 else None)
    assert row['actual_requests'][1][2] == D.NUM + changed
    assert not row['complete_chain']


def test_poisoned_judge_targets_do_not_change_execution(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    poisoned = copy.deepcopy(case)
    for step in poisoned['steps']:
        step['value'] = (step['value'] + 1) % 10
    rows = []
    with integer_matmuls():
        for item in (case, poisoned):
            rows.append(L.run(tr, cfg, par, actors, skill, item, 33, 2,
                override_node=lambda i, n, p: p['expected_nodes'][i], exact_child=True))
    for key in ('actual_requests', 'events', 'filesystem', 'answer', 'latent_hashes'):
        assert rows[0][key] == rows[1][key]
    assert rows[0]['complete_chain'] and not rows[1]['complete_chain']


def test_neural_policy_can_halt_without_host_terminal_check(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    with integer_matmuls():
        row = L.run(tr,cfg,par,actors,skill,case,33,2,
            override_node=lambda i,n,p:p['expected_nodes'][0],
            request_policy=lambda node,value,book:[D.PUBLISH,D.NUM+value,D.RET])
    assert row['halted'] and row['children']==0 and not row['complete_chain']
    assert row['neural_requests'] and row['selected_nodes'][0]!=row['expected_nodes'][-1]


def test_neural_request_is_not_repaired_from_instruction(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=128, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    emitted=[D.ASK,D.BOS,D.BOOK_RAW,D.NUM+30,D.PLUS,D.NUM+30,D.EQ,D.GO]
    with integer_matmuls():
        row=L.run(tr,cfg,par,actors,skill,case,33,2,
            override_node=lambda i,n,p:p['expected_nodes'][0],
            request_policy=lambda node,value,book:emitted)
    assert row['actual_requests'][0]==emitted[1:-1]
    assert row['root_generations'][0]==emitted and not row['complete_chain']


def test_neural_out_of_vocabulary_is_rejected_not_remapped(setup):
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0,names=128,batch=1,steps=10)
    with integer_matmuls():
        row=L.run(tr,cfg,par,actors,skill,meta['test_tasks']['4'][0],33,2,
            request_policy=lambda node,value,book:[127])
    assert row['error']=='token outside vocabulary' and not row['complete_chain']


def test_feedback_only_between_executed_calls(setup):
    from triadic.fern_probe import normalized
    cfg, par, actors, skill, meta = setup
    tr = HybridTrainer(0, names=32, batch=1, steps=10)
    case = meta['test_tasks']['4'][0]
    inputs = []

    def transition(state, initial):
        inputs.append(hashlib.sha256(state.tobytes()).hexdigest())
        return normalized(state)[0]

    with integer_matmuls():
        row = L.run(tr, cfg, par, actors, skill, case, 33, 0, transition=transition,
                    override_node=lambda i, n, p: p['expected_nodes'][i], exact_child=True)
    assert row['complete_chain'] and row['query_resets'] == 0
    assert inputs == row['latent_hashes'][:-1]
    assert len(inputs) == 4 and row['explicit_state_checks'] == 5
