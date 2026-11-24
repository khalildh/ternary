"""Teacher data executes the actor graphs; it is never labeled GPU/model policy."""
import json

import numpy as np

from tfs import actor_ref as A
from tfs.actor_capture import replay
from tfs.actor_curriculum import Oracle, FAMILIES, episode
from tfs.actor_v2 import layout_of
from tfs.native_dataset import describe
from tokenizers import Tokenizer
from test_tfs_checkpoint import source
from test_actor_native import prepare_fixture


def test_all_curriculum_families_use_compiled_control_and_mask_forced_outputs(source, tmp_path):
    step, artifacts, manifest = prepare_fixture(source, tmp_path)
    ts, lay = describe(step), layout_of(step)
    tokenizer = Tokenizer.from_file(str(step / "tokenizer.json"))
    oracle, rng = Oracle(artifacts, ts), np.random.default_rng(773)
    cfg = A.Config(actors=3, inbox=2)
    for family in FAMILIES:
        prompt, programs, rec = episode(lay, ts.get("calc").lay, tokenizer, rng, family)
        docs, trace, state, arena, forced = oracle.run(prompt, programs)
        assert state[5] == 1
        assert forced["calc"] == np.count_nonzero(trace[:, 2])
        assert sum(sum(mask) for _, mask in docs) == len(trace) - forced["calc"]
        start, count = state[cfg.at(0, 6):cfg.at(0, 8)]
        assert arena[start:start + count].tolist() == rec["answer_tokens"]
        replay_state, replay_arena, replay_docs = replay(artifacts, prompt, trace)
        np.testing.assert_array_equal(replay_state, state)
        np.testing.assert_array_equal(replay_arena, arena)
        assert replay_docs == docs
        if family == "nested":
            assert len(docs) == 3 and state[0] == 3
        if family == "cancel":
            assert state[cfg.at(1)] == A.CANCELLED and len(docs) == 1
        if family == "empty_recv":
            assert lay.framing.STATUS in docs[0][0]
        if family == "discovery":
            assert lay.framing.RET in docs[0][0]
