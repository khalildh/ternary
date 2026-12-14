import os
import subprocess
import sys

import numpy as np
import pytest

from scripts.research.field_cpu.agent_trial import (
    GOLD, PROGRAMS, ROOT, TASKS, TEST, TRAIN, circuit, discover, execute, identify, prompts,
)
from scripts.research.field_cpu.agent_feedback import ALIASES, CHECK, FEEDBACK, correct
from scripts.research.field_cpu.continual import Replay


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tool")
    (directory / "skill").mkdir()
    subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_multi_skill_net.tern"),
                    str(directory / "skill")], check=True, cwd=ROOT,
                   env=dict(os.environ, TERN_DEVICE="cpu", TERN_NO_GPU="1"))
    tool = circuit(directory)
    # Use the portable evaluator if no native compiler is present.
    import shutil
    tool.fast = bool(shutil.which("clang"))
    return tool


def test_disjoint_prompts_and_operands():
    assert set(TRAIN).isdisjoint(TEST)
    rows = [q for i in range(len(TASKS)) for q in prompts(i)]
    rows += [frame.format(alias) for alias in ALIASES for frame in FEEDBACK+CHECK]
    assert len(rows) == len(set(rows)) == 384


def test_outcome_discovery_rejects_ambiguous_or_bad_rewards(net):
    assert [PROGRAMS[identify(net, i)] for i in range(len(TASKS))] == GOLD
    for examples in ([(2, 2, 4)], [(2, 2, 29)]):
        with pytest.raises(ValueError, match="ambiguous"):
            discover(net, examples)
    with pytest.raises(ValueError, match="numeric outcomes"):
        discover(net, [(2, 2, 999)])


def test_real_tool_chain_and_invalid_result(net):
    assert execute(net, (15, 86), 8, 4) == [(15, 8, 4, 12), (86, 12, 2, 24)]
    assert execute(net, (85, 86), 2, 4) == [(85, 2, 4, None)]
    with pytest.raises(ValueError):
        execute(net, (89,), 3, 1)


def test_feedback_updates_only_on_verified_error(net):
    policy = Replay(8, len(PROGRAMS))
    x = np.eye(2, 768, dtype=np.int8)*127
    policy.update([0], x[:1], np.array([[0]]))
    expected = [(a, b, a*b) for a, b in TRAIN]
    assert correct(net, policy, 1, x[1], expected)
    assert policy.head.predict(x).ravel().tolist() == [0, 2]
    assert not correct(net, policy, 2, x[1], expected)
    assert list(policy.records) == [0, 1]
