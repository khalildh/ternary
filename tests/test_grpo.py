"""RL on bAbI in tern (examples/grpo.tern, phase0/babi_rl.py, docs/chat.md "RL on bAbI"): the strict reward in tern
equals phase0.babi.check_strict; the replies the RL loop samples (many decoded together on views of the trainer's
flat parameters) are the tokens examples/chat_attn.tern and the MLX backend draw for the same seeds; the policy
gradient equals MLX's (triadic/hybrid_ref.py pggrad); interpreter and compiled program agree bit for bit."""

import json
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from phase0.babi import check, check_strict, step_reward, step_score  # noqa: E402
from phase0.babi_rl import (load_ragged, read_samples, save_ragged, write_model, write_questions,  # noqa: E402
                            write_vocab)
from tern.compiler import build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "grpo.tern"
TOKENIZER = ROOT / "data" / "tokenizer.json"
on_metal = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
needs_tok = pytest.mark.skipif(not TOKENIZER.exists(), reason="needs data/tokenizer.json")
SMALL = ["--vocab", "70", "--dim", "32", "--layers", "2", "--heads", "2", "--ffn-dk", "6", "--batch-size", "2",
         "--seq-len", "20"]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "grpo"
    build(PROG.read_text(), p, PROG)
    return p


def run(cmd, t=300):
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", *map(str, cmd)], capture_output=True, text=True,
                       timeout=t + 30, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def interp(*args, t=600):
    return run([sys.executable, "-m", "tern", PROG, *args], t)


def ref(*args):
    return run([sys.executable, "-m", "triadic.hybrid_ref", *args])


def test_check_strict():
    assert check_strict("kitchen", "Mary went to the kitchen. So the answer is kitchen.")
    assert check_strict("apple, football", "  so the ANSWER is\n apple,  football. ")
    assert check_strict("yes", "So the answer is yes.")
    # the loose check passes these, the strict one doesn't
    for reply in ["So the answer is kitchen, garden.", "So the answer is the kitchen.", "So the answer is kitchen",
                  "So the answer is kitchen. Or garden.", "Also the answer is kitchen."]:
        assert not check_strict("kitchen", reply), reply
    assert check("kitchen", "So the answer is kitchen, garden.")
    assert not check_strict("kitchen", "Xso the answer is kitchen.")


@needs_tok
def test_tern_reward_is_check_strict(tmp_path):
    """grpo.tern's reward on the reply's tokens (bytes, cut at "\\nUser:" as the harness does) equals check_strict on
    the decoded text, over hand-written and randomly perturbed replies."""
    from chat.prompts import Tokenizer
    from phase0.babi_rl import reply_text
    tok = Tokenizer(TOKENIZER)
    answers = ["kitchen", "apple, football", "yes", "north, west"]
    write_questions(tmp_path, [[0]] * len(answers), answers, [1] * len(answers))
    write_vocab(tmp_path, tok)
    texts = [" Mary went to the kitchen. So the answer is kitchen.\n", " So the answer is Apple,\tfootball.",
             " so the answer is yes. \nUser: no", " So the answer is yes.\nAssistant: So the answer is no.",
             " So the answer is north, west", " the answer is north, west.", " So the answer is kitchen. ",
             "So the answer is yes.", " Xso the answer is yes.", " So  the answer is kitchen,garden."]
    rng = random.Random(3)
    pieces = ["So", " the", " answer", " is", " kitchen", " yes", ".", ",", " football", " apple", "\n", "  ", "User:",
              " Mary", " north", " west", "\t", "So the answer is yes.", " So the answer is apple, football."]
    for _ in range(150):
        texts.append("".join(rng.choice(pieces) for _ in range(rng.randint(1, 8))))
    rows, qs = [], []
    for i, t in enumerate(texts):
        for q in range(len(answers)):
            rows.append(tok.encode(t))
            qs.append(q)
    save_ragged(tmp_path, "rw_tok", rows)
    np.save(tmp_path / "rw_q.npy", np.array(qs, np.int64))
    got = [int(v) for v in interp("rewards", tmp_path).split()[1:]]
    want = [int(check_strict(answers[q], reply_text(tok, r))) for r, q in zip(rows, qs)]
    assert got == want
    assert 20 < sum(want) < len(want) - 20


def test_step_score():
    facts = ["Mia went to the kitchen.", "Mia took the apple."]
    assert step_score("Mia went to the kitchen. Mia took the apple. So the answer is kitchen.", facts) == (2, 2)
    assert step_score(" Mia took the apple.\n Mia went home! So the answer is x.", facts) == (1, 2)
    assert step_score("Mia went to the kitchen.So the answer is kitchen.", facts) == (1, 1)
    assert step_score("Mia went to the kitchen.Mia took the apple. So the answer is x.", facts) == (0, 1)
    assert step_score("So the answer is kitchen.", facts) == (0, 0)
    assert step_score("Mia went to the kitchen. so the answer is kitchen.", facts) == (1, 2)   # case-sensitive split
    assert step_reward("kitchen", "Mia went to the kitchen. Mia left. So the answer is kitchen.", facts, 0.5) == 1.25
    assert step_reward("kitchen", "So the answer is kitchen.", facts, 0.5) == 1.0
    assert step_reward("garden", "Mia went to the kitchen. So the answer is kitchen.", facts, 0.5) == 0.0


@needs_tok
def test_tern_step_score_is_step_score(tmp_path, exe):
    """grpo.tern's step counts (on the reply's bytes, cut at "\nUser:") equal phase0.babi.step_score on the decoded
    text, over hand-written and randomly assembled replies, interpreted and compiled."""
    from chat.prompts import Tokenizer
    from phase0.babi_rl import reply_text
    tok = Tokenizer(TOKENIZER)
    facts = [["Mia went to the kitchen.", "Mia took the apple."], ["Omar is in the park."], []]
    write_questions(tmp_path, [[0]] * len(facts), ["kitchen", "park", "yes"], [1] * len(facts), facts)
    write_vocab(tmp_path, tok)
    texts = [" Mia went to the kitchen. Mia took the apple. So the answer is kitchen.",
             " Mia took the apple.\n\tMia went home! So the answer is kitchen.\nUser: Mia went to the kitchen.",
             " Omar is in the park.  Omar is in the park? So the answer is park.", "So the answer is yes.", "",
             "Mia went to the kitchen.So the answer is", " Omar is in the park. so the answer is park.",
             " Omar is in the  park. So the answer is park.", " \u00e9t\u00e9. Mia took the apple. ."]
    pieces = [" Mia", " went", " to", " the", " kitchen", ".", " Mia took the apple.", " Omar is in the park.", "\n",
              "  ", "?", "!", " So the answer is", " park", "\nUser:", "\t", " Mia went to the kitchen.", "So"]
    rng = random.Random(4)
    for _ in range(150):
        texts.append("".join(rng.choice(pieces) for _ in range(rng.randint(1, 9))))
    rows, qs = [], []
    for t in texts:
        for q in range(len(facts)):
            rows.append(tok.encode(t))
            qs.append(q)
    save_ragged(tmp_path, "rw_tok", rows)
    np.save(tmp_path / "rw_q.npy", np.array(qs, np.int64))
    want = ["%d/%d" % step_score(reply_text(tok, r), facts[q]) for r, q in zip(rows, qs)]
    out = interp("steps", tmp_path)
    assert out.split()[1:] == want
    assert run([exe, "steps", tmp_path]) == out
    assert sum(w.split("/")[0] != "0" for w in want) > 30 and sum(w.endswith("/0") for w in want) > 10


def attn_dir(tmp, prompts, seq_len=64):
    """A small random hybrid saved like a train_memory.py run, and grpo.tern's input directory for it."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_attn_model import make_run
    run_dir = make_run(tmp, "tri", 2)
    args = json.loads((run_dir / "args.json").read_text())
    (run_dir / "args.json").write_text(json.dumps({**args, "seq_len": seq_len}))
    d = tmp / "d"
    d.mkdir()
    write_model(d, run_dir, 4, seq_len)
    from chat.prompts import Tokenizer
    write_questions(d, prompts, ["x"] * len(prompts), [1] * len(prompts))
    write_vocab(d, Tokenizer(TOKENIZER))
    return run_dir, d


@needs_metal
@needs_tok
def test_rollouts_draw_chat_attn_and_mlx_tokens(tmp_path, exe):
    """The RL loop's replies (prompts prefilled once, replies decoded together in slots, on views of the flat
    parameters) are what examples/chat_attn.tern and the MLX backend generate alone with each reply's seed, at
    temperature 1 over the whole vocabulary; a long prompt ends at the context (64)."""
    from chat.engine import AttnBackend, MLXRunBackend, build_binary, ATTN_PROGRAM, ATTN_SOURCES
    from chat.sampling import Params
    rng = np.random.default_rng(4)
    prompts = [[0, 5, 9, 3], [0] + rng.integers(1, 8192, 9).tolist(), [0] + rng.integers(1, 8192, 56).tolist()]
    run_dir, d = attn_dir(tmp_path, prompts)
    G, seed, max_new = 3, 11, 12
    run([exe, "sample", d, tmp_path / "out", f"questions={len(prompts)}", f"group={G}", f"seed={seed}",
         f"max_new={max_new}"])
    got = read_samples(tmp_path / "out")
    assert len(got) == len(prompts) * G
    binary = build_binary(tmp_path / "chat_attn", ATTN_PROGRAM, ATTN_SOURCES)
    tern = AttnBackend(run_dir, compiled=True, binary=binary, cache=tmp_path / "cache")
    mlx = MLXRunBackend(run_dir)
    ended = set()
    for r in got:
        p = Params(max_new=max_new, temp=1.0, top_k=0, seed=seed + r["q"] * G + r["g"], stop=(0,))
        a = list(tern.generate(prompts[r["q"]], p))
        b = list(mlx.generate(prompts[r["q"]], p))
        ids = [e["id"] for e in a if e["type"] == "token"]
        assert ids == r["ids"] == [e["id"] for e in b if e["type"] == "token"], r
        assert (a[-1]["reason"] == "stop") == bool(r["stopped"])
        ended.add(a[-1]["reason"])
    assert "length" in ended and len({tuple(r["ids"]) for r in got}) > 3


@needs_tok
def test_rollouts_interpreter_equals_compiled(tmp_path, exe):
    run_dir, d = attn_dir(tmp_path, [[0, 5, 9, 3], [0, 7, 1]])
    opts = ["questions=2", "group=2", "seed=3", "max_new=4"]
    run([exe, "sample", d, tmp_path / "c", *opts])
    interp("sample", d, tmp_path / "i", *opts, t=900)
    assert (tmp_path / "c" / "samples.txt").read_text() == (tmp_path / "i" / "samples.txt").read_text()


def pg_dir(d):
    ref("init", d, *SMALL)
    rng = np.random.default_rng(5)
    seqs, plen = [], []
    for n in (21, 12, 17, 9, 21):                 # 5 sequences: 3 chunks of 2 rows, padded to different lengths
        seqs.append(rng.integers(0, 70, n).tolist())
        plen.append(int(rng.integers(2, n - 1)))
    save_ragged(d, "pg_tok", seqs)
    np.save(d / "pg_plen.npy", np.array(plen, np.int64))
    np.save(d / "pg_adv.npy", np.array([0.625, -0.375, -0.375, 0.5, -0.5]))
    return d


def test_policy_gradient_matches_mlx(tmp_path, exe):
    d = pg_dir(tmp_path / "m")
    ref("pggrad", d)
    out = interp("pggrad", d)
    loss = float(out.split()[-1])
    assert abs(loss - float(np.load(d / "mlx_loss.npy")[0])) < 1e-5
    worst = float(ref("compare", d / "tern_grad.npy", d / "mlx_grad.npy", d).split()[-1])
    assert worst < 1e-5
    g = np.load(d / "tern_grad.npy")
    assert run([exe, "pggrad", d]) == out
    assert np.array_equal(np.load(d / "tern_grad.npy").view(np.int32), g.view(np.int32))   # bit for bit


def tiny_loop_dir(d):
    """The SMALL random model (vocabulary 70) with prompts and a byte per token: for the parity reward."""
    ref("init", d, *SMALL)
    rng = np.random.default_rng(6)
    write_questions(d, [rng.integers(1, 70, int(n)).tolist() for n in (5, 8, 3)], ["x"] * 3, [1] * 3)
    save_ragged(d, "vocab", [[97 + i % 26] for i in range(70)])
    return d


def test_loop_interpreter_equals_compiled(tmp_path, exe):
    """Two iterations of the loop (sampling, the parity reward, the update) on a tiny model: the same samples, log
    columns and parameters, bit for bit, interpreted and compiled; the parameters moved."""
    d = tiny_loop_dir(tmp_path / "m")
    opts = ["questions=2", "group=4", "iters=2", "max_new=6", "lr=0.01", "warmup=1", "reward=parity", "seed=2"]
    run([exe, "grpo", d, tmp_path / "c", *opts])
    interp("grpo", d, tmp_path / "i", *opts, t=900)
    c, i = tmp_path / "c", tmp_path / "i"
    assert (c / "samples.txt").read_text() == (i / "samples.txt").read_text()
    strip = lambda p: [ln.split(" sample_s")[0] for ln in (p / "log.txt").read_text().splitlines()]
    assert strip(c) == strip(i) and len(strip(c)) == 2
    assert (c / "params.npy").read_bytes() == (i / "params.npy").read_bytes()
    assert not np.array_equal(np.load(c / "params.npy"), np.load(d / "params.npy"))
    assert any(float(ln.split()[5]) > 0 for ln in strip(c))           # some group was not degenerate
    assert len(load_ragged(d, "q_tok")) == 3


def tiny_v2_dir(d):
    """tiny_loop_dir with tokens that write sentences ("a", "b", "c", ". ") and supporting facts for the step reward."""
    ref("init", d, *SMALL)
    rng = np.random.default_rng(6)
    facts = [["a.", "b."], ["ab.", "c."], ["a."]]
    write_questions(d, [rng.integers(1, 70, int(n)).tolist() for n in (5, 8, 3)], ["x"] * 3, [1] * 3, facts)
    vocab = [[46, 32] if i % 4 == 0 else [97 + i % 3] for i in range(70)]
    save_ragged(d, "vocab", vocab)
    return d, facts, vocab


def test_dynamic_sampling_and_step_reward_loop(tmp_path, exe):
    """dynamic=K and step=λ: interpreted and compiled agree bit for bit; tern's step counts equal step_score; each
    iteration samples rounds of K questions in order until B groups with unequal rewards are kept."""
    d, facts, vocab = tiny_v2_dir(tmp_path / "m")
    opts = ["questions=2", "group=4", "iters=3", "max_new=6", "lr=0.01", "warmup=1", "reward=parity", "seed=2",
            "dynamic=3", "rounds=2", "step=0.5"]
    run([exe, "grpo", d, tmp_path / "c", *opts])
    interp("grpo", d, tmp_path / "i", *opts, t=900)
    c, i = tmp_path / "c", tmp_path / "i"
    for f in ("samples.txt", "steps.txt", "params.npy"):
        assert (c / f).read_bytes() == (i / f).read_bytes(), f
    strip = lambda p: [ln.split(" sample_s")[0] for ln in (p / "log.txt").read_text().splitlines()]
    assert strip(c) == strip(i) and len(strip(c)) == 3
    samples = read_samples(c)
    steps = [tuple(map(int, ln.split())) for ln in (c / "steps.txt").read_text().splitlines()]
    assert len(steps) == len(samples)
    for r, s in zip(samples, steps):
        text = b"".join(bytes(vocab[t]) for t in r["ids"]).decode()
        assert s[:3] == (r["it"], r["q"], r["g"]) and s[3:] == step_score(text, facts[r["q"]])
    assert any(s[3] > 0 for s in steps)
    drawn = 0
    for ln in strip(c):
        f = ln.split()
        kept, prompts = int(f[f.index("kept") + 1]), int(f[f.index("prompts") + 1])
        assert prompts in (3, 6) and kept <= 2 and (kept == 2 or prompts == 6)
        it = int(f[1])
        qs = [r["q"] for r in samples if r["it"] == it and r["g"] == 0]
        assert qs == [(drawn + k) % 3 for k in range(prompts)]          # questions in order, each round K more
        drawn += prompts
