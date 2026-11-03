"""The ternary voice (docs/tts.md): the tern front end reads text as PiVo's does, and the interpreter and the compiled
programs train and run the ternary student identically on a small synthetic corpus; plus the teacher driver's
helpers (no ONNX needed) and the WER scorer."""

import re
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from tts import teacher, wer

EX = ROOT / "examples"
native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the compiler target")

DICT = """\
'bout B AW1 T
a AH0
a(2) EY1
and AH0 N D
cents S EH1 N T S
doctor D AA1 K T ER0
dollars D AA1 L ER0 Z
fifty F IH1 F T IY0
first F ER1 S T
for F AO1 R # a comment
hundred HH AH1 N D R AH0 D
minus M AY1 N AH0 S
mister M IH1 S T ER0
nasa N AE1 S AH0
next N EH1 K S T
one W AH1 N
percent P ER0 S EH1 N T
point P OY1 N T
seven S EH1 V AH0 N
smith S M IH1 TH
the DH AH0
three TH R IY1
twenty T W EH1 N T IY0
two T UW1
c S IY1
p P IY1
u Y UW1
x EH1 K S
"""

# (text, phones or an error) as PiVo's frontend reads it (pivo/text.py)
CASES = [
    ("NASA, the next.", "<bos> N AE1 S AH0 , <space> DH AH0 <space> N EH1 K S T . <eos>"),
    ("Mr. Smith: $3.50!", "<bos> M IH1 S T ER0 <space> S M IH1 TH : <space> TH R IY1 <space> D AA1 L ER0 Z <space> "
                          "AH0 N D <space> F IH1 F T IY0 <space> S EH1 N T S ! <eos>"),
    ("the 21st", "<bos> DH AH0 <space> T W EH1 N T IY0 <space> F ER1 S T <eos>"),
    ("CPU 7%", "<bos> S IY1 <space> P IY1 <space> Y UW1 <space> S EH1 V AH0 N <space> P ER0 S EH1 N T <eos>"),
    ("-7, 102", "<bos> M AY1 N AH0 S <space> S EH1 V AH0 N , <space> W AH1 N <space> HH AH1 N D R AH0 D <space> "
                "T UW1 <eos>"),
    ("2.7", "<bos> T UW1 <space> P OY1 N T <space> S EH1 V AH0 N <eos>"),
    ("'bout", "error"),         # PiVo's tokenizer drops a leading apostrophe: bout is out of vocabulary
    ("one/two", "<bos> W AH1 N <space> T UW1 <eos>"),
    ("1/2", "error"),
    ("café", "error"),
    ("Dr. Who", "error"),       # who: not in this dictionary
]


def interp(src, *a):
    return subprocess.run([sys.executable, "-m", "tern", str(src), *map(str, a)], check=True, capture_output=True,
                          text=True, cwd=ROOT).stdout


@pytest.fixture(scope="module")
def exes(tmp_path_factory):
    d = tmp_path_factory.mktemp("tts")
    out = {}
    if target.RUNS_COMPILED:
        for name in ("tts_frontend", "tts_train", "tts_say"):
            src = EX / f"{name}.tern"
            build(src.read_text(), str(d / name), str(src))
            out[name] = d / name
    return out


def names(line):
    sym = [*"<pad> <bos> <eos> <space> . , ? ! ; :".split()]
    sym += "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
    sym += [v + s for v in "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split() for s in "012"]
    return " ".join(sym[int(t)] for t in line.split())


def frontend_lines(run, tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "dict").write_text(DICT)
    cases = CASES
    (tmp_path / "in.txt").write_text("\n".join(t for t, _ in cases) + "\n")
    run(f"dict={tmp_path / 'dict'}", f"in={tmp_path / 'in.txt'}", f"out={tmp_path / 'out.ids'}")
    got = (tmp_path / "out.ids").read_text().split("\n")
    return cases, got


def test_frontend(tmp_path):
    cases, got = frontend_lines(lambda *a: interp(EX / "tts_frontend.tern", *a), tmp_path)
    for (text, want), line in zip(cases, got):
        if want == "error":
            assert line == "", text
        else:
            assert names(line) == want, text


def test_frontend_spells_unknown_words(tmp_path):
    (tmp_path / "dict").write_text(DICT)
    out = interp(EX / "tts_frontend.tern", f"dict={tmp_path / 'dict'}", "strict=0", "text=next cup")
    assert out.splitlines()[1] == "<bos> N EH1 K S T <space> S IY1 Y UW1 P IY1 <eos>"


@native
def test_frontend_compiled(exes, tmp_path):
    _, got = frontend_lines(lambda *a: subprocess.run([exes["tts_frontend"], *a], check=True, cwd=ROOT,
                                                      capture_output=True), tmp_path / "c")
    _, want = frontend_lines(lambda *a: interp(EX / "tts_frontend.tern", *a), tmp_path / "i")
    assert got == want


def corpus(d, U=6, seed=0):
    """a random distilled corpus (the format of tts.teacher.distill)"""
    r = np.random.default_rng(seed)
    tok, dur, logd, feat, utok, ufr = [], [], [], [], [0], [0]
    for u in range(U):
        n = int(r.integers(4, 9))
        t = np.concatenate(([1], r.integers(3, 80, n), [2])).astype(np.int64)
        du = np.where(t >= 10, r.integers(1, 6, len(t)), 0).astype(np.int64)
        tok.append(t)
        dur.append(du)
        logd.append(np.rint(np.log1p(du) * 256).astype(np.int16))
        feat.append(r.integers(-2000, 2000, (int(du.sum()), 20)).astype(np.int16))
        utok.append(utok[-1] + len(t))
        ufr.append(ufr[-1] + int(du.sum()))
    d.mkdir(parents=True, exist_ok=True)
    for k, v in dict(tok=np.concatenate(tok), voi=np.arange(U, dtype=np.int64) % 2, dur=np.concatenate(dur),
                     logd=np.concatenate(logd), feat=np.concatenate(feat), utok=np.array(utok, np.int64),
                     ufr=np.array(ufr, np.int64)).items():
        np.save(d / f"{k}.npy", v)
    (d / "ids.txt").write_text("\n".join(" ".join(map(str, t)) for t in tok) + "\n")


def scrub(out):
    return re.sub(r"\d+ ms/step|loaded in \d+ ms|\(\d+ s\)", "", out)


def train_and_say(run, d, tag):
    outs = []
    for model in ("frame", "dur"):
        outs.append(run("tts_train", f"model={model}", f"data={d}", f"test={d}", "steps=6", "B=8", "H=16", "L=2",
                        "eval_every=3", f"out={d}/{tag}_{model}"))
    (d / f"{tag}_say").mkdir()
    (d / f"{tag}_tf").mkdir()
    outs.append(run("tts_say", f"ids={d}/ids.txt", "voice=1", f"frame={d}/{tag}_frame", f"dur={d}/{tag}_dur",
                    f"out={d}/{tag}_say"))
    outs.append(run("tts_say", f"corpus={d}", "limit=3", f"frame={d}/{tag}_frame", f"out={d}/{tag}_tf"))
    return [scrub(o) for o in outs]


def test_student_trains(tmp_path):
    corpus(tmp_path)
    outs = train_and_say(lambda name, *a: interp(EX / f"{name}.tern", *a), tmp_path, "i")
    assert "test: nmse" in outs[0] and "log-duration RMSE" in outs[1]
    assert len(list((tmp_path / "i_say").glob("u*.npy"))) == 6
    f = np.load(tmp_path / "i_tf" / "u0.npy")
    u = np.load(tmp_path / "ufr.npy")
    assert f.shape == (u[1] - u[0], 20) and f.dtype == np.int16


@native
def test_student_compiled_matches(exes, tmp_path):
    corpus(tmp_path)
    run_c = lambda name, *a: subprocess.run([exes[name], *a], check=True, capture_output=True, text=True,
                                            cwd=ROOT).stdout
    oc = train_and_say(run_c, tmp_path, "c")
    oi = train_and_say(lambda name, *a: interp(EX / f"{name}.tern", *a), tmp_path, "i")
    assert [o.replace(f"{tmp_path}/c_", "") for o in oc] == [o.replace(f"{tmp_path}/i_", "") for o in oi]
    for f in sorted(tmp_path.glob("c_*.npy")) + sorted(tmp_path.glob("c_say/*.npy")) + sorted(tmp_path.glob("c_tf/*.npy")):
        g = tmp_path / str(f.relative_to(tmp_path)).replace("c_", "i_", 1)
        assert np.array_equal(np.load(f), np.load(g)), f.name


def test_teacher_helpers():
    ph = teacher.phase(np.array([0, 2, 1, 0]), 200)
    assert ph.shape == (3, 4)
    assert np.allclose(ph[:, 0], [-0.5, 0.5, 0.0]) and np.allclose(ph[:, 3], np.log1p([2, 2, 1]) / np.log1p(200))
    f = np.zeros((1, 3, 20), np.float32)
    f[0, :, 18] = [-1.5, 0.0, 10]
    assert list(teacher.periods(f)[0]) == [255, 91, 32]
    assert np.array_equal(teacher.to_q([1.5, -0.25]), [384, -64])
    x, st = teacher.deemphasis(np.array([1.0, 0.0], np.float32), 0.0)
    assert np.allclose(x, [1.0, 0.85]) and st == pytest.approx(0.85)


def test_wer_helpers():
    assert wer.words("Sara's 2 cats!") == ["sara's", "two", "cats"]
    assert wer.edits("a b c".split(), "a x c d".split()) == 2
