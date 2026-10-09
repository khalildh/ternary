"""The training setup in tern (docs/tern_pipeline.md): the binary-file / bytes builtins, the
JSON parser (tern/std/json.tern), the .npz writer (tern/std/npz.tern), the byte-level BPE
tokenizer (tern/std/bpe.tern) against Hugging Face `tokenizers`, the TinyStories encoder against
phase0/data.py's token files, the integer model initialization (examples/int_init.tern) against
tern/intref_init.py's distribution, and an end-to-end micro run
(examples/train_tiny_end_to_end.tern)."""

import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
EXAMPLES = ROOT / "examples"

native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)
try:
    import tokenizers  # noqa: F401
    HAVE_HF = True
except ImportError:
    HAVE_HF = False
need_tokenizer = pytest.mark.skipif(not HAVE_HF or not (DATA / "tokenizer.json").exists(),
                                    reason="needs the `tokenizers` library and data/tokenizer.json")


def interpret(src, argv=(), path=None):
    out = []
    try:
        Interpreter(out=out.append, argv=[str(a) for a in argv]).run(src, str(path) if path else None)
        code = 0
    except TernError as e:
        out.append(f"error: {e}")
        code = 1
    return "".join(line + "\n" for line in out), code


# Programs that load data/tokenizer.json or encode megabytes allocate millions of objects; with
# TERN_GC_STRESS=1 (a collection at every allocation) they would take hours, so they run without it
# (the small programs here, and the rest of the suite, keep the stress setting).
NO_STRESS = {**os.environ, "TERN_GC_STRESS": "0"}


def compiled(src, tmp_path, argv=(), path=None, timeout=600, heavy=False):
    exe = tmp_path / "prog"
    build(src, str(exe), str(path) if path else None)
    r = subprocess.run(["perl", "-e", f"alarm {timeout}; exec @ARGV", str(exe), *map(str, argv)],
                       capture_output=True, text=True, timeout=timeout + 30, env=NO_STRESS if heavy else None)
    out = r.stdout + "".join(f"error: {line.removeprefix('error: ')}\n" for line in r.stderr.splitlines()[:1])
    return out, r.returncode


# ------------------------------------------------------------ builtins


BYTES_SRC = """
let d = args()[0]
let b = str_bytes("héllo")
print(len(b), b[1], b[2], bytes_str(b))
write_bytes(d + "/x.bin", b)
append_bytes(d + "/x.bin", str_bytes(" wörld"))
print(file_size(d + "/x.bin"))
let r = read_bytes_at(d + "/x.bin", 3, 4)
print(len(r), bytes_str(r), r[0] != 32)
print(len(read_bytes_at(d + "/x.bin", 10, 100)), len(read_bytes_at(d + "/x.bin", 100, 5)), len(read_bytes_at(d + "/x.bin", 0, 0)))
print(bytes_str(read_bytes_at(d + "/x.bin", 0, file_size(d + "/x.bin"))))
"""


@native
def test_bytes_builtins(tmp_path):
    want = "6 195 169 héllo\n13\n4 llo  true\n3 0 0\nhéllo wörld\n"
    assert interpret(BYTES_SRC, [tmp_path]) == (want, 0)
    assert compiled(BYTES_SRC, tmp_path, [tmp_path]) == (want, 0)


@native
@pytest.mark.parametrize("src,msg", [
    ("let v = ints_zeros(2)\nv[0] = 255\nprint(bytes_str(v))", "bytes_str(): contains a NUL byte"),
    ("let v = ints_zeros(1)\nv[0] = 255\nprint(bytes_str(v))", "bytes_str(): not valid UTF-8"),
    ("let v = ints_zeros(1)\nv[0] = 256\nprint(bytes_str(v))", "bytes_str(): value 256 at 0 is not a byte"),
    ("print(len(read_bytes_at(\"/nonexistent/x\", 0, 1)))", "cannot read /nonexistent/x"),
    ("print(len(read_bytes_at(\"/dev/null\", -1, 1)))", "read_bytes_at(): negative offset or count (-1, 1)"),
    ("print(file_size(\"/nonexistent/x\"))", "cannot read /nonexistent/x"),
])
def test_bytes_builtin_errors(tmp_path, src, msg):
    for out, code in (interpret(src), compiled(src, tmp_path)):
        assert code == 1 and msg in out, out


@native
def test_map_and_set_annotations(tmp_path):
    src = """
type Index = { words: map[str, int], seen: set[int] }
fn count(ix: Index, w: str) -> int {
    map_set(ix.words, w, map_get_or(ix.words, w, 0) + 1)
    set_add(ix.seen, len(str_bytes(w)))
    return map_get_or(ix.words, w, 0)
}
let ix = Index { words: map_new(), seen: set_new() }
let m: map[str, int] = ix.words
count(ix, "a")
print(count(ix, "a"), count(ix, "bc"), len(m), len(ix.seen))
"""
    assert interpret(src) == ("2 1 2 2\n", 0)
    assert compiled(src, tmp_path) == ("2 1 2 2\n", 0)


@native
def test_nested_fn_return_does_not_count_for_outer(tmp_path):
    src = "fn outer(n) {\n    fn inner(x) { return x * 2 }\n    print(inner(n))\n}\nouter(3)\n"
    assert interpret(src) == ("6\n", 0)
    assert compiled(src, tmp_path) == ("6\n", 0)


# ------------------------------------------------------------ JSON

JSON_SRC = """
import json
fn show(r) { return match r { Ok(x) => json.dump(x), Err(e) => e } }
for s in read_lines(args()[0]) { print(show(json.parse(s))) }
"""

JSON_DOCS = [
    '{"a": [1, -2.5e3, true, false, null, "x\\u00e9\\ud83d\\ude00\\n\\t\\"\\\\\\/"], "b": {}, "c": []}',
    '  [ 0, -0, 12345678901234, 1.5, 1E2, -3e-2, 99999999999999999999 ]  ',
    '"just a string"',
    '{"nested": {"deeper": [[[]], {"k": "v"}]}}',
    '[1,', '01', '"\\u0000"', '{"a" 1}', '[1] x', 'nul', '"\\ud800"', '"tab\there"', '',
]


@native
def test_json_parse_dump(tmp_path):
    (tmp_path / "docs.txt").write_text("\n".join(JSON_DOCS) + "\n")
    out, code = compiled(JSON_SRC, tmp_path, [tmp_path / "docs.txt"])
    assert code == 0
    assert interpret(JSON_SRC, [tmp_path / "docs.txt"]) == (out, 0)
    lines = out.splitlines()
    assert len(lines) == len(JSON_DOCS)
    for doc, got in zip(JSON_DOCS, lines):
        try:
            want = json.loads(doc)
        except ValueError:
            want = None
        if want is None or doc in ('"\\u0000"', '"\\ud800"'):
            assert got.startswith("json: "), (doc, got)
        else:
            back = json.loads(got)
            if isinstance(want, list) and doc.strip().startswith("[ 0"):
                assert back[:6] == want[:6] and back[6] == float(want[6])  # too large for an int: a float
            else:
                assert back == want, (doc, got)
    assert lines[-5] == "json: trailing characters at byte 4"
    assert lines[4] == "json: unexpected end of input at byte 3"


@native
@pytest.mark.skipif(not (DATA / "tokenizer.json").exists(), reason="needs data/tokenizer.json")
def test_json_reads_tokenizer_json(tmp_path):
    src = """
import json
let v = expect(json.read(args()[0]), "parse")
let model = unwrap(json.get(v, "model"))
print(len(unwrap(json.as_members(unwrap(json.get(model, "vocab"))))), len(unwrap(json.as_list(unwrap(json.get(model, "merges"))))))
write_file(args()[1], json.dump(v))
"""
    out, code = compiled(src, tmp_path, [DATA / "tokenizer.json", tmp_path / "back.json"], heavy=True)
    want = json.loads((DATA / "tokenizer.json").read_text())
    assert code == 0 and out == f"{len(want['model']['vocab'])} {len(want['model']['merges'])}\n"
    assert json.loads((tmp_path / "back.json").read_text()) == want


# ------------------------------------------------------------ npz


@native
def test_npz_writer(tmp_path):
    src = """
import npz
let w = npz.create(args()[0])
let a = ints_zeros(6)
for i in 0..6 { a[i] = i * 50 - 127 }
npz.add(w, "a8", 1, [2, 3], a)
let b = ints_zeros(3)
b[0] = -1
b[1] = 4294967296
b[2] = -6078832729528464400
npz.add(w, "layers.0.b64", 8, [3], b)
let s = ints_zeros(1)
s[0] = -7
npz.add(w, "s", 8, [], s)
let c = ints_zeros(2)
c[0] = -32768
c[1] = 32767
npz.add(w, "c16", 2, [2], c)
npz.add(w, "c32", 4, [1, 2], c)
npz.add(w, "empty", 8, [0], ints_zeros(0))
npz.close(w)
print(npz.crc32(w, 0, str_bytes("123456789"), 0, 9))
"""
    out, code = compiled(src, tmp_path, [tmp_path / "c.npz"])
    assert (out, code) == ("3421780262\n", 0)  # zlib.crc32(b"123456789")
    assert interpret(src, [tmp_path / "i.npz"]) == (out, 0)
    assert (tmp_path / "c.npz").read_bytes() == (tmp_path / "i.npz").read_bytes()
    assert zipfile.ZipFile(tmp_path / "c.npz").testzip() is None  # CRCs
    z = np.load(tmp_path / "c.npz")
    assert z["a8"].dtype == np.int8 and z["a8"].tolist() == [[-127, -77, -27], [23, 73, 123]]
    assert z["layers.0.b64"].tolist() == [-1, 4294967296, -6078832729528464400]
    assert z["s"].shape == () and int(z["s"]) == -7
    assert z["c16"].dtype == np.int16 and z["c16"].tolist() == [-32768, 32767]
    assert z["c32"].dtype == np.int32 and z["c32"].shape == (1, 2)
    assert z["empty"].shape == (0,)


# ------------------------------------------------------------ BPE tokenizer

TRICKY = [
    "Once upon a time, there was a little girl named Lily. She's happy!",
    "  hello   world \n\n  it's 123 apples...",
    "<|endoftext|>Tom said, “Let’s go!”<|endoftext|>",
    "I'M HERE, you're there, we've, they'll, he'd, I'm, it'S 'll ''s '",
    "tabs\tand\t\ttabs\n\n\nnewlines \n x  nbsp　ideographic em   sep",
    "numbers 3.14159 and 1,000,000 or ٣٤٥ and ½ ² Ⅻ",
    "emoji 😀👍🏽 CJK 漢字かな ﾊﾝｶｸ combining é é ñ",
    "punct!!! ??? ... --- *** ((x)) [y] {z} <a> @#$%^&",
    "    leading spaces and trailing    ",
    "x" * 300 + " " + "=" * 120 + " " * 50 + "end",
    "mixed123abc 123abc abc123 _under_score_ café's",
    "\u0000 nul and \u0085 next-line \u000b vt \u001c fs",
    "",
    " ",
    "\n",
    "a\r\nb\rc",
]

ENCODE_SRC = """
import bpe
let a = args()
let tok = expect(bpe.load(a[0]), "load")
let b = read_bytes(a[1])
let out = []
let s = 0
for i in 0..len(b) + 1 {
    let end = i == len(b)
    if end == false { end = b[i] == 30 }
    if end {
        let ids = []
        bpe.encode_bytes(tok, b, s, i, ids)
        for x in ids { push(out, x) }
        push(out, 65535)
        s = i + 1
    }
}
let v = ints_zeros(2 * len(out))
for i in 0..len(out) {
    v[2 * i] = out[i] - 256 * (out[i] / 256)
    if v[2 * i] < 0 { v[2 * i] = v[2 * i] + 256 }
    v[2 * i + 1] = (out[i] - v[2 * i]) / 256
}
write_bytes(a[2], v)
let texts = split(read_file(a[3]), "\\n")
for t in texts {
    if t != "" { print(bpe.decode(tok, bpe.encode(tok, t)) == t) }
}
"""


def hf_ids(texts):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    out = []
    for t in texts:
        out += tok.encode(t).ids + [65535]
    return out


def tern_ids(tmp_path, texts):
    (tmp_path / "in.txt").write_bytes("\x1e".join(texts).encode())
    # decode(encode(t)) == t except for special tokens (decode skips them, as HF does)
    (tmp_path / "lines.txt").write_text("\n".join(t for t in texts if "\n" not in t and "\0" not in t and "<|" not in t) + "\n")
    out, code = compiled(ENCODE_SRC, tmp_path, [DATA / "tokenizer.json", tmp_path / "in.txt", tmp_path / "ids.bin",
                                                tmp_path / "lines.txt"], heavy=True)
    assert code == 0, out
    return np.fromfile(tmp_path / "ids.bin", dtype="<u2").tolist(), out


@native
@need_tokenizer
def test_bpe_tricky_strings_match_hf(tmp_path):
    got, out = tern_ids(tmp_path, TRICKY)
    assert got == hf_ids(TRICKY)
    assert set(out.split()) == {"true"}  # decode(encode(t)) == t


@native
@need_tokenizer
def test_bpe_corpus_sample_matches_hf(tmp_path):
    """Stories from the validation and training text (the head of each, and from the middle of train)."""
    texts = []
    for name, offsets in (("valid", [0, 10_000_000]), ("train", [0, 1_000_000_000, 2_000_000_000])):
        path = DATA / f"TinyStoriesV2-GPT4-{name}.txt"
        if not path.exists():
            pytest.skip(f"needs {path}")
        with open(path, "rb") as f:
            for off in offsets:
                f.seek(off)
                chunk = f.read(400_000).decode("utf-8", errors="ignore")
                texts += [s.strip() for s in chunk.split("<|endoftext|>")[1:-1]]
    assert len(texts) > 300
    got, _ = tern_ids(tmp_path, texts)
    assert got == hf_ids(texts)


@native
@need_tokenizer
@pytest.mark.skipif(not (DATA / "valid.bin").exists() or not (DATA / "TinyStoriesV2-GPT4-valid.txt").exists(),
                    reason="needs data/valid.bin (phase0/data.py)")
def test_tinystories_encoder_matches_phase0(tmp_path):
    """The first chunk (8 MiB, whole stories) of the validation text, encoded by the tern
    pipeline with 2 workers, is a byte-identical prefix of phase0/data.py's valid.bin."""
    exe = tmp_path / "tokenize"
    src = EXAMPLES / "tokenize.tern"
    build(src.read_text(), str(exe), str(src))
    out = tmp_path / "v.bin"
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), str(DATA / "tokenizer.json"),
                        str(DATA / "TinyStoriesV2-GPT4-valid.txt"), str(out), "2", "1"],
                       capture_output=True, text=True, timeout=330, env=NO_STRESS)
    assert r.returncode == 0, r.stderr
    got = out.read_bytes()
    assert len(got) > 3_000_000
    with open(DATA / "valid.bin", "rb") as f:
        assert got == f.read(len(got))


# ------------------------------------------------------------ initialization

INIT_SRC = """
import int_init
let a = args()
print(int_init.init_model(a[0], 512, 64, 2, 4, 176, 7))
save_ints(a[1], int_init.dsilu_table())
let M = load_imodel(a[0])
print(len(M.layers), M.n_heads, len(M.norm))
"""


@native
def test_init_matches_intref_init_distribution(tmp_path):
    from tern import intref_bwd as B
    from tern import intref_init as I

    out, code = compiled(INIT_SRC, tmp_path, [tmp_path / "m.npz", tmp_path / "dsilu.npy"],
                         path=EXAMPLES / "_test.tern", heavy=True)
    assert code == 0, out
    lines = out.splitlines()
    assert lines[1] == "2 4 64"
    t = np.load(tmp_path / "m.npz")
    p = {k: np.asarray(v) for k, v in I.init_model(512, 64, 2, 4, 176, seed=7).items()}
    assert sorted(t.files) == sorted(p)
    for k in p:
        assert t[k].shape == p[k].shape, k
    # exact: tables, constants, formats
    for k in ("rope", "silu", "norm", "n_layers", "n_heads", "layers.1.mlp_subln"):
        assert np.array_equal(t[k].astype(np.int64), p[k].astype(np.int64)), k
    assert np.array_equal(np.load(tmp_path / "dsilu.npy"), B.DSILU.astype(np.int64))
    for k in [k for k in p if k.endswith((".shift", ".bits"))]:
        assert int(t[k]) == int(p[k]), k
    # same distribution: embedding int8 rows, per-row scales, trit densities, weight scales
    assert t["embed.q"].dtype == np.int8 and np.abs(t["embed.q"]).max(axis=1).min() == 127
    assert abs(t["embed.q"].std() - p["embed.q"].std()) < 0.03 * p["embed.q"].std()
    assert abs(t["embed.scale"].mean() / p["embed.scale"].mean() - 1) < 0.03
    for i in range(2):
        for k in ("q", "k", "v", "o", "gate", "up", "down"):
            c, pc = t[f"layers.{i}.{k}.codes"], p[f"layers.{i}.{k}.codes"]
            assert c.dtype == np.int8 and set(np.unique(c)) <= {-1, 0, 1}
            assert abs(np.mean(c != 0) - 0.69) < 0.03 and abs(c.mean()) < 0.08  # (std 0.013 for 64 x 64)
            assert abs(int(t[f"layers.{i}.{k}.scale"]) / int(p[f"layers.{i}.{k}.scale"]) - 1) < 0.05
    assert lines[0] == str(512 * 64 + 64 + 2 * (3 * 64 + 176 + 4 * 64 * 64 + 3 * 64 * 176))


# ------------------------------------------------------------ end to end


@native
@need_tokenizer
def test_end_to_end_micro(tmp_path):
    """Tokenize a small text in tern, initialize a micro model, train 4 steps, evaluate, save."""
    stories = ["Once upon a time, there was a little cat. The cat liked to play in the sun. " * 3,
               "Tom and Lily went to the park. They saw a big tree and a red ball! " * 3] * 40
    txt = tmp_path / "stories.txt"
    txt.write_text("\n<|endoftext|>\n".join(stories) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    src = EXAMPLES / "train_tiny_end_to_end.tern"
    exe = tmp_path / "e2e"
    build(src.read_text(), str(exe), str(src))
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), f"out={out}", f"train_txt={txt}",
                        f"valid_txt={txt}", "preset=micro", "steps=4", "batch=2", "seq=32", "warmup=2",
                        "eval_every=2", "eval_windows=4", "workers=2"],
                       capture_output=True, text=True, timeout=630, cwd=ROOT, env=NO_STRESS)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert sum(line.startswith("step ") for line in lines) == 4
    assert sum(line.startswith("eval ") for line in lines) == 3
    # the tern-encoded tokens are the HF tokenizer's, story by story (+ <|endoftext|> = 0)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    want = [i for s in stories for i in (*tok.encode(s.strip()).ids, 0)]
    assert np.fromfile(out / "train.bin", dtype="<u2").tolist() == want
    z = np.load(out / "model_out.npz")
    assert len(z.files) == 71 and z["embed.q"].shape == (8192, 64)
