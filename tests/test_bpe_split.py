"""The split pre-tokenizer of tern/std/bpe.tern (split_pre_tokenizer: DeepSeek-style, single digits or groups of
<= 3; docs/next_pretraining.md "The tokenizer") against Hugging Face `tokenizers` running the same tokenizer.json
pre_tokenizer: the same pieces on tricky strings and random strings of tricky characters; and the trainer
(examples/bpe_train.tern) in split mode against HF's BpeTrainer with that pre-tokenizer, its vocabularies above
65536 (uint32 token files) and its nested start from an existing tokenizer's merges."""

import json
import random
import subprocess

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the ARM64 compiler target")

CJK = "[一-龥぀-ゟ゠-ヿ]+"
MAIN = (r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|"""
        r""" ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
# superword mode (bpe.tern mode 2): the word alternative takes up to 3 more words joined by single spaces
SUPER = MAIN.replace(r"[\p{L}\p{M}]+|", r"[\p{L}\p{M}]+(?: [\p{L}\p{M}]+){0,3}|", 1)


def hf_pre(ndig, mode=1):
    num = r"\p{N}" if ndig == 1 else r"\p{N}{1,3}"
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(num), "isolated"), pre_tokenizers.Split(Regex(CJK), "isolated"),
        pre_tokenizers.Split(Regex(SUPER if mode == 2 else MAIN), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


TRICKY = [
    "Once upon a time, there was a little girl named Lily. She's happy!",
    "  hello   world \n\n  it's 123 apples...",
    "I'M HERE, you're there, we've, they'll, he'd, I'm, it'S 'll ''s '",
    "tabs\tand\t\ttabs\n\n\nnewlines \n x  nbsp\u00a0ideographic\u3000em\u2003 sep",
    "numbers 3.14159 and 1,000,000 or ٣٤٥ and ½ ² Ⅻ 12345678 x2 2x",
    "emoji 😀👍🏽 CJK 漢字かなカナ ﾊﾝｶｸ 한국어 combining é é ñ",
    "大文字・小文字を無視 カタカナ゠ひらがな か゛き゜く\u3099け\u309a \u3040あ\u3097い コンピューター・タブレット",
    "punct!!! ??? ... --- *** ((x)) [y] {z} <a> @#$%^& .com self.x _private __init__ (the",
    "    leading spaces and trailing    ",
    "def f(x):\n    return x**2  # comment\n\n\nclass A:\n\tpass\r\n",
    "Español: ¿Qué tal? Français: « l'été » Deutsch: Größe Português: ação Italiano: perché",
    "हिन्दी العربية ไทย עברית Ελληνικά русский",
    "\u0000 nul and \u0085 next-line \u000b vt \u001c fs \u200d zwj\u200dx \ue000pua",
    "x  1  y \n 2 \n\n3\t\t4",
    "a\r\nb\rc  \r\n  d",
    "$100 €20 £3 5% #1 @2 ^3 ~4 `5` 'quoted' \"dq\"",
    "",
    " ",
    "\n",
    "  ",
]

POOL = list("aZé ñ\t\n\r  1٣½.,'!?$€-_()[]{}#@漢かカ한😀\u0301\u0300\u200d\u00a0\u3000\u0085\u000b\u0000\ue000ﾊ") + \
    list("・゠゛゜ーゝヿ\u3099\u309a\u3040\u3097") + \
    ["  ", "\r\n", " the", "x2", "'s", "..."]


def random_strings(n, seed=0):
    r = random.Random(seed)
    return ["".join(r.choice(POOL) for _ in range(r.randint(1, 40))) for _ in range(n)]


PIECES_SRC = """
import bpe
let a = args()
let sp = bpe.splitter_mode(parse_int(a[2]), parse_int(a[1]))
let b = read_bytes(a[0])
let s = 0
for i in 0..len(b) + 1 {
    let end = i == len(b)
    if end == false { end = b[i] == 30 }
    if end {
        let ends = []
        let j = s
        while j < i {
            j = bpe.next_piece(sp, b, j, i)
            push(ends, str(j - s))
        }
        print(join(ends, ","))
        s = i + 1
    }
}
"""


def hf_ends(pt, text):
    """Byte ends of the pieces (HF's offsets are in characters)."""
    ends = []
    for _, (a, e) in pt.pre_tokenize_str(text):
        ends.append(len(text[:e].encode()))
    return ",".join(map(str, ends))


@pytest.fixture(scope="module")
def pieces_exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("needs the ARM64 compiler target")
    exe = tmp_path_factory.mktemp("split") / "pieces"
    build(PIECES_SRC, str(exe), str(ROOT / "tests" / "pieces.tern"))
    return exe


SUPER_TRICKY = ["the cat sat on the mat and then the dog", "a  b c d e f g", "x\ty z w", "of the. In the end, a b",
                "café olé señor año más", "e\u0301 a\u0301 o\u0301 u", "self.x of the (the cat) the",
                "words then 123 more words", "漢字 the cat 漢字 and so", " leading words here ", "a\nb c d\ne f g h i j",
                "one two three four five six seven eight nine ten"]


@native
@pytest.mark.parametrize("ndig,mode", [(1, 1), (3, 1), (1, 2)])
def test_split_pieces_match_hf(tmp_path, pieces_exe, ndig, mode):
    texts = TRICKY + random_strings(3000, seed=ndig + 10 * mode) + (SUPER_TRICKY if mode == 2 else [])
    texts = [t for t in texts if "\x1e" not in t]
    (tmp_path / "in.txt").write_bytes("\x1e".join(texts).encode())
    r = subprocess.run([str(pieces_exe), str(tmp_path / "in.txt"), str(ndig), str(mode)], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    got = r.stdout.split("\n")[:len(texts)]
    pt = hf_pre(ndig, mode)
    bad = [(t, g, hf_ends(pt, t)) for t, g in zip(texts, got) if g != hf_ends(pt, t)]
    assert not bad, bad[:5]


# ------------------------------------------------------------ the trainer in split mode

def hf_train(docs, vocab, ndig, specials=()):
    from phase0.data import EOT
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = hf_pre(ndig)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(docs, trainer=trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=[EOT, *specials], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def write_docs(path, docs):
    from phase0.data import EOT
    path.write_text("".join(d + EOT for d in docs))


def mixed_docs(n, seed=0):
    r = random.Random(seed)
    words = ["aaaa", "banana", "Ünïcödé", "🙂🙂", "   ", "\n\n", "x1", "2024", "it's", "—", "self.x", "(the",
             "漢字かな", "大文字・小文字", "12345", "3.14", "  \r\n", "हिन्दी", "café", "$100", "...", "__init__"]
    return [" ".join(r.choice(words) for _ in range(r.randint(1, 30))).strip() for _ in range(n)] + TRICKY[:5]


needs_native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the ARM64 compiler target")


@needs_native
@pytest.mark.parametrize("ndig", [1, 3])
def test_split_trainer_matches_hf(tmp_path, ndig):
    from phase0 import web_data as W
    docs = [d for d in map(W.doc, mixed_docs(300, ndig)) if d]
    specials = ["<|user|>", "<|end|>"]
    hf_train(docs, 600, ndig, specials).save(str(tmp_path / "hf.json"))
    write_docs(tmp_path / "t.txt", docs)
    W.run_tern("train_tokenizer", tmp_path / "t.txt", tmp_path / "tern.json", 600, 2, 0, ",".join(specials),
               f"split{ndig}")
    assert json.load(open(tmp_path / "tern.json")) == json.load(open(tmp_path / "hf.json"))


def random_words(n, seed=0):
    r = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(r.choice(letters) for _ in range(r.randint(4, 9))) for _ in range(n)]


@needs_native
def test_vocab_above_65536_matches_hf(tmp_path):
    """70000 tokens (ids above 65535, the pair keys and heap past 2^16): the same tokenizer.json as HF's trainer,
    and examples/tokenize.tern writes ids equal to HF's encoding (trit11: the format of a 70000-token vocabulary, which
    it records in the directory's meta.json)."""
    from phase0 import web_data as W
    ws = random_words(30000, seed=3)
    r = random.Random(4)
    docs = [" ".join(r.choice(ws) for _ in range(40)) + f" {i}." for i in range(1500)]
    docs += [" ".join(ws[i:i + 20]) for i in range(0, len(ws), 20)] * 2
    hf = hf_train(docs, 70000, 1)
    hf.save(str(tmp_path / "hf.json"))
    write_docs(tmp_path / "t.txt", docs)
    W.run_tern("train_tokenizer", tmp_path / "t.txt", tmp_path / "tern.json", 70000, 4, 0, "", "split1")
    tern = json.load(open(tmp_path / "tern.json"))
    assert tern == json.load(open(tmp_path / "hf.json"))
    assert len(tern["model"]["vocab"]) == 70000
    test = docs[::50] + [t for t in TRICKY if t.strip()]
    write_docs(tmp_path / "e.txt", test)
    W.run_tern("tokenize", tmp_path / "tern.json", tmp_path / "e.txt", tmp_path / "e.bin", 2)
    from ternary import corpus as C
    assert C.token_format(tmp_path) == "trit11"
    got = C.read_tokens(tmp_path / "e.bin").tolist()
    want = [i for e in hf.encode_batch([W.doc(t) for t in test]) for i in (*e.ids, 0)]
    assert got == want and max(got) >= 65536


@needs_native
def test_nested_start(tmp_path):
    """init=: the new tokenizer (split mode, more tokens) keeps the old one's ids, strings and merges as its
    first ones (special tokens renamed by position), and tern's encoding with it is HF's."""
    from phase0 import web_data as W
    docs = [d for d in map(W.doc, mixed_docs(300, 7)) if d]
    write_docs(tmp_path / "a.txt", docs[:150])
    W.run_tern("train_tokenizer", tmp_path / "a.txt", tmp_path / "old.json", 400, 2, 0, "<|user|>,<|r1|>")
    write_docs(tmp_path / "b.txt", docs[150:] + random_words(300, 9))
    W.run_tern("train_tokenizer", tmp_path / "b.txt", tmp_path / "new.json", 900, 2, 0, "<|user|>,<|back|>",
               "split1", tmp_path / "old.json")
    old, new = (json.load(open(tmp_path / f)) for f in ("old.json", "new.json"))
    ov, nv = old["model"]["vocab"], new["model"]["vocab"]
    inv = {i: s for s, i in nv.items()}
    assert all(inv[i] == s for s, i in ov.items() if i >= 3) and inv[2] == "<|back|>" and len(nv) == 900
    assert new["model"]["merges"][:len(old["model"]["merges"])] == old["model"]["merges"]
    assert [t["content"] for t in new["added_tokens"]] == ["<|endoftext|>", "<|user|>", "<|back|>"]
    hf = Tokenizer.from_file(str(tmp_path / "new.json"))
    test = docs[::7] + [t for t in TRICKY if t.strip()] + ["<|user|>hi 123<|back|>x"]
    write_docs(tmp_path / "e.txt", test)
    W.run_tern("tokenize", tmp_path / "new.json", tmp_path / "e.txt",
               tmp_path / "e.bin", 2)
    got = np.fromfile(tmp_path / "e.bin", dtype="<u2").tolist()
    want = [i for e in hf.encode_batch([W.doc(t) for t in test]) for i in (*e.ids, 0)]
    assert got == want


MERGE_SRC = """
import bpe
let argv = args()
let tok = expect(bpe.load(argv[0]), "tok")
let b = read_bytes(argv[1])
let n = len(b)
# every piece (and every whole line, as one long piece) merged both ways: the rescan and the priority queue
let bad = 0
let pieces = 0
let i = 0
while i < n {
    let j = bpe.next_piece(tok, b, i, n)
    if j - i > 1 {
        let x = bpe.merge_bytes_with(tok, b, i, j, 0)
        let y = bpe.merge_bytes_with(tok, b, i, j, 1)
        pieces = pieces + 1
        if len(x) != len(y) {
            bad = bad + 1
        } else {
            for q in 0..len(x) {
                if x[q] != y[q] {
                    bad = bad + 1
                    break
                }
            }
        }
    }
    i = j
}
let lines = 0
let a = 0
for k in 0..n + 1 {
    if k == n || b[k] == 10 {
        if k - a > 1 {
            let x = bpe.merge_bytes_with(tok, b, a, k, 0)
            let y = bpe.merge_bytes_with(tok, b, a, k, 1)
            lines = lines + 1
            if len(x) != len(y) {
                bad = bad + 1
            } else {
                for q in 0..len(x) {
                    if x[q] != y[q] {
                        bad = bad + 1
                        break
                    }
                }
            }
        }
        a = k + 1
    }
}
print(pieces, lines, bad)
"""


@needs_native
def test_merge_algorithms_agree(tmp_path):
    """bpe.tern merges a piece by a rescan of its pairs (short pieces) or a priority queue (8+ bytes): the same
    tokens on every piece of mixed text, and on whole lines merged as single long pieces (many merges, repeated
    pairs: "aaaa", digits)."""
    docs = mixed_docs(400, seed=7)
    hf_train(docs, 900, 1).save(str(tmp_path / "tok.json"))
    (tmp_path / "t.txt").write_text("\n".join(docs + ["a" * 300, "ab" * 150, "漢字" * 100]))
    exe = tmp_path / "merge"
    build(MERGE_SRC, str(exe), str(ROOT / "tests" / "merge.tern"))
    r = subprocess.run([str(exe), str(tmp_path / "tok.json"), str(tmp_path / "t.txt")], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    pieces, lines, bad = map(int, r.stdout.split())
    assert pieces > 1000 and lines > 400 and bad == 0
