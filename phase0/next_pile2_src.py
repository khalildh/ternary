"""data/next-pile2's sources (phase0/next_pile2.py): the 2B plan of docs/next_pretraining.md "Data for the next run".

tokens: planned fresh train tokens at 2B (the build scales them with --tokens); bpt: bytes per token (measured on
next-pile, a guess for the new ones) to size the text; kind / inject / group as phase0/next_pile.py's SOURCES; prev:
next-pile's token file of the same source, whose documents next-pile's train.bin did not take are fresh too (the
seen filter of the build finds them).
"""

from ternary.corpus import DATA_DIR

OUT = DATA_DIR / "next-pile2"
LANGS = ["es", "fr", "de", "pt", "it"]

S = dict
SOURCES = {
    "fineweb-edu": S(tokens=320e6, bpt=4.81, kind="text", inject=True, group="web", prev="fineweb-edu",
                     license="ODC-By 1.0 (+ Common Crawl terms)",
                     note="FineWeb-Edu (karpathy/fineweb-edu-100b-shuffle) shards 5-11, without data/mix's documents"),
    "cosmopedia": S(tokens=90e6, bpt=5.57, kind="text", inject=True, group="web", prev="cosmopedia", license="ODC-By",
                    note="Cosmopedia v2 shard 0's documents data/mix did not take"),
    "wikipedia": S(tokens=100e6, bpt=4.36, kind="text", inject=True, group="web", prev="wikipedia",
                   license="CC BY-SA 3.0 / GFDL", note="English Wikipedia 2023-11-01 shards 0-1 (>= 500 characters), "
                   "without data/mix's articles"),
    "python": S(tokens=120e6, bpt=3.77, kind="text", inject=True, group="code", prev="python",
                license="ODC-By; files under their repositories' licenses",
                note="python-edu (Avelina/python-edu-cleaned) shard 2, and shards 0-1's files next-pile did not take"),
    "stack-edu": S(tokens=80e6, bpt=3.7, kind="text", inject=True, group="code",
                   license="per file: MIT, Apache-2.0, BSD, ISC (attribution; common-pile/stackv2_edu_filtered)",
                   note="Common Pile stack-edu, permissively licensed files (stack-edu-0094): every file of >= 8k "
                        "tokens (~30 kB), and a sample of the short ones"),
    "math": S(tokens=150e6, bpt=3.54, kind="text", inject=True, group="math", prev="math", license="ODC-By",
              note="FineMath 4+ shard 2, and shards 0-1's pages next-pile did not take"),
    "arxiv": S(tokens=70e6, bpt=3.6, kind="text", inject=True, group="math",
               license="CC BY / BY-SA / CC0 per paper (common-pile/arxiv_papers_filtered)",
               note="Common Pile arXiv papers (arxiv-papers-0007), LaTeX converted to text with math kept"),
    "gutenberg": S(tokens=140e6, bpt=4.17, kind="text", inject=True, group="books",
                   license="public domain in the US (PG headers stripped)",
                   note="Project Gutenberg shards 0-1's books data/mix did not take, whole"),
    "books1929": S(tokens=80e6, bpt=4.3, kind="text", inject=True, group="books", license="public domain",
                   note="Common Pile pre-1929 books (public_library_1929_dolma-0025; HathiTrust / IA scans), whole, "
                        "without the works also in Gutenberg (MinHash of 5-word shingles)"),
    "doab": S(tokens=30e6, bpt=4.4, kind="text", inject=True, group="books", license="CC BY (a few CC BY-SA)",
              note="Common Pile DOAB open-access books (doab-0004)"),
    **{f"wiki_{l}": S(tokens=12e6, bpt=4.0, kind="text", inject=True, group="multilingual", prev=f"wiki_{l}",
                      license="CC BY-SA 3.0 / GFDL",
                      note=f"Wikipedia ({l}) 2023-11-01, the pile-v5 shard after next-pile's 61 MB") for l in LANGS},
    "chat": S(tokens=60e6, bpt=4.2, kind="chat", inject=False, group="chat", prev="chat",
              license="Apache-2.0; self-oss-instruct ODC-By",
              note="SmolTalk conversations (magpie-ultra shards 0-1 and the other subsets) data/mix did not take"),
    "chatraw": S(tokens=40e6, bpt=4.0, kind="chat", inject=False, group="chat",
                 license="Apache-2.0 (smol-smoltalk, NuminaMath-CoT), MIT (UltraChat), CC BY 4.0 (CoT-Collection)",
                 note="pile-v5's raw sources, the rows its seeded sampling left out: UltraChat 200k, smol-smoltalk, "
                      "NuminaMath-CoT (no GSM8K items), CoT-Collection"),
    "selfcorrect": S(tokens=40e6, bpt=1.85, kind="chat", inject=False, group="self-correction", gen=True,
                     note="examples/next_synth/arith.tern traces, new seeds"),
    "search": S(tokens=12e6, bpt=1.9, kind="chat", inject=False, group="self-correction", gen=True,
                note="examples/next_synth/search.tern traces, new seeds"),
    "prm800k": S(tokens=15e6, bpt=3.0, kind="chat", inject=False, group="self-correction", license="MIT",
                 note="PRM800K (tasksource/PRM800K) solutions step by step: a step rated wrong, then `Check: this "
                      "step is wrong. Redo.` and the chosen step; MATH-500 problems left out"),
    "commits": S(tokens=25e6, bpt=3.6, kind="text", inject=False, group="self-correction",
                 license="MIT (commits of permissively licensed repositories)",
                 note="CommitPackFT Python (bigcode/commitpackft): the file before, the commit message, the file after"),
    "cot": S(tokens=8e6, bpt=1.8, kind="chat", inject=False, group="reasoning", gen=True,
             note="phase0/cot_data.py problems, a new seed"),
    "passkey": S(tokens=9e6, bpt=4.6, kind="text", inject=False, group="recall", gen=True,
                 note="recall.tern pass keys, 1k-8k tokens, fresh filler"),
    "mqar": S(tokens=8e6, bpt=4.6, kind="text", inject=False, group="recall", gen=True,
              note="recall.tern MQAR, 1k-8k tokens, fresh filler"),
    "bookqa": S(tokens=8e6, bpt=4.3, kind="text", inject=False, group="recall", gen=True,
                note="recall.tern book questions, 1k-8k tokens, fresh books"),
    "passkey_long": S(tokens=12e6, bpt=4.6, kind="text", inject=False, group="recall", gen=True,
                      note="recall.tern pass keys, 8k-32k tokens"),
    "mqar_long": S(tokens=11e6, bpt=4.6, kind="text", inject=False, group="recall", gen=True,
                   note="recall.tern MQAR, 8k-32k tokens"),
    "bookqa_long": S(tokens=12e6, bpt=4.3, kind="text", inject=False, group="recall", gen=True,
                     note="recall.tern book questions, 8k-32k tokens"),
}
FRESH = sum(s["tokens"] for s in SOURCES.values())
assert abs(FRESH - 1.5e9) < 1, FRESH
BOOKS = ["gutenberg", "books1929", "doab"]
RECALL = ["passkey", "mqar", "bookqa", "passkey_long", "mqar_long", "bookqa_long"]


def text_path(name, split):
    return OUT / "text" / f"{name}.{split}.txt"


def tok_path(name, split):
    return OUT / "tok" / f"{split}.{name}.bin"


def text_bytes(name, slack=1.25):
    """Train text to write for a source: its planned tokens' bytes, with slack for the seen filter."""
    s = SOURCES[name]
    return int(s["tokens"] * s["bpt"] * slack)
