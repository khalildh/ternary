"""Run a plain-text question against an indexed archive and optional recurrent field."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from .pilot import encode, tokenizer


def ask(model, binary, reader, index, question, checkpoint=None, tokens=6, weighted=True):
    tok = tokenizer(model)
    query = encode(tok, question)
    if not 3 <= len(query) <= 64 or not 1 <= tokens <= 16:
        raise ValueError("expected 3..64 query tokens and 1..16 generated tokens")
    mode = "auto" if checkpoint else "fast"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "query.txt"
        path.write_text(",".join(map(str, query)) + "\n")
        command = [reader.resolve(), binary, checkpoint or "-", index, mode, path, str(tokens),
                   "indexed-weighted" if weighted else "indexed"]
        seen, position, answer = subprocess.check_output(command, text=True).split()
    return dict(mode=mode, tokens=int(seen), match=int(position),
                text=tok.decode(list(map(int, answer.split(","))), skip_special_tokens=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "binary", "reader", "index"):
        p.add_argument(name, type=Path)
    p.add_argument("question")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tokens", type=int, default=6)
    p.add_argument("--longest", action="store_false", dest="weighted")
    print(json.dumps(ask(**vars(p.parse_args())), ensure_ascii=False))
