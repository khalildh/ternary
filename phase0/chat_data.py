"""Dialogue data for chat fine-tuning (phase0/finetune_chat.py, docs/chat.md): Hugging Face datasets to JSONL.

Each output line is {"messages": [{"role": "system" | "user" | "assistant", "content": ...}, ...]}. A dataset needs
a "messages" column (OpenAI / chat-template style) or a "conversations" column (ShareGPT: from / value). Reading
parquet needs pyarrow, which the project does not depend on, so run with --with:

    uv run --with pyarrow python -m phase0.chat_data everyday smoltalk     # -> data/chat/<name>.<split>.jsonl
    uv run --with pyarrow python -m phase0.chat_data some-org/some-dataset --max 20000
"""

import argparse
import io
import json
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHAT_DIR = DATA_DIR / "chat"
PRESETS = {
    "everyday": "HuggingFaceTB/everyday-conversations-llama3.1-2k",   # 2.2k short, simple multi-turn chats
    "smoltalk": "HuggingFaceTB/smol-smoltalk",                        # ~460k chats used to tune SmolLM2-360M
}
ROLES = {"system": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}


def normalize(row):
    """A dataset row -> a list of {role, content}, or None if it is not a user / assistant conversation."""
    if row.get("messages") is not None:
        turns = [(m.get("role"), m.get("content")) for m in row["messages"]]
    elif row.get("conversations") is not None:
        turns = [(m.get("from"), m.get("value")) for m in row["conversations"]]
    else:
        return None
    out = []
    for role, content in turns:
        if ROLES.get(role) is None or not isinstance(content, str) or not content.strip():
            return None
        out.append({"role": ROLES[role], "content": content.strip()})
    if not any(m["role"] == "assistant" for m in out):
        return None
    return out


def parquet_urls(repo):
    """{config: {split: [urls]}} from the Hub's parquet listing (every dataset gets parquet files there)."""
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/parquet") as r:
        return json.load(r)


def rows(url):
    import pyarrow.parquet as pq
    with urllib.request.urlopen(url) as r:
        table = pq.read_table(io.BytesIO(r.read()))
    yield from table.to_pylist()


def convert(rows_iter, out, limit=None):
    n = 0
    with open(out, "w") as f:
        for row in rows_iter:
            msgs = normalize(row)
            if msgs is None:
                continue
            f.write(json.dumps({"messages": msgs}) + "\n")
            n += 1
            if limit and n >= limit:
                break
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", help=f"presets ({', '.join(PRESETS)}) or Hub dataset names")
    p.add_argument("--config", default=None, help="dataset config (default: the first)")
    p.add_argument("--max", type=int, default=None, help="at most this many conversations per split")
    a = p.parse_args()
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    for name in a.datasets:
        repo = PRESETS.get(name, name)
        listing = parquet_urls(repo)
        config = a.config or next(iter(listing))
        slug = name if name in PRESETS else repo.replace("/", "__")
        for split, urls in listing[config].items():
            out = CHAT_DIR / f"{slug}.{split}.jsonl"
            n = convert((r for u in urls for r in rows(u)), out, a.max)
            print(f"{repo} [{config}/{split}]: {n} conversations -> {out}")


if __name__ == "__main__":
    main()
