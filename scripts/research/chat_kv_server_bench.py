"""Per-turn latency of a long chat with the integer hybrid (chat/engine.py HybridBackend), before and after the
persistent decoder (docs/chat.md "Long conversations").

A conversation whose first user message is a book excerpt of `doc` tokens (data/mix/valid_gutenberg.bin), then
`turns` short questions; each turn renders the whole conversation as the chat server does (build_prompt with its
budget and block cut) and generates a reply of up to `n` tokens. Modes:

    oneshot   one hybrid_int_gen process per turn (TERN_HYBRID_SERVE=0): the model loaded and the whole prompt
              prefilled every turn (the behaviour before)
    disk      the same with TERN_HYBRID_KVCACHE (one-shot kv_load / kv_save: a new cache file per turn)
    serve     the persistent decoder (serve=1): the cache kept in memory, each turn feeds what follows the cached prefix

Python: it spawns the decoder (tern has no process builtin) and uses the Hugging Face tokenizer.

    uv run python scripts/research/chat_kv_server_bench.py CKPT [doc=32000] [turns=4] [n=64] [modes=oneshot,serve]
        [tmax=33024] [args="pbits=auto"]
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chat.engine import HybridBackend  # noqa: E402
from chat.sampling import Params  # noqa: E402
from ternary.paths import DATA  # noqa: E402
from ternary.tokens import Tokenizer, build_prompt  # noqa: E402

QUESTIONS = ["Who is the narrator of this text?", "Summarize the last paragraph in one sentence.",
             "What happens next?", "Name two people mentioned above.", "What is the mood of the passage?",
             "Give the passage a title."]


def main():
    ck = sys.argv[1]
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    doc, turns, n = int(o.get("doc", 32000)), int(o.get("turns", 4)), int(o.get("n", 64))
    tmax = int(o.get("tmax", doc + 1024))
    tok = Tokenizer(Path(ck).parent / "tokenizer.json")
    book = np.fromfile(DATA / "mix" / "valid_gutenberg.bin", np.uint16)[:doc].tolist()
    text = tok.decode(book)
    stop = tuple(i for i in (tok.tok.token_to_id(t) for t in ("<|end|>", "<|user|>", "<|endoftext|>")) if i is not None)
    out = {}
    for mode in o.get("modes", "oneshot,serve").split(","):
        os.environ["TERN_HYBRID_ARGS"] = f"tmax={tmax} " + o.get("args", "pbits=auto")
        os.environ["TERN_HYBRID_SERVE"] = "1" if mode == "serve" else "0"
        kvdir = tempfile.mkdtemp(prefix="kvbench-", dir=o.get("kvroot"))
        if mode == "disk":
            os.environ["TERN_HYBRID_KVCACHE"] = kvdir
        else:
            os.environ.pop("TERN_HYBRID_KVCACHE", None)
        b = HybridBackend(ck)
        msgs, rows = [{"role": "user", "content": text + "\n\n" + QUESTIONS[0]}], []
        for t in range(turns):
            ids, _, _ = build_prompt(tok, msgs, "chat", "", budget=tmax - n, block=tmax // 4)
            p = Params(max_new=n, temp=0.8, top_k=40, seed=7 + t, stop=stop)
            t0 = time.perf_counter()
            first, reply, pre = None, [], {}
            for ev in b.generate(ids, p):
                if ev["type"] == "token":
                    first = first or time.perf_counter()
                    reply.append(ev["id"])
                elif ev["type"] == "prefill":
                    pre = ev
            wall = time.perf_counter() - t0
            row = {"turn": t, "prompt": len(ids), "fed": pre.get("fed", len(ids)), "prefill_ms": pre.get("ms"),
                   "first_token_s": round((first or time.perf_counter()) - t0, 3), "wall_s": round(wall, 3),
                   "reply": len(reply)}
            rows.append(row)
            print(mode, json.dumps(row), flush=True)
            msgs.append({"role": "assistant", "content": tok.decode(reply).strip() or "ok"})
            msgs.append({"role": "user", "content": QUESTIONS[(t + 1) % len(QUESTIONS)]})
        b.close()
        du = sum(f.stat().st_size for f in Path(kvdir).rglob("*") if f.is_file())
        shutil.rmtree(kvdir, ignore_errors=True)
        out[mode] = {"turns": rows, "disk_bytes": du}
        print(mode, "disk bytes", du, flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
