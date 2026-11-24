"""Chat with a ternary model in the browser.

    uv run python -m chat --model data/int_train/model.npz              # then open http://127.0.0.1:8000
    uv run python -m chat --model m.npz --backend interp --port 8001    # backends: auto compiled interp ref mlx
    uv run python -m chat --model runs/hybrid-d384-10m                  # a triadic/train_memory.py attention run
    uv run python -m chat --model runs/hybrid-d384-10m --backend mlx    # the same run in MLX (the reference)
    uv run python -m chat --model runs/tern-web                         # a run of examples/hybrid_train.tern
    uv run python -m chat --model runs/a --model runs/b                 # several: the client's dropdown chooses

The model is a load_imodel .npz (an integer trainer checkpoint, or a float model quantized by
phase0.check_forward_int) or a run directory; the tokenizer is the run's (its corpus), else data/tokenizer.json.
docs/chat.md has the details.
"""

import argparse
import sys
from pathlib import Path

from ternary.paths import RUNS

from .engine import open_backend, run_tokenizer
from ternary.paths import ROOT
from ternary.tokens import Tokenizer
from .server import Chat, model_name, serve


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", help="a model to serve; repeat it for several (the first is the "
                   "default, the others open on first use). Default: data/int_train/model.npz")
    p.add_argument("--tokenizer", default=None, help="default: the first model's (a tern run's tokenizer.json, a "
                   "Python run's corpus), else data/tokenizer.json")
    p.add_argument("--backend", default="auto", choices=["auto", "compiled", "interp", "ref", "mlx"],
                   help="auto: compiled tern on ARM64 macOS, else the numpy reference (mlx for a run directory); "
                        "compiled / interp take a run directory too (examples/chat_attn.tern); mlx: a run in MLX")
    p.add_argument("--fs-image", default=None, help="a merged checkpoint's filesystem image (tfs/disk.py), mounted at "
                   "the start of every conversation; the panel's Save writes the files back to it (docs/tfs.md)")
    p.add_argument("--fs-dir", default=None, help="one filesystem image per user, DIR/USER.tfs (the client's fs_user; "
                   "instead of --fs-image)")
    p.add_argument("--fs-persist", action="store_true", help="write the files back to the image after every reply, so "
                   "the next conversation mounts what the last one wrote (needs --fs-image or --fs-dir)")
    p.add_argument("--fetch-allow", default=None, help="turn the fetch tool on (a model merged with it, docs/tfs_fetch.md) "
                   "for these origins, comma-separated (https://en.wikipedia.org,...); off by default: every call denied")
    p.add_argument("--fetch-cache", default=None, help="the fetch tool's page cache, a TFS1 image (default: none)")
    p.add_argument("--fetch-log", default=None, help="a JSONL log of every fetch with its page's SHA-256")
    p.add_argument("--fetch-agent", default=None, help="fetch v2 / v3: the User-Agent the request sends (baked into "
                   "the nets; default tfs/fetch2.py AGENT, a placeholder: docs/tfs_fetch2.md \"User-Agent\")")
    p.add_argument("--ask", action="store_true", help="turn the self-call tool on (a model merged with it, "
                   "docs/tfs_ask.md): the model's calls run it on their prompt; off by default: every call is "
                   "answered <|ask_fail|>")
    p.add_argument("--ask-calls", type=int, default=8, help="with --ask: calls per conversation at most (all depths)")
    p.add_argument("--ask-tokens", type=int, default=512, help="with --ask: tokens generated for calls per conversation")
    p.add_argument("--ask-max-answer", type=int, default=128, help="with --ask: one answer's tokens at most")
    p.add_argument("--ask-log", default=None, help="a JSONL log of every self-call with its answer's SHA-256")
    p.add_argument("--msg-spool", default=None, help="turn agent messaging on (a model merged with --tools msg, "
                   "docs/tfs_msg.md): the spool directory shared with the other agents; off by default: the msg net is "
                   "built with an empty allowlist, every message denied, nothing sent")
    p.add_argument("--msg-agent", type=int, default=None, help="with --msg-spool: this agent's index")
    p.add_argument("--msg-allow", default="", help="with --msg-spool: the agent indices it may message (compiled into "
                   "its net), comma-separated")
    p.add_argument("--msg-keys", default=None, help="with --msg-spool: the keyring (python -m tfs.msg_rt keys)")
    p.add_argument("--msg-image", default=None, help="with --msg-spool: the image peers' get / list / put reach")
    p.add_argument("--msg-names", default="mom,dad,sam,alex,kim", help="the agents' names (puts' paths)")
    p.add_argument("--msg-log", default=None, help="a JSONL log of every message with its SHA-256")
    p.add_argument("--msg-calls", type=int, default=8, help="with --msg-spool: messages per conversation (the tree)")
    p.add_argument("--msg-tokens", type=int, default=512, help="with --msg-spool: tokens peers may generate per turn")
    p.add_argument("--msg-serve", action="store_true", help="with --msg-spool: also answer peers' messages (a thread)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--bench", default=str(RUNS / "bench.jsonl"),
                   help="modelbench results shown with each model (docs/modelbench.md --out)")
    p.add_argument("--claude", action="store_true", help="enable Ask Claude: the inspector's panel runs Claude Code "
                   "(`claude -p`) with only the inspector's MCP tools (docs/chat.md, Ask Claude); off by default")
    p.add_argument("--claude-timeout", type=float, default=300.0, help="seconds an Ask Claude answer may take")
    p.add_argument("--claude-model", default=None, help="the model Claude Code uses (default: its own default)")
    # ---- explain: the windows of the explanation tests' quick scan (lens/explain.py, docs/explanations.md)
    p.add_argument("--text", default=None, help="a text file: windows of it are the reference corpus of the "
                   "explanation tests (/api/explain/*) when the model has no scan file")
    p.add_argument("--corpus", default=None, help="a prepared corpus (tinystories, data/<name>): the same, from random "
                   "windows of its valid.bin")
    p.add_argument("--explain-windows", type=int, default=128, help="windows for the explanation tests' quick scan")
    p.add_argument("--explain-len", type=int, default=64, help="tokens per window (BOS included)")
    a = p.parse_args(argv)
    models = a.model or [str(ROOT / "data" / "int_train" / "model.npz")]
    a.tokenizer = str(a.tokenizer or run_tokenizer(models[0]) or ROOT / "data" / "tokenizer.json")
    for f in (*models, a.tokenizer):
        if not Path(f).exists():
            sys.exit(f"not found: {f}")
    names = {}
    for m in models:
        n = model_name(m)
        names[n if n not in names else f"{n} ({len(names)})"] = m
    (first, path0), *rest = names.items()
    if a.fs_image and a.fs_dir:
        sys.exit("--fs-image or --fs-dir, not both")
    if a.fs_persist and not (a.fs_image or a.fs_dir):
        sys.exit("--fs-persist needs --fs-image or --fs-dir")
    fs = dict(fs_image=a.fs_image, fs_persist=a.fs_persist, fs_dir=a.fs_dir)
    if a.fetch_allow:
        fs["fetch"] = dict(allow=a.fetch_allow, cache=a.fetch_cache, log=a.fetch_log)
        if a.fetch_agent:                    # fetch v2 / v3: the User-Agent their nets send
            fs["fetch"]["agent"] = a.fetch_agent
    if a.ask:
        fs["ask"] = dict(calls=a.ask_calls, tokens=a.ask_tokens, max_answer=a.ask_max_answer, log=a.ask_log)
    if a.msg_spool:
        if a.msg_agent is None or not a.msg_keys:
            sys.exit("--msg-spool needs --msg-agent and --msg-keys")
        fs["msg"] = dict(me=a.msg_agent, allow=[int(x) for x in a.msg_allow.split(",") if x], spool=a.msg_spool,
                         keys=a.msg_keys, image=a.msg_image, names=a.msg_names.split(","), log=a.msg_log,
                         calls=a.msg_calls, tokens=a.msg_tokens, serve=a.msg_serve)
    chat = Chat(open_backend(a.backend, path0, **fs), Tokenizer(a.tokenizer), name=first,
                models={n: (lambda m=m: open_backend(a.backend, m, **fs)) for n, m in rest},
                bench_files=[a.bench])
    info = chat.info()
    if info["vocab"] != chat.tok.vocab:
        print(f"warning: {a.tokenizer} has {chat.tok.vocab} tokens, the model {info['vocab']} (--tokenizer?)")
    if a.text or a.corpus:                          # ---- explain
        from lens.explain import configure
        ex = configure(chat, a.text, a.corpus, a.explain_windows, a.explain_len)
        print(f"explanation tests: {len(ex.windows)} windows from {ex.source}")
    httpd = serve(chat, a.host, a.port)
    if a.claude:                                    # ---- claude: Ask Claude (chat/claude.py)
        from .claude import Claude
        host = "127.0.0.1" if a.host in ("0.0.0.0", "::", "") else a.host
        chat.claude = Claude(f"http://{host}:{httpd.server_address[1]}", timeout=a.claude_timeout, model=a.claude_model)
        print(f"Ask Claude: on ({chat.claude.command[0]}, the inspector's MCP tools only)")
    print(f"{info['model']} ({info['params']:,} params, context {info['max_len']}) on {info['backend']}"
          + (f"; {len(rest)} more to choose from" if rest else ""))
    print(f"chat: http://{a.host}:{httpd.server_address[1]}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
