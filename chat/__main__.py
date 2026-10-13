"""Chat with a ternary model in the browser.

    uv run python -m chat --model data/int_train/model.npz              # then open http://127.0.0.1:8000
    uv run python -m chat --model m.npz --backend interp --port 8001    # backends: auto compiled interp ref mlx
    uv run python -m chat --model runs/hybrid-d384-10m                  # a triadic/train_memory.py attention run
    uv run python -m chat --model runs/hybrid-d384-10m --backend mlx    # the same run in MLX (the reference)

The model is a load_imodel .npz (an integer trainer checkpoint, or a float model quantized by
phase0.check_forward_int); the tokenizer is data/tokenizer.json. docs/chat.md has the details.
"""

import argparse
import sys
from pathlib import Path

from .engine import open_backend
from .prompts import ROOT, Tokenizer
from .server import Chat, serve


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "data" / "int_train" / "model.npz"))
    p.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    p.add_argument("--backend", default="auto", choices=["auto", "compiled", "interp", "ref", "mlx"],
                   help="auto: compiled tern on ARM64 macOS, else the numpy reference (mlx for a run directory); "
                        "compiled / interp take a run directory too (examples/chat_attn.tern); mlx: a run in MLX")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    for f in (a.model, a.tokenizer):
        if not Path(f).exists():
            sys.exit(f"not found: {f}")
    chat = Chat(open_backend(a.backend, a.model), Tokenizer(a.tokenizer))
    info = chat.info()
    httpd = serve(chat, a.host, a.port)
    print(f"{info['model']} ({info['params']:,} params, context {info['max_len']}) on {info['backend']}")
    print(f"chat: http://{a.host}:{httpd.server_address[1]}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
