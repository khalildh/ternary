"""Prepare and serve the merged checkpoint and its five accepted training proof receipts."""
import argparse
import functools
import hashlib
import http.server
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ("worker0", "worker1", "merge", "base-score", "merged-score")


def build_archive(destination, fixtures, hosting):
    weights = json.loads((fixtures / "weights.json").read_bytes())
    raw = bytes(x for centre in weights for x in centre)
    canonical = json.dumps(weights, separators=(",", ":")).encode()
    scored = json.loads((fixtures / "merged-score.json").read_bytes())
    if hashlib.sha256(canonical).hexdigest() != scored["checkpointSHA256"]:
        raise ValueError("checkpoint differs from the scored fixture")
    proofs = json.loads((hosting / "openings.json").read_bytes())
    if len(weights) != 40 or any(len(c) != 64 for c in weights) or max(raw) > 16 or len(proofs) != 10:
        raise ValueError("invalid model or openings")
    (destination / "checkpoint.bin").write_bytes(raw)
    (destination / "checkpoint.json").write_bytes(canonical)
    for name in ("chunks", "openings", "receipts"):
        (destination / name).mkdir()
    for i, proof in enumerate(proofs):
        (destination / "chunks" / str(i)).write_bytes(raw[i*256:(i+1)*256])
        (destination / "openings" / str(i)).write_bytes(bytes.fromhex(proof[2:]))
    for i, name in enumerate(RECEIPTS):
        receipt = json.loads((fixtures / (name + ".json")).read_bytes())
        (destination / "receipts" / str(i)).write_bytes(bytes.fromhex(receipt["proof"][2:]))
    manifest = {"modelCommitment":scored["model"],"canonicalCheckpointSHA256":scored["checkpointSHA256"],
                "rawCheckpointSHA256":hashlib.sha256(raw).hexdigest(),"chunkBytes":256,"chunks":10,
                "receiptOrder":list(RECEIPTS)}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def serve(directory, port):
    if not (directory / "manifest.json").is_file():
        raise ValueError("use a prepared round archive")
    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=directory)) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("directory", type=Path)
    prepare.add_argument("--fixtures", type=Path, default=ROOT / "shared/generated")
    prepare.add_argument("--openings", type=Path, default=ROOT / "hosting/generated")
    host = commands.add_parser("serve")
    host.add_argument("directory", type=Path)
    host.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare":
        args.directory.mkdir()
        build_archive(args.directory, args.fixtures, args.openings)
    else:
        serve(args.directory, args.port)
