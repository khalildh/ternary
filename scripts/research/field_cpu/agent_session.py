"""Run a trusted unified checkpoint over JSON lines in disposable environments."""
import argparse
import json
from pathlib import Path
import sys

from .unified_agent import Agent, Graph, request


def respond(agent, item):
    if isinstance(item, str):
        item = {"text": item}
    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
        raise ValueError("expected a request string or object with text")
    if set(item) - {"text", "hex", "codec", "value"}:
        raise ValueError("unsupported request fields")
    codec = item.get("codec", "xz")
    if codec not in ("xz", "gzip", "bzip2"):
        raise ValueError("unsupported fixture codec")
    ports = ["tokens", "atomic"]
    payload = None
    if "hex" in item:
        if not isinstance(item["hex"], str) or len(item["hex"]) > 131072:
            raise ValueError("expected hex for up to 65536 bytes")
        payload = bytes.fromhex(item["hex"])
        ports.append("files")
        if len(payload) == 48:
            ports.append("buffers")
    value = item.get("value")
    if value is not None:
        if type(value) is not int or not 1 <= value <= 3:
            raise ValueError("expected a counter target from 1 through 3")
        ports.append("sandbox")
    result = request(agent, item["text"], ports, payload=payload, codec=codec, value=value)
    if "output" in result:
        result["hex"] = result.pop("output").hex()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--save", type=Path, help="new directory for retained session memory")
    args = parser.parse_args()
    agent = Agent(Graph.load(args.checkpoint))
    for line in sys.stdin:
        try:
            result = respond(agent, json.loads(line))
        except (ValueError, RuntimeError) as error:
            result = dict(error=str(error))
        print(json.dumps(result), flush=True)
    if args.save:
        args.save.mkdir()
        agent.save(args.save)


if __name__ == "__main__":
    main()
