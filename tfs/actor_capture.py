"""Offline certification and SFT extraction from an actual native actor trace.

The native run produces model tokens and executes model/skill/controller kernels.
This module replays serialized actor weights to recover exact token loss masks,
then requires final state/arena equality with the native run. It never schedules
production actors, runs tools, or formats runtime frames in Python.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .actor_artifact import WireGraph
from .actor_native import verify
from .actor_v2 import write_eval


def copy_segments(plan, arena, table, prompt):
    """Generic descriptor transport, with explicit source/destination bounds."""
    for space, source, destination, length in np.asarray(plan).reshape(-1, 4):
        space, source, destination, length = map(int, (space, source, destination, length))
        if not length:
            continue
        if length < 0 or destination < 0 or destination + length > len(arena):
            raise ValueError("compiled memory descriptor outside destination")
        if space == 0:
            arena[destination:destination + length] = source
        else:
            buffer = {1: arena, 2: table, 3: prompt}.get(space)
            if buffer is None or source < 0 or source + length > len(buffer):
                raise ValueError("compiled memory descriptor outside source")
            arena[destination:destination + length] = buffer[source:source + length].copy()


def replay(artifacts, prompt, trace):
    artifacts = Path(artifacts)
    verify(artifacts)
    version, actors, inbox, context, bos, ns, width = map(int, np.load(artifacts / "native_config.npy"))
    if version != 2:
        raise ValueError("native trace requires protocol v2")
    system, reply, bootstrap = [WireGraph(artifacts / (kind + "_wire")) for kind in ("system", "reply", "bootstrap")]
    prompt, trace = np.asarray(prompt, np.int64), np.asarray(trace, np.int64)
    table = np.load(artifacts / "descriptor_tokens.npy")
    arena, mask = np.zeros(actors * context, np.int64), np.zeros(actors * context, np.uint8)
    state = system.step(np.r_[np.zeros(ns, np.int64), [0, 0, 0, len(prompt), 0]])

    def event(kind, actor, length):
        return system.step(np.r_[state[:ns], [kind, actor, 0, length, 0]])

    for row in trace:
        if row[0] < 0:
            break
        copy_segments(bootstrap.step(state[:ns]), arena, table, prompt)
        frame = reply.step(state[:ns])
        copy_segments(frame[ns + 5:], arena, table, prompt)
        state[:ns] = frame[:ns]
        actor, token, force, enabled, error, result, selected = map(int, row)
        if state[1] != actor or state[5] != 0:
            raise ValueError("native trace actor differs from compiled selection")
        base = 8 + actor * (15 + 3 * inbox)
        missing = int(state[base + 3] - state[base + 9])
        if missing:
            state = event(12, actor, missing)
        state = system.step(np.r_[state[:ns], [16, -1, token, 0, force]])
        if state[ns] != error or state[ns + 6] != enabled or state[5] != result or state[1] != selected:
            raise ValueError("native trace control differs from serialized weights")
        write = state[ns + 7:ns + 11]
        copy_segments(write, arena, table, prompt)
        if write[3]:
            mask[int(write[2])] = int(force == 0)
        state = event(12, actor, 1)
    documents = []
    for actor in range(int(state[0])):
        base = 8 + actor * (15 + 3 * inbox)
        start, length = actor * context, int(state[base + 3])
        if mask[start:start + length].any():
            documents.append((arena[start:start + length].tolist(), mask[start:start + length].tolist()))
    return state, arena, documents


def capture(artifacts, run_prefix, prompt_file):
    artifacts, prefix, prompt_file = Path(artifacts), str(run_prefix), Path(prompt_file)
    trace = np.load(prefix + "_trace.npy")
    state, arena, documents = replay(artifacts, np.load(prompt_file), trace)
    if not np.array_equal(state, np.load(prefix + "_state.npy")):
        raise ValueError("captured state differs from actual native execution")
    if not np.array_equal(arena, np.load(prefix + "_arena.npy")):
        raise ValueError("captured token arena differs from actual native execution")
    identity = json.loads((artifacts / "native_actor.json").read_text())
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    identity.update(capture="offline serialized-weight replay, exact native state/arena parity",
                    native_trace_sha256=digest(prefix + "_trace.npy"),
                    native_state_sha256=digest(prefix + "_state.npy"),
                    native_arena_sha256=digest(prefix + "_arena.npy"),
                    prompt_sha256=digest(prompt_file),
                    documents=len(documents), supervised_tokens=sum(sum(m) for _, m in documents))
    return documents, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts")
    parser.add_argument("run_prefix")
    parser.add_argument("prompt")
    parser.add_argument("evaluation_out")
    args = parser.parse_args()
    docs, identity = capture(args.artifacts, args.run_prefix, args.prompt)
    write_eval(args.evaluation_out, docs, identity)
    print(json.dumps({"documents": len(docs), "supervised_tokens": identity["supervised_tokens"],
                      "native_trace_sha256": identity["native_trace_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
