"""Offline expert event tapes checked through actual actor controller weights.

These witnesses certify structured controller events. They do not claim that a
language model emitted the native actor token protocol or that a GPU ran here.
"""
from dataclasses import astuple
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from . import actor_ref as A


class Circuit:
    """Generic sparse ReGLU evaluator; deliberately contains no actor decisions."""
    def __init__(self, path):
        load = lambda n: np.load(Path(path) / f"{n}.npy", allow_pickle=False)
        meta = load("meta")
        self.wires = int(meta[1])
        self.inputs, self.outputs = load("input_w"), load("output_w")
        self.cw, self.cv = load("const_w"), load("const_v")
        self.ow, depths = load("op_w"), load("op_d")
        left, gate = load("op_l").reshape(-1, 3), load("op_g").reshape(-1, 3)
        if not np.isin(left[:, 2], [-1, 1]).all() or not np.isin(gate[:, 2], [-1, 1]).all():
            raise ValueError("actor circuit coefficients are not trits")
        self.layers = []
        for d in range(1, int(meta[4]) + 1):
            ops = np.flatnonzero(depths == d)
            self.layers.append((ops, left[np.isin(left[:, 0], ops)], gate[np.isin(gate[:, 0], ops)]))

    def __call__(self, state, event):
        vals = np.zeros(self.wires, np.int64)
        vals[self.cw] = self.cv
        vals[self.inputs] = np.concatenate([state, event])
        for ops, lt, gt in self.layers:
            left, gate = np.zeros(len(self.ow), np.int64), np.zeros(len(self.ow), np.int64)
            np.add.at(left, lt[:, 0], lt[:, 2] * vals[lt[:, 1]])
            np.add.at(gate, gt[:, 0], gt[:, 2] * vals[gt[:, 1]])
            vals[self.ow[ops]] = left[ops] * np.maximum(gate[ops], 0)
        return vals[self.outputs]


class ActorVerifier:
    backend = "actor-controller-trit-weights:numpy-int64"

    def __init__(self, directory, encode):
        self.cfg = A.Config(actors=3, inbox=2, depth=2, context=1024, work=4096, calls=32, quantum=8, turns=10000)
        self.encode = encode
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        exporter = ROOT / "examples/wire/actor_control_export.tern"
        r = subprocess.run([sys.executable, "-m", "tern", str(exporter), str(directory), *map(str, astuple(self.cfg))],
                           cwd=ROOT, capture_output=True, text=True, timeout=90)
        if r.returncode: raise RuntimeError(r.stdout + r.stderr)
        self.net = Circuit(directory)
        h = hashlib.sha256()
        for p in sorted(directory.glob("*.npy")):
            h.update(p.name.encode()); h.update(p.read_bytes())
        self.sha256 = h.hexdigest()

    def run(self, episode):
        cfg, state, events = self.cfg, A.initial(self.cfg), []
        payloads, offset = {}, 0
        def span(text):
            nonlocal offset
            ids = self.encode(text)
            if not ids: ids = self.encode("empty")
            ref = offset
            payloads[str(ref)] = dict(text=text, tokens=ids)
            offset += len(ids)
            return ref, len(ids)
        def event(kind, actor=None, arg=0, length=0, tool=0):
            nonlocal state
            actor = int(state[1]) if actor is None else actor
            ev = np.asarray([kind, actor, arg, length, tool], np.int64)
            got = self.net(state, ev)
            expected = A.transition(state, ev, cfg)
            if not np.array_equal(got, expected):
                raise AssertionError(f"actor circuit mismatch: {ev.tolist()}")
            if int(got[cfg.size]) != 0:
                raise AssertionError(f"expert generated refused actor event: {ev.tolist()}")
            events.append(dict(event=ev.tolist(), state_before=state.tolist(), state_after=got[:cfg.size].tolist(),
                               dispatch=got[cfg.size:].tolist()))
            state = got[:cfg.size].copy()
        root, nroot = span(episode["question"])
        event(A.INIT, 0, root, nroot)
        calls = episode["calls"]
        independent = [c for c in calls if not any(isinstance(x, dict) for x in
            next(n["args"] for n in episode["task"]["nodes"] if n["id"] == c["node"]))]
        delegated = independent[:2] if episode["mode"] == "delegated" else []
        assigned = {i + 1: c for i, c in enumerate(delegated)}
        remaining = [c for c in calls if c not in delegated]
        for aid, call in assigned.items():
            text = f"Evaluate {call['skill']}.{call['op']}({call['arguments']})"
            p, n = span(text)
            event(A.SPAWN, 0, p, n)
            event(A.ACK, 0)
        stages, awaiting, tick = {}, [], 0
        rng = np.random.default_rng(int(episode["id"][:8], 16))
        delays = {aid: int(rng.integers(1, 5)) for aid in assigned}
        acknowledged = set()
        for _ in range(300):
            tick += 1
            # Mutated completion times are observable inputs, not scheduler decisions.
            if awaiting and (int(state[1]) < 0 or min(x[0] for x in awaiting) <= tick):
                awaiting.sort(key=lambda x: (x[0], x[1]))
                tick = max(tick, awaiting[0][0])
                _, aid, call = awaiting.pop(0)
                p, n = span(json.dumps(call["result"], separators=(",", ":")))
                event(A.RESULT, aid, p, n)
                continue
            aid = int(state[1])
            if aid < 0: raise AssertionError("expert actor plan deadlocked")
            pending = int(state[cfg.at(aid, 10)])
            if pending:
                if aid == 0 and pending == 2:
                    acknowledged.add(int(state[cfg.at(0, 13)]))
                event(A.ACK, aid)
                continue
            if aid:
                call = assigned[aid]
                if not stages.get(aid):
                    p, n = span(str(call["arguments"]))
                    event(A.CALL, aid, p, n, tool=1 if call["skill"] == "calc" else 2)
                    stages[aid] = "called"
                    awaiting.append((tick + delays[aid], aid, call))
                else:
                    p, n = span(json.dumps(call["result"], separators=(",", ":")))
                    event(A.ANSWER, aid, p, n)
            elif len(acknowledged) < len(assigned):
                event(A.RECV if int(state[cfg.at(0, 8)]) else A.WAIT, 0)
            elif remaining:
                call = remaining.pop(0)
                p, n = span(str(call["arguments"]))
                event(A.CALL, 0, p, n, tool=1 if call["skill"] == "calc" else 2)
                awaiting.append((tick + int(rng.integers(1, 5)), 0, call))
            else:
                p, n = span(json.dumps(episode["answer"], separators=(",", ":")))
                event(A.ANSWER, 0, p, n)
                break
        if int(state[5]) != 1: raise AssertionError("expert actor plan did not answer")
        return dict(backend=self.backend, graph_sha256=self.sha256, protocol="actor-control-abi1-events",
                    native_actor_token_replay=False, joined_runtime_replay=False,
                    cfg=astuple(cfg), completion_delays=delays,
                    payloads=payloads, transitions=events, all_state_cells_equal=True,
                    result=int(state[5]), final_state_sha256=hashlib.sha256(state.tobytes()).hexdigest())
