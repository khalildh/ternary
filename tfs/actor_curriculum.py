"""Offline native-v2 actor curriculum, executed through serialized actor weights.

Actor choices are teacher programs. Controller/reply/task/token decisions come
from exact trit graph evaluation. Native skills use the complete source-isolated
specification oracle; this is explicitly not GPU inference or learned policy.
"""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from grow import core as G
from . import actor_v2 as V2
from . import data as D
from .actor_artifact import WireGraph
from .actor_capture import copy_segments
from .actor_native import verify
from .native_dataset import Writer, describe


class Oracle:
    def __init__(self, artifacts, toolset):
        self.artifacts = Path(artifacts)
        self.manifest = verify(self.artifacts)
        version, self.actors, self.inbox, self.context, self.bos, self.ns, self.width = map(
            int, np.load(self.artifacts / "native_config.npy"))
        if version != 2:
            raise ValueError("actor curriculum requires protocol v2")
        self.system, self.reply, self.bootstrap = [WireGraph(self.artifacts / (kind + "_wire"))
                                                  for kind in ("system", "reply", "bootstrap")]
        self.table, self.toolset = np.load(self.artifacts / "descriptor_tokens.npy"), toolset

    def run(self, prompt, programs):
        """Offline teacher only; every emitted response is a graph copy descriptor."""
        n, context = self.ns, self.context
        prompt = np.asarray(prompt, np.int64)
        arena, mask = np.zeros(self.actors * context, np.int64), np.zeros(self.actors * context, np.uint8)
        state = self.system.step(np.r_[np.zeros(n, np.int64), [0, 0, 0, len(prompt), 0]])
        programs = [list(p) for p in programs]
        cursors = [0] * len(programs)
        writers = [Writer(self.toolset) for _ in range(self.actors)]
        trace = []
        for tick in range(4096):
            copy_segments(self.bootstrap.step(state[:n]), arena, self.table, prompt)
            frame = self.reply.step(state[:n])
            copy_segments(frame[n + 5:], arena, self.table, prompt)
            state[:n] = frame[:n]
            if state[5]:
                break
            actor = int(state[1])
            if not 0 <= actor < len(programs):
                raise ValueError("compiled scheduler selected an actor without a teacher program")
            base = 8 + actor * (15 + 3 * self.inbox)
            position, end = map(int, state[[base + 9, base + 3]])
            if position == 0:
                writers[actor].feed(self.bos, False)
            if end > position:
                state = self.system.step(np.r_[state[:n], [12, actor, 0, end - position, 0]])
            writer = writers[actor]
            force = int(writer.nxt is not None)
            if force:
                token = int(writer.nxt)
            else:
                if cursors[actor] >= len(programs[actor]):
                    raise ValueError("teacher program exhausted before compiled actor completion")
                token = int(programs[actor][cursors[actor]])
                cursors[actor] += 1
            state = self.system.step(np.r_[state[:n], [16, -1, token, 0, force]])
            if state[n]:
                raise ValueError(f"teacher program caused actor error {state[n]}")
            role = int(state[n + 6])
            if role:
                writer.feed(token, not force)
            write = state[n + 7:n + 11]
            copy_segments(write, arena, self.table, prompt)
            if write[3]:
                mask[int(write[2])] = 1 - force
            trace.append([actor, token, force, role, int(state[n]), int(state[5]), int(state[1])])
            state = self.system.step(np.r_[state[:n], [12, actor, 0, 1, 0]])
        else:
            raise ValueError("offline actor episode exceeded work budget")
        if state[5] != 1:
            raise ValueError("offline teacher episode did not answer")
        documents = []
        for actor in range(int(state[0])):
            base = 8 + actor * (15 + 3 * self.inbox)
            start, length = actor * context, int(state[base + 3])
            if mask[start:start + length].any():
                documents.append((arena[start:start + length].tolist(), mask[start:start + length].tolist()))
        forced = Counter()
        for writer in writers:
            forced.update(writer.forced_by)
        return documents, np.asarray(trace, np.int64), state, arena, forced


FAMILIES = ("direct", "delegate", "nested", "empty_recv", "cancel", "discovery")


def episode(layout, calc, tokenizer, rng, family):
    L = layout.framing
    a, b = map(int, rng.integers(1, 1000, 2))
    op = str(rng.choice(["add", "sub", "mul", "div"]))
    if op == "div":
        a = b * int(rng.integers(1, 100))
    value = {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "div": lambda: a // b}[op]()
    answer = ([calc.minus] if value < 0 else []) + calc.number(abs(value))
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    question = f"Compute {a} {op} {b} exactly using the native calculator."
    if family == "delegate": question += " Delegate to one child, wait for its answer, and return it."
    if family == "nested": question += " Delegate through a child and grandchild; each parent must wait for the answer."
    if family == "empty_recv": question += " First check the empty inbox, then solve directly."
    if family == "cancel": question += " Spawn an unused child, cancel it, then solve directly."
    if family == "discovery": question += " First request a page of compiled skill descriptions."
    prompt = enc("User: " + question + "\nAssistant:")
    call, finish = calc.call(a, op, b), [L.ANSWER, *answer, L.END]
    task = enc(f"Use the native calculator for {a} {op} {b}, then return the exact answer.")
    if not 0 < len(task) <= 64:
        raise ValueError("teacher child task outside compiled framing bounds")
    if family == "delegate":
        programs = [[L.SPAWN, *task, L.END, L.WAIT, *finish], [*call, *finish]]
    elif family == "nested":
        programs = [[L.SPAWN, *task, L.END, L.WAIT, *finish],
                    [L.SPAWN, *task, L.END, L.WAIT, *finish], [*call, *finish]]
    elif family == "cancel":
        # One ordinary task token keeps cancellation within the first quantum.
        programs = [[L.SPAWN, task[0], L.END, L.CANCEL, layout.handle(1), L.END, *call, *finish], []]
    else:
        pre = [L.RECV] if family == "empty_recv" else ([L.TOOLS] if family == "discovery" else [])
        programs = [[*pre, *call, *finish]]
    return prompt, programs, {"family": family, "a": a, "b": b, "op": op, "answer": value,
                              "answer_tokens": answer}


def build(step, artifacts, out, *, tokens=100000, valid_tokens=5000, seed=0, log=None):
    step, artifacts, out = Path(step), Path(artifacts), Path(out)
    layout, ts = V2.layout_of(step), describe(step)
    if layout.actors < 3:
        raise ValueError("six-family curriculum requires at least three actor slots")
    calc_tool = ts.get("calc")
    if calc_tool is None:
        raise ValueError("initial actor curriculum requires a native calculator")
    tokenizer_file = G.run_file(str(step), "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    oracle, rng = Oracle(artifacts, ts), np.random.default_rng(seed)
    if oracle.manifest["layout"]["tokens"] != layout.tokens():
        raise ValueError("actor artifact token layout differs from checkpoint")
    if hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest() != oracle.manifest["tokenizer_sha256"]:
        raise ValueError("actor artifact tokenizer differs from checkpoint")
    if tokens < 1 or valid_tokens < 1:
        raise ValueError("actor curriculum needs positive train and validation token targets")
    docs, counts, family_counts, seen, records = {"train": [], "valid": []}, Counter(), Counter(), set(), []
    forced, rejected = Counter(), 0
    while counts["train"] < tokens or counts["valid"] < valid_tokens:
        split = "train" if counts["train"] < tokens else "valid"
        family = FAMILIES[len(records) % len(FAMILIES)]
        prompt, programs, rec = episode(layout, calc_tool.lay, tokenizer, rng, family)
        documents, trace, state, arena, by = oracle.run(prompt, programs)
        start, length = map(int, state[8 + 6:8 + 8])
        if arena[start:start + length].tolist() != rec["answer_tokens"]:
            raise ValueError("compiled root answer differs from arithmetic teacher")
        hashes = [hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest() for ids, _ in documents]
        if seen.intersection(hashes):
            rejected += 1
            if rejected > 1000:
                raise ValueError("too many duplicate actor documents")
            continue
        seen.update(hashes)
        docs[split].extend(documents)
        count = sum(len(ids) + 1 for ids, _ in documents)
        counts[split] += count
        family_counts[family] += count
        forced.update(by)
        records.append({**rec, "split": split, "documents": hashes,
                        "trace_sha256": hashlib.sha256(trace.tobytes()).hexdigest(), "model_tokens": len(trace)})
        if log and len(records) % 250 == 0:
            log({"episodes": len(records), "train_tokens": counts["train"], "valid_tokens": counts["valid"]})
    identity = json.loads((artifacts / "native_actor.json").read_text())
    identity.update(backend="offline-wire-and-composite-spec", actor_action_source="teacher curriculum",
                    seed=seed, families=dict(family_counts), forced_tokens_by=dict(forced),
                    episodes=len(records), rejected_duplicate_episodes=rejected,
                    scope="six actor coordination families with calculator; other skills trained by the nonactor corpus")
    V2.write_sft(out, docs["train"], docs["valid"], identity)
    shutil.copy2(tokenizer_file, out / "tokenizer.json")
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    cfg = G.load_cfg(str(step))
    manifest = D.validate_dataset(out, cfg.V, padding=np.load(step / "padding.npy"), provenance=identity)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step")
    parser.add_argument("artifacts")
    parser.add_argument("out")
    parser.add_argument("--tokens", type=int, default=100000)
    parser.add_argument("--valid-tokens", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(build(args.step, args.artifacts, args.out, tokens=args.tokens,
                           valid_tokens=args.valid_tokens, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
