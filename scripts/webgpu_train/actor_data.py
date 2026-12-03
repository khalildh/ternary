"""Offline actor teacher fixtures and serialization of their isolated histories.

Actor transitions execute exported ReGLU graphs through the existing exact
reference fixture. Calculator responses use its independent reference; native
full-model conformance remains a separate check, not inferred from these rows.
"""
import argparse
import json
import inspect
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from crowd import agent_package as P
from tfs.actor_artifact import WireGraph
from tfs.actor_ref import Config
from tfs.actor_stage1_fixture import fixture
from tfs.calc import Layout


class ActorFixtures:
    def __init__(self, package):
        self.package = Path(package)
        self.manifest = P.check_package(package)
        self.profile = json.loads((self.package / "actor_runtime/actor_stage1.json").read_text())
        self.cfg = Config(**self.profile["config"])
        self.tokenizer = Tokenizer.from_file(str(self.package / "tokenizer.json"))
        tools = json.loads((self.package / "tools.json").read_text())
        row = next(x for x in tools["tools"] if x["kind"] == "calc")
        self.calc = Layout(row["lo"], row.get("digits"), row.get("minus"))
        self.graphs = {n: WireGraph(self.package / "actor_runtime" / (n + "_src"))
                       for n in ("system", "reply", "bootstrap", "gate", "auth", "lifecycle", "mask")}

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def make(self, a, b, op="add", depth=1, style=0):
        P._require(op in ("add", "sub", "mul", "div") and depth in (1, 2), "unsupported actor fixture")
        P._require(type(a) is int and type(b) is int and 0 <= a < 10**8 and 0 <= b < 10**8,
                   "actor fixture operands out of bounds")
        P._require(op != "div" or b > 0 and a % b == 0, "actor division fixture must be exact")
        value = {"add": lambda: a + b, "sub": lambda: a - b,
                 "mul": lambda: a * b, "div": lambda: a // b}[op]()
        expression = f"{a}{dict(add='+', sub='-', mul='*', div='/')[op]}{b}"
        text = (f"Delegate {expression} to a child and return its answer.",
                f"Ask a child to calculate {expression}, wait, and report the result.",
                f"Have a child compute {expression} with the calculator. Return its answer.")[style % 3]
        if depth == 2:
            text = f"Delegate {expression} to a child that delegates it to another child. Return the final answer."
        prompt = np.array(self.encode(text), np.int64)
        aid = lambda n: self.tokenizer.token_to_id("<|act_" + n + "|>")
        programs = [[] for _ in range(self.cfg.actors)]
        for actor in range(depth):
            question = (f"Delegate {expression} to a child and return its answer." if actor + 1 < depth
                        else f"{expression}? Use the calculator.")
            programs[actor] = [aid("spawn"), *self.encode(question), aid("end"), aid("wait"),
                               aid("answer"), *self.encode(str(value)), aid("end")]
        programs[depth] = [*self.calc.call(a, op, b), aid("answer"), *self.encode(str(value)), aid("end")]
        case = fixture(self.package / "actor_runtime", self.cfg, self.profile["actor_lo"], prompt,
                       programs, self.calc, self.package / "native_fs_profile", max_calls=self.cfg.calls,
                       graphs=self.graphs)
        forced = case["expected"][case["expected"][:, 2] == 1, 1].tolist()
        wanted = ([self.calc.minus] if value < 0 else []) + self.calc.number(abs(value)) + [self.calc.DONE]
        P._require(forced == wanted, "independent actor calculator answer differs")
        return prompt, case


def histories(case, context):
    """Mask only committed policy actions at their actor's actual position.

    Bootstrap, mailbox copies and forced tool outputs are context, never policy
    labels. This fixture has one epoch per actor; overwritten positions reject.
    """
    arena = case["arena"]
    result = []
    for actor, length in enumerate(case["positions"]):
        if not length:
            continue
        ids = arena[actor * context:actor * context + int(length)].tolist()
        mask = [0] * len(ids)
        origins = ["runtime"] * len(ids)
        policy_positions = [int(r[6]) - 1 for r in case["expected"] if r[0] == actor and r[2] == 0 and r[13]]
        P._require(policy_positions, "actor has no committed policy actions")
        origins[:min(policy_positions)] = ["prompt"] * min(policy_positions)
        seen = set()
        for row in case["expected"]:
            who, token, role, kind = map(int, row[:4])
            if who != actor:
                continue
            P._require(role != 0 or kind == 0 and row[13], "uncommitted policy action needs a decision-prefix dataset")
            if kind != 0 or not row[13]:
                continue
            pos = int(row[6]) - 1
            P._require(pos not in seen and 0 <= pos < len(ids) and ids[pos] == token,
                       "actor history position reused or differs from committed action")
            seen.add(pos)
            mask[pos] = int(role == 0)
            origins[pos] = "policy" if role == 0 else "runtime"
        P._require(any(mask) and ids[0] == 0, "actor teacher lacks BOS or supervised actions")
        result.append(dict(actor=actor, token_ids=ids, loss_mask=mask, origins=origins))
    return result


def generate(package, output, train=128, valid=32, heldout=32):
    f = ActorFixtures(package)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, specifications = [], []
    for split, count, offset in (("train", train, 0), ("valid", valid, 10000), ("heldout", heldout, 20000)):
        for i in range(count):
            op = ("add", "sub", "mul", "div")[i % 4]
            a, b = offset + 2 + i, 2 + (i * 7) % 17
            if op == "div":
                a *= b
            depth = 2 if i % 8 >= 4 else 1
            spec = dict(a=a, b=b, op=op, depth=depth, style=i % 3, split=split)
            prompt, case = f.make(a, b, op, depth, i % 3)
            identity = P.digest(spec)
            proof = P.digest({k: case[k].tolist() for k in
                              ("tape", "expected", "state", "arena", "authority", "call_records", "positions")})
            for history in histories(case, f.cfg.context):
                actor = history.pop("actor")
                record = dict(trace_id=P.digest(dict(run=identity, actor=actor)), run_id=identity,
                    split=split, family=f"actor.delegate.depth{depth}", language="en",
                    package_id=f.manifest["package_id"], tokenizer_sha256=f.manifest["files"]["tokenizer.json"]["sha256"],
                    abi_sha256=P.digest(f.manifest["capabilities"]), split_provenance_sha256=P.digest(spec), **history)
                rows.append(dict(record=record, fixture_sha256=proof))
            specifications.append(dict(**spec, id=identity, fixture_sha256=proof, actions=len(case["tape"])))
            if i % 16 == 0:
                print(split, i, "scenarios serialized", flush=True)
    report = dict(package_id=f.manifest["package_id"], specifications=specifications, examples=len(rows),
        implementation_sha256=P.J.file_sha(__file__), fixture_source_sha256=P.J.file_sha(inspect.getsourcefile(fixture)),
        evidence_class="fixture", learned_decisions=False,
        scope="exact actor graph fixtures with reference calculator; independent native conformance required")
    (output / "records.json").write_bytes(P.canonical(rows) + b"\n")
    (output / "report.json").write_bytes(P.canonical(report) + b"\n")
    print(json.dumps(dict(examples=len(rows), scenarios=len(specifications)), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train", type=int, default=128)
    p.add_argument("--valid", type=int, default=32)
    p.add_argument("--heldout", type=int, default=32)
    a = p.parse_args()
    generate(a.package, a.output, a.train, a.valid, a.heldout)
