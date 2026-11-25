"""Coverage-directed, execution-verified task graphs for skill policy datasets.

Python is offline glue to the existing NumPy circuit/reference evaluators and
Tern exporter. It is not a production skill implementation or actor scheduler.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from tokenizers import Tokenizer

from ternary.paths import ROOT
from . import sort as SO
from . import tools as TL
from . import data as D
from .native_dataset import Writer, describe

VERSION = 1
SPLITS = ("train", "valid", "test")
PATTERNS = ("single", "chain", "fork_join", "mixed", "sort_reduce", "division_error")
PROMPTS = {
    "train": ("Execute this dependency graph: ", "Find the exact result for: "),
    "valid": ("Resolve these dependent operations: ", "Calculate this workflow: "),
    "test": ("Complete this held-out workflow: ", "Evaluate the following task graph: "),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def ref(node):
    return {"ref": node}


def resolve(value, outputs):
    if isinstance(value, dict):
        if set(value) != {"ref"} or value["ref"] not in outputs:
            raise ValueError("invalid or forward task reference")
        return outputs[value["ref"]]
    if isinstance(value, list):
        return [resolve(v, outputs) for v in value]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("task literals must be integers")
    return value


def oracle(skill, op, args):
    """Independent task meaning, never used as the compiled backend's answer."""
    if skill == "calc":
        a, b = args
        if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 10**8 for x in args):
            raise ValueError("calculator operand domain")
        if op == "div":
            return {"error": "calc_err"} if b == 0 or a % b else a // b
        if op == "add": return a + b
        if op == "sub": return a - b
        if op == "mul": return a * b
    if skill == "sort":
        xs = args[0]
        if not isinstance(xs, list) or not 1 <= len(xs) <= SO.NMAX or any(type(x) is not int or not 0 <= x < 1000 for x in xs):
            raise ValueError("sort operand domain")
        if op == "sort": return sorted(xs)
        if op == "rev": return xs[::-1]
        if op == "max": return max(xs)
        if op == "min": return min(xs)
        if op == "count": return xs.count(args[1])
    raise ValueError(f"unsupported operation {skill}/{op}")


def evaluate(task):
    if not task.get("nodes") or len(task["nodes"]) > 16:
        raise ValueError("task graph must contain 1..16 nodes")
    outputs = {}
    for node in task["nodes"]:
        if node["id"] in outputs:
            raise ValueError("duplicate task node")
        args = resolve(node["args"], outputs)
        outputs[node["id"]] = oracle(node["skill"], node["op"], args)
    if task["result"] not in outputs:
        raise ValueError("missing graph result")
    return outputs


def family(task):
    """Topology + operations + reference positions; excludes literals and wording."""
    def shape(value):
        if isinstance(value, dict): return value
        if isinstance(value, list):
            # Literal list lengths and values are mutations inside a family.
            if all(type(x) is int for x in value): return "integer-list"
            return [shape(x) for x in value]
        return "integer"
    return fingerprint([[n["id"], n["skill"], n["op"], shape(n["args"])] for n in task["nodes"]])


def split_of(task, split_seed=0):
    bucket = int(fingerprint([int(split_seed), family(task)])[:8], 16) % 10
    return "train" if bucket < 8 else "valid" if bucket == 8 else "test"


def candidate(rng):
    pattern = str(rng.choice(PATTERNS))
    edge = [0, 1, 2, 9, 10, 19]
    value = lambda: int(rng.choice(edge)) if rng.random() < .6 else int(rng.integers(0, 20))
    op = lambda: str(rng.choice(["add", "mul", "sub"]))
    node = lambda i, s, o, a: dict(id=f"n{i}", skill=s, op=o, args=a)
    if pattern in ("single", "division_error"):
        ns = [node(0, "calc", "div" if pattern == "division_error" else op(), [value(), 0 if pattern == "division_error" else value()])]
    elif pattern == "chain":
        ns = [node(0, "calc", op(), [value(), value()]), node(1, "calc", op(), [ref("n0"), value()])]
    elif pattern == "fork_join":
        ns = [node(0, "calc", op(), [value(), value()]), node(1, "calc", op(), [value(), value()]),
              node(2, "calc", op(), [ref("n0"), ref("n1")])]
    elif pattern == "mixed":
        ns = [node(0, "sort", str(rng.choice(["min", "max"])), [[value() for _ in range(int(rng.integers(2, 7)))]]),
              node(1, "calc", op(), [ref("n0"), value()])]
    else:
        ns = [node(0, "sort", str(rng.choice(["sort", "rev"])), [[value() for _ in range(int(rng.integers(2, 7)))]]),
              node(1, "sort", "count", [ref("n0"), value()])]
    return dict(pattern=pattern, nodes=ns, result=ns[-1]["id"])


def coverage(task, mode):
    keys = {f"pattern:{task['pattern']}", f"mode:{mode}", f"length:{len(task['nodes'])}"}
    for n in task["nodes"]:
        keys.add(f"operation:{n['skill']}/{n['op']}")
        def visit(v):
            if type(v) is int:
                keys.add("value:zero" if v == 0 else "value:one" if v == 1 else "value:multi-digit" if v >= 10 else "value:digit")
            elif isinstance(v, list):
                for x in v: visit(x)
        visit(n["args"])
    return sorted(keys)


def generate(count, split, *, seed=0, split_seed=0, candidates=8):
    if split not in SPLITS or count < 1 or not 1 <= candidates <= 64:
        raise ValueError("invalid generation bounds")
    rng = np.random.default_rng(seed)
    counts, seen = Counter(), set()
    for index in range(count):
        pool = []
        for attempt in range(10000):
            task = candidate(rng)
            try: evaluate(task)
            except (ValueError, TypeError): continue
            key = fingerprint(task)
            if key in seen or split_of(task, split_seed) != split:
                continue
            choices = ["direct", "delegated", "no_tool"] if task["pattern"] == "single" else ["direct", "delegated"]
            mode = "direct" if index == 0 else str(rng.choice(choices))
            tags = coverage(task, mode)
            pool.append((sum(1 / (1 + counts[t]) for t in tags), task, mode, tags))
            if len(pool) == candidates:
                break
        if not pool:
            raise ValueError("generator exhausted the split's supported task families")
        _, task, mode, tags = max(pool, key=lambda x: x[0])
        seen.add(fingerprint(task)); counts.update(tags)
        template = int(rng.integers(len(PROMPTS[split])))
        text = "; ".join(f"{n['id']} = {n['skill']}.{n['op']}({canonical(n['args'])})" for n in task["nodes"])
        yield dict(id=fingerprint(task), family=family(task), task=task, mode=mode, coverage=tags,
                   split=split, split_seed=split_seed, generator_seed=seed, index=index,
                   sampling_attempts=attempt+1, template=f"{split}:{template}",
                   question=PROMPTS[split][template] + text + f". Return {task['result']}.")


class WitnessWriter(Writer):
    def __init__(self, ts):
        super().__init__(ts)
        self.expected = []

    def feed(self, t, trained):
        super().feed(t, trained)
        self.expected.append(self.nxt)


class CompiledVerifier:
    """Circuit outputs are evaluated independently from Writer's spec outputs."""
    def __init__(self, ts, cache, step=None):
        self.ts = ts
        self.identity = {}
        if any(t.kind not in ("calc", "sort") for t in ts.tools):
            raise ValueError("first version certifies calc/sort-only toolsets; other components cannot be silently omitted")
        if {t.kind for t in ts.tools} != {"calc", "sort"}:
            raise ValueError("task generation requires both calc and sort components")
        for tool in ts.tools:
            path = Path(step) / tool.dirname if step else Path(cache) / tool.kind
            if step:
                if not (path / "meta.npy").exists(): raise ValueError(f"missing compiled circuit {tool.kind}")
            else:
                path.mkdir(parents=True, exist_ok=True)
                tool.export(path)
            tool.load(path)
            self.identity[tool.kind] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted(path.iterdir()) if p.is_file()}

    def verify(self, writer):
        if len(writer.ids) != len(writer.expected):
            raise AssertionError("incomplete expected next-token witness")
        decs = [t.net.decoder() for t in self.ts.tools]
        enabled = [True] * len(decs)
        for pos, (token, expected) in enumerate(zip(writer.ids, writer.expected)):
            outs = []
            for tool, dec, enable in zip(self.ts.tools, decs, enabled):
                code, fire, nf = dec.step(token) if enable else (np.zeros(tool.net.nb, np.int64), 0, tool.net.nb)
                if (fire not in (0, 1) or (not fire and (code.any() or nf != tool.net.nb))
                        or (fire and (nf != 0 or not np.all(np.abs(code) == 1)))):
                    raise AssertionError(f"{tool.kind}: invalid silence at {pos}")
                outs.append(tool.net.decode_code(code) if fire else None)
            chosen = next((i for i, value in enumerate(outs) if value is not None), None)
            got = outs[chosen] if chosen is not None else None
            if got != expected:
                raise AssertionError(f"compiled/reference mismatch at {pos}: {got} != {expected}")
            owner = self.ts.tools[chosen].kind if chosen is not None else None
            from .flow import readers
            enabled = [owner is None or readers(owner, t.kind) for t in self.ts.tools]
        return dict(backend="compiled-net:numpy-int64", positions=len(writer.ids), all_next_tokens_equal=True,
                    circuit_sha256=fingerprint(self.identity), token_sha256=fingerprint(writer.ids))


def execute(case, ts, encode, verifier, chat=None, *, prefix=None):
    expected = evaluate(case["task"])
    writer = WitnessWriter(ts)
    if prefix is not None:
        if not chat or not prefix or prefix[0] != 0:
            raise ValueError("explicit fuzzer prefix requires BOS chat framing")
        writer.put(prefix)
    elif chat:
        writer.put([0, chat["user"], *encode(" " + case["question"]), chat["end"], chat["assistant"]])
    else:
        writer.put([0, *encode(case["question"] + "\n")])
    outputs, calls = {}, []
    for node in ([] if case["mode"] == "no_tool" else case["task"]["nodes"]):
        args = resolve(node["args"], outputs)
        lay = ts.get(node["skill"]).lay
        call = lay.call(args[0], node["op"], args[1]) if node["skill"] == "calc" else lay.call(node["op"], args[0], args[1] if len(args) > 1 else None)
        start = len(writer.ids)
        writer.put(call, True)
        response = writer.ids[start + len(call):]
        if response[-1] == lay.ERR:
            result = {"error": "calc_err" if node["skill"] == "calc" else "sort_err"}
        elif node["skill"] == "calc":
            names = {lay.minus: "-", **{t: str(i) for i, t in enumerate(lay.digits)}}
            result = int("".join(names[t] for t in response[:-1]))
        else:
            names = {lay.SEP: ",", **{t: str(i) for i, t in enumerate(lay.digits)}}
            text = "".join(names[t] for t in response[:-1])
            result = [int(x) for x in text.split(",")] if node["op"] in ("sort", "rev") else int(text)
        if result != expected[node["id"]]:
            raise AssertionError("task oracle and skill specification disagree")
        outputs[node["id"]] = result
        calls.append(dict(node=node["id"], skill=node["skill"], op=node["op"], arguments=args, result=result,
                          input_tokens=call, forced_tokens=response, span=[start, len(writer.ids)]))
    answer = expected[case["task"]["result"]]
    writer.put(encode("\nAnswer: " + canonical(answer)), True)
    if chat:
        writer.put([chat["end"]], True)
    proof = verifier.verify(writer)
    return {**case, "calls": calls, "answer": answer, "verification": proof,
            "document": dict(ids=writer.ids, mask=writer.mask),
            "document_scope": "direct-native-skills; delegated episodes excluded from token SFT"}


def build(out, *, count=10, seed=0, split_seed=0, step=None, v0=300, actor=True):
    if count < 1:
        raise ValueError("cases per split must be positive")
    out = Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError("output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    if step:
        step = Path(step)
        ts = describe(step)
        tj = next((p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists()), None)
        if tj is None: raise ValueError("checkpoint tokenizer missing")
        tok = Tokenizer.from_file(str(tj))
        encode = lambda text: tok.encode(text, add_special_tokens=False).ids
        from .sft import template
        chat = template(tok)
    else:
        if v0 < 257: raise ValueError("byte fixture requires v0 >=257")
        ts = TL.Toolset.plan(v0, ["calc", "sort"])
        encode = lambda text: [b + 1 for b in text.encode()]
        tj, chat = None, None
    verifier = CompiledVerifier(ts, out / "circuits", step)
    actor_verifier = None
    if actor:
        from .task_fuzz_actor import ActorVerifier
        actor_verifier = ActorVerifier(out / "controller", encode)
    families, task_ids, stats, direct_docs = {}, set(), {}, {}
    for split in SPLITS:
        docs, cov, episodes = [], Counter(), 0
        with (out / f"{split}.jsonl").open("w") as stream:
            for case in generate(count, split, seed=seed, split_seed=split_seed):
                if case["id"] in task_ids: raise AssertionError("task leakage")
                task_ids.add(case["id"])
                if case["family"] in families and families[case["family"]] != split: raise AssertionError("family leakage")
                families[case["family"]] = split
                try:
                    result = execute(case, ts, encode, verifier, chat=chat)
                    if actor_verifier:
                        result["actor_witness"] = actor_verifier.run(result)
                except (AssertionError, ValueError) as error:
                    (out / "failure.json").write_text(json.dumps(dict(case=case, error=type(error).__name__,
                        message=str(error), circuit_sha256=fingerprint(verifier.identity)), indent=2) + "\n")
                    raise
                doc = result.pop("document")
                if case["mode"] != "delegated": docs.append(doc)
                result["skill_document"] = doc
                result["document_in_sft"] = case["mode"] != "delegated"
                result["document_sha256"] = fingerprint(doc)
                stream.write(canonical(result) + "\n")
                episodes += 1; cov.update(case["coverage"])
        direct_docs[split] = docs
        stats[split] = dict(episodes=episodes, direct_documents=len(docs), coverage=dict(cov))
    def write_docs(directory, name, docs):
        ids, mask, offsets = [], [], []
        for doc in docs:
            offsets.append([len(ids), len(doc["ids"])])
            ids.extend(doc["ids"] + [0]); mask.extend(doc["mask"] + [0])
        D.write_tokens(directory / f"{name}.bin", ids, vocabulary=max(ts.V, 65537))
        np.asarray(mask, np.uint8).tofile(directory / f"{name}.mask.bin")
        (directory / f"{name}.documents.json").write_text(canonical(offsets) + "\n")
    train = out / "sft"; heldout = out / "heldout"
    train.mkdir(); heldout.mkdir()
    for split in ("train", "valid"): write_docs(train, split, direct_docs[split])
    write_docs(heldout, "eval", direct_docs["test"])
    if tj:
        shutil.copy2(tj, train / "tokenizer.json"); shutil.copy2(tj, heldout / "tokenizer.json")
    identity = dict(version=VERSION, kind="coverage-directed-verified-task-graphs", seed=seed, split_seed=split_seed,
                    split_policy="sha256(topology,operations,reference-positions,split_seed); 80/10/10 buckets",
                    families=families, stats=stats, vocabulary=ts.V, corpus_dtype="uint32",
                    circuit_sha256=fingerprint(verifier.identity), actor_backend=actor_verifier.backend if actor_verifier else None,
                    circuit_files_sha256=verifier.identity,
                    tokenizer_sha256=hashlib.sha256(tj.read_bytes()).hexdigest() if tj else None,
                    toy_byte_codec=tj is None, sft_scope="direct-native-calc-sort-only",
                    actor_sft_exported=False, joined_runtime_replay=False, gpu_certified=False,
                    limits=["two skills; bounded DAGs", "actor witness is structured events, not full native token replay",
                            "no trained policy or latent reasoning claim", "no full-toolset/GPU certification"],
                    generator_sha256={p:hashlib.sha256((ROOT / "tfs" / p).read_bytes()).hexdigest()
                                      for p in ("task_fuzz.py", "task_fuzz_actor.py")},
                    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    for directory in (train, heldout): D.write_meta(directory, identity)
    D.validate_dataset(train, ts.V, padding=ts.padding, provenance={"kind":identity["kind"], "sft_scope":identity["sft_scope"]})
    D.validate_dataset(heldout, ts.V, padding=ts.padding, splits=("eval",),
                       provenance={"kind":identity["kind"], "sft_scope":identity["sft_scope"]})
    identity["corpus_manifests_sha256"] = {p:hashlib.sha256((out / p / "manifest.json").read_bytes()).hexdigest()
                                          for p in ("sft", "heldout")}
    identity["files"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.jsonl")}
    (out / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases-per-split", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--step", type=Path, help="prepared calc/sort-only checkpoint and actual tokenizer")
    parser.add_argument("--v0", type=int, default=300, help="byte-fixture base vocabulary; not a trained model")
    parser.add_argument("--no-actor-witness", action="store_true")
    a = parser.parse_args()
    result = build(a.out, count=a.cases_per_split, seed=a.seed, split_seed=a.split_seed, step=a.step,
                   v0=a.v0, actor=not a.no_actor_witness)
    print(json.dumps({k:result[k] for k in ("stats", "vocabulary", "actor_backend", "toy_byte_codec")}, indent=2))


if __name__ == "__main__": main()
