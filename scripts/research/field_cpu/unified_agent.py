"""Build and exercise a single Tern graph on disposable software tasks."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from tfs.invariant_readback import compile_readback
from tfs.ledger_program import controller
from tfs.online_session import compile_online
from tfs.tensor_recurrence import Graph
from tfs.unified_agent import Agent, compile_pipeline, compile_agent
from tfs.write_outcomes import compile_outcomes
from scripts.research.field_next6 import TOKENIZER, checked
from tokenizers import Tokenizer

from . import (byte_calibration, byte_programs, introgression as field, ledger_programs as ledger,
               schema_memory, software_agent as files, sqlite_session, write_outcomes as stock)

LESSONS = [
    ["please recall retained tokens passkey", "recall"],
    ["please unpack archive and verify checksum", "archive"],
    ["please transform mixed image", "transform"],
    ["please transfer inventory stock", "transfer"],
    ["please set counter", "counter"],
]
MOVES = [(0, -1, 1), (1, -1, 0), (-1, 1, 0), (0, 1, -1)]
START, GOAL = (3, 0, 0), (0, 0, 3)
KEY = "unified-agent-v1"


def recall_graph(data):
    """Gather packed slots directly from the embedded field by token prefix."""
    field.unpack(data)
    layers, base = field.STATE.fields["layers"][:2]
    layer, _ = layers.subdtype
    offset = base + layer.fields["sums"][1] + field.PACKED + len(field.TAG)
    positions = (offset + layer.itemsize*np.arange(field.LAYERS)[:, None]
                 + field.SLOT.itemsize*np.arange(field.SLOTS)).reshape(-1)//4
    g = Graph()
    op, c = g.op, g.const
    packed = c(np.frombuffer(data, "<i4"))
    g.meta["field"] = packed
    prefix = g.state("prefix", np.zeros(8, np.int64))
    g.outputs["prefix"] = prefix
    occupied = op("sign", op("take", packed, c(positions)))
    keys = op("take", packed, c(positions[:, None]+1+np.arange(8)))
    difference = op("max", op("abs", op("sub", keys, prefix)), axis=1)
    hits = op("mul", occupied, op("sub", c(1), op("sign", difference)))
    count = op("sum", hits, axis=0)
    unique = op("sub", c(1), op("sign", op("abs", op("sub", count, c(1)))))
    index = op("mul", unique, op("matmul", hits, c(positions)))
    ids = op("take", packed, op("add", index, c(1+np.arange(field.SPAN))))
    g.observers.update(found=unique, ids=op("mul", unique, ids))
    return g


def byte_tools():
    readers = byte_programs.inventory()
    return [readers[i] for i in (0, 1, 4, 5)]


def build(snapshot, tokenizer_blob=None):
    data = schema_memory.store(snapshot, KEY, LESSONS)
    recall = recall_graph(data)
    archive = files.compile_agent(len(files.FILES), len(files.TOOLS), attempts=5)
    trained, probes = files.discover(archive, files.TOOLS)
    archive.initial.update(trained)
    archive.initial["goals"][:] = (np.arange(32) & 16) != 0
    rules, calls, _ = byte_calibration.calibrate(byte_tools(), 48, True)
    buffers = [bytes(range(48)), b"Abc_Xyz0"*6, random.Random(577).randbytes(48)]
    examples = [(x, byte_programs.target("mixed", x)) for x in buffers]
    program = ledger.discover(MOVES, START, GOAL)
    actions = [step[0] for step in program]
    samples = stock.calibrate(MOVES, [0, 1, 2], [(False, None), (True, None),
                                              (False, "other"), (True, "other")])
    initial = [sum(START), 0, 0]
    options = dict(program=actions, samples=samples, labels=[0, 1, 0, 1], initial=initial, budget=96)
    passive = samples[0][2]
    success = [[pairs[1], pairs[3]] for pairs in samples]
    parts = dict(recall=recall, archive=archive, transform=compile_pipeline(rules, examples),
                 ledger=controller(577, program), fixed=compile_outcomes(**options),
                 moving=compile_outcomes(**options, peer_sample=passive),
                 snapshot=compile_readback(actions, passive, success, initial, budget=96),
                 counter=compile_online(4, 4))
    graph = compile_agent(parts, schema_memory.load(data)[KEY])
    if tokenizer_blob is not None:
        checked(tokenizer_blob, TOKENIZER)
        graph.meta["tokenizer"] = graph.const(np.frombuffer(tokenizer_blob, np.uint8))
    graph.meta.update(field_tokens=-int.from_bytes(data[:8], "little", signed=True),
                      field_bytes=len(data), calibration_calls=sum(calls), file_probes=len(probes))
    return Agent(graph)


def archive_io(agent, payload, codec):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        files.layout(root, 2, codec, payload)
        obs = agent.tick(current=files.observe(root))
        trace = []
        for _ in range(24):
            slot = obs["action"].item()
            if slot < 0:
                break
            trace.append(slot)
            result = files.invoke(root, files.TOOLS[slot])
            agent.tick(result=result, feedback=2)
            obs = agent.tick()
        if not obs["reached"].item() or (root/"restored").read_bytes() != payload:
            raise RuntimeError("archive failed")
        return dict(calls=len(trace), slots=trace), (root/"restored").read_bytes()


def byte_io(agent, payload):
    readers = byte_tools()
    feedback = {"live.data": np.frombuffer(payload, np.uint8)}
    repairs, selected, calls, probes = [], [], 0, 0
    for _ in range(5000):
        obs = agent.tick(**feedback)
        feedback = {}
        if any(obs[k].item() for k in ("repair_limit", "stale", "unreachable", "full", "exhausted")):
            raise RuntimeError("pipeline failed")
        live = obs["executing"].item()
        if not live:
            if obs["repair_slot"].item() >= 0:
                repairs.append(obs["repair_slot"].item())
            if obs["counterexample"].item() >= 0:
                selected.append(obs["counterexample"].item())
        if obs["done"].item():
            return dict(calls=calls, repairs=repairs, selected=selected,
                        length=agent.state["transform.length"].item(),
                        output=obs["data"].astype(np.uint8).tobytes())
        slot = obs["tool"].item()
        if slot < 0:
            continue
        data = obs["data"].astype(np.uint8).tobytes()
        if not live:
            # Exchange two commands after the planner's first request.
            if probes == 1:
                readers[0], readers[1] = readers[1], readers[0]
            probes += 1
            feedback["reply"] = np.frombuffer(readers[slot](data), np.uint8)
        else:
            calls += 1
            # Lose the first reply, then execute through a different mapping.
            if calls > 1:
                output = readers[(slot+1) % len(readers)](data)
                feedback = {"live.available": 1, "live.reply": np.frombuffer(output, np.uint8)}
    raise RuntimeError("pipeline budget")


def counter_io(agent, value):
    with sqlite_session.database() as (writer, reader):
        def read():
            return reader.execute("SELECT value FROM counter").fetchone()[0]

        rng = np.random.default_rng(577)
        calls = 0
        while calls < 128:
            current = read()
            obs = agent.tick(goal=value, current=current, priority=rng.permutation(16))
            if obs["done"].item():
                if writer.in_transaction:
                    raise RuntimeError("unverified counter")
                return dict(calls=calls, value=current)
            for slot in obs["program"].reshape(-1):
                sqlite_session.act(writer, (2, 0, 3, 1)[int(slot)])
                calls += 1
                if read() != current:
                    break
    raise RuntimeError("counter budget")


def stock_io(agent):
    with closing(sqlite3.connect(":memory:")) as db:
        receipts = agent.route == "ledger"
        (ledger.create if receipts else stock.create)(db, START)
        feedback, attempts, reads = {}, 0, 0
        for _ in range(200):
            obs = agent.tick(**feedback)
            feedback = {}
            if any(obs[k].item() for k in ("conflict", "exhausted", "ambiguous") if k in obs):
                raise RuntimeError("unverified transfer")
            if obs["done"].item():
                actual = ledger.balance(db) if receipts else db.execute("SELECT a,b,c FROM stock").fetchone()
                if actual != GOAL:
                    raise RuntimeError("balance mismatch")
                return dict(attempts=attempts, reads=reads, balance=actual)
            if receipts:
                index = obs["index"].item()
                if obs["write"].item():
                    attempts += 1
                    job, _, slot, *delta = obs["expected"].tolist()
                    if attempts != 1:
                        ledger.append(db, MOVES, index, job, slot, delta)
                elif obs["read"].item():
                    reads += 1
                    row = db.execute("SELECT job,step,slot,a,b,c FROM events WHERE seq=?", (index,)).fetchone()
                    if reads != 3:
                        feedback = dict(available=1, present=int(row is not None))
                        if row:
                            feedback["record"] = row
                continue
            action, sensor = obs["action"].item(), obs["sensor"].item()
            if action >= 0:
                attempts += 1
                if attempts != 1:
                    stock.apply(db, MOVES[action])
            if sensor >= 0:
                reads += 1
                if agent.route == "snapshot":
                    db.execute("UPDATE stock SET peer=peer+137")
                    value = db.execute("SELECT a+b+c,b+2*c+peer,b+2*c-peer FROM stock").fetchone()
                else:
                    if agent.route == "moving":
                        db.execute("UPDATE stock SET peer=peer+1")
                    value = stock.sense(db, sensor)
                if reads != 1:
                    feedback = dict(available=1, reply=value)
    raise RuntimeError("stock budget")


def passkey(agent, text):
    """Translate the benchmark question form into a field prefix, then decode the span."""
    pattern = (r"what is the (?:secret )?passkey for ([^?]+)\?"
               r"(?: the (?:secret )?passkey for \1 is)?")
    match = re.fullmatch(pattern, text.strip(), re.IGNORECASE)
    key = agent.graph.meta.get("tokenizer")
    if not match or key is None:
        return None
    if not hasattr(agent, "tokenizer"):
        blob = agent.graph.constants[key].tobytes()
        agent.tokenizer = Tokenizer.from_str(checked(blob, TOKENIZER).decode())
    phrase = "The secret passkey for " + match[1] + " is"
    ids = agent.tokenizer.encode("\n"+phrase, add_special_tokens=False).ids[1:]
    if len(ids) < 8:
        return None
    obs = agent.tick(prefix=ids[:8])
    if not obs["found"].item():
        return None
    span = agent.tokenizer.decode(obs["ids"].tolist())
    result = re.match(re.escape(phrase)+r" ([0-9]+)\.", span)
    return result[1] if result else None


def request(agent, text, ports, *, payload=None, codec="xz", value=3, prefix=None):
    route = agent.begin(text, ports)
    if route is None:
        return dict(route=None)
    if route == "recall" and prefix is None:
        result = dict(answer=passkey(agent, text))
    elif route == "recall":
        obs = agent.tick(prefix=prefix)
        result = dict(ids=obs["ids"].tolist() if obs["found"].item() else None)
    elif route == "archive":
        result, restored = archive_io(agent, payload, codec)
        if agent.state["released"].item():
            agent.retain()
            route = agent.select()
            if route != "transform":
                raise RuntimeError("unexpected next controller")
            result = dict(archive=result, **byte_io(agent, restored))
    elif route == "transform":
        result = byte_io(agent, payload)
    elif route == "counter":
        result = counter_io(agent, value)
    else:
        result = stock_io(agent)
    agent.retain()
    return dict(route=route, **result)


def evaluate(snapshot, output, *, tokenizer_blob=None, cases=None):
    agent = build(snapshot, tokenizer_blob)
    agent.teach("redistribute", "transfer")
    agent.save(output)
    # Every following request uses the same reloaded model.
    agent = Agent(Graph.load(output))
    graph = agent.graph
    rows = []
    rng = random.Random(577)
    ports = ("tokens", "files", "buffers", "sandbox")
    packed = np.frombuffer(snapshot, field.STATE)[0]
    for layer in packed["layers"]:
        raw = layer["sums"].view("u1").reshape(-1)
        slots = np.frombuffer(raw, field.SLOT, count=field.SLOTS, offset=field.PACKED+len(field.TAG))
        for slot in slots:
            if slot["pos"]:
                ids = slot["ids"].tolist()
                result = request(agent, "recall tokens", ports, prefix=ids[:8])
                if result["ids"] != ids:
                    raise AssertionError("field retrieval failed")
                rows.append(dict(route="recall", matched=len(ids)))
                break
        if rows:
            break
    if not rows:
        raise ValueError("expected a packed field with at least one retained span")
    recall_scores = {}
    if cases is not None:
        queries = json.loads(cases.read_text())
        for name in ("original", "short"):
            answers = []
            for item in queries:
                text = item["prompt"]
                if name == "short":
                    text = text.split("?")[0].replace("secret ", "")+"?"
                result = request(agent, text, ports)
                answers.append(result.get("answer"))
            correct = sum(a == item["answer"] for a, item in zip(answers, queries))
            recall_scores[name] = dict(total=len(answers), correct=correct, missing=answers.count(None))
        unknown = request(agent, "What is the passkey for Absent Village?", ports)
        if unknown.get("answer") is not None:
            raise AssertionError("unexpected match")
    for codec in ("xz", "bzip2", "gzip"):
        rows.append(request(agent, "verify the archive", ports, payload=rng.randbytes(99), codec=codec))
    for value in (3, 2):
        rows.append(request(agent, "set the counter", ports, value=value))
    for capability in ("receipts", "atomic", "bounded", "stationary"):
        rows.append(request(agent, "redistribute", (*ports, capability)))
    for text in ("unpack the archive and transform the image", "transform this image"):
        data = rng.randbytes(48)
        result = request(agent, text, ports, payload=data)
        if result.pop("output") != byte_programs.target("mixed", data):
            raise AssertionError("wrong transformation")
        rows.append(result)
    refusals = ["not transfer", "transfer and counter", "unfamiliar task", "redistribute"]
    for text in refusals:
        if agent.begin(text, ports) is not None:
            raise AssertionError("unexpected activation")
    return dict(graph_nodes=len(graph.nodes), checkpoint_bytes=sum(p.stat().st_size for p in output.iterdir()),
                **graph.meta, tasks=rows, abstentions=len(refusals), recall_scores=recall_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    if args.cases and not args.tokenizer:
        parser.error("--cases requires --tokenizer")
    args.output.mkdir()
    print(json.dumps(evaluate(args.snapshot.read_bytes(), args.output,
                              tokenizer_blob=args.tokenizer and args.tokenizer.read_bytes(),
                              cases=args.cases), indent=2))
