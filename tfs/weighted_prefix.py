"""TRAIN-only weighted prefix metadata and independent cursor/accounting reference.

This module does not write training tensors or authenticate the full source.
The native assembler copies exact frozen321 source windows; this reference
plans their lineage and audits the visits that a later bounded job could use.
"""
import bisect
import collections
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


SOURCE = "50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff"
PARENT = "0404973938ff1d58d05c02fb07927d086c560b8fa975b291d9c4ef7c7fdf9e5b"
RECIPE = "native-close-ceiling-N-v1"
BUDGET = dict(visits=2048, raw=262144, policy=196608, native=16384, divisor=10)


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


@dataclass(frozen=True, slots=True)
class Row:
    digest: str
    start: int
    mask: int  # bit at absolute document position; bit 0 is not a target
    family: str
    calls: tuple = ()  # (start, end-exclusive, terminal, operation)
    prefix: bool = False
    close: int = 0

    @property
    def supervised(self):
        return self.mask.bit_count()

    def mass(self, mask=None):
        """Return disjoint invocation/answer/language and per-operation mass."""
        mask = self.mask if mask is None else mask
        if not self.calls:
            return (0, 0, mask.bit_count()), {}
        invocation = 0
        ops = collections.defaultdict(collections.Counter)
        for a, z, _, op in self.calls:
            count = ((mask >> a) & ((1 << (z-a))-1)).bit_count()
            invocation += count
            ops[op]["invocation"] += count
        answer = (mask >> (max(call[2] for call in self.calls)+1)).bit_count()
        ops[self.calls[-1][3]]["answer"] += answer
        if invocation + answer != mask.bit_count():
            raise ValueError("source has policy targets outside call/answer boundaries")
        return (invocation, answer, 0), ops


def placement(original, prefix):
    """Negative reference -1-i = prefix row, nonnegative = original row."""
    total = original + prefix
    credit = original if prefix else 0
    o = p = 0
    for _ in range(total):
        credit += prefix
        if credit >= total:
            credit -= total
            yield -1-p
            p += 1
        else:
            yield o
            o += 1
    if (o, p) != (original, prefix):
        raise ValueError("interleaving does not preserve both pools")


def replication(family, count):
    if family.startswith("spell.") or family == "sha.sha256":
        return count * 4
    if family.startswith("vm."):
        return count * 3 if family == "vm.divzero" else 90
    if "->" in family:
        return count * 2
    return 0


def weighted_pool(groups):
    """Round-robin families, exhausting distinct rows before repeat ordinals."""
    queues = {}
    for family, members in sorted(groups.items()):
        count = len(members)
        weight = replication(family, count)
        reps = [(i+1)*weight//count - i*weight//count for i in range(count)]
        if min(reps) < 1:
            raise ValueError("recipe dropped unique TRAIN prefix")
        queues[family] = collections.deque(
            (value, repeat) for repeat in range(max(reps))
            for i, value in enumerate(members) if repeat < reps[i])
    while queues:
        for family in list(queues):
            yield queues[family].popleft()
            if not queues[family]:
                del queues[family]


def ceiling(lengths, close, source_n):
    at = bisect.bisect_left(lengths, close)
    if at == len(lengths) or not (close <= lengths[at] <= min(close+8, source_n)):
        raise ValueError("no compatible source-native ceiling length")
    return lengths[at]


def visits(buckets, cfg):
    """Independent reference for native order: actual modulo-S cursors, initially zero."""
    used = [0] * len(buckets)
    raw = policy = native = 0
    for _ in range(cfg["visits"]):
        best = [None, None]
        for i, (n, skill, rows) in enumerate(buckets):
            seen = used[i]
            row = rows[seen % len(rows)]
            cost = row.supervised
            if raw+n > cfg["raw"] or policy+cost > cfg["policy"]:
                continue
            if skill and (native+cost > cfg["native"] or
                          (native+cost)*cfg["divisor"] > policy+cost):
                continue
            j = best[skill]
            if j is not None:
                pool = buckets[j][2]
                other = pool[used[j] % len(pool)]
                order = seen*len(pool)-used[j]*len(rows)
                if order > 0 or (order == 0 and
                                (not row.prefix, -len(rows), i) >=
                                (not other.prefix, -len(pool), j)):
                    continue
            best[skill] = i
        i = best[1] if best[1] is not None else best[0]
        if i is None:
            break
        n, skill, rows = buckets[i]
        j = used[i] % len(rows)
        row = rows[j]
        used[i] += 1
        raw += n
        policy += row.supervised
        native += skill * row.supervised
        yield i, j


def exposure(buckets, order):
    total = collections.Counter()
    families = collections.defaultdict(collections.Counter)
    operations = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(int)
    original = set()
    for i, j in order:
        n, skill, rows = buckets[i]
        row = rows[j]
        if not row.prefix:
            original.add((i, j))
        fresh = row.mask & ~seen[row.digest]
        seen[row.digest] |= row.mask
        inv_ans_lang, ops = row.mass()
        ext = row.mask & ~((1 << (row.close+1))-1) if row.prefix else 0
        (einv, eans, _), _ = row.mass(ext)
        counts = dict(visits=1, compute_n=n, prefix_visits=int(row.prefix),
                      invocation=inv_ans_lang[0], answer=inv_ans_lang[1], language=inv_ans_lang[2],
                      prefix_invocation=inv_ans_lang[0] if row.prefix else 0,
                      prefix_answer=inv_ans_lang[1] if row.prefix else 0,
                      policy=row.supervised, unique_policy=fresh.bit_count(),
                      duplicate_policy=row.supervised-fresh.bit_count(), masked=n-row.supervised,
                      extension_invocation=einv, extension_answer=eans,
                      extension_forced=(n-row.close-ext.bit_count()) if row.prefix else 0)
        total.update(counts)
        families[row.family].update(counts)
        for op, op_counts in ops.items():
            operations[op].update(op_counts)
            if row.prefix:
                operations[op].update({f"prefix_{k}": v for k, v in op_counts.items()})
    return dict(total=dict(total), families=dict(sorted(families.items())),
                operations=dict(sorted(operations.items())), distinct_original_rows=len(original))


def stage(parent, source, out):
    """Light metadata-only planning; verify every source array only in later audit."""
    parent, source, out = map(Path, (parent, source, out))
    if (parent/"CONTENT.sha256").read_text().strip() != PARENT:
        raise ValueError("complete parent seal marker differs")
    parent_index = (parent/"index.json").read_bytes()
    if hashlib.sha256(parent_index).hexdigest() != PARENT:
        raise ValueError("complete parent index differs")
    entries = json.loads(parent_index)["buckets"]
    if len(entries) != 237 or len(entries)+16 > 256:
        raise ValueError("frozen original bucket count differs")
    if hashlib.sha256((source/"manifest.json").read_bytes()).hexdigest() != SOURCE:
        raise ValueError("frozen native source manifest differs")
    docs = {}
    stream = jsonl(source/"documents.jsonl")
    for _ in range(3000):
        row = next(stream)
        if row["split"] != "train":
            raise ValueError("expected only frozen TRAIN documents")
        calls = row["verification"]["calls"]
        bounds = tuple((int(c["start"]), int(c["start"])+len(c["arguments"]),
                        int(c["terminal"]), f'{c["capability"]}:{c["operation"]}') for c in calls)
        docs[row["document_sha256"]] = row["family"], bounds, tuple(c["arguments"][-1] for c in calls)
    stream.close()  # Do not decode the first VALID/TEST record.
    if len(docs) != 3000:
        raise ValueError("native source duplicate TRAIN document")

    groups = collections.defaultdict(list)
    prefixes = set()
    base = []
    lengths = sorted({e["N"] for e in entries if e["class"] == "skill_sft"})
    dest = {}
    for i, e in enumerate(entries):
        n, skill = e["N"], e["class"] == "skill_sft"
        if e["class"] not in ("skill_sft", "language_sft") or e["K"] != 0 or e["state_encoding"] != "implicit_zero":
            raise ValueError("incompatible parent")
        if skill:
            if n in dest:
                raise ValueError("ambiguous same-length native destination")
            dest[n] = i
        rows = []
        for j, m in enumerate(jsonl(parent/e["path"]/"sft_metadata.jsonl")):
            digest = m["document_sha256"]
            start, end = m["span"]
            bits = m["mask"]
            if (m["index"] != j or end != start+n+1 or len(bits) != n or
                    any(bit not in (0, 1) for bit in bits) or not any(bits)):
                raise ValueError("original row metadata differs")
            mask = int("".join(map(str, reversed(bits))), 2) << (start+1)
            family, calls, last = docs[digest] if skill else ("assistant_replay", (), ())
            row = Row(digest, start, mask, family, calls)
            rows.append(row)
            if not skill or start != 0 or not replication(family, 1):
                continue
            for ordinal, (_, close_end, _, _) in enumerate(calls):
                close = close_end-1
                key = digest, ordinal
                if key in prefixes or not (mask >> close) & 1:
                    raise ValueError("invalid or duplicate TRAIN close source")
                prefixes.add(key)
                size = ceiling(lengths, close, n)
                truncated = mask & ((1 << (size+1))-1)
                groups[family].append((size, i, j, ordinal, last[ordinal],
                                       Row(digest, 0, truncated, family, calls, True, close)))
        if len(rows) != e["S"]:
            raise ValueError("original row count differs")
        base.append((n, int(skill), rows))
    if len(prefixes) != 990:
        raise ValueError("frozen prefix support differs")

    planned = collections.defaultdict(list)
    for item, repeat in weighted_pool(groups):
        planned[dest[item[0]]].append((item, repeat))
    if sum(map(len, planned.values())) != 3106:
        raise ValueError("frozen repetition support differs")
    merged = []
    out.mkdir(parents=True, exist_ok=False)
    output = []
    with (out/"costs.tsv").open("w") as costs:
        for i, ((n, skill, rows), e) in enumerate(zip(base, entries, strict=True)):
            extra = planned.get(i, ())
            new = [rows[k] if k >= 0 else extra[-1-k][0][-1]
                   for k in placement(len(rows), len(extra))]
            merged.append((n, skill, new))
            for row in new:
                costs.write(f"{n}\t{skill}\t{len(new)}\t{row.supervised}\t{int(row.prefix)}\n")
            record = {"original":e, "derived_S":len(new)}
            if extra:
                if n*len(new)>131072:
                    raise ValueError("derived native bucket exceeds cell bound")
                source_indices = sorted({v[1] for v, _ in extra})
                sources = [entries[ix] for ix in source_indices]
                positions = {ix:p for p, ix in enumerate(source_indices)}
                refs = [[positions[v[1]],v[2],v[3],v[4],v[-1].close,repeat] for v, repeat in extra]
                plan = dict(version=1,recipe=RECIPE,dest=e,sources=sources,prefix=refs)
                plan_name = e["id"] + ".json"
                record.update(plan=plan_name,plan_sha256=write(out/plan_name,plan))
            output.append(record)
    report = dict(budget=BUDGET, original_buckets=len(entries), actor_reserve=16,
                  affected_buckets=len(planned), weighted_prefix_rows=sum(map(len,planned.values())),
                  unique_prefix_spans=len(prefixes),
                  unique_prefix_extension=dict(collections.Counter(
                      v[0]-v[-1].close for values in groups.values() for v in values)),
                  weighted_prefix_mass=exposure(merged, ((i,j) for i,(_,_,rows) in enumerate(merged)
                                                        for j,r in enumerate(rows) if r.prefix)),
                  scope="Metadata projection; not source-byte audit, actual emission, training, or admission.",
                  sha_missing_positive_bytes=57)
    for name, buckets in (("original", base), ("weighted", merged)):
        order = list(visits(buckets,BUDGET))
        report[name] = exposure(buckets,order)
        report[name]["first_128"] = exposure(buckets,order[:128])
        if name == "weighted":
            report[name]["cursor_replay_sha256"] = write(out/"reference_order.json",order)
    write(out/"proposal.json",report)
    return write(out/"plan.json",dict(version=1,recipe=RECIPE,parent_seal=PARENT,source=SOURCE,
                 parent_index_sha256=hashlib.sha256(parent_index).hexdigest(),bucket_plans=output,
                 costs_sha256=hashlib.sha256((out/"costs.tsv").read_bytes()).hexdigest(),
                 training_order_status="new dataset and zero-cursor proposal, not an admitted resume"))


def verify_emission(parent, plan, out):
    """Independent output audit against the already authenticated original rows."""
    import numpy as np
    from . import ordinary_k0 as K0

    dest = plan["dest"]
    n = dest["N"]
    refs = plan["prefix"]
    opened = {}
    def open_rows(path):
        return (list(jsonl(path/"sft_metadata.jsonl")),
                np.load(path/"tokens.npy",mmap_mode="r",allow_pickle=False),
                np.load(path/"targets.npy",mmap_mode="r",allow_pickle=False))
    for entry in (dest, *plan["sources"]):
        if entry["id"] not in opened:
            opened[entry["id"]] = open_rows(parent/entry["path"])
    meta, tokens, targets = open_rows(out)
    rows = dest["S"]+len(refs)
    if len(meta)!=rows or tokens.shape!=(rows,n) or targets.shape!=(rows,1,n):
        raise ValueError("derived rows not exhaustive")
    if tokens.dtype.str!="<i8" or targets.dtype.str!="<i8":
        raise ValueError("derived array types differ")
    lineage=(out/"row_lineage.tsv").read_text().splitlines()
    if len(lineage)!=rows:
        raise ValueError("derived row lineage is incomplete")
    for i, pick in enumerate(placement(dest["S"],len(refs))):
        old, j, call, close, repeat = dest, pick, -1, -1, -1
        if pick<0:
            p,j,call,close_token,close,repeat=refs[-1-pick]
            old=plan["sources"][p]
            if not 0<close<=n or n-close>8 or int(opened[old["id"]][2][j,0,close-1])!=close_token:
                raise ValueError("derived closure proof differs")
        old_meta, old_tokens, old_targets=opened[old["id"]]
        m=old_meta[j]
        if pick<0 and (m["span"][0]!=0 or old_tokens[j,0]!=0):
            raise ValueError("derived prefix did not start at BOS")
        expected={**m,"index":i,"span":[m["span"][0],m["span"][0]+n+1],
                  "origin":m["origin"][:n],"mask":m["mask"][:n]}
        if meta[i]!=expected or lineage[i]!=f"{i}\t{old['id']}\t{j}\t{call}\t{close}\t{repeat}":
            raise ValueError("derived source role/offset/row differs")
        np.testing.assert_array_equal(tokens[i],old_tokens[j,:n])
        np.testing.assert_array_equal(targets[i,0],old_targets[j,0,:n])
    if read(out/"sft_manifest.json")!={**read(parent/dest["path"]/"sft_manifest.json"),"S":rows}:
        raise ValueError("derived frozen321 manifest differs")
    pin=K0.content_pin(out,"skill_sft")
    if (out/"bucket.pin").read_text().strip()!=pin:
        raise ValueError("derived frozen321 pin differs")
    return pin
