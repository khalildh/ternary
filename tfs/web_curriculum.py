"""Offline browser/find/DNS curriculum using the existing protocol fuzzers.

The byte providers are generated fixtures, never claims about live web access.
Protocol outputs are reference-executed and masked; the final answer is checked
against the independent site/resolver fixture. No model or GPU is executed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from . import dns as D, dns_fuzz as DZ, fetch2 as F2, fetch3 as F3
from . import fetch3_sft as S3, fetch_compact as FC, fetch_sft as FS
from . import find as FD, find_sft as FIND, flow, sft, tools as TL


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Composite:
    """Priority and declared source readers match the production composition."""
    def __init__(self, ts, site, mode, rng):
        self.site, self.mode, self.rng = site, mode, rng
        self.exchanges, self.http = [], []
        f3, find, dns = ts.get("fetch3"), ts.get("find"), ts.get("dns")
        self.s3 = F3.Spec(f3.lay, [S3.ORIGIN], self.respond_http, f3.page)
        self.sf = FD.Spec(find.lay, find.decl["groups"])
        self.sd = D.Spec(dns.lay, [S3.ORIGIN], self.respond_dns,
                         lambda q: self.respond_dns(q, tcp=True))
        self.nxt, self.owner = None, None
        self.public4 = bytes([93, 184, int(rng.integers(1, 255)), int(rng.integers(1, 255))])

    def respond_http(self, scheme, target, request):
        path = request.split(b" ")[1].decode()
        raw = self.site.response(path)
        self.http.append(dict(scheme=scheme, target=target, request_hex=request.hex(), response_hex=raw.hex()))
        return list(raw), F2.EOF

    def respond_dns(self, q, tcp=False):
        host, qt = D.qname_host(q), int(q[-3])
        mode = self.mode
        records = [(host, 1, 1, int(self.rng.integers(1, 65536)), self.public4)]
        if mode == "tcp" and not tcp:
            raw = DZ.tc_answer(q, self.rng)
        elif mode == "ipv6" and qt == 1:
            raw = DZ.answer(q, [])
        elif mode == "ipv6":
            records = [(host, 28, 1, 60, DZ.PUB6[0])]
            raw = DZ.answer(q, records)
        elif mode == "cname":
            alias = "edge.wx.test"
            raw = DZ.answer(q, [(host, 5, 1, 60, ("name", alias)), (alias, 1, 1, 60, self.public4)])
        elif mode == "nxdomain":
            raw = DZ.answer(q, [], rcode=3)
        elif mode == "private":
            raw = DZ.answer(q, [(host, 1, 1, 60, bytes([127, 0, 0, 1]))])
        elif mode == "bad_id":
            raw = DZ.answer(q, records, ident=int.from_bytes(q[:2], "big") ^ 1)
        elif mode == "nodata":
            raw = DZ.answer(q, [])
        else:
            raw = DZ.answer(q, records, compress=mode != "uncompressed")
        reference = D.ref_resolve(raw, q, qt)
        self.exchanges.append(dict(query_hex=q.hex(), response_hex=raw.hex(), tcp=tcp,
                                   reference=[x.hex() if isinstance(x, bytes) else x for x in reference]))
        return raw, D.EOF

    def feed(self, token):
        if self.nxt is not None and token != self.nxt:
            raise ValueError("model overwrote a forced protocol token")
        owner = self.owner if self.nxt is not None else None
        values = []
        for name, spec in (("dns", self.sd), ("find", self.sf), ("fetch3", self.s3)):
            if owner is None or flow.readers(owner, name):
                value = spec.feed(token)
                if value is not None:
                    values.append((name, value))
        self.owner, self.nxt = values[0] if values else (None, None)
        return self.nxt


class Builder:
    def __init__(self, step):
        self.step = Path(step)
        self.meta = json.loads((self.step / "tools.json").read_text())
        m = self.meta
        self.ts = TL.Toolset.plan(m["v0"], [], have=m["tools"], start=m["V"], padding=m.get("padding", []))
        self.tok = Tokenizer.from_file(str(self.step / "tokenizer.json"))
        self.tm = sft.template(self.tok)
        self.f3 = self.ts.get("fetch3").lay

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def record(self, family, seed, split):
        rng = np.random.default_rng(seed)
        site = S3.Site(rng)
        # This joint DNS/browser corpus uses direct links; redirect-specific
        # raw request interleaving remains covered by the separate fuzz suite.
        site.redir = ""
        modes = ("a", "uncompressed", "tcp", "ipv6", "cname", "nxdomain", "private", "bad_id", "nodata")
        mode = modes[seed % len(modes)] if family == "dns" else "a"
        kind = ("day1", "day2", "night")[seed % 3]
        city, question = S3.question(kind, rng)
        if family == "dns":
            kind = "day1"
            city = S3.PAGE1[int(rng.integers(len(S3.PAGE1)))]
            question = f" Fetch {S3.START}c/{site.k}/{city} and report the weather; if DNS fails, report its reason."
        elif family == "find":
            question += " Use page keyword search to locate the links."
        else:
            question += " Start at https://wx.test/ and follow its links."
        fixture = dict(k=site.k, k2=site.k2, day=site.day, night=site.night, redirect=site.redir)
        identity = dict(family=family, fixture=fixture, kind=kind, city=city, dns_mode=mode)
        cp = Composite(self.ts, site, mode, rng)
        user = [0, self.tm["user"], *self.enc(question), self.tm["end"], self.tm["assistant"]]
        for t in user:
            if cp.feed(t) is not None:
                raise ValueError("prompt unexpectedly activated protocol")
        if family == "dns":
            reply, forced = [], []
            def model(values):
                for t in values:
                    nxt = cp.feed(t); reply.append(t); forced.append(False)
                    while nxt is not None:
                        reply.append(nxt); forced.append(True); nxt = cp.feed(nxt)
                        if len(reply) > 12000:
                            raise ValueError("unbounded DNS transcript")
            model(cp.sd.lay.call(f"{S3.START}c/{site.k}/{city}"))
            failure = {"nxdomain": "NXDOMAIN", "private": "private address refused", "bad_id": "malformed DNS response", "nodata": "no DNS address"}
            if mode in failure:
                if cp.sd.chosen or cp.http or reply[-1] != self.f3.f.FAIL:
                    raise ValueError("DNS failure escaped into HTTP")
                answer = " DNS failed: " + failure[mode] + "."
            else:
                expected_ip = DZ.PUB6[0] if mode == "ipv6" else cp.public4
                if not cp.sd.chosen or cp.sd.chosen[-1][1] != expected_ip or not cp.http or reply[-1] != self.f3.PCE:
                    raise ValueError("resolved DNS/HTTP output differs from fixture")
                answer = " the web says " + FS.page_text(city, site.day[city])
            ans = self.enc(answer)
            model(ans + [self.tm["end"]])
            calls = 1
        elif family == "find":
            reply, forced = [], []
            fl = self.ts.get("find").lay
            def model(values):
                for t in values:
                    nxt = cp.feed(t); reply.append(t); forced.append(False)
                    while nxt is not None:
                        reply.append(nxt); forced.append(True); nxt = cp.feed(nxt)
            model(self.f3.f.call(S3.START))
            for action in FIND.plan(kind, city):
                if action[0] == "find":
                    word = action[1]
                    keyword = [self.f3.words[word]] if word in self.f3.words else [self.f3.tid[b] for b in word.encode()[:FD.MK]]
                    model(fl.call(keyword))
                else:
                    link = FIND.found(fl, reply)
                    if link is None:
                        raise ValueError("fixture link not found")
                    model([self.f3.FOLLOW, link])
            if reply[-1] != self.f3.PCE:
                raise ValueError("keyword navigation failed")
            ans = self.enc(" the web says " + FS.page_text(city, site.night[city] if kind == "night" else site.day[city]))
            model(ans + [self.tm["end"]])
            calls = 1 + len(FIND.plan(kind, city))
        else:
            reply, forced = [], []
            def model(values):
                for t in values:
                    nxt = cp.feed(t); reply.append(t); forced.append(False)
                    while nxt is not None:
                        reply.append(nxt); forced.append(True); nxt = cp.feed(nxt)
            model(self.f3.f.call(S3.START))
            links = ([S3.PAGE1.index(city)+1] if kind == "day1" else
                     [7, S3.PAGE2.index(city)+1] if kind == "day2" else
                     [S3.PAGE1.index(city)+1, 1])
            for link in links:
                model([self.f3.FOLLOW, self.f3.LN[link-1]])
            if reply[-1] != self.f3.PCE:
                raise ValueError("site graph navigation failed")
            ans = self.enc(" the web says " + FS.page_text(city, site.night[city] if kind == "night" else site.day[city]))
            model(ans + [self.tm["end"]])
            calls = 2 if kind == "day1" else 3
        if family != "dns":
            expected = self.enc(" the web says " + FS.page_text(city, site.night[city] if kind == "night" else site.day[city]))
            if ans != expected or not cp.sd.chosen or not cp.http:
                raise ValueError("browser answer differs from independently generated site facts")
            path = f"/c/{site.k}/{city}" + ("/night" if kind == "night" else "")
            if bytes.fromhex(cp.http[-1]["request_hex"]).split(b" ")[1].decode() != path:
                raise ValueError("teacher navigation did not retrieve the requested fact")
        raw_ids = user + reply
        raw_mask = [0] * len(user) + [int(not f) for f in forced]
        flags = [False] * len(user) + forced
        ids, mask = FC.base_view(self.f3, raw_ids, flags, raw_mask)
        if not ids or len(ids) != len(mask) or not sum(mask) or max(ids) >= self.meta["V"]:
            raise ValueError("invalid curriculum tokens/masks")
        if sum(mask) != sum(raw_mask):
            raise ValueError("compaction removed a supervised model decision")
        rec = dict(id=digest(identity), split=split, family=family, question=question,
            fixture=fixture, kind=kind, city=city, dns_mode=mode,
            answer_tokens=ans, dns_exchanges=cp.exchanges, http_exchanges=cp.http,
            verification=dict(backend="source-isolated DNS/find/fetch3 reference specifications",
                answer_oracle="independent site facts and dns.ref_resolve", model_executed=False, gpu_executed=False,
                live_network=False, raw_tokens=len(raw_ids), compact_tokens=len(ids), supervised_tokens=sum(mask),
                forced_tokens=sum(forced), full_composite_compiled_verification=False),
            optimization=dict(cost={"policy_calls": calls}, proof_status="fixed-fixture-shortest-navigation" if family == "fetch3" else "constrained-teacher",
                required_capabilities=[family], scope="known site edges; prescribed keyword/DNS tasks; no GPU latency claim"))
        return ids, mask, rec


def build(step, out, train=4000, valid=200, test=200, seed=20261110):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    builder = Builder(step)
    seen, seen_documents, stats = set(), set(), {}
    start = time.monotonic()
    for split, count, offset in (("train", train, 0), ("valid", valid, 100000000), ("test", test, 200000000)):
        counts = Counter(); families = {}
        with (out / f"{split}.bin").open("wb") as tf, (out / f"{split}.mask.bin").open("wb") as mf, (out / f"{split}.jsonl").open("w") as jf:
            for family_no, family in enumerate(("fetch3", "find", "dns")):
                fc = Counter()
                attempt = 0
                while fc["examples"] < count:
                    ids, mask, rec = builder.record(family, seed + offset + family_no * 1000000 + attempt, split)
                    attempt += 1
                    if attempt > count * 10:
                        raise ValueError("unique fixture space exhausted")
                    doc_hash = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
                    if rec["id"] in seen or doc_hash in seen_documents:
                        continue
                    seen.add(rec["id"])
                    seen_documents.add(doc_hash)
                    rec["document_sha256"] = doc_hash
                    rec["span"] = [counts["tokens"], counts["tokens"] + len(ids)]
                    np.asarray(ids, dtype="<u4").tofile(tf)
                    np.asarray(mask, dtype="u1").tofile(mf)
                    jf.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                    for c in (counts, fc):
                        c["examples"] += 1; c["tokens"] += len(ids); c["supervised_tokens"] += sum(mask)
                    if fc["examples"] % 100 == 0:
                        tf.flush(); mf.flush(); jf.flush()
                        progress = dict(split=split, family=family, completed=fc["examples"], target=count, elapsed=time.monotonic()-start)
                        (out / "progress.json").write_text(json.dumps(progress))
                        print(json.dumps(progress), flush=True)
                families[family] = dict(fc)
        stats[split] = dict(counts=counts, families=families)
    manifest = dict(version=1, kind="fuzzer-web-curriculum", vocabulary=builder.meta["V"], seed=seed, stats=stats,
        tokenizer_sha256=file_hash(builder.step / "tokenizer.json"),
        files={p.name:file_hash(p) for p in sorted(out.iterdir()) if p.suffix in (".bin", ".jsonl")},
        scope="offline fixture execution; reference checked; no live-network or compiled-model claim")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(manifest_sha256=file_hash(out / "manifest.json"), stats=stats)), flush=True)
    return manifest


def normalize(step, source, out):
    """Retain generated examples, replace exact duplicates, and check the bytes.

    This supports completed early batches without rerunning every protocol tape.
    Replacements go through the same reference generator with fresh seeds.
    """
    source, out = Path(source), Path(out)
    parent = json.loads((source / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    builder = Builder(step)
    seen, documents, stats = set(), set(), {}
    replacements = 0
    for si, split in enumerate(("train", "valid", "test")):
        source_tokens = np.memmap(source / f"{split}.bin", mode="r", dtype="<u4")
        source_mask = np.memmap(source / f"{split}.mask.bin", mode="r", dtype="u1")
        counts, families = Counter(), {}
        with (source / f"{split}.jsonl").open() as rows, (out / f"{split}.jsonl").open("w") as jf, (out / f"{split}.bin").open("wb") as tf, (out / f"{split}.mask.bin").open("wb") as mf:
            for row_no, line in enumerate(rows):
                rec = json.loads(line)
                a, b = rec["span"]
                ids, mask = source_tokens[a:b].tolist(), source_mask[a:b].tolist()
                attempt = 0
                while True:
                    raw = np.asarray(ids, dtype="<u4").tobytes()
                    dh = hashlib.sha256(raw).hexdigest()
                    if dh not in documents and rec["id"] not in seen:
                        break
                    attempt += 1; replacements += 1
                    if attempt > 100:
                        raise ValueError("replacement fixture space exhausted")
                    ids, mask, rec = builder.record(rec["family"], 400000000 + si * 100000000 + row_no * 100 + attempt, split)
                if len(ids) != len(mask) or not all(m in (0, 1) for m in mask) or max(ids) >= builder.meta["V"]:
                    raise ValueError("malformed token or mask stream")
                answer = rec["answer_tokens"] + [builder.tm["end"]]
                if ids[-len(answer):] != answer or mask[-len(answer):] != [1] * len(answer):
                    raise ValueError("incorrect final answer target span")
                if sum(mask) != rec["verification"]["supervised_tokens"]:
                    raise ValueError("supervised target count changed during compaction")
                if rec["family"] != "dns":
                    expected_path = f"/c/{rec['fixture']['k']}/{rec['city']}" + ("/night" if rec["kind"] == "night" else "")
                    actual_path = bytes.fromhex(rec["http_exchanges"][-1]["request_hex"]).split(b" ")[1].decode()
                    if actual_path != expected_path:
                        raise ValueError("retrieved page does not support the answer")
                documents.add(dh); seen.add(rec["id"])
                rec["document_sha256"] = dh
                rec["span"] = [counts["tokens"], counts["tokens"] + len(ids)]
                tf.write(raw); mf.write(bytes(mask)); jf.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                fc = families.setdefault(rec["family"], Counter())
                for c in (fc, counts):
                    c["examples"] += 1; c["tokens"] += len(ids); c["supervised_tokens"] += sum(mask)
        stats[split] = dict(counts=counts, families=families)
    manifest = dict(parent, stats=stats, normalization=dict(exact_duplicate_replacements=replacements,
        source_manifest_sha256=file_hash(source / "manifest.json"), all_answer_spans_checked=True,
        all_retrieved_fact_paths_checked=True, unique_document_tokens=len(documents), source_sha256=file_hash(__file__)))
    manifest["files"] = {p.name:file_hash(p) for p in sorted(out.iterdir())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pin = file_hash(out / "manifest.json")
    (out / "SEALED.sha256").write_text(pin + "\n")
    print(json.dumps(dict(manifest_sha256=pin, stats=stats, replacements=replacements)), flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step"); p.add_argument("out")
    p.add_argument("--train", type=int, default=4000); p.add_argument("--valid", type=int, default=200)
    p.add_argument("--test", type=int, default=200); p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--normalize-from")
    a = p.parse_args()
    if a.normalize_from:
        normalize(a.step, a.normalize_from, a.out)
    else:
        build(a.step, a.out, a.train, a.valid, a.test, a.seed)


if __name__ == "__main__":
    main()
