"""In-forward I/O ops vs token-level paging (docs/tfs_io_ops.md "Measured"): the filesystem's mounted-file reads.

    uv run python scripts/research_tfs_io/measure.py [--out build/tfs_io] [--sessions 6] [--merged] [--fetch2]

1. The fs net alone (examples/wire/fs_net.tern exported for V0 = 70): an image of mounted files, random sessions of
   reads (mounted files, overwritten ones, written ones, deletes, missing paths), each driven twice from the same
   model-written tokens, every forced token followed: token-level (tfs/disk.py Mount: <|fs_data|> forced, the file paged
   into the copy head's virtual KV) and in-forward (tfs/io_ops.py DiskRead through the copy head's port). Compared:
   the forced tokens and fire bits at every position (and against tfs/ref.py's spec), context positions, the copy
   head's KV entries, disk reads, decode time per step, and the I/O log: replayed with no capability, the run gives
   the same tokens and a log with the same chain head.
2. --merged: the same through tfs/model.py's merged decoder on a small hybrid checkpoint (tests/test_tfs.py's fixture
   recipe), where a step is the hybrid's forward plus the net's.
3. --fetch2: fetch v2's pipe as an in-forward network op (NetPipe), to a local test server only.

Python: the decoders are Python (tfs/net.py, tfs/model.py); the net itself is tern's.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tfs import disk as DK  # noqa: E402
from tfs import io_ops as IO  # noqa: E402
from tfs import net as N  # noqa: E402
from tfs import ref  # noqa: E402
from ternary.paths import ROOT  # noqa: E402

V0 = 70


def image(path, rng, n=8, tlen=(20, 300)):
    files = []
    for k in range(n):
        p = tuple(int(x) for x in rng.integers(1, V0, int(rng.integers(1, 4))))
        while any(p == q for q, _ in files):
            p = tuple(int(x) for x in rng.integers(1, V0, int(rng.integers(1, 4))))
        files.append((p, tuple(int(x) for x in rng.integers(1, V0, int(rng.integers(*tlen))))))
    DK.save(path, V0, files)
    return files


def script(lay, rng, files, n_calls=10):
    """Model-written chunks: reads of mounted files (most), an overwrite and its read, a delete, a missing path."""
    out = [[0, 3]]
    paths = [p for p, _ in files]
    for _ in range(n_calls):
        r = rng.random()
        p = paths[int(rng.integers(len(paths)))]
        if r < 0.7:
            out.append([lay.READ, *p, lay.END])
        elif r < 0.8:
            out.append([lay.WRITE, *p, lay.TEXT, *(int(x) for x in rng.integers(1, V0, 5)), lay.END])
        elif r < 0.9:
            out.append([lay.DELETE, *p, lay.END])
        else:
            out.append([lay.READ, 69, 68, 67, lay.END])
        out.append([int(rng.integers(1, V0))])
    return out


def drive(dec, chunks, prefix, after=None):
    """Feed BOS, the mount prefix, then each chunk, following every forced token. Returns (tokens, [(code, fire)])."""
    toks, outs = [], []
    head = [chunks[0][0], *prefix]                  # BOS and the stubs with their acks: fed as they are
    flat = [*chunks[0][1:]] + [t for c in chunks[1:] for t in c]
    i = 0
    nxt = None
    t0 = time.perf_counter()
    for t in head:
        code, fire, _ = dec.step(t)
        toks.append(t)
        outs.append((tuple(int(x) for x in code), fire))
    while True:
        if nxt is None:
            if i >= len(flat):
                break
            t = flat[i]
            i += 1
        else:
            t = nxt
        code, fire, _ = dec.step(t)
        if after is not None:
            after(dec, code, fire)
        toks.append(t)
        outs.append((tuple(int(x) for x in code), fire))
        nxt = dec.net.decode_code(code) if fire == 1 else None
    return toks, outs, time.perf_counter() - t0


def net_level(net, out, sessions, rng, n_files=8, tlen=(20, 300), n_calls=10):
    lay = net.lay
    tot = dict(sessions=0, positions=0, reads=0, forced_equal=0, spec_equal=0, virtual_kv_token=0, virtual_kv_io=0,
               disk_reads_token=0, disk_reads_io=0, io_ops=0, denied=0, replay_identical=0, t_token=0.0, t_io=0.0,
               t_replay=0.0, log_bytes=0)
    for s in range(sessions):
        img = out / f"img{s}.tfs"
        files = image(img, rng, n_files, tlen)
        chunks = script(lay, rng, files, n_calls)
        # token-level
        m = DK.Mount(img, net)
        d1 = N.Decoder(net)
        t1, o1, dt1 = drive(d1, chunks, m.prefix, after=lambda d, c, f: m.after(d, c, f))
        # in-forward
        log = out / f"io{s}.jsonl"
        cap = IO.DiskRead(img)
        io = IO.IO(cap, log=log)
        d2 = N.Decoder(net)
        d2.ports["copy"] = IO.fs_port(net, io, len(files))
        t2, o2, dt2 = drive(d2, chunks, m.prefix)
        # replay: no capability, the logged results
        rp = IO.IO(replay=log)
        d3 = N.Decoder(net)
        d3.ports["copy"] = IO.fs_port(net, rp, len(files))
        t3, o3, dt3 = drive(d3, chunks, m.prefix)
        assert rp.replay_done()
        want = ref.forced(lay, t1, dict(files))
        spec_ok = all((w is None and f == 0) or (f == 1 and net.decode_code(c) == w) for w, (c, f) in zip(want, o1))
        tot["sessions"] += 1
        tot["positions"] += len(t1)
        tot["reads"] += sum(1 for t in t1 if t == lay.DATA)
        tot["forced_equal"] += int(t1 == t2 and o1 == o2)
        tot["spec_equal"] += int(spec_ok and t1 == t2)
        tot["virtual_kv_token"] += len(d1.virtual)
        tot["virtual_kv_io"] += len(d2.virtual)
        tot["disk_reads_token"] += m.im.reads
        tot["disk_reads_io"] += cap.im.reads
        tot["io_ops"] += len(io.entries)
        tot["denied"] += sum(e["status"] != "ok" for e in io.entries)
        same = t3 == t2 and o3 == o2 and rp.head == io.head
        tot["replay_identical"] += int(same and IO.verify(log) == len(io.entries))
        tot["t_token"] += dt1
        tot["t_io"] += dt2
        tot["t_replay"] += dt3
        tot["log_bytes"] += log.stat().st_size
    P = tot["positions"]
    tot["ms_per_step_token"] = round(1000 * tot.pop("t_token") / P, 3)
    tot["ms_per_step_io"] = round(1000 * tot.pop("t_io") / P, 3)
    tot["ms_per_step_replay"] = round(1000 * tot.pop("t_replay") / P, 3)
    tot["log_bytes_per_op"] = round(tot["log_bytes"] / max(1, tot["io_ops"]), 1)
    return tot


SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T (tests/test_tfs.py)


def merged_step(d):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    out = d / "fs" / "step_00002"
    if out.exists():
        return out
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, H, F = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    for _ in range(2):
        w = rng.integers(0, V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00002"
    G.save_trainer(tr, src)
    M.merge(src, out, log=lambda s: None)
    return out


def merged_level(step, out, sessions, rng):
    from tfs.model import FSModel
    m = FSModel(step)
    lay = m.lay
    tot = dict(sessions=0, positions=0, logits_equal=0, tokens_equal=0, replay_identical=0, t_token=0.0, t_io=0.0)

    def run(dec, chunks, prefix):
        flat = [*chunks[0][1:]] + [t for c in chunks[1:] for t in c]
        toks, lgs, i, nxt = [], [], 0, None
        t0 = time.perf_counter()
        for t in [chunks[0][0], *prefix]:
            lgs.append(dec.step(t).copy())
            toks.append(t)
        while True:
            if nxt is None:
                if i >= len(flat):
                    break
                t = flat[i]
                i += 1
            else:
                t = nxt
            lg = dec.step(t)
            toks.append(t)
            lgs.append(lg.copy())
            _, fire, code = dec.last
            nxt = m.net.decode_code(code) if fire == 1 else None
        return toks, lgs, time.perf_counter() - t0

    for s in range(sessions):
        img = out / f"mimg{s}.tfs"
        files = image(img, rng, n=4)
        chunks = script(lay, rng, files, n_calls=6)
        mnt = DK.Mount(img, m.net)
        d1 = m.decoder(mount=mnt, tmax=4096)
        t1, l1, dt1 = run(d1, chunks, mnt.prefix)
        log = out / f"mio{s}.jsonl"
        io = IO.IO(IO.DiskRead(img), log=log)
        d2 = m.decoder(mount=DK.Mount(img, m.net), tmax=4096, io=io)
        t2, l2, dt2 = run(d2, chunks, mnt.prefix)
        d3 = m.decoder(mount=DK.Mount(img, m.net), tmax=4096, io=IO.IO(replay=log))
        t3, l3, _ = run(d3, chunks, mnt.prefix)
        tot["sessions"] += 1
        tot["positions"] += len(t1)
        tot["tokens_equal"] += int(t1 == t2)
        tot["logits_equal"] += int(len(l1) == len(l2) and all(np.array_equal(a, b) for a, b in zip(l1, l2)))
        tot["replay_identical"] += int(t3 == t2 and all(np.array_equal(a, b) for a, b in zip(l2, l3)))
        tot["t_token"] += dt1
        tot["t_io"] += dt2
    P = tot["positions"]
    tot["ms_per_step_token"] = round(1000 * tot.pop("t_token") / P, 3)
    tot["ms_per_step_io"] = round(1000 * tot.pop("t_io") / P, 3)
    return tot


def fetch2_level(out):
    """Fetch v2's pipe as an in-forward network op (NetPipe through the tape port), to a local server only (the tests'
    loopback mapping): token-level (Pipe + page) vs in-forward vs replayed vs no capability."""
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as FZ
    from tfs import fetch2_rt as FR2
    nd = out / "fetch2_net"
    lay = F2.Layout(449, 395, [(w, 100 + i) for i, w in enumerate(FZ.WORDS)])
    if not (nd / "meta.npy").exists():
        F2.export(nd, lay, 511, FZ.LIVE_ALLOW)
    net = F2.Fetch2Net(nd, lay, 511)

    def drive(url, pipe=None, io=None):
        dec = net.decoder()
        if io is not None:
            dec.ports["copy"] = IO.fetch2_port(net, io)
        q, toks = [0, 7, *lay.f.call(url)], []
        t0 = time.perf_counter()
        while q and len(toks) < 4000:
            t = q.pop(0)
            code, fire, _ = dec.step(t)
            toks.append(t)
            if fire == 1:
                f = net.decode_code(code)
                if f == lay.SEND and pipe is not None:
                    body, term, _ = pipe.send(*FR2.parse_block(lay, dec.tokens))
                    net.page(dec, body[:F2.PMAX] + [term])
                q.insert(0, f)
        return toks, (time.perf_counter() - t0) / len(toks), dec

    srv = FZ.Server()
    page = b"HTTP/1.1 200 OK\r\nContent-Length: 18\r\n\r\noslo is rainy now."
    try:
        srv.queue.append(page)
        pipe = FR2.Pipe(FZ.LIVE_ALLOW, allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)})
        t1, s1, d1 = drive("https://wx.test/w", pipe=pipe)
        srv.queue.append(page)
        log = out / "fetch2_io.jsonl"
        io = IO.IO(IO.NetPipe(FZ.LIVE_ALLOW, loopback={"wx.test:443": srv.port}), log=log)
        t2, s2, d2 = drive("https://wx.test/w", io=io)
        n = len(srv.requests)
        t3, s3, _ = drive("https://wx.test/w", io=IO.IO(replay=log))
        t4, _, _ = drive("https://wx.test/w", io=IO.IO(tools=("fetch2",)))
    finally:
        srv.close()
    return dict(positions=len(t1), tokens_equal=t1 == t2, fetch_done=lay.f.DONE in t2,
                requests_equal=srv.requests[0] == srv.requests[1], ops=len(io.entries), replay_equal=t3 == t2,
                replay_connections=len(srv.requests) - n, inert_fails=lay.f.FAIL in t4,
                virtual_kv_token=len(d1.virtual), virtual_kv_io=len(d2.virtual),
                ms_per_step_token=round(1000 * s1, 2), ms_per_step_io=round(1000 * s2, 2),
                chain=IO.verify(log))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "tfs_io"))
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--merged", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--text", default="20,300", help="file lengths: lo,hi tokens (hi <= 511)")
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fetch2", action="store_true", help="also the network op (local server only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"s{a.tag}").mkdir(exist_ok=True)
    nd = out / "fs_net"
    if not (nd / "meta.npy").exists():
        N.export(nd, V0)
    net = N.Net(nd)
    rng = np.random.default_rng(a.seed)
    tlen = tuple(int(x) for x in a.text.split(","))
    res = {"args": vars(a), "net": net_level(net, out / f"s{a.tag}", a.sessions, rng, a.files, tlen, a.calls)}
    print(json.dumps(res, indent=1), flush=True)
    if a.merged:
        res["merged"] = merged_level(merged_step(out / "merged"), out / f"s{a.tag}", max(1, a.sessions // 2), rng)
        print(json.dumps(res["merged"], indent=1), flush=True)
    if a.fetch2:
        res["fetch2"] = fetch2_level(out)
        print(json.dumps(res["fetch2"], indent=1), flush=True)
    (out / f"measure{a.tag}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
