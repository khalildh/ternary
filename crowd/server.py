"""Crowd-training coordinator: hands out jobs to volunteers over HTTP, checks their results, merges each round.

    uv run python -m crowd.server --workers-per-round 4 --local 16 --rounds 40 [--port 8765] [--verify 0.25]
    build/crowd_worker http://HOST:8765 NAME                    # on each volunteer's machine

Python because tern can't listen on a socket or spawn processes. The model work (init, replay, merge, eval, format
checks) is examples/crowd_tool.tern, compiled once at start (the volunteers run the same crowd_net.tern), so the
server never touches weights: it moves text and compares SHA-256s. docs/crowd_training.md has the design.

Protocol (all bodies text/plain):
  GET  /api/job?worker=NAME     -> "job ID\\nround R\\nckpt /ckpt/R\\nsteps S\\ndseed D\\nuseed U\\nt0 T\\ntotal N\\n",
                                   or "wait MS\\n" (nothing to do yet), or "done 1\\n"
  GET  /ckpt/R                  -> round R's checkpoint (crowd_net.tern's text format; HTTP Range: the torrent's web seed)
  GET  /torrent/R               -> round R's .torrent (web seed: /ckpt/R); the job also names its SHA-256 and magnet
  POST /api/result?worker=NAME&job=ID   body: the trained checkpoint -> "accepted ..." / "rejected ..."
  GET  /api/status              -> JSON; GET / -> the status page
  GET  /train                   -> the page that trains in the browser (crowd/static/train.html, train_worker.js):
                                   examples/crowd_tool.tern compiled to WebAssembly (/web/crowd_tool.{js,wasm},
                                   docs/wasm.md; /web32/: the 32-bit build, for Safari and iPhones), the training
                                   data from /data/{xtr,ytr}.npy

Trust: training is exact, so a job's result is a pure function of (checkpoint, job). A result is verified when the
server replays the job itself and gets the same SHA-256 (always for a worker's first `--probation` results and when
two workers disagree, then with probability `--verify`), or, with `--trust-agreement`, when another worker sent the
same hash; otherwise it is accepted after a format check (the spot-check risk is in the doc). A mismatch rejects the result and gives the worker a
strike; at `--strikes` a worker is banned and its unverified results in the open round are dropped.
"""

import argparse
import hashlib
import html
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from crowd import torrent
from ternary.paths import BUILD, ROOT

TOOL_SRC = ROOT / "examples" / "crowd_tool.tern"


def mix(a, b, c):
    return ((a * 1000003 + b) * 1000033 + c) % 2147483647


class Tool:
    """examples/crowd_tool.tern, compiled (or interpreted with interp=True)."""

    def __init__(self, data, interp=False):
        self.data = str(data)
        if interp:
            self.cmd = [sys.executable, "-m", "tern", str(TOOL_SRC)]
        else:
            from tern.compiler import build
            exe = Path(BUILD) / "crowd_tool"
            exe.parent.mkdir(parents=True, exist_ok=True)
            build(TOOL_SRC.read_text(), str(exe), TOOL_SRC)
            self.cmd = [str(exe)]

    def run(self, *args, timeout=600):
        p = subprocess.run(self.cmd + [str(a) for a in args], capture_output=True, text=True, timeout=timeout,
                           cwd=ROOT)
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip()[-400:])
        return p.stdout.strip()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Coordinator:
    def __init__(self, a):
        self.a = a
        self.dir = Path(a.dir)
        (self.dir / "results").mkdir(parents=True, exist_ok=True)
        self.tool = Tool(a.data, a.interp)
        self.web = None  # the WebAssembly build of crowd_tool for browsers, when the toolchain is here
        self.web32 = None  # and its 32-bit build (Safari, iPhones: no 64-bit WebAssembly memory)
        if a.browser:
            from tern import wasm
            why = wasm.available()
            if why:
                print(f"no browser workers: {why}", flush=True)
            else:
                webdir = self.dir / "web"
                webdir.mkdir(parents=True, exist_ok=True)
                wasm.build(TOOL_SRC.read_text(), webdir / "crowd_tool.js", path=TOOL_SRC, env="web")
                self.web = webdir
                web32 = self.dir / "web32"
                web32.mkdir(parents=True, exist_ok=True)
                try:
                    wasm.build(TOOL_SRC.read_text(), web32 / "crowd_tool.js", path=TOOL_SRC, env="web", bits=32)
                    self.web32 = web32
                except (subprocess.CalledProcessError, OSError) as e:  # (the 64-bit browsers still work)
                    print(f"no 32-bit build for Safari / iPhones: {e}", flush=True)
        self.lock = threading.Lock()
        # the replay draw from the OS's generator: not reproducible from the code and --seed, which stays for the
        # jobs' data and update seeds (mix) and the init
        self.verify_rng = secrets.SystemRandom()
        self.workers = {}          # name -> {jobs, verified, rejected, strikes, banned, seconds, last}
        self.history = []          # {round, test, total, time, contributors}
        self.events = []
        self.round = 0
        self.published = {}        # round -> {sha256, infohash, magnet, bytes}
        self.merging = False
        self.done = False
        self.t_start = time.time()
        for old in (list(self.dir.glob("ckpt_*")) + list((self.dir / "results").glob("*.txt")) +
                    list(self.dir.glob("sums_*.txt"))):
            old.unlink()
        self.tool.run("init", a.layers, a.hidden, a.batch, a.frac, a.seed, self.ckpt(0))
        self.publish(0)
        self.evaluate(0, [])
        self.new_round()

    # ------------------------------------------------------------------ rounds

    def ckpt(self, r):
        return self.dir / f"ckpt_{r}.txt"

    def publish(self, r):
        """Round r's checkpoint as a torrent, with the coordinator as its web seed."""
        data = self.ckpt(r).read_bytes()
        name = f"crowd_ckpt_{r}.txt"
        base = self.a.public_url.rstrip("/")
        trackers = [t for t in self.a.trackers.split(",") if t]
        meta, ih = torrent.make(data, name, f"{base}/ckpt/{r}", trackers)
        (self.dir / f"ckpt_{r}.torrent").write_bytes(meta)
        self.published[r] = dict(round=r, sha256=hashlib.sha256(data).hexdigest(), infohash=ih, bytes=len(data),
                                 magnet=torrent.magnet(ih, name, f"{base}/ckpt/{r}", f"{base}/torrent/{r}", trackers),
                                 torrent=f"/torrent/{r}")

    def log(self, msg):
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")
        del self.events[:-200]
        print(msg, flush=True)

    def evaluate(self, r, contributors):
        out = self.tool.run("eval", self.ckpt(r), self.a.data).split()
        self.history.append(dict(round=r, test=int(out[1]), total=int(out[2]), time=round(time.time() - self.t_start, 1),
                                 contributors=contributors))
        self.log(f"round {r}: test {int(out[1]) / int(out[2]):.2%}")

    def new_round(self):
        r, a = self.round, self.a
        self.base_sha = sha(self.ckpt(r).read_text())
        self.jobs = []
        for k in range(a.workers_per_round):
            jid = f"{r}-{k}"
            self.jobs.append(dict(id=jid, k=k, steps=a.local, dseed=mix(a.seed, r, 2 * k + 2),
                                  useed=mix(a.seed, r, 2 * k + 3), t0=r * a.local, total=a.rounds * a.local,
                                  assigned={}, results={}, accepted=None, accepted_by=None, verified=False))
        self.round_start = time.time()

    def job_text(self, j):
        p = self.published[self.round]
        return (f"job {j['id']}\nround {self.round}\nckpt /ckpt/{self.round}\nsteps {j['steps']}\n"
                f"dseed {j['dseed']}\nuseed {j['useed']}\nt0 {j['t0']}\ntotal {j['total']}\n"
                f"sha256 {p['sha256']}\ntorrent {p['torrent']}\ninfohash {p['infohash']}\n")

    def worker(self, name):
        return self.workers.setdefault(name, dict(jobs=0, verified=0, rejected=0, strikes=0, banned=False,
                                                  seconds=0.0, last=0.0))

    def next_job(self, name):
        with self.lock:
            w = self.worker(name)
            w["last"] = time.time()
            if w["banned"]:
                return "done 1\n"
            if self.done:
                return "done 1\n"
            if self.merging:
                return "wait 1000\n"
            now = time.time()
            open_jobs = [j for j in self.jobs if j["accepted"] is None and name not in j["results"]]
            # free first (no live assignment), then duplicates of the oldest live assignment (stragglers,
            # and a second opinion for verification)
            free = [j for j in open_jobs if not any(now - t < self.a.job_timeout for t in j["assigned"].values())]
            pick = free[0] if free else None
            if pick is None and open_jobs and self.a.duplicate:
                pick = min(open_jobs, key=lambda j: min(j["assigned"].values(), default=now))
            if pick is None:
                return "wait 1000\n"
            pick["assigned"][name] = now
            return self.job_text(pick)

    def submit(self, name, jid, body):
        with self.lock:
            w = self.worker(name)
            if w["banned"]:
                return "rejected: banned"
            j = next((j for j in self.jobs if j["id"] == jid), None)
            if j is None or self.merging:
                return "rejected: stale job (the round has moved on)"
            if name not in j["assigned"]:
                return "rejected: not assigned to you"
            if name in j["results"]:
                return "rejected: already submitted"
            t_assigned = j["assigned"][name]
            path = self.dir / "results" / f"{jid}_{len(j['results'])}.txt"
            path.write_text(body)
            h = sha(body)
            j["results"][name] = (h, path)
            others = [(n, hh) for n, (hh, _) in j["results"].items() if n != name]
            probation = w["jobs"] < self.a.probation
            replay = probation or self.verify_rng.random() < self.a.verify or any(hh != h for _, hh in others)
        # checks outside the lock (they run tern)
        reason = None
        try:
            self.tool.run("check", self.ckpt(self.round), path)
        except RuntimeError as e:
            reason = f"malformed: {e}"
        verified = False
        if reason is None and replay:
            jf = self.dir / "results" / f"{jid}_job.txt"
            jf.write_text(self.job_text(j))
            ref = self.dir / "results" / f"{jid}_ref.txt"
            if not ref.exists():
                self.tool.run("replay", self.ckpt(self.round), jf, self.a.data, ref)
            if sha(ref.read_text()) != h:
                reason = "replay mismatch"
            else:
                verified = True
        if reason is None and self.a.trust_agreement and any(hh == h for _, hh in others):
            verified = True   # two identities agreeing: off by default (one person can run both, see the doc)
        with self.lock:
            if reason is not None:
                del j["results"][name]
                w["rejected"] += 1
                w["strikes"] += 1
                self.log(f"{name}: job {jid} rejected ({reason})")
                if w["strikes"] >= self.a.strikes:
                    w["banned"] = True
                    self.log(f"{name}: banned")
                    for jj in self.jobs:   # drop its unverified accepted results in this round
                        if jj["accepted_by"] == name and not jj["verified"]:
                            jj["accepted"] = jj["accepted_by"] = None
                return f"rejected: {reason}"
            if verified:   # anyone who sent this job a different result sent a wrong one
                for n2, (h2, _) in list(j["results"].items()):
                    if h2 != h:
                        del j["results"][n2]
                        w2 = self.worker(n2)
                        w2["rejected"] += 1
                        w2["strikes"] += 1
                        self.log(f"{n2}: job {jid} rejected (differs from a verified result)")
                        if w2["strikes"] >= self.a.strikes:
                            w2["banned"] = True
                            self.log(f"{n2}: banned")
            w["jobs"] += 1
            w["seconds"] += time.time() - t_assigned
            if verified:
                w["verified"] += 1
            if j["accepted"] is None or (verified and not j["verified"]):
                j["accepted"], j["accepted_by"], j["verified"] = path, name, verified
            self.log(f"{name}: job {jid} accepted{' (verified)' if verified else ''}")
            ready = all(jj["accepted"] is not None for jj in self.jobs)
            timed_out = (time.time() - self.round_start > self.a.round_timeout and
                         sum(jj["accepted"] is not None for jj in self.jobs) >= max(1, len(self.jobs) // 2))
            if (ready or timed_out) and not self.merging:
                self.merging = True
                threading.Thread(target=self.merge, daemon=True).start()
            return "accepted" + (" (verified)" if verified else "")

    def merge(self):
        r = self.round
        acc = [j for j in self.jobs if j["accepted"] is not None]
        paths = [j["accepted"] for j in acc]
        try:
            G = self.a.group_size
            if G <= 0 or G >= len(paths):
                self.tool.run("merge", self.a.merge, self.a.outer, self.ckpt(r), self.ckpt(r + 1), *paths)
            else:   # as sub-coordinators would: each group's sums, added, then one finish (the same bytes)
                groups = [paths[i:i + G] for i in range(0, len(paths), G)]
                parts = [self.dir / f"sums_{r}_{g}.txt" for g in range(len(groups))]
                threads = [threading.Thread(target=self.tool.run, args=("sums", out, *grp))
                           for out, grp in zip(parts, groups)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                total = self.dir / f"sums_{r}.txt"
                self.tool.run("addsums", total, *parts)
                self.tool.run("finish", self.a.merge, self.a.outer, self.ckpt(r), self.ckpt(r + 1), total)
                self.log(f"round {r}: merged in {len(groups)} groups")
            self.publish(r + 1)
            with self.lock:
                self.round = r + 1
            self.evaluate(r + 1, sorted({j["accepted_by"] for j in acc}))
        except Exception as e:   # keep serving; the round is retried
            self.log(f"merge of round {r} failed: {e}")
            with self.lock:
                self.merging = False
            return
        with self.lock:
            if self.round >= self.a.rounds:
                self.done = True
                self.log("training finished")
            else:
                self.new_round()
            self.merging = False

    def status(self):
        with self.lock:
            return dict(
                round=self.round, rounds=self.a.rounds, done=self.done, merging=self.merging,
                settings=dict(workers_per_round=self.a.workers_per_round, local=self.a.local, frac=self.a.frac,
                              layers=self.a.layers, hidden=self.a.hidden, merge=self.a.merge, verify=self.a.verify),
                jobs=[dict(id=j["id"], assigned=sorted(j["assigned"]), results=len(j["results"]),
                           accepted_by=j["accepted_by"], verified=j["verified"]) for j in self.jobs],
                workers={n: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in w.items()}
                         for n, w in self.workers.items()},
                history=self.history, events=self.events[-30:],
                checkpoints=[self.published[r] for r in sorted(self.published)[-5:]][::-1],
            )


STATIC = Path(__file__).parent / "static"
ISOLATED = {"/train", "/static/train_worker.js"}  # (and /web/*, /web32/*): cross-origin isolated, for WebAssembly threads


def make_handler(co):
    page = (STATIC / "index.html").read_text()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def isolate(self):
            """The training page and what it loads are cross-origin isolated: WebAssembly threads need
            SharedArrayBuffer (docs/wasm.md)."""
            if urlparse(self.path).path in ISOLATED or self.path.startswith(("/web/", "/web32/")):
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")

        def send(self, code, body, ctype="text/plain; charset=utf-8", head=False):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.isolate()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            if not head:
                self.wfile.write(b)

        def send_file(self, data, ctype, head=False):
            """data with HTTP Range support (single ranges): web seeds fetch pieces by range."""
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and "," not in rng:
                a, _, b = rng[6:].partition("-")
                try:
                    if a == "":
                        lo, hi = max(0, len(data) - int(b)), len(data) - 1
                    else:
                        lo, hi = int(a), (int(b) if b else len(data) - 1)
                    hi = min(hi, len(data) - 1)
                    if lo > hi:
                        raise ValueError
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    return
                part = data[lo:hi + 1]
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                self.send_header("Content-Length", str(len(part)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length")
                self.end_headers()
                if not head:
                    self.wfile.write(part)
                return
            self.send_response(200)
            self.isolate()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if not head:
                self.wfile.write(data)

        def do_OPTIONS(self):   # CORS preflight (a Range header makes a browser ask)
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Range")
            self.send_header("Access-Control-Max-Age", "86400")
            self.end_headers()

        def do_HEAD(self):
            self.do_GET(head=True)

        def name(self, q):
            n = q.get("worker", [""])[0]
            ok = 0 < len(n) <= 40 and all(c.isalnum() or c in "-_." for c in n)
            return n if ok else None

        def do_GET(self, head=False):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self.send(200, page, "text/html; charset=utf-8")
            if u.path == "/train":
                if co.web is None:
                    return self.send(404, "browser workers are off (no WebAssembly toolchain, or --no-browser)\n")
                return self.send(200, (STATIC / "train.html").read_text(), "text/html; charset=utf-8")
            if u.path == "/static/train_worker.js":
                return self.send(200, (STATIC / "train_worker.js").read_text(), "text/javascript; charset=utf-8")
            web = {"/web/": co.web, "/web32/": co.web32}.get(u.path[:u.path.rfind("/") + 1])
            if web is not None and u.path.split("/")[-1] in ("crowd_tool.js", "crowd_tool.wasm"):
                f = web / u.path.split("/")[-1]
                ctype = "application/wasm" if f.suffix == ".wasm" else "text/javascript; charset=utf-8"
                return self.send_file(f.read_bytes(), ctype, head)
            if u.path in ("/data/xtr.npy", "/data/ytr.npy"):
                return self.send_file((Path(co.a.data) / u.path.split("/")[-1]).read_bytes(), "application/octet-stream",
                                      head)
            if u.path == "/api/status":
                return self.send(200, json.dumps(co.status()), "application/json")
            if u.path == "/api/job":
                n = self.name(q)
                if n is None:
                    return self.send(400, "worker: 1-40 letters, digits, - _ .\n")
                return self.send(200, co.next_job(n))
            for prefix, path, ctype in (("/ckpt/", co.ckpt, "text/plain; charset=utf-8"),
                                        ("/torrent/", lambda r: co.dir / f"ckpt_{r}.torrent", "application/x-bittorrent")):
                if u.path.startswith(prefix):
                    try:
                        p = path(int(u.path[len(prefix):]))
                    except ValueError:
                        return self.send(404, "no such round\n")
                    if not p.exists():
                        return self.send(404, "no such round\n")
                    return self.send_file(p.read_bytes(), ctype, head)
            return self.send(404, "not found\n")

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path != "/api/result":
                return self.send(404, "not found\n")
            n = self.name(q)
            if n is None:
                return self.send(400, "worker: 1-40 letters, digits, - _ .\n")
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > co.a.max_upload:
                return self.send(413, "rejected: size\n")
            body = self.rfile.read(size).decode("utf-8", "replace")
            return self.send(200, co.submit(n, q.get("job", [""])[0], body) + "\n")

    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--dir", default=str(Path(ROOT) / "runs" / "crowd_server"))
    ap.add_argument("--data", default="data/evo_full")
    ap.add_argument("--workers-per-round", type=int, default=4, help="jobs per round (K)")
    ap.add_argument("--local", type=int, default=16, help="local steps per job")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--frac", type=int, default=5, choices=[0, 5])
    ap.add_argument("--merge", default="lam", choices=["lam", "trit"])
    ap.add_argument("--outer", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--verify", type=float, default=0.25, help="probability of replaying an accepted result (drawn by "
                    "secrets.SystemRandom: not reproducible from --seed)")
    ap.add_argument("--probation", type=int, default=2, help="a new worker's first results are always replayed")
    ap.add_argument("--strikes", type=int, default=1)
    ap.add_argument("--trust-agreement", action="store_true",
                    help="count two workers' matching hashes as verified (Sybil-prone: only for known workers)")
    ap.add_argument("--duplicate", type=int, default=1, help="1: hand a running job to idle workers too")
    ap.add_argument("--job-timeout", type=float, default=120)
    ap.add_argument("--round-timeout", type=float, default=600)
    ap.add_argument("--max-upload", type=int, default=64 << 20)
    ap.add_argument("--public-url", default="", help="the URL volunteers reach this server at (web seeds, magnets)")
    ap.add_argument("--tls-cert", default="", help="serve HTTPS with this certificate chain (PEM): a browser trains (threads, "
                                                    "WebGPU) only on HTTPS or localhost")
    ap.add_argument("--tls-key", default="", help="the certificate's private key (PEM)")
    ap.add_argument("--trackers", default="wss://tracker.openwebtorrent.com,wss://tracker.webtorrent.dev,"
                    "udp://tracker.opentrackr.org:1337/announce",
                    help="comma-separated trackers in each torrent (wss:// for browsers); '' for none")
    ap.add_argument("--group-size", type=int, default=0,
                    help="merge by groups of this many results (sums per group, added, then finished), "
                         "as sub-coordinators would; 0: one merge")
    ap.add_argument("--interp", action="store_true", help="run crowd_tool in the interpreter (no compiler)")
    ap.add_argument("--no-browser", dest="browser", action="store_false",
                    help="don't build the WebAssembly worker for browsers (/train)")
    a = ap.parse_args(argv)
    if not a.public_url:
        a.public_url = f"{'https' if a.tls_cert else 'http'}://{a.host}:{a.port}"
    return a


def main(argv=None):
    a = parse_args(argv)
    co = Coordinator(a)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(co))
    if a.tls_cert:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(a.tls_cert, a.tls_key or None)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print(f"crowd coordinator on {a.public_url}/  (round {co.round} of {a.rounds}; volunteers: {a.public_url}/train)",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
