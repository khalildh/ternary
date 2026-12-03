"""The crowd coordinator for the integer hybrid LLM (docs/crowd_training.md "Training the LLM"): volunteers continue
training a checkpoint, full weights (the default) or LoRA adapters, and the coordinator verifies their results by
exact native replay, merges each round and logs its validation loss.

    uv run python -m crowd.llm --base runs/next6-l8/step_03973 --data data/next-pile2c --port 8770 \\
        [--mode full|lora] [--workers-per-round 4] [--steps 16] [--seq 256] [--rounds 10] [--verify 0.25]
    node crowd/llm_node_worker.js http://HOST:8770 NAME TRAINER.js     # a volunteer without a browser
    # or open http://HOST:8770/train-llm (the browser build, when built: --web DIR)

Python because tern can't listen on a socket or spawn processes; the model work is tern (crowd/llm_jobs.py: the
trainer examples/hybrid_int_train.tern and examples/crowd_llm_tool.tern).

Protocol (all bodies are bundles, crowd/llm_jobs.py bundle(): `NAME SIZE\\n` + bytes per file, in name order):
  GET  /api/llm/job?worker=NAME    -> text: `job ID / round R / mode M / state R / state_sha HEX / data /llm/data/ID /
                                      data_sha HEX / steps S / seq T / args ARGS` (+ `base_sha HEX` in lora mode,
                                      `state_url URL` with --state-base-url: the state's files there, else here;
                                      with --overlap the `state` may be the round before `round`),
                                      or `wait MS`, or `done 1`. ARGS: the trainer's command line with {run} {state}
                                      {data} {base} for the worker's directories (the coordinator replays the same)
  GET  /llm/state/R[?from=Q]       -> round R's state (full: the whole checkpoint; lora: the adapters), gzip'd: the
                                      bundle, or with from=Q a delta bundle from round Q's (llm_jobs delta_bundle)
  GET  /llm/base                   -> (lora) the base's files a job reads, gzip'd bundle (once per volunteer)
  GET  /llm/data/ID                -> the job's data dir (its windows, starts.npy, a small valid.bin)
  POST /api/llm/result?worker=NAME&job=ID   body: gzip(delta bundle of the trained state from round R's) ->
                                      "accepted [(verified)]" / "rejected: ..."
  GET  /api/llm/status             -> JSON; GET /llm -> the status page, GET /train-llm -> the browser worker's page

The result's identity is the SHA-256 of its full bundle (reconstructed from the delta). Replay: the coordinator runs
the job natively and compares hashes (a worker's first --probation results, a share --verify of the rest, any two
results of one job that differ, each round's first result). A mismatch is a strike; at --strikes the worker is banned,
its unverified results in the open round are dropped, and (--rollback) the kept rounds merged from them are rebuilt
without them. Per-address limits (--rate-jobs, --rate-uploads, --new-names) and a new-name hook (--name-check; the job
request's token=) price a name; --clip caps each result's change. The state is in DIR/coord.json, written after every
change: a restart on the same --dir resumes the round (docs/crowd_training.md "Containing cheaters", "Restarts").
"""

import argparse
import gzip
import json
import os
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from crowd import llm_jobs as J
from ternary.paths import ROOT

STATIC = Path(__file__).parent / "static"


# ------------------------------------------------------------------ delta bundles

def _npy_split(b):
    """(header, body, dtype) of an .npy file's bytes."""
    if not b.startswith(b"\x93NUMPY"):
        return None
    major = b[6]
    hl = int.from_bytes(b[8:10], "little") if major == 1 else int.from_bytes(b[8:12], "little")
    start = (10 if major == 1 else 12) + hl
    header = b[:start]
    descr = header.decode("latin1").split("'descr':")[1].split(",")[0].strip().strip("'\"")
    return header, b[start:], np.dtype(descr)


def delta_bundle(new_dir, old_dir, names):
    """The files of new_dir as a delta from old_dir's: per file `NAME SIZE KIND\\n` + payload, KIND `same` (no payload),
    `raw` (the file), or `dN` (an .npy whose header is old's: the body as new - old, wrapping in its integer type).
    apply_delta() gives back new_dir's bundle, byte for byte."""
    parts = []
    for n in sorted(names):
        nb = (Path(new_dir) / n).read_bytes()
        op = Path(old_dir) / n
        ob = op.read_bytes() if op.exists() else None
        if ob == nb:
            parts.append(f"{n} 0 same\n".encode())
            continue
        a, b = (_npy_split(nb), _npy_split(ob)) if ob is not None else (None, None)
        if a and b and a[0] == b[0] and a[2].kind in "iu" and len(a[1]) == len(b[1]):
            d = (np.frombuffer(a[1], a[2]).astype(np.int64) - np.frombuffer(b[1], a[2]).astype(np.int64)).astype(a[2])
            body = d.tobytes()
            parts += [f"{n} {len(body)} d{a[2].itemsize * 8}\n".encode(), body]
        else:
            parts += [f"{n} {len(nb)} raw\n".encode(), nb]
    return b"".join(parts)


def apply_delta(data, old_dir, out_dir, metadata=None):
    """Write the files of a delta bundle (over old_dir) into out_dir; returns (their names, the bundle's manifest or
    None). A worker's upload starts with `MANIFEST SIZE manifest\n` + the whole result's manifest (llm_jobs.manifest),
    which may name files the upload leaves out (the job's `skip`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    i, names, man = 0, [], None
    while i < len(data):
        j = data.index(b"\n", i)
        name, size, kind = data[i:j].decode().split(" ")
        size = int(size)
        body = data[j + 1:j + 1 + size]
        if len(body) != size:
            raise ValueError("a truncated bundle")
        i = j + 1 + size
        if kind == "manifest" and name == "MANIFEST" and man is None and not names:
            man = body.decode()
            continue
        if metadata is not None and kind == "agent-provenance" and name == "PROVENANCE" and man is not None and not names:
            if "agent_provenance" in metadata:
                raise ValueError("duplicate agent provenance")
            metadata["agent_provenance"] = json.loads(body)
            continue
        if "/" in name or name.startswith(".") or not name:
            raise ValueError(f"bad file name {name!r}")
        if kind == "same":
            J.link_or_copy(Path(old_dir) / name, out_dir / name)
        elif kind == "raw":
            J.write_new(out_dir / name, body)
        elif kind[0] == "d":
            ob = (Path(old_dir) / name).read_bytes()
            h, ob_body, dt = _npy_split(ob)
            if dt.itemsize * 8 != int(kind[1:]) or len(body) != len(ob_body):
                raise ValueError(f"{name}: a delta of another type or size")
            v = (np.frombuffer(ob_body, dt).astype(np.int64) + np.frombuffer(body, dt).astype(np.int64)).astype(dt)
            J.write_new(out_dir / name, h + v.tobytes())
        else:
            raise ValueError(f"{name}: unknown kind {kind}")
        names.append(name)
    return names, man


# ------------------------------------------------------------------ the coordinator

class RateLimit:
    """Per-address token buckets: at most `n` events per `per` seconds per key (0: no limit)."""

    def __init__(self, n, per):
        self.n, self.per, self.b = n, per, {}

    def take(self, key, now=None):
        if self.n <= 0:
            return True
        now = time.time() if now is None else now
        tokens, t = self.b.get(key, (self.n, now))
        tokens = min(self.n, tokens + (now - t) * self.n / self.per)
        if tokens < 1:
            self.b[key] = (tokens, now)
            return False
        self.b[key] = (tokens - 1, now)
        if len(self.b) > 100000:            # (forget the oldest keys: a bounded table)
            for k in sorted(self.b, key=lambda k: self.b[k][1])[:50000]:
                del self.b[k]
        return True


def load_hook(spec):
    """--name-check MODULE:FUNC: the callable a new name's first job request goes through (crowd/name_check.py)."""
    import importlib
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn or "check")


STATE_FILE = "coord.json"
# the settings a run's state depends on: a restart with other values starts over only with --fresh
RUN_KEYS = ["base", "data", "mode", "lora", "lora_sites", "lr_lora", "opts", "workers_per_round", "steps", "seq",
            "seed", "momentum", "outer", "outer_lr", "outer_momentum", "clip", "overlap"]


class LLMCoordinator:
    def __init__(self, a):
        self.a = a
        self.dir = Path(a.dir)
        if self.dir.exists() and a.fresh:
            shutil.rmtree(self.dir)
        (self.dir / "results").mkdir(parents=True, exist_ok=True)
        exe = J.build_native() if not a.trainer else {"hybrid_int_train": Path(a.trainer), "crowd_llm_tool": Path(a.tool)}
        self.trainer, self.tool = exe["hybrid_int_train"], exe["crowd_llm_tool"]
        self.lock = threading.RLock()
        self.replay_lock = threading.Lock()
        # the replay draw: from the OS's generator, so which uploads get checked can't be computed from the code and
        # --seed (a cheater who could would cheat only on the unchecked ones). --seed stays for what must be
        # reproducible: the jobs' windows and trainer seeds (llm_jobs.mix), the LoRA init
        self.verify_rng = secrets.SystemRandom()
        # abuse limits per address: job requests, uploads, new names; the new-name hook (default: allow all)
        self.limits = dict(job=RateLimit(a.rate_jobs, 60), upload=RateLimit(a.rate_uploads, 3600),
                           name=RateLimit(a.new_names, 3600))
        self.name_check = load_hook(a.name_check)
        self.skip = [".m.npy"] if a.momentum == "zero" else []   # (what a result's upload leaves out)
        self.merging, self.rolling, self.base = False, False, self.dir / "base"
        if (self.dir / STATE_FILE).exists():
            self.load()
        else:
            self.start()

    # ---------------------------------------------------------------- starting, saving, resuming

    def start(self):
        a = self.a
        self.workers, self.history, self.events, self.replays = {}, [], [], []
        # bytes served and received (the status page's traffic): state downloads whole / as deltas, uploads, job data
        self.traffic = dict(state_full=0, state_full_n=0, state_delta=0, state_delta_n=0, upload=0, upload_n=0,
                            data=0, data_n=0, base=0, base_n=0)
        self.round, self.done, self.gen, self.uploads = 0, False, 0, 0
        self.rule_ref = {}       # round -> a verified result of it (every result's rule step counts are its)
        self.ahead = []          # (--overlap) the next round's jobs, handed out early: they train from this round's state
        self.merged = {}         # round r -> the results its state was merged from: [{job, name, verified, path}]
        self.t_start = time.time()
        # the checkpoint, self-contained, as copies (nothing here can write into the original); round 0's state links
        # to these copies
        J.complete_state(a.base, self.base, copy=True)
        if a.mode == "full":
            self.names = J.state_files(a.base)                          # what a result holds: the step dir's files
            if a.momentum == "zero":    # (no momentum in any round: the base merged alone, its momentum zeroed)
                J.merge(self.tool, self.state(0), self.names, self.base, [self.base], momentum="zero")
                for p in self.base.iterdir():
                    if p.is_file() and not (self.state(0) / p.name).exists():
                        J.link_or_copy(p, self.state(0) / p.name)
            else:
                J.complete_state(self.base, self.state(0))
        else:
            J.run([self.trainer, "lora_init", self.base, self.state(0), f"lora={a.lora}", f"lora_sites={a.lora_sites}",
                   f"seed={a.seed}"])
            self.names = sorted(p.name for p in self.state(0).iterdir())
        self.lora_base()
        self.state_names = sorted(p.name for p in self.state(0).iterdir() if p.is_file())   # (what a worker downloads)
        self.published = {}
        self.publish(0)
        self.evaluate(0, [])
        with self.lock:
            self.new_round()
            self.save()

    def lora_base(self):
        if self.a.mode == "lora":
            self.base_names = [n for n in sorted(p.name for p in self.base.iterdir()) if self.base_file(n)]
            self.base_gz = gzip.compress(J.bundle(self.base, self.base_names), 1)
            self.base_sha = J.sha256_bytes(J.bundle(self.base, self.base_names))

    def settings(self):
        return {k: str(getattr(self.a, k)) for k in RUN_KEYS}

    def save(self):
        """The coordinator's state (rounds, jobs, assignments, results by manifest hash, workers and bans, history,
        traffic) written atomically to DIR/coord.json: a restart resumes from it (load). Called with the lock held,
        after every change."""
        enc = lambda js: [{**j, "accepted": str(j["accepted"]) if j["accepted"] else None,  # noqa: E731
                           "results": {n: [h, str(p)] for n, (h, p) in j["results"].items()}} for j in js]
        jobs, ahead = enc(self.jobs), enc(self.ahead)
        d = dict(version=1, settings=self.settings(), round=self.round, done=self.done, gen=self.gen,
                 uploads=self.uploads, rule_ref={str(k): v for k, v in self.rule_ref.items()}, names=self.names,
                 state_names=self.state_names, jobs=jobs, ahead=ahead,
                 workers=self.workers, history=self.history, published={str(k): v for k, v in self.published.items()},
                 merged={str(k): v for k, v in self.merged.items()}, traffic=self.traffic, replays=self.replays[-200:],
                 events=self.events[-200:], elapsed=time.time() - self.t_start, round_start=self.round_start)
        tmp = self.dir / f".{STATE_FILE}.tmp"
        with open(tmp, "w") as f:
            json.dump(d, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.dir / STATE_FILE)

    def load(self):
        """Resume from DIR/coord.json: the current round's state checked against its published manifest hash, every
        recorded result against its own; a round whose jobs were all in (a merge cut short) is merged again (the merge
        is exact: the same state)."""
        d = json.loads((self.dir / STATE_FILE).read_text())
        if d["settings"] != self.settings():
            diff = {k: (d["settings"].get(k), v) for k, v in self.settings().items() if d["settings"].get(k) != v}
            raise SystemExit(f"{self.dir}: a run with other settings {diff}: start over with --fresh, or another --dir")
        self.round, self.done, self.gen, self.uploads = d["round"], d["done"], d["gen"], d["uploads"]
        self.rule_ref = {int(k): v for k, v in d["rule_ref"].items() if Path(v).exists()}
        self.names, self.state_names = d["names"], d["state_names"]
        self.workers, self.history, self.traffic = d["workers"], d["history"], d["traffic"]
        self.published = {int(k): v for k, v in d["published"].items()}
        self.merged = {int(k): v for k, v in d["merged"].items()}
        self.replays, self.events = d["replays"], d["events"]
        self.t_start, self.round_start = time.time() - d["elapsed"], d["round_start"]
        self.lora_base()
        st = self.state(self.round)
        if not st.exists() or J.manifest_sha(st, self.state_names) != self.published[self.round]["sha256"]:
            raise SystemExit(f"{st}: missing or not the state published for round {self.round}: start over with --fresh")
        def dec(js):
            out = []
            for j in js:
                j["results"] = {n: (h, Path(p)) for n, (h, p) in j["results"].items()}
                for n, (h, p) in list(j["results"].items()):        # (a result must still be there, with its hash)
                    if not p.exists() or J.manifest_sha(p, self.names) != h:
                        del j["results"][n]
                if j["accepted"] and j["accepted_by"] not in j["results"]:
                    j["accepted"] = j["accepted_by"] = None
                    j["verified"] = False
                elif j["accepted"]:
                    j["accepted"] = Path(j["accepted"])
                out.append(j)
            return out
        self.jobs, self.ahead = dec(d["jobs"]), dec(d["ahead"])
        self.log(f"resumed round {self.round} from {self.dir / STATE_FILE}: "
                 f"{sum(j['accepted'] is not None for j in self.jobs)} of {len(self.jobs)} jobs in")
        with self.lock:
            self.save()
            if not self.done and self.jobs and all(j["accepted"] is not None for j in self.jobs):
                self.merging = True
                threading.Thread(target=self.merge, daemon=True).start()

    # ---------------------------------------------------------------- rounds

    def base_file(self, n):
        """(lora) the base's files a job reads: no momentum or rule state (from= without from_opt: fresh, frozen)."""
        return not n.endswith((".m.npy", ".r2hi.npy", ".r2lo.npy", ".ct.npy", ".tacc.npy", ".tst.npy", ".tr2hi.npy",
                               ".tr2lo.npy", ".tset.txt")) and n != "log.txt" and n != "tokenizer.json"

    def state(self, r):
        return self.dir / f"round_{r}"

    def log(self, msg):
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")
        del self.events[:-200]
        print(msg, flush=True)

    def publish(self, r):
        """Round r's state as a gzip'd bundle (and as a delta from round r - 1's), and its SHA-256 (its manifest's)."""
        b = J.bundle(self.state(r), self.state_names)
        d = dict(sha256=J.manifest_sha(self.state(r), self.state_names), bytes=len(b))
        J.write_new(self.dir / f"round_{r}.bundle.gz", gzip.compress(b, 1))
        d["gz_bytes"] = (self.dir / f"round_{r}.bundle.gz").stat().st_size
        if r > 0:
            db = delta_bundle(self.state(r), self.state(r - 1), self.state_names)
            J.write_new(self.dir / f"round_{r}.from_{r - 1}.gz", gzip.compress(db, 1))
            d["delta_gz_bytes"] = (self.dir / f"round_{r}.from_{r - 1}.gz").stat().st_size
        self.published[r] = d
        if self.a.publish_hook:     # (copy the files to a static host / CDN before the round's jobs go out)
            files = [str(self.dir / f"round_{r}.bundle.gz")] + ([str(self.dir / f"round_{r}.from_{r - 1}.gz")] if r else [])
            cmd = [x for c in shlex.split(self.a.publish_hook) for x in (files if c == "{files}" else [c.replace(
                "{dir}", str(self.dir)).replace("{round}", str(r))])]
            subprocess.run(cmd, check=True, timeout=3600)
        for old in range(0, r - self.a.keep + 1):        # keep the last --keep rounds' states (replays, deltas)
            if old > 0 and self.state(old).exists():
                shutil.rmtree(self.state(old))
                for f in self.dir.glob(f"round_{old}.*"):
                    f.unlink()
            if (self.dir / "outer" / f"round_{old}").exists():
                shutil.rmtree(self.dir / "outer" / f"round_{old}")
            # (the results round old + 1 was merged from: only a rollback reads them, and it needs round old's state)
            for e in self.merged.get(old + 1, []) if old > 0 else []:
                if Path(e["path"]).exists():
                    shutil.rmtree(e["path"])

    def evaluate(self, r, contributors, note=None):
        a = self.a
        if a.mode == "full":
            v = J.evaluate(self.trainer, self.state(r), a.data, a.eval_tokens, a.seq, threads=a.threads,
                           device=a.eval_device)
        else:
            v = J.evaluate(self.trainer, self.base, a.data, a.eval_tokens, a.seq, lora_from=self.state(r),
                           threads=a.threads, device=a.eval_device)
        h = dict(round=r, val=v, time=round(time.time() - self.t_start, 1), contributors=contributors,
                 sha256=self.published[r]["sha256"])
        if note:
            h["note"] = note
        with self.lock:
            self.history = [x for x in self.history if x["round"] != r] + [h]
            J.write_new(self.dir / "val.txt", "".join(f"{x['round']} {x['val']} {x['sha256']}\n"
                                                      for x in self.history).encode())
        self.log(f"round {r}: val {v:.6f}" + (f" ({note})" if note else ""))

    def job_args(self):
        """The job's trainer command line with placeholders (the worker's and the replay's)."""
        a = self.a
        if a.mode == "full":
            args = J.job_args("{state}", "{data}", a.steps, a.seq, "{seed}", a.opts)
        else:
            args = J.job_args("{base}", "{data}", a.steps, a.seq, "{seed}", a.opts, lora_from="{state}") + \
                [f"lr_lora={a.lr_lora}"]
        return ["train", "{run}"] + args

    def new_round(self):
        """The round's jobs, from its own state (lock held)."""
        self.jobs = self.make_jobs(self.round, self.round)
        self.round_start = time.time()

    def make_jobs(self, r, base):
        """Round r's jobs, training from round base's state (r, or with --overlap r - 1: handed out a round early).
        After a rollback (gen > 0) the jobs' ids carry the generation, so an upload for a job of the discarded rounds
        can't pass for one of the new jobs; their windows and seeds are the same."""
        a, jobs = self.a, []
        for k in range(a.workers_per_round):
            jid = f"{r}-{k}" + (f"g{self.gen}" if self.gen else "")
            jd = self.dir / "jobs" / jid
            jd.parent.mkdir(parents=True, exist_ok=True)
            J.run([self.tool, "jobdata", f"{a.data}/train.bin", jd, a.steps, a.seq, J.mix(a.seed, r, k),
                   f"{a.data}/valid.bin", a.seq])
            names = [p.name for p in jd.iterdir() if p.is_file()]
            data = J.bundle(jd, names)
            (self.dir / "jobs" / f"{jid}.bundle").write_bytes(data)
            jobs.append(dict(id=jid, k=k, round=r, base=base, seed=J.mix(a.seed + 7, r, k), data_sha=J.sha256_bytes(data),
                             assigned={}, results={}, accepted=None, accepted_by=None, verified=False))
        return jobs

    def all_jobs(self):
        return self.jobs + self.ahead

    def job_text(self, j):
        r, b, a = j["round"], j["base"], self.a
        args = " ".join(x.replace("{seed}", str(j["seed"])) for x in self.job_args())
        t = (f"job {j['id']}\nround {r}\nmode {a.mode}\nstate {b}\nstate_sha {self.published[b]['sha256']}\n"
             f"data /llm/data/{j['id']}\ndata_sha {j['data_sha']}\nsteps {a.steps}\nseq {a.seq}\n")
        if a.mode == "lora":
            t += f"base_sha {self.base_sha}\n"
        if self.skip:            # (files the upload leaves out: the manifest still names them)
            t += f"skip {' '.join(self.skip)}\n"
        if a.state_base_url:     # (the state's files on a static host: round_R.bundle.gz, round_R.from_Q.gz)
            t += f"state_url {a.state_base_url.rstrip('/')}\n"
        return t + f"args {args}\n"

    def worker(self, name):
        return self.workers.setdefault(name, dict(jobs=0, verified=0, rejected=0, strikes=0, banned=False,
                                                  seconds=0.0, last=0.0, device="", adapter="", job_s=0.0, tok_s=0,
                                                  up_bytes=0))

    def allow(self, kind, addr):
        """A job request / an upload from address addr within --rate-jobs / --rate-uploads."""
        with self.lock:
            return self.limits[kind].take(addr)

    def next_job(self, name, device="", adapter="", addr="", token=""):
        with self.lock:
            if name not in self.workers:       # a new name: the address's limit, then the hook (--name-check)
                if not self.limits["name"].take(addr):
                    return "done 1\nreason too many new names from this address: try again later\n"
                why = self.name_check(name, addr, token)
                if why:
                    return f"done 1\nreason {why}\n"
            w = self.worker(name)
            w["last"] = time.time()
            if device:
                w["device"], w["adapter"] = device[:20], adapter[:120]
            if w["banned"] or self.done:
                return "done 1\n"
            if self.a.mode == "full" and device == "wasm-cpu":
                # (a full-weight job doesn't fit WebAssembly's CPU path: docs/crowd_training.md "Time and memory")
                return "done 1\nreason full-weight jobs need a GPU: WebGPU with 32-lane subgroups (Chrome or Edge)\n"
            if self.rolling or (self.merging and not self.a.overlap):
                return "wait 2000\n"
            now = time.time()
            live = lambda j: any(now - t < self.a.job_timeout for t in j["assigned"].values())  # noqa: E731
            pick = None
            if not self.merging:
                pick = self.pick(self.jobs, name, now, live, dup=not self.a.overlap)
            if pick is None and self.a.overlap:
                # (every job of the round is out or in: the next round's, from this round's state, one round stale)
                if not self.ahead and self.round + 1 < self.a.rounds and \
                        all(j["accepted"] is not None or live(j) for j in self.jobs):
                    self.ahead = self.make_jobs(self.round + 1, self.round)
                    self.log(f"round {self.round + 1}'s jobs handed out early, on round {self.round}'s state")
                pick = self.pick(self.ahead, name, now, live, dup=True)
                if pick is None and not self.merging:
                    pick = self.pick(self.jobs, name, now, live, dup=True)
            if pick is None:
                return "wait 2000\n"
            pick["assigned"][name] = now
            self.save()
            return self.job_text(pick)

    def pick(self, jobs, name, now, live, dup):
        """A free job of jobs for name (none of its results yet), else (dup) the one handed out longest ago."""
        open_jobs = [j for j in jobs if j["accepted"] is None and name not in j["results"]]
        free = [j for j in open_jobs if not live(j)]
        if free:
            return free[0]
        if open_jobs and dup and self.a.duplicate:
            return min(open_jobs, key=lambda j: min(j["assigned"].values(), default=now))
        return None

    def replay(self, j):
        """The job run natively: the reference result dir (once per job; one replay at a time: a d768 job takes
        4.4 GB on the GPU, 12 GB on the CPU, and two uploads may arrive together)."""
        ref = self.dir / "results" / f"{j['id']}_ref"
        done = ref / "step_done"
        with self.replay_lock:
            if not done.exists():
                sub = {"{run}": str(ref), "{state}": str(self.state(j["base"])),
                       "{data}": str(self.dir / "jobs" / j["id"]), "{base}": str(self.base), "{seed}": str(j["seed"])}
                args = []
                for x in self.job_args():
                    for k, v in sub.items():
                        x = x.replace(k, v)
                    args.append(x)
                if ref.exists():
                    shutil.rmtree(ref)
                t0 = time.time()
                J.run([self.trainer] + args, threads=self.a.threads, device=self.a.replay_device)
                self.replays.append(round(time.time() - t0, 1))
                done.write_text("")
        return ref / f"step_{self.a.steps:05d}"

    def strike(self, name, jid, reason):
        """A rejected result (lock held): a strike, and at --strikes a ban: its unverified results in the open round
        dropped, and (--rollback) the published rounds merged from its unverified results rebuilt without them."""
        w = self.worker(name)
        w["rejected"] += 1
        w["strikes"] += 1
        self.log(f"{name}: job {jid} rejected ({reason})")
        if w["strikes"] >= self.a.strikes and not w["banned"]:
            w["banned"] = True
            self.log(f"{name}: banned")
            for jj in self.all_jobs():
                if jj["accepted_by"] == name and not jj["verified"]:
                    jj["accepted"] = jj["accepted_by"] = None
                    jj["verified"] = False
                jj["results"].pop(name, None)
            self.maybe_rollback()

    def tainted(self):
        """The published rounds merged from an unverified result of a banned name, that can be rebuilt (the round
        before is still on disk, and so are the other results it was merged from): [(round, its kept results)]."""
        banned = {n for n, w in self.workers.items() if w["banned"]}
        out = []
        for r in sorted(self.merged):
            es = self.merged[r]
            bad = [e for e in es if e["name"] in banned and not e["verified"]]
            if not bad or r > self.round:
                continue
            kept = [e for e in es if e not in bad]
            if self.state(r - 1).exists() and all(Path(e["path"]).exists() for e in kept):
                out.append((r, kept))
            elif not any(e.get("lost") for e in bad):
                for e in bad:
                    e["lost"] = True
                self.log(f"round {r}: merged from {len(bad)} unverified result(s) of a banned name, beyond --keep: "
                         "it can't be rebuilt here (docs/crowd_training.md \"Containing cheaters\")")
        return out

    def maybe_rollback(self):
        if self.a.rollback and not self.merging:
            t = self.tainted()
            if t:
                self.merging = self.rolling = True
                threading.Thread(target=self.rollback, args=t[0], daemon=True).start()

    def rollback(self, r0, kept):
        """Rebuild round r0's state from round r0 - 1's and the results it was merged from, less a banned name's
        unverified ones (the merge is exact: the same state as if they had never come). The rounds after r0 trained
        from the bad state: they are discarded, and round r0's jobs handed out again (ids of a new generation)."""
        try:
            with self.lock:
                old_round = self.round
                self.log(f"rollback: round {r0} rebuilt from round {r0 - 1} with {len(kept)} result(s), "
                         f"rounds {r0 + 1}..{old_round} discarded")
            tmp = self.dir / f".rebuild_{r0}"
            if tmp.exists():
                shutil.rmtree(tmp)
            if kept:
                outer = self.outer(r0 - 1)
                if outer:
                    outer["om_out"] = self.dir / "outer" / f".rebuild_{r0}"
                out = J.merge(self.tool, tmp, self.names, self.state(r0 - 1), [e["path"] for e in kept],
                              momentum="zero" if self.skip else "mean", outer=outer, clip=self.a.clip)
                self.log(out.strip())
                for f in self.state_names:
                    if not (tmp / f).exists() and (self.state(r0 - 1) / f).exists():
                        J.link_or_copy(self.state(r0 - 1) / f, tmp / f)
            else:                                   # (nothing kept: round r0 is round r0 - 1's state)
                J.complete_state(self.state(r0 - 1), tmp)
                outer = self.outer(r0 - 1)
                if outer:
                    om = self.dir / "outer" / f".rebuild_{r0}"
                    if om.exists():
                        shutil.rmtree(om)
                    shutil.copytree(outer["om_in"], om) if outer.get("om_in") else om.mkdir(parents=True)
            with self.lock:
                for r in range(r0, old_round + 1):  # the discarded rounds' states, files, results
                    if self.state(r).exists():
                        shutil.rmtree(self.state(r))
                    for f in self.dir.glob(f"round_{r}.*"):
                        f.unlink()
                    if (self.dir / "outer" / f"round_{r}").exists():
                        shutil.rmtree(self.dir / "outer" / f"round_{r}")
                    if r > r0:
                        for e in self.merged.pop(r, []):
                            if Path(e["path"]).exists():
                                shutil.rmtree(e["path"])
                    self.published.pop(r, None)
                for e in self.merged.get(r0, []):
                    if e not in kept and Path(e["path"]).exists():
                        shutil.rmtree(e["path"])
                for p in (self.dir / "results").iterdir():          # (the open round's uploads and replays)
                    if any(p.name.startswith(f"{r}-") for r in range(r0, old_round + 2)) and \
                            str(p) not in {e["path"] for e in kept}:
                        shutil.rmtree(p) if p.is_dir() else p.unlink()
                os.replace(tmp, self.state(r0))
                if (self.dir / "outer" / f".rebuild_{r0}").exists():
                    os.replace(self.dir / "outer" / f".rebuild_{r0}", self.dir / "outer" / f"round_{r0}")
                self.merged[r0] = kept
                self.history = [h for h in self.history if h["round"] < r0]
                self.jobs, self.ahead = [], []
                self.rule_ref = {}
            self.publish(r0)
            self.evaluate(r0, sorted({e["name"] for e in kept}), note="rebuilt without a banned name's results")
            with self.lock:
                self.gen += 1
                self.round, self.done = r0, False
                self.new_round()
                self.merging = self.rolling = False
                self.save()
                self.maybe_rollback()
        except Exception as e:   # noqa: BLE001 (keep serving; a later ban retries)
            self.log(f"rollback of round {r0} failed: {e}")
            with self.lock:
                self.merging = self.rolling = False

    def submit(self, name, jid, body, ms=0, tok_s=0):
        with self.lock:
            w = self.worker(name)
            if w["banned"]:
                return "rejected: banned"
            j = next((j for j in self.all_jobs() if j["id"] == jid), None)
            if j is None or self.done or self.rolling or (self.merging and j in self.jobs):
                return "rejected: stale job (the round has moved on)"
            if name not in j["assigned"]:
                return "rejected: not assigned to you"
            if name in j["results"]:
                return "rejected: already submitted"
            t_assigned = j["assigned"][name]
            self.uploads += 1
            path = self.dir / "results" / f"{jid}_{self.uploads}"
            round_dir = self.state(j["base"])
            gen, ref = self.gen, self.rule_ref.get(j["round"])
        reason, h, t_in = None, None, time.time()
        try:
            names, man = apply_delta(gzip.decompress(body), round_dir, path)
            got = J.manifest(path, names)
            if man is None:             # (the whole result: its own manifest)
                man = got
            # the manifest names exactly the state's files; the files sent are the ones it names, as sent
            lines = {ln.split(" ")[0]: ln for ln in man.splitlines()}
            if sorted(lines) != self.names or len(man.splitlines()) != len(self.names) or not man.endswith("\n"):
                raise ValueError(f"a manifest of {len(lines)} files, the state has {len(self.names)}")
            if any(lines.get(ln.split(" ")[0]) != ln for ln in got.splitlines()):
                raise ValueError("a file differs from its manifest line")
            missing = [n for n in self.names if n not in names]
            if any(not any(n.endswith(x) for x in self.skip) for n in missing):
                raise ValueError(f"{len(missing)} files missing")
            for n in missing:           # (left out: the round's, which the merge doesn't use: --momentum zero)
                J.link_or_copy(round_dir / n, path / n)
            h = J.sha256_bytes(man.encode())
            J.check(self.tool, self.names, round_dir, path, self.a.steps, path.with_suffix(".names.txt"), ref)
        except Exception as e:      # noqa: BLE001 (any malformed upload)
            reason = f"malformed: {str(e)[-200:]}"
        with self.lock:
            if self.gen != gen or j not in self.all_jobs():       # (a rollback came in between)
                return "rejected: stale job (the round has moved on)"
            others = [(n, hh) for n, (hh, _) in j["results"].items() if n != name]
            # (and the round's first result: it becomes the round's reference for the rule's step counts)
            replay = (w["jobs"] < self.a.probation or self.verify_rng.random() < self.a.verify or
                      any(hh != h for _, hh in others) or ref is None)
            if reason is None:
                j["results"][name] = (h, path)
        verified, t_ck = False, time.time() - t_in
        if reason is None and replay:
            ref = self.replay(j)
            if J.manifest_sha(ref, self.names) != h:
                reason = "replay mismatch"
            else:
                verified = True
        with self.lock:
            if self.gen != gen or j not in self.all_jobs():
                return "rejected: stale job (the round has moved on)"
            if reason is not None:
                j["results"].pop(name, None)
                self.strike(name, jid, reason)
                self.save()
                return f"rejected: {reason}"
            if verified:
                for n2, (h2, _) in list(j["results"].items()):
                    if h2 != h:
                        del j["results"][n2]
                        self.strike(n2, jid, "differs from a verified result")
            w["jobs"] += 1
            w["seconds"] += time.time() - t_assigned
            w["job_s"], w["tok_s"], w["up_bytes"] = round(ms / 1000, 1), int(tok_s), len(body)
            j["up_bytes"] = len(body)
            if verified:
                w["verified"] += 1
                if j["round"] not in self.rule_ref:
                    self.rule_ref[j["round"]] = str(path)
            if j["accepted"] is None or (verified and not j["verified"]):
                j["accepted"], j["accepted_by"], j["verified"] = path, name, verified
            self.log(f"{name}: job {jid} accepted{' (verified)' if verified else ''} sha256 {h[:12]} "
                     f"(upload {len(body) / 1e6:.1f} MB, its check {t_ck:.1f} s, with the replay "
                     f"{time.time() - t_in:.1f} s)")
            ready = all(jj["accepted"] is not None for jj in self.jobs)
            if ready and not self.merging and j in self.jobs:
                self.merging = True
                threading.Thread(target=self.merge, daemon=True).start()
            self.save()
            return "accepted" + (" (verified)" if verified else "")

    def outer(self, r):
        """(--outer nesterov) the merge's outer step from round r to r + 1: the outer momentum after round r (none
        before round 1: zero) in DIR/outer/round_R, the coordinator's only (workers never see it)."""
        if self.a.outer == "none":
            return None
        om = self.dir / "outer"
        return dict(lr=self.a.outer_lr, beta=self.a.outer_momentum,
                    om_in=om / f"round_{r}" if (om / f"round_{r}").exists() else None, om_out=om / f"round_{r + 1}")

    def merge(self):
        r = self.round
        acc = [j for j in self.jobs if j["accepted"] is not None]
        try:
            nxt, t0 = self.state(r + 1), time.time()
            if nxt.exists():
                shutil.rmtree(nxt)
            # (jobs handed out a round early trained from round r - 1's state: their changes from it, onto round r's)
            out = J.merge(self.tool, nxt, self.names, self.state(r), [j["accepted"] for j in acc],
                          momentum="zero" if self.skip else "mean", outer=self.outer(r), clip=self.a.clip,
                          base=self.state(acc[0]["base"]))
            self.log(out.strip())
            if self.a.mode == "full":
                for f in self.state_names:      # (the run's files beside the step dir's)
                    if not (nxt / f).exists() and (self.state(r) / f).exists():
                        J.link_or_copy(self.state(r) / f, nxt / f)
            t1 = time.time()
            with self.lock:
                self.merged[r + 1] = [dict(job=j["id"], name=j["accepted_by"], verified=j["verified"],
                                           path=str(j["accepted"])) for j in acc]
            self.publish(r + 1)
            pb = self.published[r + 1]
            self.log(f"round {r + 1} published in {time.time() - t1:.1f} s (the merge {t1 - t0:.1f} s): "
                     f"{pb['gz_bytes'] / 1e6:.1f} MB whole, {pb.get('delta_gz_bytes', 0) / 1e6:.1f} MB as a delta")
            ups = [j.get("up_bytes", 0) for j in acc]
            traffic = dict(upload_mean=int(sum(ups) / max(1, len(ups))),
                           delta_down=self.published[r + 1].get("delta_gz_bytes", 0),
                           full_down=self.published[r + 1]["gz_bytes"], seconds=round(time.time() - self.round_start, 1))
            self.evaluate(r + 1, sorted({j["accepted_by"] for j in acc}))
            with self.lock:
                self.history[-1]["traffic"] = traffic
                kept = {str(j["accepted"]) for j in acc} if self.a.rollback else set()
                for p in (self.dir / "results").iterdir():       # (kept: the merged results, for a rollback)
                    if p.name.startswith(f"{r}-") and str(p) not in kept:
                        shutil.rmtree(p) if p.is_dir() else p.unlink()
        except Exception as e:   # noqa: BLE001 (keep serving; the round is retried)
            self.log(f"merge of round {r} failed: {e}")
            with self.lock:
                self.merging = False
            return
        with self.lock:
            self.round = r + 1
            self.rule_ref.pop(r, None)
            if self.round >= self.a.rounds:
                self.done = True
                self.log("training finished")
            elif self.ahead:                    # (--overlap: the jobs already out become the round's)
                self.jobs, self.ahead = self.ahead, []
                self.round_start = time.time()
            else:
                self.new_round()
            self.merging = False
            if not self.done and all(j["accepted"] is not None for j in self.jobs):
                self.merging = True
                threading.Thread(target=self.merge, daemon=True).start()
            self.save()
            self.maybe_rollback()

    def count(self, kind, n):
        with self.lock:
            self.traffic[kind] += n
            self.traffic[kind + "_n"] += 1

    def status(self):
        with self.lock:
            a = self.a
            return dict(
                round=self.round, rounds=a.rounds, done=self.done, merging=self.merging, mode=a.mode, gen=self.gen,
                settings=dict(workers_per_round=a.workers_per_round, steps=a.steps, seq=a.seq, opts=a.opts,
                              verify=a.verify, probation=a.probation, base=str(a.base),
                              lora=a.lora if a.mode == "lora" else 0, clip=str(a.clip), rollback=a.rollback,
                              rate_jobs=a.rate_jobs, rate_uploads=a.rate_uploads, new_names=a.new_names),
                jobs=[dict(id=j["id"], assigned=sorted(j["assigned"]), results=len(j["results"]), base=j["base"],
                           accepted_by=j["accepted_by"], verified=j["verified"]) for j in self.all_jobs()],
                workers={n: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in w.items()}
                         for n, w in self.workers.items()},
                history=self.history, events=self.events[-40:], published=self.published.get(self.round),
                traffic=self.traffic, replays=self.replays[-20:], momentum=a.momentum,
                outer=None if a.outer == "none" else dict(kind=a.outer, lr=str(a.outer_lr), beta=str(a.outer_momentum)),
            )


STATIC_SCRIPTS = {"/static/" + name for name in (
    "llm_worker.js", "llm_core.js", "llm_trainer.js", "agent_package.js", "byte_sources.js", "storage_transport.js", "opfs_store.js", "storage_fs.js", "paged_job.js",
    "vendor/hash-wasm/sha256.umd.min.js")}
ISOLATED = {"/train-llm", "/train-agent"} | STATIC_SCRIPTS


def make_handler(co):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="text/plain; charset=utf-8"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            p = urlparse(self.path).path
            if p in ISOLATED or p.startswith("/web/") or p.startswith("/llm/"):
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)

        def name(self, q):
            n = q.get("worker", [""])[0]
            return n if 0 < len(n) <= 40 and all(c.isalnum() or c in "-_." for c in n) else None

        def addr(self):
            """The client's address: the socket's, or behind a proxy (--trust-proxy) the one it forwards."""
            if co.a.trust_proxy:
                for h in ("CF-Connecting-IP", "X-Forwarded-For"):
                    v = self.headers.get(h, "")
                    if v:
                        return v.split(",")[0].strip()[:64]
            return self.client_address[0]

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            bin_t = "application/octet-stream"
            if hasattr(co, "agent_get"):
                response = co.agent_get(u.path)
                if response is not None:
                    return self.send(*response)
            if u.path in ("/", "/llm"):
                return self.send(200, (STATIC / "llm.html").read_text(), "text/html; charset=utf-8")
            if u.path in ("/train-llm", "/train-agent"):
                return self.send(200, (STATIC / "train_llm.html").read_text(), "text/html; charset=utf-8")
            if u.path in STATIC_SCRIPTS:
                return self.send(200, (STATIC / u.path.removeprefix("/static/")).read_text(), "text/javascript; charset=utf-8")
            if u.path.startswith("/web/") and co.a.web:
                f = Path(co.a.web) / u.path[5:]
                if f.name in ("hybrid_int_train.js", "hybrid_int_train.wasm", "kernels.wgsl") and f.exists():
                    # (kernels.wgsl, when DIR has one: the kernels' WGSL for the page to use instead of the build's,
                    # scripts/webgpu_train/serve.py's wgsl())
                    return self.send(200, f.read_bytes(), {".wasm": "application/wasm", ".wgsl": "text/plain"}.get(
                        f.suffix, "text/javascript; charset=utf-8"))
            if u.path == "/api/llm/status":
                return self.send(200, json.dumps(co.status()), "application/json")
            if u.path == "/api/llm/job":
                n = self.name(q)
                if n is None:
                    return self.send(400, "worker: 1-40 letters, digits, - _ .\n")
                ad = self.addr()
                if not co.allow("job", ad):         # (a polite wait: a worker over the limit polls too often)
                    return self.send(200, "wait 10000\n")
                options = {"opted_in": q.get("opt_in", [""])[0] == "1"} if getattr(co, "protected_agent", False) else {}
                return self.send(200, co.next_job(n, q.get("device", [""])[0], q.get("adapter", [""])[0], ad,
                                                  q.get("token", [""])[0][:2048], **options))
            if u.path == "/llm/base" and co.a.mode == "lora":
                co.count("base", len(co.base_gz))
                return self.send(200, co.base_gz, bin_t)
            if u.path.startswith("/llm/data/"):
                f = co.dir / "jobs" / (u.path[len("/llm/data/"):] + ".bundle")
                if "/" not in u.path[len("/llm/data/"):] and f.exists():
                    b = f.read_bytes()
                    co.count("data", len(b))
                    return self.send(200, b, bin_t)
            if u.path.startswith("/llm/state/"):
                try:
                    r = int(u.path[len("/llm/state/"):])
                    fr = q.get("from", [None])[0]
                    f = co.dir / (f"round_{r}.from_{int(fr)}.gz" if fr is not None else f"round_{r}.bundle.gz")
                except ValueError:
                    f = None
                if f is not None and f.exists():
                    b = f.read_bytes()
                    co.count("state_delta" if fr is not None else "state_full", len(b))
                    return self.send(200, b, bin_t)
                return self.send(404, "no such state (or delta)\n")
            return self.send(404, "not found\n")

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == '/api/llm/agent/progress' and hasattr(co,'report_progress'):
                try:
                    n = self.name(q)
                    size = int(self.headers.get('Content-Length','0'))
                    if not n or not 0 < size <= 4096: return self.send(400,'invalid progress report')
                    if not co.allow('progress',self.addr()): return self.send(429,'progress rate limited')
                    return self.send(200,co.report_progress(q,n,self.rfile.read(size)))
                except (ValueError, OSError) as error: return self.send(400,str(error))
            chunked = u.path in ("/api/llm/agent/chunk", "/api/llm/agent/finish") and getattr(co, "chunk_upload", None)
            if u.path != "/api/llm/result" and not chunked:
                return self.send(404, "not found\n")
            n = self.name(q)
            if n is None:
                return self.send(400, "worker: 1-40 letters, digits, - _ .\n")
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send(400, "invalid content length\n")
            limit = (co.chunk_upload.chunk_bytes if u.path.endswith("/chunk") else 1024) if chunked else co.a.max_upload
            if size <= 0 or size > limit:
                return self.send(413, "rejected: size\n")
            if not co.allow("chunk" if chunked else "upload", self.addr()):
                return self.send(429, "rejected: too many uploads from this address (--rate-uploads)\n")
            body = bytearray()
            while len(body) < size:
                chunk = self.rfile.read(min(1 << 24, size - len(body)))
                if not chunk:
                    break
                body += chunk
            co.count("upload", len(body))
            if chunked:
                return self.send(200, co.chunk_submit(u.path, q, n, bytes(body)) + "\n")
            num = lambda k: int(q.get(k, ["0"])[0]) if q.get(k, ["0"])[0].isdigit() else 0  # noqa: E731
            return self.send(200, co.submit(n, q.get("job", [""])[0], bytes(body), num("ms"), num("tok_s")) + "\n")

    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--dir", default=str(ROOT / "runs" / "crowd_llm"))
    ap.add_argument("--fresh", action="store_true", help="start over: remove --dir first (without it a coordinator "
                    "resumes the run in --dir from its coord.json, when there is one)")
    ap.add_argument("--base", default=str(ROOT / "runs/next6-l8/step_03973"))
    ap.add_argument("--data", default=str(ROOT / "data/next-pile2c"))
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--lora", type=int, default=16, help="(lora) the rank")
    ap.add_argument("--lora-sites", default="qkv,o,xy,C")
    ap.add_argument("--lr-lora", default="3")
    ap.add_argument("--opts", default=J.DEFAULT_OPTS, help="the trainer's options for every job")
    ap.add_argument("--workers-per-round", type=int, default=4)
    ap.add_argument("--steps", type=int, default=16, help="steps per job")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--eval-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1, help="the jobs' windows and trainer seeds (not the replay draw)")
    ap.add_argument("--verify", type=float, default=0.25, help="the probability of replaying a result past probation "
                    "(drawn by secrets.SystemRandom: not reproducible from --seed)")
    ap.add_argument("--probation", type=int, default=2, help="a new worker's first results are always replayed")
    ap.add_argument("--strikes", type=int, default=1)
    ap.add_argument("--duplicate", type=int, default=1)
    ap.add_argument("--job-timeout", type=float, default=1800)
    ap.add_argument("--keep", type=int, default=2, help="round states kept on disk (deltas, replays)")
    ap.add_argument("--max-upload", type=int, default=4 << 30)
    ap.add_argument("--threads", type=int, default=2, help="TERN_THREADS for replays and evals")
    ap.add_argument("--replay-device", default="cpu", choices=["cpu", "gpu"],
                    help="TERN_DEVICE of the replays (gpu: the trainer's GPU path, the same integers; here ~7 s and "
                    "4.4 GB a job against the CPU's ~125 s and 12 GB)")
    ap.add_argument("--eval-device", default="cpu", choices=["cpu", "gpu"], help="TERN_DEVICE of the round's eval")
    ap.add_argument("--momentum", default="mean", choices=["mean", "zero"],
                    help="(full) the merged momentum: the results' mean (uploads carry it), or zero in every round "
                    "(no momentum up or down: ~1/3 of the traffic; docs/crowd_training.md \"Traffic\")")
    ap.add_argument("--outer", default="none", choices=["none", "nesterov"],
                    help="(full) the round's merge: the results' average (none), or DiLoCo's outer Nesterov step on the "
                    "masters' averaged change, exact in integers (docs/crowd_training.md \"The outer optimizer\")")
    ap.add_argument("--outer-lr", default="0.7", help="(--outer nesterov) the outer lr, as a fraction (0.7 or 7/10)")
    ap.add_argument("--outer-momentum", default="0.9", help="(--outer nesterov) the outer momentum beta, in [0, 1)")
    ap.add_argument("--clip", default="2", help="each result's change of the masters scaled down to at most CLIP x "
                    "the round's lower-median result's norm before the merge (0: off; honest d768 results came within "
                    "1.03x: docs/crowd_training.md \"Containing cheaters\")")
    ap.add_argument("--rollback", type=int, default=1, help="1: on a ban, rebuild the kept rounds merged from the "
                    "banned name's unverified results without them, and discard the rounds after (--keep rounds back)")
    ap.add_argument("--rate-jobs", type=int, default=600, help="job requests per minute per address (0: no limit; "
                    "over it a worker is told to wait)")
    ap.add_argument("--rate-uploads", type=int, default=600, help="uploads per hour per address (0: no limit)")
    ap.add_argument("--new-names", type=int, default=30, help="new worker names per hour per address (0: no limit)")
    ap.add_argument("--name-check", default="crowd.name_check:allow",
                    help="MODULE:FUNC called as FUNC(name, address, token) on a new name's first job request: None to "
                    "let it in, else the reason (crowd/name_check.py: allow, the default; signed_names)")
    ap.add_argument("--trust-proxy", action="store_true", help="take the address from CF-Connecting-IP / "
                    "X-Forwarded-For (only behind a proxy that sets them: anyone else can forge them)")
    ap.add_argument("--overlap", type=int, default=0, choices=[0, 1],
                    help="1: once every job of the round is out, hand out the next round's on this round's state (one "
                    "round stale; each result merged as its change from there onto the newer state: "
                    "docs/crowd_training.md \"Overlapping rounds\")")
    ap.add_argument("--state-base-url", default="", help="where workers download the rounds' states: a static host "
                    "or CDN serving the files --publish-hook copies there (round_R.bundle.gz, round_R.from_Q.gz); "
                    "checked by the published manifest hash, the coordinator's /llm/state the fallback")
    ap.add_argument("--publish-hook", default="", help="a command run after each round is published, before its jobs "
                    "go out: {files} the new files, {dir} --dir, {round} the round (e.g. 'rclone copy {files} r2:bucket' "
                    "or 'cp {files} /srv/mirror')")
    ap.add_argument("--trainer", default="", help="a built trainer (default: build it)")
    ap.add_argument("--tool", default="", help="a built crowd_llm_tool (with --trainer)")
    ap.add_argument("--web", default="", help="a dir with the browser build hybrid_int_train.{js,wasm} (env web)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    co = LLMCoordinator(a)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(co))
    print(f"LLM crowd coordinator on http://{a.host}:{a.port}/llm ({a.mode}; volunteers: /train-llm)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
