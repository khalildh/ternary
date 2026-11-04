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
                                      data_sha HEX / steps S / seq T / args ARGS` (+ `base_sha HEX` in lora mode),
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
results of one job that differ). A mismatch is a strike; at --strikes the worker is banned and its unverified
results in the open round are dropped.
"""

import argparse
import gzip
import json
import secrets
import shutil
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


def apply_delta(data, old_dir, out_dir):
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

class LLMCoordinator:
    def __init__(self, a):
        self.a = a
        self.dir = Path(a.dir)
        if self.dir.exists() and a.fresh:
            shutil.rmtree(self.dir)
        (self.dir / "results").mkdir(parents=True, exist_ok=True)
        exe = J.build_native() if not a.trainer else {"hybrid_int_train": Path(a.trainer), "crowd_llm_tool": Path(a.tool)}
        self.trainer, self.tool = exe["hybrid_int_train"], exe["crowd_llm_tool"]
        self.lock = threading.Lock()
        self.replay_lock = threading.Lock()
        # the replay draw: from the OS's generator, so which uploads get checked can't be computed from the code and
        # --seed (a cheater who could would cheat only on the unchecked ones). --seed stays for what must be
        # reproducible: the jobs' windows and trainer seeds (llm_jobs.mix), the LoRA init
        self.verify_rng = secrets.SystemRandom()
        self.workers, self.history, self.events = {}, [], []
        # bytes served and received (the status page's traffic): state downloads whole / as deltas, uploads, job data
        self.traffic = dict(state_full=0, state_full_n=0, state_delta=0, state_delta_n=0, upload=0, upload_n=0,
                            data=0, data_n=0, base=0, base_n=0)
        self.skip = [".m.npy"] if a.momentum == "zero" else []   # (what a result's upload leaves out)
        self.round, self.merging, self.done = 0, False, False
        self.t_start = time.time()
        # the checkpoint, self-contained, as copies (nothing here can write into the original); round 0's state links
        # to these copies
        self.base = J.complete_state(a.base, self.dir / "base", copy=True)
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
            self.names = None
            J.run([self.trainer, "lora_init", self.base, self.state(0), f"lora={a.lora}", f"lora_sites={a.lora_sites}",
                   f"seed={a.seed}"])
            self.names = sorted(p.name for p in self.state(0).iterdir())
            self.base_names = [n for n in sorted(p.name for p in self.base.iterdir()) if self.base_file(n)]
            self.base_gz = gzip.compress(J.bundle(self.base, self.base_names), 1)
            self.base_sha = J.sha256_bytes(J.bundle(self.base, self.base_names))
        self.state_names = sorted(p.name for p in self.state(0).iterdir() if p.is_file())   # (what a worker downloads)
        self.published = {}
        self.publish(0)
        self.evaluate(0, [])
        self.new_round()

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
        (self.dir / f"round_{r}.bundle.gz").write_bytes(gzip.compress(b, 1))
        d["gz_bytes"] = (self.dir / f"round_{r}.bundle.gz").stat().st_size
        if r > 0:
            db = delta_bundle(self.state(r), self.state(r - 1), self.state_names)
            (self.dir / f"round_{r}.from_{r - 1}.gz").write_bytes(gzip.compress(db, 1))
            d["delta_gz_bytes"] = (self.dir / f"round_{r}.from_{r - 1}.gz").stat().st_size
        self.published[r] = d
        for old in range(0, r - self.a.keep + 1):        # keep the last --keep rounds' states (replays, deltas)
            if old > 0 and self.state(old).exists():
                shutil.rmtree(self.state(old))
                for f in self.dir.glob(f"round_{old}.*"):
                    f.unlink()
            if (self.dir / "outer" / f"round_{old}").exists():
                shutil.rmtree(self.dir / "outer" / f"round_{old}")

    def evaluate(self, r, contributors):
        a = self.a
        if a.mode == "full":
            v = J.evaluate(self.trainer, self.state(r), a.data, a.eval_tokens, a.seq, threads=a.threads,
                           device=a.eval_device)
        else:
            v = J.evaluate(self.trainer, self.base, a.data, a.eval_tokens, a.seq, lora_from=self.state(r),
                           threads=a.threads, device=a.eval_device)
        self.history.append(dict(round=r, val=v, time=round(time.time() - self.t_start, 1), contributors=contributors,
                                 sha256=self.published[r]["sha256"]))
        self.log(f"round {r}: val {v:.6f}")
        with open(self.dir / "val.txt", "a") as f:
            f.write(f"{r} {v} {self.published[r]['sha256']}\n")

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
        r, a = self.round, self.a
        self.jobs = []
        for k in range(a.workers_per_round):
            jid = f"{r}-{k}"
            jd = self.dir / "jobs" / jid
            jd.parent.mkdir(parents=True, exist_ok=True)
            J.run([self.tool, "jobdata", f"{a.data}/train.bin", jd, a.steps, a.seq, J.mix(a.seed, r, k),
                   f"{a.data}/valid.bin", a.seq])
            names = [p.name for p in jd.iterdir() if p.is_file()]
            data = J.bundle(jd, names)
            (self.dir / "jobs" / f"{jid}.bundle").write_bytes(data)
            self.jobs.append(dict(id=jid, k=k, round=r, seed=J.mix(a.seed + 7, r, k), data_sha=J.sha256_bytes(data),
                                  assigned={}, results={}, accepted=None, accepted_by=None, verified=False))
        self.round_start = time.time()

    def job_text(self, j):
        r, a = self.round, self.a
        args = " ".join(x.replace("{seed}", str(j["seed"])) for x in self.job_args())
        t = (f"job {j['id']}\nround {r}\nmode {a.mode}\nstate {r}\nstate_sha {self.published[r]['sha256']}\n"
             f"data /llm/data/{j['id']}\ndata_sha {j['data_sha']}\nsteps {a.steps}\nseq {a.seq}\n")
        if a.mode == "lora":
            t += f"base_sha {self.base_sha}\n"
        if self.skip:            # (files the upload leaves out: the manifest still names them)
            t += f"skip {' '.join(self.skip)}\n"
        return t + f"args {args}\n"

    def worker(self, name):
        return self.workers.setdefault(name, dict(jobs=0, verified=0, rejected=0, strikes=0, banned=False,
                                                  seconds=0.0, last=0.0, device="", adapter="", job_s=0.0, tok_s=0,
                                                  up_bytes=0))

    def next_job(self, name, device="", adapter=""):
        with self.lock:
            w = self.worker(name)
            w["last"] = time.time()
            if device:
                w["device"], w["adapter"] = device[:20], adapter[:120]
            if w["banned"] or self.done:
                return "done 1\n"
            if self.a.mode == "full" and device == "wasm-cpu":
                # (a full-weight job doesn't fit WebAssembly's CPU path: docs/crowd_training.md "Time and memory")
                return "done 1\nreason full-weight jobs need a GPU: WebGPU with 32-lane subgroups (Chrome or Edge)\n"
            if self.merging:
                return "wait 2000\n"
            now = time.time()
            open_jobs = [j for j in self.jobs if j["accepted"] is None and name not in j["results"]]
            free = [j for j in open_jobs if not any(now - t < self.a.job_timeout for t in j["assigned"].values())]
            pick = free[0] if free else None
            if pick is None and open_jobs and self.a.duplicate:
                pick = min(open_jobs, key=lambda j: min(j["assigned"].values(), default=now))
            if pick is None:
                return "wait 2000\n"
            pick["assigned"][name] = now
            return self.job_text(pick)

    def replay(self, j):
        """The job run natively: the reference result dir (once per job; one replay at a time: a d768 job takes
        4.4 GB on the GPU, 12 GB on the CPU, and two uploads may arrive together)."""
        ref = self.dir / "results" / f"{j['id']}_ref"
        done = ref / "step_done"
        with self.replay_lock:
            if not done.exists():
                sub = {"{run}": str(ref), "{state}": str(self.state(self.round)),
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
                self.replays = getattr(self, "replays", []) + [round(time.time() - t0, 1)]
                done.write_text("")
        return ref / f"step_{self.a.steps:05d}"

    def submit(self, name, jid, body, ms=0, tok_s=0):
        with self.lock:
            w = self.worker(name)
            if w["banned"]:
                return "rejected: banned"
            j = next((j for j in self.jobs if j["id"] == jid), None)
            if j is None or self.merging or self.done or j["round"] != self.round:
                return "rejected: stale job (the round has moved on)"
            if name not in j["assigned"]:
                return "rejected: not assigned to you"
            if name in j["results"]:
                return "rejected: already submitted"
            t_assigned = j["assigned"][name]
            self.uploads = getattr(self, "uploads", 0) + 1
            path = self.dir / "results" / f"{jid}_{self.uploads}"
            round_dir = self.state(self.round)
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
            J.check(self.tool, self.names, round_dir, path, self.a.steps, path.with_suffix(".names.txt"))
        except Exception as e:      # noqa: BLE001 (any malformed upload)
            reason = f"malformed: {str(e)[-200:]}"
        with self.lock:
            others = [(n, hh) for n, (hh, _) in j["results"].items() if n != name]
            replay = (w["jobs"] < self.a.probation or self.verify_rng.random() < self.a.verify or
                      any(hh != h for _, hh in others))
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
            if reason is not None:
                j["results"].pop(name, None)
                w["rejected"] += 1
                w["strikes"] += 1
                self.log(f"{name}: job {jid} rejected ({reason})")
                if w["strikes"] >= self.a.strikes:
                    w["banned"] = True
                    self.log(f"{name}: banned")
                    for jj in self.jobs:
                        if jj["accepted_by"] == name and not jj["verified"]:
                            jj["accepted"] = jj["accepted_by"] = None
                return f"rejected: {reason}"
            if verified:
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
            w["job_s"], w["tok_s"], w["up_bytes"] = round(ms / 1000, 1), int(tok_s), len(body)
            j["up_bytes"] = len(body)
            if verified:
                w["verified"] += 1
            if j["accepted"] is None or (verified and not j["verified"]):
                j["accepted"], j["accepted_by"], j["verified"] = path, name, verified
            self.log(f"{name}: job {jid} accepted{' (verified)' if verified else ''} sha256 {h[:12]} "
                     f"(upload {len(body) / 1e6:.1f} MB, its check {t_ck:.1f} s, with the replay "
                     f"{time.time() - t_in:.1f} s)")
            ready = all(jj["accepted"] is not None for jj in self.jobs)
            if ready and not self.merging:
                self.merging = True
                threading.Thread(target=self.merge, daemon=True).start()
            return "accepted" + (" (verified)" if verified else "")

    def merge(self):
        r = self.round
        acc = [j for j in self.jobs if j["accepted"] is not None]
        try:
            nxt, t0 = self.state(r + 1), time.time()
            if nxt.exists():
                shutil.rmtree(nxt)
            out = J.merge(self.tool, nxt, self.names, self.state(r), [j["accepted"] for j in acc],
                          momentum="zero" if self.skip else "mean", outer=self.outer(r))
            self.log(out.strip())
            if self.a.mode == "full":
                for f in self.state_names:      # (the run's files beside the step dir's)
                    if not (nxt / f).exists() and (self.state(r) / f).exists():
                        J.link_or_copy(self.state(r) / f, nxt / f)
            t1 = time.time()
            self.publish(r + 1)
            pb = self.published[r + 1]
            self.log(f"round {r + 1} published in {time.time() - t1:.1f} s (the merge {t1 - t0:.1f} s): "
                     f"{pb['gz_bytes'] / 1e6:.1f} MB whole, {pb.get('delta_gz_bytes', 0) / 1e6:.1f} MB as a delta")
            with self.lock:
                self.round = r + 1
            ups = [j.get("up_bytes", 0) for j in acc]
            traffic = dict(upload_mean=int(sum(ups) / max(1, len(ups))),
                           delta_down=self.published[r + 1].get("delta_gz_bytes", 0),
                           full_down=self.published[r + 1]["gz_bytes"], seconds=round(time.time() - self.round_start, 1))
            self.evaluate(r + 1, sorted({j["accepted_by"] for j in acc}))
            self.history[-1]["traffic"] = traffic
            for p in (self.dir / "results").iterdir():
                if p.name.startswith(f"{r}-"):
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
        except Exception as e:   # noqa: BLE001 (keep serving; the round is retried)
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

    def outer(self, r):
        """(--outer nesterov) the merge's outer step from round r to r + 1: the outer momentum after round r (none
        before round 1: zero) in DIR/outer/round_R, the coordinator's only (workers never see it)."""
        if self.a.outer == "none":
            return None
        om = self.dir / "outer"
        return dict(lr=self.a.outer_lr, beta=self.a.outer_momentum,
                    om_in=om / f"round_{r}" if (om / f"round_{r}").exists() else None, om_out=om / f"round_{r + 1}")

    def count(self, kind, n):
        with self.lock:
            self.traffic[kind] += n
            self.traffic[kind + "_n"] += 1

    def status(self):
        with self.lock:
            a = self.a
            return dict(
                round=self.round, rounds=a.rounds, done=self.done, merging=self.merging, mode=a.mode,
                settings=dict(workers_per_round=a.workers_per_round, steps=a.steps, seq=a.seq, opts=a.opts,
                              verify=a.verify, base=str(a.base), lora=a.lora if a.mode == "lora" else 0),
                jobs=[dict(id=j["id"], assigned=sorted(j["assigned"]), results=len(j["results"]),
                           accepted_by=j["accepted_by"], verified=j["verified"]) for j in self.jobs],
                workers={n: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in w.items()}
                         for n, w in self.workers.items()},
                history=self.history, events=self.events[-40:], published=self.published.get(self.round),
                traffic=self.traffic, replays=getattr(self, "replays", [])[-20:], momentum=a.momentum,
                outer=None if a.outer == "none" else dict(kind=a.outer, lr=str(a.outer_lr), beta=str(a.outer_momentum)),
            )


ISOLATED = {"/train-llm", "/static/llm_worker.js", "/static/llm_core.js", "/static/llm_trainer.js"}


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

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            bin_t = "application/octet-stream"
            if u.path in ("/", "/llm"):
                return self.send(200, (STATIC / "llm.html").read_text(), "text/html; charset=utf-8")
            if u.path == "/train-llm":
                return self.send(200, (STATIC / "train_llm.html").read_text(), "text/html; charset=utf-8")
            if u.path in ("/static/llm_worker.js", "/static/llm_core.js", "/static/llm_trainer.js"):
                return self.send(200, (STATIC / u.path.split("/")[-1]).read_text(), "text/javascript; charset=utf-8")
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
                return self.send(200, co.next_job(n, q.get("device", [""])[0], q.get("adapter", [""])[0]))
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
            if u.path != "/api/llm/result":
                return self.send(404, "not found\n")
            n = self.name(q)
            if n is None:
                return self.send(400, "worker: 1-40 letters, digits, - _ .\n")
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > co.a.max_upload:
                return self.send(413, "rejected: size\n")
            body = bytearray()
            while len(body) < size:
                chunk = self.rfile.read(min(1 << 24, size - len(body)))
                if not chunk:
                    break
                body += chunk
            co.count("upload", len(body))
            num = lambda k: int(q.get(k, ["0"])[0]) if q.get(k, ["0"])[0].isdigit() else 0  # noqa: E731
            return self.send(200, co.submit(n, q.get("job", [""])[0], bytes(body), num("ms"), num("tok_s")) + "\n")

    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--dir", default=str(ROOT / "runs" / "crowd_llm"))
    ap.add_argument("--fresh", action="store_true", help="start over: remove --dir first")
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
