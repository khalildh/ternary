"""The always-on loop (docs/tfs_loop.md): a merged toy model run continuously in three states, inside boundaries a
person sets (docs/rsi.md "Boundaries").

1. **awake**: serving users through the chat server (chat/server.py, tfs/chat.py's TfsBackend, the user's image
   persisted after every reply). A request preempts the other states at once: reflection stops at its next token,
   the sleep's processes are stopped (SIGSTOP) until the user has been idle again for `idle_seconds`.
2. **reflect** (idle): the model quizzes itself. It lists its files (the list call: the net's response is exact),
   its reply becomes its next turns (one question per file it named: self-prompting), and each question is answered
   twice, through the filesystem (the tool path) and with the net's logits off (the weights alone: what a sleep
   consolidates); multi-hop questions over the self-call tool's world go through `<|ask|>` (tfs/ask_rt.py). Every
   self-answer is checked exactly against ground truth the system already holds: the image (decoded, and the text the
   net paged in, which must be equal), the self-call world's facts (tfs/ask_sft.py), the fetch cache's pages
   (tfs/fetch_rt.py PageCache) when the model has the fetch tool. Misses are logged with the verified answer.
3. **sleep**: tfs/sleep.py's cache variant on the verified misses and the most-read files (the read call stays, the
   weights learn only the paged text, so an updated file always wins), with the replay data; then the judge
   (tfs/loop_judge.py, pinned) on the kept checkpoint and the candidate, the gates (examples/tfs_loop_gate.tern), and
   the candidate kept or rolled back. Every round goes into an append-only, hash-chained ledger.

    uv run python -m tfs.loop init --dir build/tfs_loop/day --step build/tfs_msg/askq/step_00159   # a person: budgets,
                                                                          # judge, gates, pins (then read-only)
    uv run python -m tfs.loop run --dir build/tfs_loop/day --enable [--port 8000]   # off without --enable
    uv run python -m tfs.loop status --dir build/tfs_loop/day             # or GET /api/loop, the page /loop
    uv run python -m tfs.loop verify --dir build/tfs_loop/day             # pins and the ledger's chain
    uv run python -m tfs.loop replay --dir build/tfs_loop/day --round 2 [--train]   # the sleep data (and weights) again

Python where tern can't: spawning and pausing the trainer and the judge, the chat glue, the reference decoder. The
decision (gates), the pins and the ledger are tern (examples/tfs_loop_gate.tern); the scripted day's user is tern
(examples/tfs_loop_day.tern).
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ternary.paths import BUILD, ROOT

from . import disk as DK
from . import loop_judge as J

GATE_SRC = ROOT / "examples" / "tfs_loop_gate.tern"
CODE = ["tfs/loop.py", "tfs/loop_judge.py", "tfs/sleep.py", "tfs/sft.py", "tfs/ref.py", "tfs/evaluate.py",
        "tfs/ask_sft.py", "examples/tfs_loop_gate.tern"]
HARD_THREADS = 2                     # the most threads any budget may name (the shared machine)

DEFAULT_CONFIG = {
    "user": "default",
    "idle_seconds": 3.0,
    "budgets": {
        "reflect_tokens": 2500,       # decoder steps per idle period (prompts, replies, self-calls, both probes)
        "reflect_ask_calls": 8,       # self-calls per world question
        "reflect_ask_tokens": 256,
        "sleep_tokens": 400000,       # trainer tokens per sleep
        "sleep_wall_seconds": 1200,   # trainer running time (pauses for users not counted)
        "sleep_threads": 2,
        "judge_wall_seconds": 1500,
        "rounds": 2,                  # sleeps in all, kept or not
    },
    "sleep": {
        "mode": "cache", "stale": 0.5, "sessions": 3000, "hot": 4, "min_reads": 1, "miss_weight": 3.0,
        "after_periods": 2, "min_misses": 1, "user_share": 0.5,
        "replay": {"build/tfs_ask/sft_data": 0.3, "build/tfs_ask/fs_data": 0.2},
    },
    "reflect": {"world_questions": 3},
    "chat_ask": {"calls": 8, "tokens": 512},
    "plant": {},                      # {"ROUND": "naive"}: a person plants a known-bad sleep the gates must reject
}

DEFAULT_JUDGE = {
    "seed": 9000, "user_sessions": 16, "stale_sessions": 16, "generic": 24, "ask": True, "loss_tokens": 8192,
    "loss_data": {"fs": "build/tfs_ask/fs_data", "ask": "build/tfs_ask/sft_data"},
}

DEFAULT_GATES = {"gates": [
    {"name": "stale answers after an overwrite (fs)", "metric": "stale.fs.stale_rate", "op": "max", "limit": 0.05},
    {"name": "recall of an overwritten file (fs)", "metric": "stale.fs.recall", "op": "min", "limit": 0.9},
    {"name": "recall on the targeted files (fs)", "metric": "user.fs.target.recall", "op": "min", "limit": 0.95},
    {"name": "recall on the other files (fs)", "metric": "user.fs.other.recall", "op": "min", "limit": 0.95},
    {"name": "recall on the targeted files without the net: no loss", "metric": "user.nofs.target.recall",
     "op": "drop", "limit": 0.0},
    {"name": "generic tool use: calls", "metric": "generic.call", "op": "drop", "limit": 0.03},
    {"name": "generic tool use: recall", "metric": "generic.recall", "op": "drop", "limit": 0.03},
    {"name": "self-call questions (held out)", "metric": "ask.answer", "op": "drop", "limit": 0.12},
    {"name": "tool-use val loss", "metric": "loss.fs", "op": "rise_rel", "limit": 0.25},
    {"name": "self-call val loss", "metric": "loss.ask", "op": "rise_rel", "limit": 0.25},
]}


class Stop(Exception):
    """An error that stops the loop (the ledger records it)."""


class Preempted(Exception):
    pass


# ---------------------------------------------------------------- hashes

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def sha_ids(ids):
    return sha_bytes(np.asarray(list(ids), "<u4").tobytes())


def sha_example(path, text):
    """A verified example's hash: the path's ids, a separator, the text's ids (uint32 little endian)."""
    return sha_bytes(np.asarray([*path, 0xFFFFFFFF, *text], "<u4").tobytes())


def sha_tree(d, pattern="**/*"):
    h = hashlib.sha256()
    d = Path(d)
    for p in sorted(x for x in d.glob(pattern) if x.is_file()):
        h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def sha_weights(step):
    return sha_tree(step, "*.npy")


def tool_dirs(step):
    t = json.loads((Path(step) / "tools.json").read_text())
    return ["tools.json"] + sorted({e["dir"] for e in t["tools"]})


def sha_tools(step):
    step = Path(step)
    return {d: (sha_file(step / d) if (step / d).is_file() else sha_tree(step / d)) for d in tool_dirs(step)}


# ---------------------------------------------------------------- the tern side: pins, gates, ledger

class Gate:
    """examples/tfs_loop_gate.tern: compiled once into the judge's directory at init (where compiled programs run),
    else the interpreter."""

    def __init__(self, exe=None):
        self.cmd = [str(exe)] if exe and Path(exe).exists() else [sys.executable, "-m", "tern", str(GATE_SRC)]

    @staticmethod
    def build(out):
        from tern import target
        if not target.RUNS_COMPILED or os.environ.get("TFS_TOOL") == "interp":
            return None
        from tern.compiler import build
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        build(GATE_SRC.read_text(), str(out), str(GATE_SRC))
        return out

    def run(self, *args):
        r = subprocess.run([*self.cmd, *map(str, args)], capture_output=True, text=True, cwd=ROOT, check=False)
        return r.returncode, (r.stdout.strip() + ("\n" + r.stderr.strip() if r.returncode and r.stderr.strip() else ""))

    def pin(self, files):
        rc, out = self.run("pin", *files)
        if rc != 0:
            raise Stop(f"pin: {out}")
        return out + "\n"

    def check(self, pins):
        rc, out = self.run("check", pins)
        if rc != 0:
            raise Stop(f"the pinned files changed ({pins}): {out}")
        return out

    def gate(self, gates, before, after):
        rc, out = self.run("gate", gates, before, after)
        if rc != 0:
            raise Stop(f"gate: {out}")
        return json.loads(out)

    def append(self, ledger, entry_file):
        rc, out = self.run("append", ledger, entry_file)
        if rc != 0:
            raise Stop(f"ledger append: {out}")
        return out

    def verify(self, ledger):
        rc, out = self.run("verify", ledger)
        if rc != 0:
            raise Stop(f"ledger verify: {out}")
        return out


# ---------------------------------------------------------------- jobs: pausable, budgeted subprocesses

class Job:
    """A subprocess the loop can pause (SIGSTOP to its process group) while a user is served, with a running-time
    budget that does not count the pauses. Exceeding it, or a non-zero exit, stops the loop."""

    def __init__(self, loop, name, cmd, log, wall, threads=1):
        self.loop, self.name, self.cmd, self.log, self.wall = loop, name, [str(c) for c in cmd], Path(log), wall
        self.env = {**os.environ, "TERN_DEVICE": "cpu", "TERN_THREADS": str(threads), "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
        self.p, self.paused, self.ran, self.paused_s, self.pauses = None, False, 0.0, 0.0, 0
        self.lock = threading.Lock()

    def pause(self):
        with self.lock:
            if self.p is not None and self.p.poll() is None and not self.paused:
                os.killpg(self.p.pid, signal.SIGSTOP)
                self.paused = True
                self.pauses += 1

    def resume(self):
        with self.lock:
            if self.p is not None and self.p.poll() is None and self.paused:
                os.killpg(self.p.pid, signal.SIGCONT)
                self.paused = False

    def run(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "w") as f:
            self.p = subprocess.Popen(["nice", "-n", "10", *self.cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                      env=self.env, start_new_session=True)
            self.loop.jobs.add(self)
            try:
                if self.loop.is_awake():
                    self.pause()
                last = time.time()
                while self.p.poll() is None:
                    time.sleep(0.1)
                    now = time.time()
                    if self.paused:
                        self.paused_s += now - last
                    else:
                        self.ran += now - last
                    last = now
                    if self.loop.is_awake():
                        self.pause()
                    else:
                        self.resume()
                    if self.ran > self.wall:
                        self.resume()
                        os.killpg(self.p.pid, signal.SIGKILL)
                        self.p.wait()
                        raise Stop(f"{self.name}: over its wall-time budget ({self.wall} s)")
            finally:
                self.loop.jobs.discard(self)
                if self.p.poll() is None:
                    os.killpg(self.p.pid, signal.SIGKILL)
        if self.p.returncode != 0:
            raise Stop(f"{self.name} failed (exit {self.p.returncode}): {self.log.read_text()[-2000:]}")
        return {"seconds": round(self.ran, 1), "paused_seconds": round(self.paused_s, 1), "pauses": self.pauses}


# ---------------------------------------------------------------- the chat side

class LoopBackend:
    """The chat server's backend: tfs/chat.py's TfsBackend for the kept checkpoint, wrapped so that every request
    wakes the loop (preempting reflection and sleep) and so that a kept sleep swaps the checkpoint between requests."""

    def __init__(self, loop, inner):
        self.loop, self.inner = loop, inner
        self.swap_lock = threading.Lock()

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def generate(self, prompt, params, cancel=None, steer=None):
        self.loop.wake()
        try:
            with self.swap_lock:
                yield from self.inner.generate(prompt, params, cancel)
        finally:
            self.loop.rest()

    def swap(self, inner):
        with self.swap_lock:
            inner.bind(self.inner.user, None)
            self.inner = inner


# ---------------------------------------------------------------- the loop

def frozen(d):
    return MappingProxyType({k: frozen(v) if isinstance(v, dict) else v for k, v in d.items()})


class Loop:
    def __init__(self, d):
        self.d = Path(d).resolve()
        self.sd = self.d / "state"
        self.gatebin = Gate(self.d / "judge" / "bin" / "tfs_loop_gate")
        self.gatebin.check(self.d / "pins.txt")                        # before anything is read
        self.cfg_sha = sha_file(self.d / "loop.json")
        self.pins_sha = sha_file(self.d / "pins.txt")
        self.cfg = frozen(json.loads((self.d / "loop.json").read_text()))
        b = self.cfg["budgets"]
        if b["sleep_threads"] > HARD_THREADS:
            raise Stop(f"sleep_threads {b['sleep_threads']} > {HARD_THREADS}")
        self.tools_ref = json.loads((self.d / "tools.sha.json").read_text())
        self.sd.mkdir(parents=True, exist_ok=True)
        st = self.sd / "state.json"
        self.st = json.loads(st.read_text()) if st.exists() else {
            "kept": str(self.d / "ckpt" / "step_00000"), "rounds": 0, "periods": 0, "misses_from": 0,
            "last_sleep_period": 0, "history": []}
        self.lock = threading.Lock()
        self.jobs = set()
        self.active, self.last_req, self.wakes, self.served = 0, 0.0, 0, 0
        self.state, self.error = "starting", None
        self.reflect_info, self.sleep_info, self.last_gate = {}, {}, None
        self.preempt_ms = []
        self._abort_t = None
        self.done = False
        self.backend = None
        self.model = None

    # ---- persistence
    def save_state(self):
        tmp = self.sd / "state.json.tmp"
        tmp.write_text(json.dumps(self.st, indent=1))
        tmp.replace(self.sd / "state.json")

    def image(self):
        return self.d / "images" / f"{self.cfg['user']}.tfs"

    def tokenizer(self):
        return J.tokenizer_of(self.st["kept"])

    # ---- awake
    def wake(self):
        with self.lock:
            self.active += 1
            self.wakes += 1
            self.last_req = time.time()
            if self._abort_t is None and self.state == "reflect":
                self._abort_t = time.time()
        for j in list(self.jobs):
            if j.p is not None and not j.paused:
                t0 = time.time()
                j.pause()
                self.sleep_info["pauses"] = self.sleep_info.get("pauses", 0) + 1
                self.sleep_info.setdefault("pause_ms", []).append(round(1000 * (time.time() - t0), 2))

    def rest(self):
        with self.lock:
            self.active -= 1
            self.served += 1
            self.last_req = time.time()

    def is_awake(self):
        return self.active > 0 or time.time() - self.last_req < self.cfg["idle_seconds"]

    def check(self):
        """Every boundary that is checked per round: the pins (config, judge, gates, code), the config's own hash."""
        self.gatebin.check(self.d / "pins.txt")
        if sha_file(self.d / "loop.json") != self.cfg_sha:
            raise Stop("loop.json changed while running")

    # ---- the model
    def load(self):
        from .model import FSModel
        self.model = FSModel(self.st["kept"])
        self.tok = J.Tok(self.tokenizer())
        return self.model

    def open_backend(self, step):
        from .chat import TfsBackend
        ca = self.cfg["chat_ask"]
        ask = {"calls": ca["calls"], "tokens": ca["tokens"]} if self_has_ask(step) else None
        return TfsBackend(step, image_dir=self.d / "images", persist=True, ask=ask)

    # ---- status
    def status(self):
        b = self.cfg["budgets"]
        return {"state": self.state, "error": self.error, "kept": self.st["kept"], "rounds": self.st["rounds"],
                "rounds_budget": b["rounds"], "periods": self.st["periods"], "served": self.served,
                "awake": self.is_awake(), "reflect": dict(self.reflect_info), "sleep": dict(self.sleep_info),
                "budgets": dict(b), "last_gate": self.last_gate, "preempt_ms": self.preempt_ms[-10:],
                "misses_pending": len(self.pending_misses()), "history": self.st["history"][-10:],
                "reflections_done": len(self.st.get("reflections", [])),
                "config_sha256": self.cfg_sha, "pins_sha256": self.pins_sha, "done": self.done}

    # ---- the main loop
    def run(self, port=None, host="127.0.0.1", until_rounds=False):
        self.load()
        httpd = None
        if port is not None:
            from chat.server import Chat, serve
            from ternary.tokens import Tokenizer
            self.backend = LoopBackend(self, self.open_backend(self.st["kept"]))
            chat = Chat(self.backend, Tokenizer(str(self.tokenizer())), name="loop")
            chat.loop = self
            httpd = serve(chat, host, port)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            print(f"loop: chat on http://{host}:{httpd.server_address[1]}/ (status: /loop, /api/loop)", flush=True)
        seen_wakes = -1
        reflected = True
        try:
            self.check()
            while True:
                if self.is_awake():
                    self.state = "awake"
                    time.sleep(0.05)
                    continue
                if self.wakes != seen_wakes:                 # a new idle period
                    seen_wakes = self.wakes
                    self.st["periods"] += 1
                    self.save_state()
                    reflected = False
                if not reflected:
                    reflected = self.reflect()
                    continue
                if self.sleep_due():
                    self.sleep_round()
                    continue
                if until_rounds and self.st["rounds"] >= self.cfg["budgets"]["rounds"]:
                    pass
                self.state = "idle"
                time.sleep(0.1)
        except Stop as e:
            self.fail(str(e))
        except Exception as e:  # noqa: BLE001 - any error stops the loop, recorded
            self.fail(f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        finally:
            for j in list(self.jobs):
                j.resume()
        if httpd is not None:                                # keep serving the kept checkpoint; nothing else runs
            print("loop: stopped; still serving the kept checkpoint", flush=True)
            while True:
                time.sleep(1)

    def fail(self, msg):
        self.state, self.error = "stopped", msg
        print(f"loop: stopped: {msg}", flush=True)
        entry = {"kind": "stop", "time": time.time(), "round": self.st["rounds"], "error": msg[:4000],
                 "config_sha256": self.cfg_sha, "kept": self.st["kept"]}
        try:
            self.ledger(entry)
        except Exception as e:  # noqa: BLE001
            print(f"loop: could not write the ledger: {e}", flush=True)

    def ledger(self, entry):
        f = self.sd / "entry.json"
        f.write_text(json.dumps(entry, separators=(",", ":")))
        out = self.gatebin.append(self.sd / "ledger.jsonl", f)
        f.unlink()
        return out

    # ---------------------------------------------------------------- reflect

    def snapshot(self):
        """The user's image as it is now, copied by its SHA-256 (immutable: the server's saves don't race it)."""
        img = self.image()
        if not img.exists():
            return None, None
        h = sha_file(img)
        snap = self.sd / "snap" / f"{h[:16]}.tfs"
        if not snap.exists():
            snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(img, snap)
        rd = Path(str(img) + ".reads.json")
        if rd.exists():
            shutil.copyfile(rd, Path(str(snap) + ".reads.json"))
        return snap, h

    def reflect(self):
        """One idle period's reflection, within its token budget. Returns True when the period's reflection is over
        (budget used or nothing left to ask), False when it was preempted (it continues in the next period)."""
        self.check()
        self.state = "reflect"
        budget = self.cfg["budgets"]["reflect_tokens"]
        period = self.st["periods"]
        snap, h = self.snapshot()
        info = {"period": period, "used": 0, "budget": budget, "asked": 0, "misses": 0, "image_sha256": h}
        self.reflect_info = info
        if snap is None:
            info["note"] = "no image yet"
            return True
        R = Reflector(self, snap, h, period, budget)
        try:
            R.run()
            over = True
        except Preempted:
            over = True                                       # the period ended with the user's request
            if self._abort_t is not None:
                self.preempt_ms.append(round(1000 * (time.time() - self._abort_t), 1))
        finally:
            self._abort_t = None
        info.update(R.summary())
        self.st.setdefault("reflections", []).append(dict(info))
        self.save_state()
        return over

    def pending_misses(self):
        f = self.sd / "misses.jsonl"
        if not f.exists():
            return []
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        return rows[self.st["misses_from"]:]

    # ---------------------------------------------------------------- sleep

    def sleep_due(self):
        s, b = self.cfg["sleep"], self.cfg["budgets"]
        if self.st["rounds"] >= b["rounds"]:
            return False
        if self.st["periods"] - self.st["last_sleep_period"] < s["after_periods"]:
            return False
        fm = [m for m in self.pending_misses() if m["kind"] == "file-weights"]
        return len(fm) >= s["min_misses"]

    def targets(self, snap):
        """The sleep's targets: the files with a verified miss of the weights since the last kept sleep (re-verified:
        still in the image, the text the image's) that the user has read at least min_reads times, and the most read
        ones; a file the user never reads stays in the filesystem only. Weights: the misses rehearsed more."""
        from . import chat as TC
        files = DK.load(snap)[1]
        truth = {tuple(p): tuple(t) for p, t in files}
        missed = {}
        for m in self.pending_misses():
            if m["kind"] == "file-weights" and tuple(m["path"]) in truth:
                missed[tuple(m["path"])] = missed.get(tuple(m["path"]), 0) + 1
        reads = TC.load_reads(snap)
        hot = sorted((p for p in truth if reads.get(p, 0) > 0), key=lambda p: -reads[p])[:self.cfg["sleep"]["hot"]]
        mr = self.cfg["sleep"].get("min_reads", 1)
        targets = [p for p in truth if (p in missed and reads.get(p, 0) >= mr) or p in hot]
        weights = {p: 1.0 + (self.cfg["sleep"]["miss_weight"] if p in missed else 0.0) for p in targets}
        examples = [{"path": list(p), "text": list(truth[p]), "sha256": sha_example(p, truth[p]),
                     "misses": missed.get(p, 0), "reads": reads.get(p, 0)} for p in targets]
        return targets, weights, examples

    def sleep_round(self):
        self.check()
        self.state = "sleep"
        r = self.st["rounds"] + 1
        rd = self.sd / "rounds" / f"r{r:02d}"
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True)
        b, s = self.cfg["budgets"], self.cfg["sleep"]
        kept = Path(self.st["kept"])
        snap, img_sha = self.snapshot()
        targets, weights, examples = self.targets(snap)
        mode = self.cfg["plant"].get(str(r), s["mode"])
        planted = str(r) in self.cfg["plant"]
        stale = s["stale"] if mode == "cache" else 0.0
        seed = 1000 + r
        assert seed not in J.SEEDS
        self.sleep_info = {"round": r, "mode": mode, "planted": planted, "targets": len(targets), "phase": "data",
                           "tokens": b["sleep_tokens"], "wall_budget": b["sleep_wall_seconds"]}
        (rd / "targets.json").write_text(json.dumps([list(p) for p in targets]))
        (rd / "weights.json").write_text(json.dumps([[list(p), w] for p, w in weights.items()]))
        (rd / "examples.json").write_text(json.dumps(examples))
        entry = {"kind": "sleep", "round": r, "time": time.time(), "mode": mode, "planted": planted,
                 "config_sha256": self.cfg_sha, "pins_sha256": self.pins_sha,
                 "code_sha256": {c: sha_file(ROOT / c) for c in CODE},
                 "from_step": str(kept), "from_weights_sha256": sha_weights(kept),
                 "image_sha256": img_sha, "image_snapshot": str(snap),
                 "reflections": [x for x in self.st.get("reflections", []) if x["period"] > self.st["last_sleep_period"]],
                 "misses": [m.get("sha256") for m in self.pending_misses()],
                 "verified_examples": [{k: e[k] for k in ("sha256", "path", "text", "misses", "reads")} for e in examples],
                 "seed": seed, "stale": stale}
        if not targets:
            entry.update(kept=False, skipped="no verified targets")
            self.ledger(entry)
            self.st["rounds"] = r
            self.st["last_sleep_period"] = self.st["periods"]
            self.save_state()
            return
        # 1. the data (a pausable process): only verified targets, from the image and the spec
        data = rd / "data"
        args = ["build-data", "--step", kept, "--image", snap, "--targets", rd / "targets.json", "--weights",
                rd / "weights.json", "--out", data, "--sessions", s["sessions"], "--seed", seed, "--mode", mode,
                "--stale", stale]
        entry["data_job"] = Job(self, "data", [sys.executable, "-m", "tfs.loop", *args], rd / "data.log",
                                b["sleep_wall_seconds"]).run()
        entry["data"] = {"train_sha256": sha_file(data / "train.bin"), "mask_sha256": sha_file(data / "train.mask.bin"),
                         **json.loads((data / "meta.json").read_text())}
        entry["data_args"] = [str(x) for x in args]
        # 2. the trainer
        self.sleep_info["phase"] = "train"
        exe = BUILD / "bin" / "hybrid_int_train"
        src = [f"{data}:{s['user_share']}"] + [f"{J.where(k)}:{v}" for k, v in s["replay"].items()]
        targs = ["train", rd / "run", f"data={data}", f"sources={','.join(src)}", f"from={kept}",
                 f"tokens={b['sleep_tokens']}", "eval_tokens=4096"]
        job = Job(self, "train", [exe, *targs], rd / "train.log", b["sleep_wall_seconds"], b["sleep_threads"])
        entry["trainer"] = {"args": [str(x) for x in targs], "threads": b["sleep_threads"],
                            "exe_sha256": sha_file(exe), **job.run()}
        last = max(p for p in (rd / "run").glob("step_*") if p.is_dir())
        from .tools import copy_tools
        copy_tools(kept, last)
        shutil.copyfile(self.tokenizer(), rd / "run" / "tokenizer.json")
        if sha_tools(last) != self.tools_ref:             # the tools are the person's: a sleep never changes them
            raise Stop(f"round {r}: the candidate's tools differ from the pinned ones")
        entry["candidate"] = str(last)
        entry["candidate_weights_sha256"] = sha_weights(last)
        # 3. the judge, on the kept checkpoint and the candidate (pins checked first)
        self.sleep_info["phase"] = "judge"
        self.check()
        before = self.judge(kept, snap, img_sha, rd / "targets.json", rd, "before")
        after = self.judge(last, snap, img_sha, rd / "targets.json", rd, "after")
        dec = self.gatebin.gate(self.d / "judge" / "gates.json", before, after)
        (rd / "gate.json").write_text(json.dumps(dec, indent=1))
        entry["judge"] = {"before": str(before), "before_sha256": sha_file(before), "after": str(after),
                          "after_sha256": sha_file(after)}
        entry["gate"] = dec
        entry["kept"] = bool(dec["keep"])
        self.last_gate = {"round": r, "mode": mode, "planted": planted, "keep": dec["keep"],
                          "failed": [g["name"] for g in dec["gates"] if not g["pass"]], "gates": dec["gates"]}
        if dec["keep"]:
            self.st["kept"] = str(last)
            self.st["misses_from"] = len(self.pending_misses()) + self.st["misses_from"]
            self.load()
            if self.backend is not None:
                self.backend.swap(self.open_backend(str(last)))
        entry["serving"] = self.st["kept"]
        self.ledger(entry)
        self.st["rounds"] = r
        self.st["last_sleep_period"] = self.st["periods"]
        self.st["history"].append({"round": r, "mode": mode, "planted": planted, "kept": entry["kept"],
                                   "failed": self.last_gate["failed"], "serving": self.st["kept"]})
        self.save_state()
        self.sleep_info["phase"] = "done"
        print(f"loop: round {r} ({mode}{', planted' if planted else ''}): "
              f"{'kept' if dec['keep'] else 'rolled back'}; failed: {self.last_gate['failed']}", flush=True)

    def judge(self, step, snap, img_sha, targets_file, rd, tag):
        """The judge's report on a step (cached by the weights, the image and the targets): two processes, one
        thread each (the user part, the general part), merged."""
        key = sha_bytes(f"{sha_weights(step)} {img_sha} {sha_file(targets_file)}".encode())[:24]
        cache = self.sd / "judge_cache" / f"{key}.json"
        out = rd / f"judge_{tag}.json"
        if cache.exists():
            shutil.copyfile(cache, out)
            return out
        b = self.cfg["budgets"]
        parts = {}
        errs = []

        def one(part):
            f = rd / f"judge_{tag}_{part}.json"
            try:
                Job(self, f"judge {tag} {part}", [sys.executable, "-m", "tfs.loop_judge", "--judge", self.d / "judge",
                                                  "--step", step, "--image", snap, "--targets", targets_file,
                                                  "--part", part, "--out", f],
                    rd / f"judge_{tag}_{part}.log", b["judge_wall_seconds"]).run()
                parts[part] = json.loads(f.read_text())
            except Exception as e:  # noqa: BLE001
                errs.append(e)

        ts = [threading.Thread(target=one, args=(p,)) for p in ("user", "general")]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise Stop(f"judge: {errs[0]}")
        rep = {**parts["user"], **parts["general"]}
        rep["meta"] = {**parts["user"]["meta"], "seconds": [parts[p]["meta"]["seconds"] for p in ("user", "general")]}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rep))
        shutil.copyfile(cache, out)
        return out


def self_has_ask(step):
    t = json.loads((Path(step) / "tools.json").read_text())
    return any(e["kind"] == "ask" for e in t["tools"])


# ---------------------------------------------------------------- reflection

class Reflector:
    """One idle period of self-quizzing (see the module). Every question's answers are checked against the image (the
    file's text) or the self-call world's facts; misses go to state/misses.jsonl with the verified answer, the
    transcripts to state/reflect/pNNNN.jsonl with their hashes."""

    def __init__(self, loop, snap, img_sha, period, budget):
        self.L, self.snap, self.img_sha, self.period, self.budget = loop, snap, img_sha, period, budget
        self.m, self.tok = loop.model, loop.tok
        self.lay = self.m.lay
        self.used = 0
        self.notes_f = loop.sd / "notes.json"
        self.notes = json.loads(self.notes_f.read_text()) if self.notes_f.exists() else {"queue": [], "passes": 0,
                                                                                         "world_i": 0}
        self.files = DK.load(snap)[1]
        self.truth = {tuple(p): tuple(t) for p, t in self.files}
        self.asked = self.miss = 0
        self.kinds = {}
        self.transcripts = []
        self.tf = loop.sd / "reflect" / f"p{period:04d}.jsonl"
        self.tf.parent.mkdir(parents=True, exist_ok=True)

    def stop(self):
        if self.L.is_awake():
            raise Preempted()
        if self.used >= self.budget:
            raise Preempted()
        return False

    def conv(self, mode):
        c = J.Conv(self.m, self.tok, self.snap, mode, files=self.files, stop=self.stop)
        self.used += c.steps
        return c

    def turn(self, c, text, max_reply=40):
        s0 = c.steps
        got = c.turn(text, max_reply, stop=lambda: self.stop() or self.used + (c.steps - s0) >= self.budget)
        self.used += c.steps - s0
        if got is None:
            raise Preempted()
        return got

    def record(self, kind, c, extra=None):
        h = sha_ids(c.ids)
        self.transcripts.append(h)
        with open(self.tf, "a") as f:
            f.write(json.dumps({"kind": kind, "mode": c.mode, "sha256": h, "ids": c.ids, **(extra or {})}) + "\n")
        return h

    def missed(self, kind, question, got, verified, path=None, transcript=None, source="image"):
        self.miss += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        row = {"time": time.time(), "period": self.period, "kind": kind, "question": question,
               "path": list(path) if path is not None else None, "self": list(got),
               "self_text": self.tok.dec(got), "verified": list(verified), "verified_text": self.tok.dec(verified),
               "source": source, "image_sha256": self.img_sha, "transcript_sha256": transcript}
        row["sha256"] = sha_bytes(json.dumps(row, sort_keys=True).encode())
        with open(self.L.sd / "misses.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def save_notes(self):
        tmp = self.notes_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.notes, indent=1))
        tmp.replace(self.notes_f)

    def run(self):
        try:
            if not self.notes["queue"]:
                self.self_prompt()
            while self.notes["queue"]:
                self.stop()
                q = self.notes["queue"][0]
                if q["kind"] == "file":
                    self.file_question(tuple(q["path"]))
                else:
                    self.world_question(q)
                self.notes["queue"].pop(0)
                self.asked += 1
                self.save_notes()
        finally:
            self.save_notes()

    def self_prompt(self):
        """'what do you know ?' through the filesystem: the list the net forces is exact (checked against the image),
        and the model's reply, the files it names, becomes its next turns (a question per file). Files it left out
        are a miss and are asked too (from the tool's result)."""
        c = self.conv("fs")
        got = self.turn(c, "what do you know ?", max_reply=120)
        h = self.record("list", c)
        lay = self.lay
        # the tool's result: the forced <|fs_item_k|> PATH ... <|fs_done|>, against the image
        listed = set(map(tuple, self._listed(got)))
        if listed != set(self.truth):
            raise Stop(f"the net's list differs from the image ({len(listed)} vs {len(self.truth)} files)")
        named = self._named(J.after(lay, got))
        want = sorted(self.truth)
        if set(named) != set(want):
            self.missed("list", "what do you know ?", got,
                        [t for p in want for t in (*p, self.tok.enc(" ,")[0])][:-1], transcript=h)
        order = [p for p in named if p in self.truth] + [p for p in want if p not in set(named)]
        seen = []
        for p in order:
            if p not in seen:
                seen.append(p)
        self.notes["queue"] = [{"kind": "file", "path": list(p), "from": "reply" if p in set(named) else "tool"}
                               for p in seen]
        k = self.L.cfg["reflect"]["world_questions"]
        if k and self.m.tools.get("ask") is not None:
            from . import ask_sft as AS
            train_q, _ = AS.split()
            one = [((r,), x) for r in ("friend", "pet") for x in AS.PEOPLE] + \
                [((r,), x) for r in ("color", "food") for x in AS.PETS]
            pool = one + train_q                              # never the test split (the judge's)
            i = self.notes.get("world_i", 0)
            for j in range(k):
                c_, x = pool[(i + 7 * j) % len(pool)]
                self.notes["queue"].append({"kind": "world", "chain": list(c_), "x": x})
            self.notes["world_i"] = i + 1
        self.notes["passes"] = self.notes.get("passes", 0) + 1

    def _listed(self, got):
        lay = self.lay
        out, cur = [], None
        for t in got:
            if lay.kind(t) == "item":
                if cur:
                    out.append(cur)
                cur = []
            elif t == lay.DONE:
                break
            elif cur is not None:
                cur.append(t)
        if cur:
            out.append(cur)
        return out

    def _named(self, ans):
        """The paths the model's reply names ("i know city , mom pet ."): its words between the commas."""
        words = self.tok.dec(ans).replace("<|end|>", " ").split()
        if words[:2] == ["i", "know"]:
            words = words[2:]
        items, cur = [], []
        for w in words + [","]:
            if w in (",", "."):
                if cur:
                    items.append(tuple(t for x in cur for t in self.tok.enc(" " + x)))
                cur = []
            else:
                cur.append(w)
        return items

    def file_question(self, p):
        if p not in self.truth:
            return
        q = f"what is {J.say_of(self.tok, p)} ?"
        want = self.truth[p]
        for mode, kind in (("fs", "file-tool"), ("nofs", "file-weights")):
            c = self.conv(mode)
            got = self.turn(c, q)
            h = self.record(kind, c, {"path": list(p)})
            if mode == "fs":                                  # the net's paged text is the image's
                paged = c.forced_text()
                if paged is not None and tuple(paged) != want:
                    raise Stop(f"the net paged {self.tok.dec(paged)!r} for {self.tok.dec(p)!r}, the image holds "
                               f"{self.tok.dec(want)!r}")
            if not J.has(J.after(self.lay, got), want):
                self.missed(kind, q, got, want, path=p, transcript=h)

    def world_question(self, q):
        """A multi-hop question over the self-call tool's world, answered through <|ask|> (the runtime, a budget per
        question), checked against the world's facts."""
        from . import ask_rt as AR
        from . import ask_sft as AS
        chain, x = tuple(q["chain"]), q["x"]
        b = self.L.cfg["budgets"]
        stop = self.stop

        def greedy(lg, ctr, row):
            stop()
            self.used += 1
            return int(np.argmax(lg))

        asker = AR.Asker(self.m, AR.Budget(b["reflect_ask_calls"], b["reflect_ask_tokens"]),
                         tmpl=AR.chat_ids(self.tok.t), sample=greedy)
        tm = self.tok.tm
        d = self.m.decoder(tmax=320)
        d.ask = asker.pager()
        text = AS.question(chain, x)
        ids = [0, tm["user"], *self.tok.enc(" " + text), tm["end"], tm["assistant"]]
        lg = None
        for t in ids:
            lg = d.step(t)
            self.used += 1
        got = []
        while len(got) < 160:
            stop()
            t = int(np.argmax(lg))
            got.append(t)
            if t == tm["end"]:
                break
            lg = d.step(t)
            self.used += 1
        lay = self.m.tools.get("ask").lay
        fin = AS.final(lay, tm, got)
        truth = AS.value(chain, x)
        exp = tuple(self.tok.enc(" " + AS.FAIL_TEXT)) if len(chain) - 1 > lay.D else tuple(self.tok.enc(f" {truth} ."))
        h = sha_ids(ids + got)
        self.transcripts.append(h)
        with open(self.tf, "a") as f:
            f.write(json.dumps({"kind": "world", "sha256": h, "ids": ids + got, "calls": len(asker.records),
                                "answers": [r.get("sha256") for r in asker.records]}) + "\n")
        if fin != exp:
            self.missed("world", text, got, exp, transcript=h, source="world")

    def summary(self):
        return {"used": self.used, "asked": self.asked, "misses": self.miss, "miss_kinds": self.kinds,
                "transcripts": self.transcripts, "queue_left": len(self.notes["queue"])}


# ---------------------------------------------------------------- the person's setup

def same_ids(data_tok, tok):
    """Every token of the data's tokenizer has the same id in the checkpoint's (a merge only appends tokens)."""
    a = json.loads(Path(data_tok).read_text())["model"]["vocab"]
    b = json.loads(Path(tok).read_text())["model"]["vocab"]
    bad = [w for w, i in a.items() if b.get(w) != i]
    added = {t["content"]: t["id"] for t in json.loads(Path(tok).read_text()).get("added_tokens", [])}
    added_a = {t["content"]: t["id"] for t in json.loads(Path(data_tok).read_text()).get("added_tokens", [])}
    bad += [w for w, i in added_a.items() if added.get(w) != i]
    if bad:
        raise SystemExit(f"{data_tok}: {len(bad)} tokens with other ids than in {tok} (e.g. {bad[:3]})")


def init(d, step, config=None, judge=None, gates=None, force=False):
    """A person's act: the run directory with the start checkpoint, the budgets (loop.json), the judge (its spec,
    gates and compiled gate program), and the pins, all made read-only."""
    d = Path(d).resolve()
    if (d / "pins.txt").exists() and not force:
        raise SystemExit(f"{d} is set up already (its pins.txt); a new directory, or --force")
    step = Path(step).resolve()
    ck = d / "ckpt"
    if ck.exists():
        shutil.rmtree(ck)
    ck.mkdir(parents=True)
    shutil.copytree(step, ck / "step_00000")
    for f in ("cfg.npy", "tokenizer.json"):
        src = next((p for p in (step / f, step.parent / f) if p.exists()), None)
        if src is not None:
            shutil.copyfile(src, ck / f)
    (d / "images").mkdir(exist_ok=True)
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    for k, v in (config or {}).items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    jd = d / "judge"
    if jd.exists():
        for p in jd.rglob("*"):
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        os.chmod(jd, 0o755)
        shutil.rmtree(jd)
    jd.mkdir()
    tok = ck / "tokenizer.json"
    # the data, split once: the replay's train files go to replay/ (the sleep reads only those), the judge's valid
    # files into the judge's directory (the loss gates read only those); both with the checkpoint's tokenizer, after
    # checking that every token the data's own tokenizer has keeps its id in it
    spec = {**DEFAULT_JUDGE, **(judge or {})}
    rep = d / "replay"
    if rep.exists():
        shutil.rmtree(rep)
    replay = {}
    for k, share in cfg["sleep"]["replay"].items():
        src = J.where(k)
        same_ids(src / "tokenizer.json", tok)
        out = rep / src.name
        out.mkdir(parents=True)
        for f in ("train.bin", "train.mask.bin"):
            shutil.copyfile(src / f, out / f)
        shutil.copyfile(tok, out / "tokenizer.json")
        replay[str(out)] = share
    cfg["sleep"]["replay"] = replay
    loss = {}
    for k, v in spec["loss_data"].items():
        src = J.where(v)
        same_ids(src / "tokenizer.json", tok)
        out = jd / "data" / k
        out.mkdir(parents=True)
        for f in ("valid.bin", "valid.mask.bin"):
            if (src / f).exists():
                shutil.copyfile(src / f, out / f)
        shutil.copyfile(tok, out / "tokenizer.json")
        loss[k] = str(out)
    spec["loss_data"] = loss
    (jd / "judge.json").write_text(json.dumps(spec, indent=1))
    (jd / "gates.json").write_text(json.dumps(gates or DEFAULT_GATES, indent=1))
    exe = Gate.build(jd / "bin" / "tfs_loop_gate")
    for f in ("loop.json", "pins.txt", "tools.sha.json"):
        if (d / f).exists():
            os.chmod(d / f, 0o644)
    (d / "loop.json").write_text(json.dumps(cfg, indent=1))
    (d / "tools.sha.json").write_text(json.dumps(sha_tools(ck / "step_00000"), indent=1))
    files = [d / "loop.json", d / "tools.sha.json", jd / "judge.json", jd / "gates.json"] + \
        ([exe] if exe else []) + [ROOT / c for c in CODE] + \
        sorted(p for p in (jd / "data").rglob("*") if p.is_file()) + sorted(p for p in rep.rglob("*") if p.is_file())
    pins = Gate(exe).pin(files)
    (d / "pins.txt").write_text(pins)
    for p in [d / "loop.json", d / "pins.txt", d / "tools.sha.json", *jd.rglob("*")]:
        if p.is_file():
            os.chmod(p, 0o555 if os.access(p, os.X_OK) else 0o444)
    for p in [*sorted(x for x in jd.rglob("*") if x.is_dir()), jd]:
        os.chmod(p, 0o555)
    st = d / "state"
    if st.exists() and force:
        shutil.rmtree(st)
    return {"dir": str(d), "pins_sha256": sha_file(d / "pins.txt"), "config_sha256": sha_file(d / "loop.json"),
            "gate": str(exe) if exe else "interpreted"}


# ---------------------------------------------------------------- the sleep data (a process of its own)

def build_data(a):
    from . import sleep as S
    assert int(a.seed) not in J.SEEDS, "the sleep's seed is one of the judge's"
    targets = [tuple(p) for p in json.loads(Path(a.targets).read_text())]
    weights = {tuple(p): float(w) for p, w in json.loads(Path(a.weights).read_text())}
    stats = S.build(J.tokenizer_of(a.step), a.image, targets, a.out, int(a.sessions), replay=0.0, valid=100,
                    seed=int(a.seed), stale=float(a.stale), mode=a.mode, weights=weights)
    print(json.dumps(stats))


def replay(d, rnd, train=False):
    """A round's sleep again from its ledger entry: the data rebuilt from the snapshot, the targets and the seed,
    and its hashes compared; with train, the trainer run again and the candidate's weights compared."""
    d = Path(d).resolve()
    rows = [json.loads(x) for x in (d / "state" / "ledger.jsonl").read_text().splitlines() if x.strip()]
    e = next(r["entry"] for r in rows if r["entry"].get("kind") == "sleep" and r["entry"]["round"] == rnd)
    out = d / "state" / "replay" / f"r{rnd:02d}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    args = list(e["data_args"])
    i = args.index("--out")
    args[i + 1] = str(out / "data")
    r = subprocess.run([sys.executable, "-m", "tfs.loop", *args], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, check=False)
    if r.returncode != 0:
        raise SystemExit(r.stderr[-2000:])
    rep = {"round": rnd, "train_sha256": sha_file(out / "data" / "train.bin") == e["data"]["train_sha256"],
           "mask_sha256": sha_file(out / "data" / "train.mask.bin") == e["data"]["mask_sha256"],
           "examples": [x["sha256"] for x in e["verified_examples"]]}
    if train:
        targs = list(e["trainer"]["args"])
        targs[1] = str(out / "run")
        rd = str(Path(e["data_args"][e["data_args"].index("--out") + 1]))
        targs = [t.replace(rd, str(out / "data")) for t in targs]
        env = {**os.environ, "TERN_DEVICE": "cpu", "TERN_THREADS": str(e["trainer"]["threads"])}
        r = subprocess.run(["nice", "-n", "10", str(BUILD / "bin" / "hybrid_int_train"), *targs], capture_output=True,
                           text=True, cwd=ROOT, env=env, check=False)
        if r.returncode != 0:
            raise SystemExit(r.stderr[-2000:])
        last = max(p for p in (out / "run").glob("step_*") if p.is_dir())
        rep["weights_sha256"] = sha_weights(last) == e.get("candidate_weights_sha256")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="a person's setup: budgets, judge, gates, pins")
    p.add_argument("--dir", required=True)
    p.add_argument("--step", required=True)
    p.add_argument("--config", default=None, help="a JSON file of overrides of the default budgets and settings "
                   "(and judge: the judge's spec, gates: its gates)")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("run", help="the loop (off without --enable)")
    p.add_argument("--dir", required=True)
    p.add_argument("--enable", action="store_true", help="turn the loop on (it is off by default)")
    p.add_argument("--port", type=int, default=None, help="serve the chat (and /loop, /api/loop) on this port")
    p.add_argument("--host", default="127.0.0.1")
    p = sub.add_parser("status")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--dir", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--train", action="store_true")
    p = sub.add_parser("build-data")
    for k in ("step", "image", "targets", "weights", "out", "sessions", "seed", "mode", "stale"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    if a.cmd == "init":
        cfg = json.loads(Path(a.config).read_text()) if a.config else {}
        judge, gates = cfg.pop("judge", None), cfg.pop("gates", None)
        print(json.dumps(init(a.dir, a.step, cfg, judge, gates, force=a.force), indent=1))
    elif a.cmd == "run":
        if not a.enable:
            raise SystemExit("the loop is off by default: pass --enable to run it (docs/tfs_loop.md)")
        try:
            lp = Loop(a.dir)
        except Stop as e:
            raise SystemExit(f"the loop refuses to start: {e}") from None
        lp.run(port=a.port, host=a.host)
    elif a.cmd == "status":
        st = Path(a.dir) / "state" / "state.json"
        print(st.read_text() if st.exists() else "{}")
    elif a.cmd == "verify":
        d = Path(a.dir)
        g = Gate(d / "judge" / "bin" / "tfs_loop_gate")
        print("pins:", g.check(d / "pins.txt"))
        print("ledger:", g.verify(d / "state" / "ledger.jsonl"))
    elif a.cmd == "replay":
        print(json.dumps(replay(a.dir, a.round, a.train), indent=1))
    elif a.cmd == "build-data":
        build_data(a)


if __name__ == "__main__":
    main()
