"""Persistent loopback front end for serial, guarded M5c volunteer rounds.

The public URL remains stable while a completed or expired round is replaced.
Each volunteer explicitly starts the currently pinned round. The parent never
runs model kernels. Only verified, judge-approved child checkpoints are kept.
"""
import argparse
import fcntl
import html
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

from crowd import agent_package as P
from scripts.webgpu_train.campaign_round import SOURCE, atomic, check_config, identity, live, read


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def training_url(config, package_id):
    suffix = "&storage=1" if config.get("browser_profile", "desktop") == "portable-paged" else ""
    return f"/train-agent?package_id={package_id}&campaign=1" + suffix


class Campaign:
    def __init__(self, root, campaign_id, state):
        self.root, self.state = Path(root).resolve(), Path(state).resolve()
        P._require(self.state != self.root and self.root not in self.state.parents,
                   "runtime state must be outside immutable campaign")
        self.config = check_config(self.root, campaign_id)
        self.initial = P.check_package(self.root / "package", self.config["package_id"])
        if self.state.exists() and not (self.state / "state.json").exists():
            P._require(not any(p.name != "server.lock" for p in self.state.iterdir()), "unrecognized nonempty runtime directory")
        self.state.mkdir(parents=True, exist_ok=True)
        self.lease = (self.state / "server.lock").open("a+")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("attempts", "checkpoints", "receipts"):
            (self.state / name).mkdir(exist_ok=True)
        self.lock = threading.RLock(); self.stop = threading.Event(); self.child = None
        path = self.state / "state.json"
        self.journal = read(path) if path.exists() else dict(campaign_id=campaign_id, round=0, attempts=0,
            package_id=self.config["package_id"], checkpoint="initial", active=None, promoted=0, verified=0)
        P._require(self.journal["campaign_id"] == campaign_id, "runtime belongs to a different campaign")
        P.check_package(self.checkpoint(), self.journal["package_id"])
        atomic(path, self.journal)
        self.public = dict(phase="starting", campaign_id=campaign_id, round=self.journal["round"],
                           browser_profile=self.config.get("browser_profile", "desktop"),
                           package_id=self.journal["package_id"], verified=self.journal["verified"], promoted=self.journal["promoted"])
        self.backend = None

    def checkpoint(self):
        name = self.journal["checkpoint"]
        if name == "initial": return self.root / "package"
        P._require(P.SHA.fullmatch(name), "invalid saved checkpoint")
        return self.state / "checkpoints" / name

    def save(self): atomic(self.state / "state.json", self.journal)

    def status(self):
        with self.lock: return dict(self.public)

    def dashboard_status(self):
        """Read durable receiver snapshots even while the receiver is offline."""
        summary = self.status()
        snapshots = []
        for directory in sorted((self.state/'receipts').iterdir(),key=lambda p:p.stat().st_mtime)[-12:]:
            path = directory/'device-status.json'
            if path.exists():
                item = read(path); receipt = read(directory/'receipt.json')
                for worker in item['workers'].values():
                    worker.update(stage='verified' if receipt['verified'] else 'interrupted',
                                  verified=int(receipt['verified']),jobs=int(receipt['verified']))
                snapshots.append(item)
        active = self.journal.get('active')
        path = self.state/'attempts'/active/'device-status.json' if active else None
        if path and path.exists(): snapshots.append(read(path))
        workers = {}
        for snapshot in snapshots: workers.update(snapshot['workers'])
        latest = snapshots[-1] if snapshots else dict(jobs=[],events=[],traffic=dict(state_full=0,state_delta=0,data=0,base=0,upload=0))
        return dict(latest, workers=workers, phase=summary['phase'], round=summary['round'], rounds='ongoing',
                    done=False,merging=summary['phase']=='verifying',mode='full',settings={},history=[],
                    protected_agent=True,shared=self.config.get('workers_per_round',1)==2,
                    contributors_required=self.config.get('workers_per_round',1),
                    package_id=summary['package_id'],training_url=training_url(self.config,summary['package_id']))

    def set_status(self, phase, **fields):
        with self.lock:
            self.public.update(phase=phase, round=self.journal["round"], package_id=self.journal["package_id"],
                               verified=self.journal["verified"], promoted=self.journal["promoted"], **fields)
            if phase != "ready": self.public.pop("training_url", None)
            atomic(self.state / "status.json", self.public)

    def launch(self):
        name = "attempt-" + uuid.uuid4().hex
        attempt = self.state / "attempts" / name; attempt.mkdir()
        request = dict(campaign=str(self.root), campaign_id=self.config["campaign_id"], checkpoint=str(self.checkpoint()),
                       package_id=self.journal["package_id"], round=self.journal["round"], port=free_port())
        atomic(attempt / "request.json", request)
        self.journal.update(active=name, attempts=self.journal["attempts"] + 1); self.save()
        self.spawn(attempt)

    def spawn(self, attempt):
        with (attempt / "supervisor.log").open("ab") as log:
            self.child = subprocess.Popen([sys.executable, "-m", "scripts.webgpu_train.campaign_round", "guard",
                str(attempt / "request.json"), P.J.file_sha(attempt / "request.json")], cwd=SOURCE,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def retry_verification(self, attempt):
        """Keep one staged donation through a resource-guard interruption."""
        if not (attempt / "verification-handoff.json").is_file():
            return False
        guard_path = attempt / "guard/execution.json"
        if not guard_path.is_file(): return False
        guard = read(guard_path)
        if guard.get("stop_reason") not in ("memory_floor", "time_cap", "guard_observation_or_execution_error"):
            return False
        retries = len(list(attempt.glob("guard-retry-*")))
        self.backend = None
        if retries >= 3:
            self.set_status("verification_interrupted", retained_update=True)
            return True
        self.set_status("waiting_for_verification_memory", retained_update=True)
        # Leave headroom for the native verifier as well as the global 25% floor.
        if P.J.free_memory_percent() < 45: return True
        # An outcome written before a guard failure has not been accepted.
        # Replay it again, keeping that uncommitted outcome with the failed guard.
        if (attempt / "result.json").exists():
            os.replace(attempt / "result.json", attempt / "guard/uncommitted-result.json")
        os.replace(attempt / "guard", attempt / ("guard-retry-" + str(retries + 1)))
        self.spawn(attempt)
        self.set_status("verifying", retained_update=True)
        return True

    def finish(self, attempt):
        self.backend = None
        request = read(attempt / "request.json")
        result = read(attempt / "result.json") if (attempt / "result.json").exists() else None
        guard = read(attempt / "guard/execution.json") if (attempt / "guard/execution.json").exists() else None
        verified = bool(guard and guard["returncode"] == 0 and guard["stop_reason"] is None and
                        not guard["leftover_owned_pids"] and result and result["completed"])
        if verified:
            P._require(result["campaign_id"] == self.config["campaign_id"] and
                       result["request_sha256"] == P.J.file_sha(attempt / "request.json") and
                       result["source_package_id"] == self.journal["package_id"], "round result identity differs")
            outcome = result["outcome"]
            P._require(outcome["native_replay_verified"] is True and
                       outcome["evaluation"]["evaluation_pins"] == self.initial["evaluation_pins"] and
                       outcome["promoted"] is outcome["evaluation"]["approved"], "round lacks pinned replay/gate decision")
            if outcome["promoted"]:
                package_id = outcome["active_package_id"]
                P._require(package_id == outcome["evaluation"]["candidate_package_id"], "promotion candidate differs")
                current = attempt / "round/current"
                P.check_package(current, package_id)
                dest = self.state / "checkpoints" / package_id
                if dest.exists(): P.check_package(dest, package_id)
                else:
                    stage = self.state / "checkpoints" / (".preparing-" + package_id)
                    if stage.exists(): shutil.rmtree(stage)
                    P.snapshot(current, stage); os.replace(stage, dest)
                self.journal.update(package_id=package_id, checkpoint=package_id, promoted=self.journal["promoted"] + 1)
            self.journal.update(round=self.journal["round"] + 1, verified=self.journal["verified"] + 1)
        # Commit the receipt before the state cursor. Restart can recognize this
        # attempt as finished and never promote an unverified interrupted update.
        receipt = dict(request=request, result=result, guard=guard, verified=verified,
                       next_state={**self.journal, "active": None})
        dest = self.state / "receipts" / attempt.name
        dest.mkdir(exist_ok=True)
        atomic(dest / "receipt.json", receipt)
        for name in ("ready.json", "phase.json", "supervisor.log", "device-status.json"):
            if (attempt / name).is_file(): shutil.copy2(attempt / name, dest / name)
        if (attempt / "round").exists():
            for name in ("job.json", "agent-events.jsonl"):
                if (attempt / "round" / name).is_file(): shutil.copy2(attempt / "round" / name, dest / name)
            for label in ("base", "candidate"):
                logs = attempt / "round" / ("campaign-judge-" + label)
                if logs.is_dir() and not (dest / logs.name).exists(): shutil.copytree(logs, dest / logs.name)
        self.journal["active"] = None; self.save()
        if not verified and ((attempt/'verification-handoff.json').exists() or list((attempt/'round').glob('*/pending.json'))):
            # Keep failed/partial shared submissions for operator recovery.
            shutil.move(str(attempt),str(dest/'retained-attempt'))
        else: shutil.rmtree(attempt)
        # Checkpoints no longer referenced by the durable journal can be removed.
        for path in (self.state / "checkpoints").iterdir():
            if path.is_dir() and path.name != self.journal["checkpoint"] and (
                    P.SHA.fullmatch(path.name) or path.name.startswith(".preparing-") and P.SHA.fullmatch(path.name[11:])):
                shutil.rmtree(path)
        self.set_status("preparing", last_round_verified=verified,
                        last_promoted=bool(verified and result["outcome"]["promoted"]))

    def run(self):
        try:
            while not self.stop.is_set():
                if not self.journal["active"]:
                    if P.J.free_memory_percent() < 25:
                        self.set_status("waiting_for_memory"); self.stop.wait(5); continue
                    self.set_status("preparing"); self.launch()
                name = self.journal["active"]
                P._require(name.startswith("attempt-") and "/" not in name and "\\" not in name, "invalid active attempt")
                attempt = self.state / "attempts" / name
                prior = self.state / "receipts" / name / "receipt.json"
                if prior.exists():
                    receipt = read(prior)
                    P._require(receipt["next_state"]["campaign_id"] == self.config["campaign_id"], "recovery receipt campaign differs")
                    self.journal = receipt["next_state"]; self.save()
                    if attempt.exists(): shutil.rmtree(attempt)
                    continue
                child_running = self.child is not None and self.child.poll() is None
                guard_running = live(attempt / "guard-pid.json")
                if not child_running and not guard_running:
                    # A killed guard must not leave an unguarded model process.
                    if live(attempt / "worker-pid.json"):
                        worker = read(attempt / "worker-pid.json")
                        if identity(worker["pid"]) == worker["identity"]:
                            os.killpg(worker["pid"], signal.SIGTERM)
                        self.stop.wait(1); continue
                    if not (attempt / "guard-pid.json").exists() and not (attempt / "guard").exists():
                        # Parent may have stopped between journaling and spawning.
                        self.spawn(attempt); self.stop.wait(1); continue
                    if self.retry_verification(attempt):
                        self.stop.wait(5); continue
                    self.finish(attempt); self.child = None; self.stop.wait(2); continue
                if (attempt / "ready.json").exists():
                    ready = read(attempt / "ready.json")
                    self.backend = ready["port"]
                    phase = read(attempt / "phase.json")["phase"] if (attempt / "phase.json").exists() else "ready"
                    self.set_status(phase, steps=ready["steps"], seq=ready["seq"],
                                    workers_per_round=ready.get('workers_per_round',1),
                                    training_url=training_url(self.config, ready['package_id']))
                self.stop.wait(1)
        except Exception as error:
            self.backend = None
            self.set_status("error", error="The verification service needs attention.")
            print("campaign stopped advancing: " + str(error), file=sys.stderr, flush=True)


def handler(campaign):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def send(self, code, body, mime="text/html; charset=utf-8"):
            if isinstance(body, str): body = body.encode()
            self.send_response(code); self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            status = campaign.status()
            if path == "/api/campaign": return self.send(200, json.dumps(status), "application/json")
            if path == '/api/llm/status': return self.send(200,json.dumps(campaign.dashboard_status()),'application/json')
            if path == '/llm': return self.send(200,(SOURCE/'crowd/static/llm.html').read_text())
            if path == "/":
                link = '<a class="button" href="' + html.escape(status["training_url"], quote=True) + '">Donate a training round</a>' if status.get("training_url") else "<p>The next round is being prepared. This page refreshes automatically.</p>"
                if status.get('workers_per_round') == 2 and status.get('training_url'):
                    url = html.escape(status['training_url'],quote=True)
                    link = '<p>Shared round: two devices, '+str(status['steps'])+' steps each. Use a different name on each device.</p>' + \
                        '<a class="button" href="'+url+'&amp;name=macbook">Join as MacBook</a> '+ \
                        '<a class="button" href="'+url+'&amp;name=phone">Join as phone</a>'
                requirement = ("WebGPU and browser storage are required. Allow about 3 GB of free browser storage."
                               if status.get("browser_profile") == "portable-paged" else
                               "Chrome with supported WebGPU hardware is required.")
                page = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="refresh" content="10"><title>M5c volunteer training</title>
<style>body{font:18px/1.6 system-ui;max-width:760px;margin:8vh auto;padding:24px;background:#10141c;color:#eef2fa}a{color:#9ed8ff}.button{display:inline-block;padding:12px 20px;border:1px solid #9ed8ff;border-radius:8px}small{color:#adb8c9}</style>
<h1>Train M5c in your browser</h1><p>Donate a short GPU training round to a model with compiled skills and actors.</p>
<p>''' + requirement + ''' Each round downloads about 470 MB and uploads roughly 150–250 MB. Keep the training tab open until its update is submitted. You can stop at any time.</p>
''' + link + '<p><a href="/llm">Devices and shared-round progress</a></p><p>Status: <strong>' + html.escape(status["phase"]) + '</strong><br>Verified rounds: ' + str(status["verified"]) + '; approved checkpoints: ' + str(status["promoted"]) + '''</p>
<p>Every update is replayed on the host GPU. A fixed skills, actors and language loss gate decides whether to keep it. Submission alone does not mean a checkpoint was approved.</p>
<small>Experimental training, temporarily hosted from a Mac. After submitting, return here for verification status and the next round. Browser training uses masked skill/actor transcripts; the fixed compiled circuits are preserved.</small>'''
                return self.send(200, page)
            return self.proxy()

        def do_POST(self): return self.proxy()

        def proxy(self):
            path = urlsplit(self.path).path
            allowed = (path in ("/train-agent", "/api/llm/job", "/api/llm/status", "/api/llm/agent/chunk", "/api/llm/agent/finish", '/api/llm/agent/progress') or
                       path.startswith(("/static/", "/web/", "/api/llm/agent/job/", "/llm/state/", "/llm/data/", "/llm/agent/package/")))
            if not allowed: return self.send(404, "Not found", "text/plain")
            port = campaign.backend
            if port is None: return self.send(503, "Preparing the next round. Return to the campaign page.", "text/plain")
            try: length = int(self.headers.get("Content-Length", "0"))
            except ValueError: return self.send(400, "Invalid length", "text/plain")
            if length < 0 or length > 8 << 20 or self.headers.get("Transfer-Encoding"):
                return self.send(413, "Use bounded upload chunks", "text/plain")
            if self.command == "POST" and path not in ("/api/llm/agent/chunk", "/api/llm/agent/finish", '/api/llm/agent/progress'):
                return self.send(404, "Not found", "text/plain")
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            sent = False
            try:
                connection.putrequest(self.command, self.path)
                connection.putheader("Content-Length", str(length)); connection.putheader("Content-Type", self.headers.get("Content-Type", "application/octet-stream"))
                connection.endheaders()
                remaining = length
                self.connection.settimeout(30)
                while remaining:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk: raise ConnectionError("incomplete request body")
                    connection.send(chunk); remaining -= len(chunk)
                response = connection.getresponse()
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in ("connection", "transfer-encoding", "server", "date"):
                        self.send_header(key, value)
                self.end_headers(); sent = True
                while True:
                    chunk = response.read(65536)
                    if not chunk: break
                    self.wfile.write(chunk)
            except (OSError, http.client.HTTPException):
                if not sent: self.send(503, "Round unavailable; return to the campaign page.", "text/plain")
            finally: connection.close()
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign"); p.add_argument("campaign_id"); p.add_argument("state")
    p.add_argument("--port", type=int, default=8779)
    args = p.parse_args()
    campaign = Campaign(args.campaign, args.campaign_id, args.state)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(campaign))
    thread = threading.Thread(target=campaign.run, daemon=True); thread.start()
    atomic(campaign.state / "server.json", dict(pid=os.getpid(), identity=identity(os.getpid()), port=server.server_port,
                                              campaign_id=campaign.config["campaign_id"]))
    print("campaign front end: http://127.0.0.1:" + str(server.server_port), flush=True)
    try: server.serve_forever()
    finally:
        campaign.stop.set(); server.server_close(); thread.join(timeout=5)


if __name__ == "__main__": main()
