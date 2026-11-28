"""Exercise actual restart and abandoned partial-upload recovery without GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.parse
import urllib.request

from crowd import agent_package as P
from scripts.webgpu_train.campaign_control import control
from scripts.webgpu_train.campaign_round import SOURCE, atomic, check_config, read
from scripts.webgpu_train.campaign_server import free_port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path); parser.add_argument("campaign_id"); parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = check_config(args.campaign, args.campaign_id)
    args.output.mkdir(parents=True, exist_ok=False)
    root, state = args.output / "campaign", args.output / "state"
    subprocess.run(["cp", "-cR", str(args.campaign.resolve()), str(root.resolve())], check=True)
    cfg = read(root / "campaign.json"); cfg["ttl"] = 60; cfg.pop("campaign_id"); cfg["campaign_id"] = P.digest(cfg)
    atomic(root / "campaign.json", cfg)
    port = free_port(); origin = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "scripts.webgpu_train.campaign_server", str(root.resolve()), cfg["campaign_id"], str(state.resolve()), "--port", str(port)]
    front = None
    with (args.output / "server.log").open("ab") as log:
        def start(): return subprocess.Popen(command, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def get(path):
            with urllib.request.urlopen(origin + path, timeout=5) as response: return json.load(response)
        def ready(different=None):
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if front.poll() is not None: raise RuntimeError("front end exited")
                try:
                    status = get("/api/campaign")
                    if status["phase"] == "error": raise RuntimeError(str(status))
                    if status["phase"] == "ready":
                        job = get("/api/llm/status")
                        if different is None or job["jobs"][0]["id"] != different: return status, job
                except (OSError, ValueError): pass
                time.sleep(1)
            raise TimeoutError("round did not become ready")
        try:
            front = start(); _, job = ready(); old = job["jobs"][0]["id"]
            owner = "abandoned-recovery-test"
            with urllib.request.urlopen(origin + "/api/llm/job?worker=" + owner + "&opt_in=1&device=webgpu", timeout=10) as response:
                offer = dict(line.split(" ", 1) for line in response.read().decode().splitlines())
            assert offer["job"] == old
            body = bytes(8 << 20)
            query = urllib.parse.urlencode(dict(worker=owner, job=old, ticket=offer["upload_ticket"], offset=0,
                                                total=len(body) + 1, sha256=hashlib.sha256(body).hexdigest()))
            request = urllib.request.Request(origin + "/api/llm/agent/chunk?" + query, data=body, method="POST")
            with urllib.request.urlopen(request, timeout=15) as response: assert response.read().decode().strip() == "stored " + str(len(body))
            old_attempt = state / "attempts" / read(state / "state.json")["active"]
            assert (old_attempt / "round/upload.part").stat().st_size == len(body)
            front.terminate(); front.wait(timeout=10); front = start()
            _, resumed = ready()
            assert resumed["jobs"][0]["id"] == old and owner in resumed["jobs"][0]["assigned"]
            _, replaced = ready(different=old)
            journal = read(state / "state.json")
            assert journal["round"] == 0 and journal["verified"] == 0 and journal["attempts"] >= 2
            assert not replaced["jobs"][0]["assigned"] and not old_attempt.exists()
            receipts = [read(p) for p in (state / "receipts").glob("*/receipt.json")]
            assert any(r["result"] and r["result"]["expired"] and not r["verified"] for r in receipts)
            result = dict(passed=True, source_campaign_id=original["campaign_id"], test_campaign_id=cfg["campaign_id"],
                package_id=original["package_id"], shortened_ttl=60, old_job=old, resumed_job=resumed["jobs"][0]["id"],
                replacement_job=replaced["jobs"][0]["id"], partial_upload_bytes=len(body),
                restart_preserved_live_assigned_job=True, expired_partial_upload_removed=True,
                expired_job_requeued=True, unverified_checkpoint_not_promoted=True,
                controller_sha256=P.J.file_sha(SOURCE / "scripts/webgpu_train/campaign_server.py"),
                round_worker_sha256=P.J.file_sha(SOURCE / "scripts/webgpu_train/campaign_round.py"))
            atomic(args.output / "result.json", result)
            print(json.dumps(result, indent=2), flush=True)
        finally:
            if (state / "state.json").exists(): control(state, stop=True)
            if front and front.poll() is None: front.terminate(); front.wait(timeout=10)


if __name__ == "__main__": main()
