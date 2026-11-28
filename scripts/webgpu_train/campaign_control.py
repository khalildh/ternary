"""Inspect or explicitly stop the owned processes of a local campaign instance."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from crowd import agent_package as P
from scripts.webgpu_train.campaign_round import identity, live, read


def stop_owned(path, command_hint, *, group=False):
    if not live(path): return False
    record = read(path)
    command = subprocess.check_output(["ps", "-p", str(record["pid"]), "-o", "command="], text=True, timeout=3)
    P._require(command_hint in command, "recorded process is not the expected campaign component")
    if identity(record["pid"]) != record["identity"]: return False
    target = -record["pid"] if group else record["pid"]
    try: os.kill(target, signal.SIGTERM)
    except ProcessLookupError: return False
    deadline = time.monotonic() + 10
    while live(path) and time.monotonic() < deadline: time.sleep(0.1)
    if live(path): os.kill(target, signal.SIGKILL)
    return True


def control(state, *, stop=False):
    state = Path(state).resolve()
    if stop:
        stop_owned(state / "server.json", "scripts.webgpu_train.campaign_server")
    journal = read(state / "state.json")
    active = journal["active"]
    if active: P._require(active.startswith("attempt-") and "/" not in active and "\\" not in active, "invalid attempt name")
    attempt = state / "attempts" / active if active else None
    if stop:
        if attempt:
            stop_owned(attempt / "worker-pid.json", "scripts.webgpu_train.campaign_round run", group=True)
            stop_owned(attempt / "guard-pid.json", "scripts.webgpu_train.campaign_round guard")
        stop_owned(state / "tunnel-pid.json", "cloudflared tunnel")
    return dict(campaign_id=journal["campaign_id"], round=journal["round"], verified=journal["verified"],
        promoted=journal["promoted"], front_live=live(state / "server.json"),
        tunnel_live=live(state / "tunnel-pid.json"),
        round_live=bool(attempt and live(attempt / "worker-pid.json")),
        guard_live=bool(attempt and live(attempt / "guard-pid.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "stop")); parser.add_argument("state")
    args = parser.parse_args()
    print(json.dumps(control(args.state, stop=args.command == "stop"), indent=2))
