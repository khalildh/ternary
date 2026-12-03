"""Run one real browser donation, close Chrome, then replay and evaluate natively.

Only host process orchestration. Campaign preparation and its pinned evaluator
remain explicit inputs; this runner cannot turn a diagnostic loss into approval.
"""
import argparse
import inspect
import json
import os
import re
from pathlib import Path
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer

from crowd import agent_package as P, llm as L
from crowd.agent_donor import AgentCoordinator
from scripts.webgpu_train.cycle_judge import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--web", required=True)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--round", default="round")
    parser.add_argument("--chunk-mb", type=int, default=0)
    parser.add_argument("--storage", action="store_true", help="qualify the paged 32-bit WebGPU donor with OPFS transport")
    parser.add_argument("--tunnel", action="store_true", help="temporary public HTTPS qualification; stops when this test exits")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = json.loads((campaign / "judge-config.json").read_text())
    manifest = P.check_package(campaign / "package")
    os.environ["TERN_AGENT_JUDGE_CONFIG"] = str(campaign / "judge-config.json")
    P._relative(args.round)
    co = AgentCoordinator(campaign / "package", campaign / "data", campaign / args.round,
        expected_package_id=manifest["package_id"], trainer=campaign / "native/hybrid_int_train",
        tool=campaign / "native/crowd_llm_tool", evaluator=evaluate, evaluator_path=inspect.getsourcefile(evaluate),
        evaluation_files={"judge_dependencies_sha256": campaign / "judge-dependencies.json",
                          "judge_config_sha256": campaign / "judge-config.json", "heldout_sha256": campaign / "heldout"},
        steps=1, seq=config["seq"], seed=1, opts=config.get("opts", "etrit=1 mixed=0 lr=67109"), web=args.web,
        max_package_bytes=4096 << 20, verification_schedule="staged", replay_device="gpu",
        upload_chunk_bytes=args.chunk_mb << 20)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), L.make_handler(co))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    tunnel = None
    tunnel_log = None
    try:
        origin = f"http://127.0.0.1:{args.port}"
        if args.tunnel:
            tunnel_log = (campaign / "tunnel.log").open("w")
            tunnel = subprocess.Popen(["cloudflared", "tunnel", "--url", origin, "--protocol", "http2", "--no-autoupdate"],
                                      stdout=tunnel_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                text = (campaign / "tunnel.log").read_text()
                found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
                if found and "Registered tunnel connection" in text:
                    origin = found.group(0)
                    break
                if tunnel.poll() is not None:
                    raise RuntimeError("tunnel exited; see tunnel.log")
                time.sleep(0.5)
            else:
                raise TimeoutError("tunnel did not become ready")
        url = f"{origin}/train-agent?package_id={manifest['package_id']}"
        if args.storage:
            url += "&campaign=1&storage=1"
        (campaign / "qualification-url.txt").write_text(url + "\n")
        print("browser", url, flush=True)
        subprocess.run(["node", str(Path(__file__).with_suffix(".js")), url,
                        str(campaign / "browser-events.json")], check=True, timeout=360)
        print("Chrome exited; beginning native replay and heldout evaluation", flush=True)
        result = co.verify_staged()
        (campaign / "cycle-result.json").write_text(json.dumps(co.status(), indent=2) + "\n")
        P._require(co.done and co.outcome and co.outcome["native_replay_verified"], str(result))
        print(result, flush=True)
    finally:
        if tunnel:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill(); tunnel.wait()
        if tunnel_log:
            tunnel_log.close()
        server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == "__main__":
    main()
