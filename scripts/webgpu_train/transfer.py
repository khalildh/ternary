"""Copy and verify a relocatable WebGPU deployment payload, without publishing it.

Host packaging only. Native binaries retain their platform and exact replay pins.
A transport qualification payload is explicitly not a running training campaign.
"""
import argparse
import json
import platform
from pathlib import Path
import shutil

import numpy as np

from crowd import agent_package as P
from crowd.agent_donor import evaluation_file_pin
from scripts.webgpu_train.dependencies import verify as verify_dependencies


FORMAT = "tern-webgpu-transfer-v1"
MANIFEST = "transfer.json"


def inventory(root):
    files = {}
    for p in sorted(Path(root).rglob("*")):
        P._require(not p.is_symlink(), "transfer payload contains a symlink")
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(root).as_posix()] = dict(size=p.stat().st_size, sha256=P.J.file_sha(p))
    return files


def verify(root, expected_sha256):
    root = Path(root).resolve()
    P._require(P.J.file_sha(root / MANIFEST) == expected_sha256, "transfer manifest differs from external pin")
    manifest = json.loads((root / MANIFEST).read_text())
    P._require(manifest["format"] == FORMAT, "unsupported transfer format")
    payload = root / "payload"
    P._require(inventory(payload) == manifest["files"], "transfer payload inventory changed")
    campaign, source = payload / "campaign", payload / "source"
    package = P.check_package(campaign / "package", manifest["package_id"])
    config = json.loads((campaign / "judge-config.json").read_text())
    for key, name in (("judge_config_sha256", "judge-config.json"),
                      ("judge_dependencies_sha256", config["dependencies"]),
                      ("heldout_sha256", config["heldout"])):
        P._require(evaluation_file_pin(campaign / name) == package["evaluation_pins"][key],
                   "transfer evaluator binding differs")
    dependencies = json.loads((campaign / config["dependencies"]).read_text())
    verify_dependencies(dependencies, campaign, source)
    judge_name = "campaign_judge.py" if manifest.get("campaign_id") else "cycle_judge.py"
    P._require(P.J.file_sha(source / "scripts/webgpu_train" / judge_name) ==
               package["evaluation_pins"]["judge_sha256"], "transfer judge differs")
    for name, key in (("hybrid_int_train.js", "browser_js_sha256"),
                      ("hybrid_int_train.wasm", "browser_wasm_sha256")):
        P._require(P.J.file_sha(payload / "web" / name) == package["replay_pins"][key],
                   "transfer browser differs")
    if manifest.get("campaign_id"):
        campaign_config = json.loads((campaign / "campaign.json").read_text())
        P._require(P.digest({k:v for k,v in campaign_config.items() if k != "campaign_id"}) ==
                   manifest["campaign_id"] == campaign_config["campaign_id"], "transfer campaign identity differs")
        for name, pin in campaign_config["inputs"].items():
            P._relative(name)
            P._require(evaluation_file_pin(campaign / name) == pin, "transfer campaign input changed")
        for name, key in (("hybrid_int_train.js", "browser_js_sha256"), ("hybrid_int_train.wasm", "browser_wasm_sha256")):
            P._require(P.J.file_sha(campaign / "web" / name) == package["replay_pins"][key], "campaign browser differs")
        if manifest["campaign_ready"]:
            qualification = json.loads((payload / "qualification.json").read_text())
            P._require(qualification["campaign_id"] == manifest["campaign_id"] and
                       all(qualification.get(k) is True for k in
                           ("passed", "public_https", "native_replay_verified", "recovery_verified")),
                       "campaign qualification incomplete")
        seed = payload / "runtime-seed"
        state = json.loads((seed / "state.json").read_text())
        P._require(state["campaign_id"] == manifest["campaign_id"] and state["active"] is None, "unsafe transfer runtime seed")
        if state["checkpoint"] != "initial":
            P._require(P.SHA.fullmatch(state["checkpoint"]), "invalid transfer checkpoint")
            approved = P.check_package(seed / "checkpoints" / state["checkpoint"], state["package_id"])
            for key in ("capabilities", "replay_pins", "evaluation_pins"):
                P._require(approved[key] == package[key], "transferred approved checkpoint changed campaign authority")
            protected = lambda m: {n:e for n,e in m["files"].items() if e["role"] == "protected"}
            P._require(protected(approved) == protected(package), "transferred fixed circuits changed")
        else: P._require(state["package_id"] == package["package_id"], "initial runtime seed differs")
    return dict(verified=True, package_id=package["package_id"], files=len(manifest["files"]),
                bytes=sum(x["size"] for x in manifest["files"].values()),
                platform=manifest["native_platform"], campaign_ready=manifest["campaign_ready"],
                campaign_id=manifest.get("campaign_id"))


def build(campaign, web, curriculum, output, *, qualification=None, qualification_sha256=None, runtime=None):
    campaign, web, curriculum, output = map(lambda p: Path(p).resolve(), (campaign, web, curriculum, output))
    P._require(not output.exists(), "transfer output already exists")
    repository = Path(__file__).resolve().parents[2]
    package = P.check_package(campaign / "package")
    complete = (campaign / "campaign.json").exists()
    campaign_config = json.loads((campaign / "campaign.json").read_text()) if complete else None
    qualified = False
    if qualification:
        P._require(complete and P.J.file_sha(qualification) == qualification_sha256, "qualification external pin differs")
        proof = json.loads(Path(qualification).read_text())
        P._require(proof["campaign_id"] == campaign_config["campaign_id"] and
                   all(proof.get(k) is True for k in ("passed", "public_https", "native_replay_verified", "recovery_verified")),
                   "qualification does not cover this campaign")
        qualified = True
    dependencies = json.loads((campaign / "judge-dependencies.json").read_text())
    verify_dependencies(dependencies, campaign, repository)
    payload = output / "payload"
    payload.mkdir(parents=True)
    target = payload / "campaign"
    target.mkdir()
    for name in (("package", "native", "heldout", "web") if complete else ("package", "native", "heldout", "data")):
        shutil.copytree(campaign / name, target / name)
    for name in (("judge-config.json", "judge-dependencies.json", "campaign.json", "curriculum.json", "source-package.json") if complete
                 else ("judge-config.json", "judge-dependencies.json", "records.json")):
        shutil.copy2(campaign / name, target / name)
    source = payload / "source"
    source.mkdir()
    names = {name.removeprefix("source/") for name in dependencies if name.startswith("source/")}
    names.update(p.relative_to(repository).as_posix() for p in (repository / "crowd/static").rglob("*") if p.is_file())
    names.update("scripts/webgpu_train/" + n for n in
                 ("transfer.py", "dependencies.py", "cycle_judge.py", "donor_cycle.py", "donor_cycle.js", "guard.py"))
    names.update(("scripts/native_qualification_guard.py", "scripts/local_native_archive_guard.py"))
    if complete: names.add("scripts/webgpu_train/campaign_control.py")
    for name in sorted(names):
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repository / name, dest)
    (payload / "web").mkdir()
    for name in ("hybrid_int_train.js", "hybrid_int_train.wasm", "kernels.wgsl"):
        if (web / name).is_file():
            shutil.copy2(web / name, payload / "web" / name)
    (payload / "curriculum").mkdir()
    for name in ("curriculum.json", "heldout.json", "report.json"):
        shutil.copy2(curriculum / name, payload / "curriculum" / name)
    if qualification: shutil.copy2(qualification, payload / "qualification.json")
    if complete:
        seed = payload / "runtime-seed"; seed.mkdir()
        state = (json.loads((Path(runtime) / "state.json").read_text()) if runtime else
                 dict(campaign_id=campaign_config["campaign_id"], round=0, attempts=0,
                      package_id=package["package_id"], checkpoint="initial", active=None, promoted=0, verified=0))
        P._require(state["campaign_id"] == campaign_config["campaign_id"], "runtime campaign differs")
        state["active"] = None  # never migrate a partially submitted or unverified round
        if state["checkpoint"] != "initial":
            P._require(P.SHA.fullmatch(state["checkpoint"]), "invalid approved checkpoint name")
            saved = Path(runtime) / "checkpoints" / state["checkpoint"]
            P.check_package(saved, state["package_id"])
            P.snapshot(saved, seed / "checkpoints" / state["checkpoint"])
        (seed / "state.json").write_bytes(P.canonical(state) + b"\n")
    (payload / "requirements.txt").write_text("numpy==" + np.__version__ + "\n")
    (payload / "README.txt").write_text(
        "M5c WebGPU transfer payload\n\n"
        "This contains the bound model, compiled actors/skills, browser trainer, native replay tools,\n"
        "masked workflow/actor/language curriculum, and pinned evaluator.\n" +
        ("The continuing campaign controller and frozen per-family promotion gate are included.\n\n" if complete else
         "Diagnostic only: a continuing campaign controller is not included.\n\n") +
        "Native tools target " + platform.system() + " " + platform.machine() + ".\n"
        "Another architecture needs rebuilt native tools, updated pins and exact replay qualification.\n"
        "Install Python 3.11+ and requirements.txt. Verify from payload/source with:\n"
        "  PYTHONDONTWRITEBYTECODE=1 python -m scripts.webgpu_train.transfer verify ../.. EXTERNAL_SHA256\n"
        "The SHA256 comes from the publisher; do not trust a checksum supplied by an unknown mirror.\n\n"
        "Hosting: one HTTPS origin for /train-agent, /static/*, /web/* and /api/llm/*;\n"
        "proxy to a loopback coordinator. Preserve COOP: same-origin and COEP: require-corp.\n"
        "Allow 8 MiB POST chunks. Keep checkpoints and round receipts on persistent storage.\n"
        "Keep corpus proofs, heldout data, native tools and source private; expose only coordinator routes.\n"
        "Use a separate runtime/state directory outside this immutable payload.\n")
    if complete:
        host_env = "TERN_H2_LOW_MEMORY=1 " if campaign_config.get("browser_profile") == "portable-paged" else ""
        with (payload / "README.txt").open("a") as stream:
            stream.write("\nLaunch from payload/source after verification:\n"
                "  cp -R ../runtime-seed /ABSOLUTE/PERSISTENT/runtime\n"
                "  " + host_env + "PYTHONDONTWRITEBYTECODE=1 python -m scripts.webgpu_train.campaign_server ../campaign " +
                campaign_config["campaign_id"] + " /ABSOLUTE/PERSISTENT/runtime --port 8779\n"
                "Proxy your HTTPS origin to 127.0.0.1:8779, including / (the campaign landing page).\n"
                "The fixed guard uses macOS memory_pressure/ps and requires Darwin arm64 here.\n"
                "For a domain-only move, keep this Mac as the guarded native backend and replace the temporary tunnel\n"
                "with a stable HTTPS reverse proxy. Do not expose the payload directory as static web hosting.\n"
                "Stop the previous campaign before starting the transferred runtime; otherwise training forks.\n"
                "  python -m scripts.webgpu_train.campaign_control status /ABSOLUTE/PERSISTENT/runtime\n"
                "  python -m scripts.webgpu_train.campaign_control stop /ABSOLUTE/PERSISTENT/runtime\n"
                "An interrupted unverified job is requeued; its state is never promoted by the transfer.\n"
                "After restarting the server against the same runtime directory, its live guarded job is reattached.\n"
                "An expired donor lease is retried on the same approved checkpoint and curriculum position.\n")
    manifest = dict(format=FORMAT, package_id=package["package_id"],
                    native_platform=dict(system=platform.system(), machine=platform.machine()),
                    campaign_ready=qualified, files=inventory(payload))
    if complete: manifest["campaign_id"] = campaign_config["campaign_id"]
    (output / MANIFEST).write_bytes(P.canonical(manifest) + b"\n")
    pin = P.J.file_sha(output / MANIFEST)
    return dict(manifest_sha256=pin, **verify(output, pin))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build")
    for name in ("campaign", "web", "curriculum", "output"):
        create.add_argument(name, type=Path)
    create.add_argument("--qualification", type=Path)
    create.add_argument("--qualification-sha256")
    create.add_argument("--runtime", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("root", type=Path)
    check.add_argument("expected_sha256")
    args = parser.parse_args()
    result = build(args.campaign, args.web, args.curriculum, args.output, qualification=args.qualification,
                   qualification_sha256=args.qualification_sha256, runtime=args.runtime) if args.command == "build" else verify(args.root, args.expected_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
