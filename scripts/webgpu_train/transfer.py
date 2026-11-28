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
    P._require(P.J.file_sha(source / "scripts/webgpu_train/cycle_judge.py") ==
               package["evaluation_pins"]["judge_sha256"], "transfer judge differs")
    for name, key in (("hybrid_int_train.js", "browser_js_sha256"),
                      ("hybrid_int_train.wasm", "browser_wasm_sha256")):
        P._require(P.J.file_sha(payload / "web" / name) == package["replay_pins"][key],
                   "transfer browser differs")
    return dict(verified=True, package_id=package["package_id"], files=len(manifest["files"]),
                bytes=sum(x["size"] for x in manifest["files"].values()),
                platform=manifest["native_platform"], campaign_ready=False)


def build(campaign, web, curriculum, output):
    campaign, web, curriculum, output = map(lambda p: Path(p).resolve(), (campaign, web, curriculum, output))
    P._require(not output.exists(), "transfer output already exists")
    repository = Path(__file__).resolve().parents[2]
    package = P.check_package(campaign / "package")
    dependencies = json.loads((campaign / "judge-dependencies.json").read_text())
    verify_dependencies(dependencies, campaign, repository)
    payload = output / "payload"
    payload.mkdir(parents=True)
    target = payload / "campaign"
    target.mkdir()
    for name in ("package", "native", "heldout", "data"):
        shutil.copytree(campaign / name, target / name)
    for name in ("judge-config.json", "judge-dependencies.json", "records.json"):
        shutil.copy2(campaign / name, target / name)
    source = payload / "source"
    source.mkdir()
    names = {name.removeprefix("source/") for name in dependencies if name.startswith("source/")}
    names.update(p.relative_to(repository).as_posix() for p in (repository / "crowd/static").glob("*") if p.is_file())
    names.update("scripts/webgpu_train/" + n for n in
                 ("transfer.py", "dependencies.py", "cycle_judge.py", "donor_cycle.py", "donor_cycle.js", "guard.py"))
    names.update(("scripts/native_qualification_guard.py", "scripts/local_native_archive_guard.py"))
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
    (payload / "requirements.txt").write_text("numpy==" + np.__version__ + "\n")
    (payload / "README.txt").write_text(
        "M5c WebGPU transfer payload\n\n"
        "This contains the bound model, compiled actors/skills, browser trainer, native replay tools,\n"
        "masked workflow/actor/language curriculum, and a non-promoting diagnostic evaluator.\n"
        "It is deployment preparation; a repeatable public campaign controller is not included yet.\n"
        "Do not advertise this diagnostic as volunteer training that promotes checkpoints.\n\n"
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
    manifest = dict(format=FORMAT, package_id=package["package_id"],
                    native_platform=dict(system=platform.system(), machine=platform.machine()),
                    campaign_ready=False, files=inventory(payload))
    (output / MANIFEST).write_bytes(P.canonical(manifest) + b"\n")
    pin = P.J.file_sha(output / MANIFEST)
    return dict(manifest_sha256=pin, **verify(output, pin))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build")
    for name in ("campaign", "web", "curriculum", "output"):
        create.add_argument(name, type=Path)
    check = sub.add_parser("verify")
    check.add_argument("root", type=Path)
    check.add_argument("expected_sha256")
    args = parser.parse_args()
    result = build(args.campaign, args.web, args.curriculum, args.output) if args.command == "build" else verify(args.root, args.expected_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
