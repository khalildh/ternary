"""Pinned campaign preparation and one resource-guarded donation round.

Host serialization/process/network orchestration. All token-window selection,
training, merging and loss evaluation execute existing Tern programs.
"""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

from crowd import agent_package as P, llm as L
from crowd.agent_donor import AgentCoordinator, evaluation_file_pin
from scripts.webgpu_train import campaign_judge as judge
from scripts.webgpu_train.dependencies import manifest as dependencies, verify as verify_dependencies

SOURCE = Path(__file__).resolve().parents[2]
OPTIONS = "etrit=1 mixed=0 lr=67109 attn=recompute attn_chunk=32 layer_recompute=1"


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def identity(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "stat=,lstart="], capture_output=True, text=True, timeout=3)
    parts = result.stdout.split()
    return " ".join(parts[1:]) if result.returncode == 0 and parts and not parts[0].startswith("Z") else None


def live(path):
    if not Path(path).is_file(): return False
    record = read(path)
    return (type(record.get("pid")) is int and record["pid"] > 1 and
            isinstance(record.get("identity"), str) and bool(record["identity"]) and
            identity(record["pid"]) == record["identity"])


def pid_record(path):
    atomic(path, dict(pid=os.getpid(), identity=identity(os.getpid())))


def check_config(root, expected_id):
    root = Path(root).resolve()
    config = read(root / "campaign.json")
    P._require(config["format"] == "tern-volunteer-campaign-v1" and
               P.digest({k: v for k, v in config.items() if k != "campaign_id"}) == expected_id == config["campaign_id"],
               "campaign differs from external pin")
    P._require(config.get("browser_profile", "desktop") in ("desktop", "portable-paged"),
               "unsupported campaign browser profile")
    P._require(type(config.get('workers_per_round',1)) is int and config.get('workers_per_round',1) in (1,2),
               'campaign supports one or two donor shards')
    repetitions = config.get('examples_per_family', 1)
    P._require(type(repetitions) is int and 1 <= repetitions <= 64, 'invalid per-family training budget')
    for name, pin in config["inputs"].items():
        P._relative(name)
        P._require(evaluation_file_pin(root / name) == pin, "campaign input changed: " + name)
    verify_dependencies(read(root / "judge-dependencies.json"), root, SOURCE)
    return config


def prepare(source, curriculum, heldout, trainer, tool, web, output, *, curriculum_sha256, heldout_sha256,
            browser_profile="desktop"):
    P._require(browser_profile in ("desktop", "portable-paged"), "unsupported campaign browser profile")
    source, curriculum, heldout, trainer, tool, web, output = map(Path, (source, curriculum, heldout, trainer, tool, web, output))
    original = P.check_package(source)
    P._require(P.J.file_sha(curriculum) == curriculum_sha256, "curriculum pin differs")
    data = read(curriculum)
    P._require(data["package_id"] == original["package_id"], "curriculum source package differs")
    output.mkdir(parents=True, exist_ok=False)
    (output / "native").mkdir(); (output / "web").mkdir()
    for name, path in (("hybrid_int_train", trainer), ("crowd_llm_tool", tool)):
        shutil.copy2(path, output / "native" / name)
    for name in ("hybrid_int_train.js", "hybrid_int_train.wasm"):
        shutil.copy2(web / name, output / "web" / name)
    if (web / "kernels.wgsl").is_file(): shutil.copy2(web / "kernels.wgsl", output / "web/kernels.wgsl")
    shutil.copy2(curriculum, output / "curriculum.json")
    atomic(output / "source-package.json", original)
    judge.prepare(source, heldout, heldout_sha256, output / "heldout")
    cfg = dict(trainer="native/hybrid_int_train", heldout="heldout", dependencies="judge-dependencies.json")
    atomic(output / "judge-config.json", cfg)
    deps = dependencies(output, SOURCE)
    for name in ("scripts/webgpu_train/campaign_round.py", "scripts/webgpu_train/campaign_server.py",
                 "scripts/webgpu_train/campaign_judge.py", "scripts/native_qualification_guard.py",
                 "scripts/local_native_archive_guard.py"):
        deps["source/" + name] = P.J.file_sha(SOURCE / name)
    atomic(output / "judge-dependencies.json", deps)
    shutil.copytree(source, output / "package")
    manifest = copy.deepcopy(original)
    manifest["replay_pins"].update(trainer_sha256=P.J.file_sha(trainer), tool_sha256=P.J.file_sha(tool),
        browser_js_sha256=P.J.file_sha(web / "hybrid_int_train.js"), browser_wasm_sha256=P.J.file_sha(web / "hybrid_int_train.wasm"))
    if (web / "kernels.wgsl").is_file(): manifest["replay_pins"]["browser_kernels_sha256"] = P.J.file_sha(web / "kernels.wgsl")
    else: manifest["replay_pins"].pop("browser_kernels_sha256", None)
    manifest["evaluation_pins"] = dict(judge_sha256=P.J.file_sha(inspect.getsourcefile(judge.evaluate)),
        judge_entrypoint_sha256=P.digest(dict(module=judge.evaluate.__module__, qualname=judge.evaluate.__qualname__)),
        **{key: evaluation_file_pin(output / name) for key, name in (("judge_config_sha256", "judge-config.json"),
           ("judge_dependencies_sha256", "judge-dependencies.json"), ("heldout_sha256", "heldout"))})
    manifest = P._write_manifest(output / "package", manifest)
    P.check_package(output / "package", manifest["package_id"])
    config = dict(format="tern-volunteer-campaign-v1", package_id=manifest["package_id"], ttl=1800,
                  opts=OPTIONS, upload_chunk_bytes=8 << 20, verification_grace_seconds=5,
                  inputs={n: evaluation_file_pin(output / n) for n in
                          ("curriculum.json", "source-package.json", "judge-config.json", "judge-dependencies.json", "heldout")})
    config["browser_profile"] = browser_profile
    config["campaign_id"] = P.digest(config)
    atomic(output / "campaign.json", config)
    return config


def bound_curriculum(source, current, curriculum, index, examples_per_family=1):
    P._require(type(examples_per_family) is int and 1 <= examples_per_family <= 64, 'invalid per-family training budget')
    protected = lambda m: {k: v for k, v in m["files"].items() if v["role"] == "protected"}
    P._require(protected(source) == protected(current) and source["capabilities"] == current["capabilities"],
               "teacher binding changed across checkpoints")
    P._require(curriculum["package_id"] == source["package_id"], "teacher source identity differs")
    families = sorted({x["record"]["family"] for x in curriculum["examples"] if x["record"]["split"] == "train"})
    P._require({"language.replay", "actor.delegate.depth1", "actor.delegate.depth2"} <= set(families), "campaign coverage missing")
    selected = []
    # Pair each skill/actor example with a distinct language replay window.
    # The gate remains frozen; replay frequency addresses observed retention.
    work = [f for f in families if f != "language.replay"]
    schedule = []
    for repetition in range(examples_per_family):
        position = index * examples_per_family + repetition
        for slot, family in enumerate(work):
            schedule.extend(((family, position), ("language.replay", position * len(work) + slot)))
    for family, position in schedule:
        choices = [x for x in curriculum["examples"] if x["record"]["split"] == "train" and x["record"]["family"] == family]
        selected.append(choices[position % len(choices)])
    validation = [x for x in curriculum["examples"] if x["record"]["split"] == "valid" and x["record"]["family"] == "language.replay"]
    P._require(validation, "language validation missing")
    selected.append(validation[index % len(validation)])
    rows, receipts = [], {}
    pin = P.J.file_sha(__file__)
    for occurrence, item in enumerate(selected):
        old = item["record"]
        P._require(old["package_id"] == source["package_id"] and item["receipt"]["evidence_class"] == "fixture",
                   "unsupported teacher receipt")
        r = copy.deepcopy(old)
        r.update(package_id=current["package_id"], teacher_source_package_id=source["package_id"],
                 teacher_record_sha256=P.digest(old), trace_id=old["trace_id"] + ":donation:" + str(occurrence))
        rid = P.digest(r)
        rows.append(r)
        receipts[rid] = dict(record_sha256=rid, package_id=current["package_id"], verifier_sha256=pin,
            evidence_class="fixture", source_receipt_sha256=P.digest(item["receipt"]),
            scope="pinned supplied teachers rebound only across identical protected circuits/tokenizer/ABI; not sampled behavior")
    result = P.select_curriculum(rows, receipts, current, verifier_pins={"campaign_teacher_binding": pin},
        receipt_verifier=lambda r, receipt, _: receipt == receipts.get(P.digest(r)), required_languages=["en"])
    return result


def dataset(tool, curriculum, output, seed):
    """Serialize native whole-context outputs in the balanced schedule order."""
    train = [x for x in curriculum["examples"] if x["record"]["split"] == "train"]
    valid = [x for x in curriculum["examples"] if x["record"]["split"] == "valid"]
    seq = max(len(x["record"]["token_ids"]) for x in curriculum["examples"]) - 1
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    tokens, masks = [], []
    with tempfile.TemporaryDirectory(prefix="campaign-contexts-") as td:
        for i, example in enumerate(train):
            part = Path(td) / str(i)
            one = {**curriculum, "examples": [example, *valid]}
            P.prepare_job_data(tool, one, part, steps=1, seq=seq, seed=seed + i, whole_contexts=True)
            tokens.append((part / "train.bin").read_bytes()); masks.append((part / "train.mask.bin").read_bytes())
        for name in ("valid.bin", "valid.mask.bin", "meta.json"):
            shutil.copy2(part / name, output / name)
    (output / "train.bin").write_bytes(b"".join(tokens)); (output / "train.mask.bin").write_bytes(b"".join(masks))
    np.save(output / "starts.npy", np.arange(len(train), dtype=np.int64) * (seq + 1))
    (output / "curriculum.json").write_bytes(P.canonical(curriculum))
    (output / "windows.txt").write_text("curriculum:" + P.digest(curriculum) + " balanced-whole-context-v1\n")
    P._check_dataset(output, len(train), seq, curriculum["vocab_size"])
    return len(train), seq


def split_curriculum(curriculum):
    train = [x for x in curriculum['examples'] if x['record']['split'] == 'train']
    valid = [x for x in curriculum['examples'] if x['record']['split'] == 'valid']
    P._require(len(train) >= 2 and len(train) % 2 == 0, 'shared schedule must split into equal nonempty shards')
    n = len(train)//2
    return [{**curriculum,'examples':train[i*n:(i+1)*n]+valid} for i in range(2)]


def run_round(request_path, expected_request):
    request_path = Path(request_path).resolve(); attempt = request_path.parent
    pid_record(attempt / "worker-pid.json")
    P._require(P.J.file_sha(request_path) == expected_request, "round request changed")
    request = read(request_path); root = Path(request["campaign"])
    config = check_config(root, request["campaign_id"])
    current = P.check_package(request["checkpoint"], request["package_id"])
    initial = P.check_package(root / "package", config["package_id"])
    P._require(current["replay_pins"] == initial["replay_pins"] and current["evaluation_pins"] == initial["evaluation_pins"],
               "campaign replay/evaluator changed")
    curriculum = bound_curriculum(read(root / "source-package.json"), current, read(root / "curriculum.json"), request["round"], config.get("examples_per_family", 1))
    os.environ["TERN_AGENT_CAMPAIGN_JUDGE_CONFIG"] = str(root / "judge-config.json")
    options = dict(
        expected_package_id=current["package_id"], trainer=root / "native/hybrid_int_train", tool=root / "native/crowd_llm_tool",
        evaluator=judge.evaluate, evaluator_path=inspect.getsourcefile(judge.evaluate),
        evaluation_files={"judge_dependencies_sha256": root / "judge-dependencies.json", "judge_config_sha256": root / "judge-config.json",
                          "heldout_sha256": root / "heldout"},
        opts=config["opts"], ttl=config["ttl"], web=str(root / "web"), max_package_bytes=4096 << 20,
        verification_schedule="staged", replay_device="gpu", upload_chunk_bytes=config["upload_chunk_bytes"])
    shared = config.get('workers_per_round',1) == 2
    if shared:
        from crowd.agent_shared import SharedCoordinator
        (attempt/'round').mkdir()
        children = []
        for i, shard in enumerate(split_curriculum(curriculum)):
            seed = request['round']*2+i+1
            data = attempt/('data-'+str(i))
            steps, seq = dataset(root/'native/crowd_llm_tool',shard,data,seed)
            children.append(AgentCoordinator(request['checkpoint'],data,attempt/'round'/('shard-'+str(i)),
                steps=steps,seq=seq,seed=seed,**options))
        co = SharedCoordinator(attempt/'round',children)
    else:
        steps, seq = dataset(root/'native/crowd_llm_tool',curriculum,attempt/'data',request['round']+1)
        co = AgentCoordinator(request['checkpoint'],attempt/'data',attempt/'round',
            steps=steps,seq=seq,seed=request['round']+1,**options)
    server = ThreadingHTTPServer(("127.0.0.1", request["port"]), L.make_handler(co))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    atomic(attempt / "ready.json", dict(port=request["port"], package_id=current["package_id"], steps=steps, seq=seq,
                                      job_sha256=co.contract["job_sha256"], expires_at=co.contract["expires_at"],
                                      workers_per_round=config.get('workers_per_round',1)))
    handoff = None
    try:
        while not co.done and co.verification_failure is None and time.time() < co.contract["expires_at"]:
            atomic(attempt/'device-status.json',co.status())
            if co.pending:
                atomic(attempt / "phase.json", dict(phase="verifying"))
                time.sleep(config["verification_grace_seconds"])
                handoff = dict(request_sha256=expected_request, package_id=current["package_id"],
                               **(dict(shards=co.handoff()) if shared else
                                  dict(job_sha256=co.contract['job_sha256'],pending_sha256=co.pending_pin)))
                atomic(attempt / "verification-handoff.json", handoff)
                atomic(attempt / "phase.json", dict(phase="verifying", handoff_sha256=P.digest(handoff)))
                break
            else: time.sleep(0.5)
        if handoff is None: atomic(attempt / "result.json", dict(campaign_id=config["campaign_id"], request_sha256=expected_request,
            source_package_id=current["package_id"], completed=co.done, outcome=co.outcome,
            verification_failure=co.verification_failure, expired=not co.done and co.verification_failure is None))
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)

    if handoff is not None:
        # Drop the upload receiver's Python heap before native replay starts.
        os.execv(sys.executable, [sys.executable, "-m", __spec__.name, "verify",
                                 str(request_path), expected_request, "--handoff", P.digest(handoff)])


def verify_handoff(request_path, expected_request, expected_handoff):
    request_path = Path(request_path).resolve(); attempt = request_path.parent
    pid_record(attempt / "worker-pid.json")
    P._require(P.J.file_sha(request_path) == expected_request, "round request changed")
    request = read(request_path); root = Path(request["campaign"])
    config = check_config(root, request["campaign_id"])
    handoff = read(attempt / "verification-handoff.json")
    P._require(P.digest(handoff) == expected_handoff and handoff["request_sha256"] == expected_request and
               handoff["package_id"] == request["package_id"], "verification handoff differs")
    os.environ["TERN_AGENT_CAMPAIGN_JUDGE_CONFIG"] = str(root / "judge-config.json")
    os.environ.update(TERN_GPU_RESIDENT="0", TERN_GPU_BATCH_MB="256", TERN_GPU_POOL_MB="32")
    if 'shards' in handoff:
        from crowd.agent_shared import verify_shared
        P._require(config.get('workers_per_round') == 2 and len(handoff['shards']) == 2 and
                   [s['directory'] for s in handoff['shards']] == ['shard-0','shard-1'], 'shared handoff inventory differs')
        children = [AgentCoordinator.resume_staged(attempt/'round'/s['directory'],
            expected_job_sha256=s['job_sha256'],expected_pending_sha256=s['pending_sha256'],
            expected_package_id=request['package_id'],trainer=root/'native/hybrid_int_train',tool=root/'native/crowd_llm_tool',
            evaluator=judge.evaluate,evaluator_path=inspect.getsourcefile(judge.evaluate),
            evaluation_files={'judge_dependencies_sha256':root/'judge-dependencies.json',
                              'judge_config_sha256':root/'judge-config.json','heldout_sha256':root/'heldout'})
            for s in handoff['shards']]
        output = attempt/'round/current'
        if output.exists(): shutil.rmtree(output)
        outcome = verify_shared(children,output)
        atomic(attempt/'result.json',dict(campaign_id=config['campaign_id'],request_sha256=expected_request,
            source_package_id=request['package_id'],completed=True,outcome=outcome,verification_failure=None,expired=False))
        return
    co = AgentCoordinator.resume_staged(attempt / "round", expected_job_sha256=handoff["job_sha256"],
        expected_pending_sha256=handoff["pending_sha256"], expected_package_id=request["package_id"],
        trainer=root / "native/hybrid_int_train", tool=root / "native/crowd_llm_tool",
        evaluator=judge.evaluate, evaluator_path=inspect.getsourcefile(judge.evaluate),
        evaluation_files={"judge_dependencies_sha256": root / "judge-dependencies.json",
                          "judge_config_sha256": root / "judge-config.json", "heldout_sha256": root / "heldout"})
    co.verify_staged()
    atomic(attempt / "result.json", dict(campaign_id=config["campaign_id"], request_sha256=expected_request,
        source_package_id=request["package_id"], completed=co.done, outcome=co.outcome,
        verification_failure=co.verification_failure, expired=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare")
    for name in ("source", "curriculum", "heldout", "trainer", "tool", "web", "output", "curriculum_sha256", "heldout_sha256"):
        make.add_argument(name)
    make.add_argument("--browser-profile", choices=("desktop", "portable-paged"), default="desktop")
    for mode in ("run", "guard", "verify"):
        p = sub.add_parser(mode); p.add_argument("request"); p.add_argument("expected_request"); p.add_argument("--handoff")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.source, args.curriculum, args.heldout, args.trainer, args.tool, args.web, args.output,
            curriculum_sha256=args.curriculum_sha256, heldout_sha256=args.heldout_sha256,
            browser_profile=args.browser_profile), indent=2))
    elif args.command == "run": run_round(args.request, args.expected_request)
    elif args.command == "verify": verify_handoff(args.request, args.expected_request, args.handoff)
    else:
        attempt = Path(args.request).resolve().parent
        pid_record(attempt / "guard-pid.json")
        P._require(P.J.file_sha(args.request) == args.expected_request, "guard request changed")
        request = read(args.request)
        config = check_config(request["campaign"], request["campaign_id"])
        sys.path.insert(0, str(SOURCE / "scripts"))
        from native_qualification_guard import run
        env = {**os.environ, "TERN_THREADS":"1", "TERN_GC_MAX_MB":"256", "TERN_GC_GROWTH":"2"}
        command = [sys.executable, "-m", __spec__.name, "run", args.request, args.expected_request]
        if (attempt / "verification-handoff.json").exists():
            pin = read(attempt / "phase.json").get("handoff_sha256")
            P._require(pin and P.SHA.fullmatch(pin), "missing verification handoff pin")
            command = [sys.executable, "-m", __spec__.name, "verify", args.request, args.expected_request, "--handoff", pin]
        result = run(command, attempt / "guard",
            seconds=config["ttl"] + 600, rss_mib=16384, environment=env,
            lease="user-authorized public M5c campaign; one bounded donation and serial native verification")
        sys.exit(result)


if __name__ == "__main__": main()
