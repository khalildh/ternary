"""Offline identities in existing signed TTL cards; evidence is not attestation."""
import copy
import hashlib
import json
from pathlib import Path
from . import msg_rt as MR

EXT = "dev.ternary/native-skill/v1"
PACKAGE_EXT = "dev.ternary/package/v1"
EXTERNAL_ACTOR_TARGET_ABI = "7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555"
SUPPORTED = frozenset(("calc", "sort"))
BACKENDS = {"fixture-cpu": "fixture", "native-tern-metal": "native-replay"}

def digest(value):
    return hashlib.sha256(MR.canon(value)).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def verify_external_abi_manifest(path):
    """Offline target-schema pin, never admission of a live raw int64 record."""
    manifest = json.loads(Path(path).read_text())
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    if manifest.get("sha256") != EXTERNAL_ACTOR_TARGET_ABI or digest(body) != EXTERNAL_ACTOR_TARGET_ABI:
        raise ValueError("unsupported external actor transport schema")
    return manifest

def build_descriptor(step, artifacts, *, skills=("calc", "sort"), evidence=(), binary=None):
    """Hash actual operands without loading model tensors; paths stay portable."""
    step, artifacts = Path(step), Path(artifacts)
    manifest = json.loads((artifacts / "manifest.json").read_text())
    schemas = json.loads((step / "tools.json").read_text())
    if manifest.get("version") != 2 or manifest.get("composition_semantics") != "source-isolated-v1":
        raise ValueError("unsupported native composition ABI")
    if manifest.get("tools") != schemas or manifest.get("vocabulary") != schemas.get("V"):
        raise ValueError("checkpoint and circuit schemas differ")
    selected = list(skills)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= SUPPORTED:
        raise ValueError("unsupported or duplicate remotely callable skill")
    available = {c["kind"] for c in manifest["circuits"]}
    if len(available) != len(manifest["circuits"]) or \
            len({c["file"] for c in manifest["circuits"]}) != len(manifest["circuits"]):
        raise ValueError("duplicate native circuit identity")
    if not set(selected) <= available or not manifest.get("composition"):
        raise ValueError("missing native skill/composition artifact")
    files = []
    def pin(scope, name, path):
        files.append({"scope": scope, "name": name, "sha256": file_hash(path)})
    for path in sorted(step.glob("*.npy")):
        pin("checkpoint", path.name, path)
    if not files:
        raise ValueError("checkpoint contains no tensors")
    for name in ("cfg.npy", "tokenizer.json", "groups.npy", "members.npy", "padding.npy", "window.npy",
                 "qlevels.npy", "rope.npy", "ropeint.npy", "rope_glob.npy"):
        path = next((p / name for p in (step, step.parent) if (p / name).is_file()), None)
        if path is None:
            if name in ("cfg.npy", "tokenizer.json"):
                raise ValueError(f"missing native identity file: {name}")
            continue
        if not any(p["scope"] == "checkpoint" and p["name"] == name for p in files):
            pin("checkpoint", name, path)
    for name in ("tools.json", "actor_v2.json"):
        if (step / name).is_file():
            pin("schema", name, step / name)
    for circuit in manifest["circuits"]:
        name = circuit["file"]
        if Path(name).name != name or not name.endswith(".npy"):
            raise ValueError("circuit path must be a local filename")
        pin("artifacts", name, artifacts / name)
        if files[-1]["sha256"] != circuit["sha256"]:
            raise ValueError("native circuit hash differs from export manifest")
    pin("artifacts", "composition.npy", artifacts / "composition.npy")
    if files[-1]["sha256"] != manifest["composition"]["sha256"]:
        raise ValueError("native composition hash differs from export manifest")
    for name, projection in manifest.get("result_projections", {}).items():
        filename = projection["file"]
        if name not in SUPPORTED or Path(filename).name != filename or projection.get("format") != "safe-base-result-v1":
            raise ValueError("unsupported result projection")
        pin("artifacts", filename, artifacts / filename)
        if files[-1]["sha256"] != projection["sha256"]:
            raise ValueError("native result projection hash differs")
    root = Path(__file__).resolve().parent.parent
    for name in ("examples/skill_runtime.tern", "examples/native_skill_rpc.tern", "tfs/native_result.py"):
        pin("runtime", name, root / name)
    if binary is not None:
        pin("executable", "native_skill_rpc", binary)
    files.sort(key=lambda p: (p["scope"], p["name"]))
    return _descriptor(files, schemas, manifest, selected, evidence)


def _descriptor(files, schemas, manifest, selected, evidence):
    by_scope = lambda scope: [p for p in files if p["scope"] == scope]
    tokenizer = next(p["sha256"] for p in files if p["name"] == "tokenizer.json")
    pins = {"checkpoint_sha256": digest(by_scope("checkpoint")), "tokenizer_sha256": tokenizer,
            "schema_sha256": digest(by_scope("schema")), "circuits_sha256": digest(by_scope("artifacts")),
            "composition_sha256": next(p["sha256"] for p in files if p["name"] == "composition.npy"),
            "runtime_sha256": digest(by_scope("runtime"))}
    if by_scope("executable"):
        pins["executable_sha256"] = by_scope("executable")[0]["sha256"]
    abi = {"artifact_version": 2, "composition_semantics": "source-isolated-v1",
           "schema_sha256": pins["schema_sha256"], "vocabulary": schemas["V"], "base_vocabulary": schemas["v0"],
           "components": [c["kind"] for c in manifest["circuits"]], "capacity": manifest["capacity"],
           "circuit_files": {c["kind"]: c["file"] for c in manifest["circuits"]},
           "service_kind": "explicit-single-circuit", "provisional": True,
           "ticket_layer": "typed-rpc-host-transport", "wire_protocol": "ttl/0.1",
           "payload_codec": "native-token-ids/v1", "external_actor_abi_sha256": None,
           "external_actor_target_abi_sha256": EXTERNAL_ACTOR_TARGET_ABI,
           "external_actor_binding": "pending-compiled-controller",
           "result_projections": manifest.get("result_projections", {})}
    identity = digest({"pins": pins, "abi": abi})
    records = []
    for name in selected:
        receipts = [copy.deepcopy(e) for e in evidence if e.get("skill") == name]
        for receipt in receipts:
            validate_evidence(receipt, identity)
        records.append({"name": name, "evidence": receipts,
                        "certified": any(e["backend"] == "native-tern-metal" for e in receipts)})
    result = {"protocol": "native-skill", "version": 1, "engine": "compiled-skill-rpc",
              "learned_delegation": False, "abi": abi, "abi_sha256": digest(abi), "pins": pins,
              "tokenizer_sha256": tokenizer, "identity_sha256": identity, "files": files, "skills": records}
    return verify_descriptor({**result, "descriptor_id": digest(result)})

def verify_files(descriptor, step, artifacts, *, binary=None):
    verify_descriptor(descriptor)
    expected = build_descriptor(step, artifacts, skills=[s["name"] for s in descriptor["skills"]],
                                evidence=[e for s in descriptor["skills"] for e in s["evidence"]], binary=binary)
    if descriptor != expected:
        raise ValueError("native files no longer match descriptor")
    return descriptor

def validate_evidence(receipt, identity):
    if not isinstance(receipt, dict):
        raise ValueError("malformed capability evidence")
    if receipt.get("identity_sha256") != identity or receipt.get("backend") not in BACKENDS:
        raise ValueError("evidence identity/backend differs")
    if receipt.get("evidence_class") != BACKENDS[receipt["backend"]] or receipt.get("passed") is not True:
        raise ValueError("nonpositive or incompatible evidence")
    if type(receipt.get("cases")) is not int or receipt["cases"] < 1:
        raise ValueError("positive test cases required")
    for field in ("trace_sha256", "verifier_sha256"):
        value = receipt.get(field, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("evidence hash missing")

def verify_descriptor(descriptor):
    if not isinstance(descriptor, dict):
        raise ValueError("native capability must be an object")
    if descriptor.get("protocol") != "native-skill" or type(descriptor.get("version")) is not int or descriptor.get("version") not in (1, 2):
        raise ValueError("unsupported native capability version")
    if descriptor.get("version") == 2 and (not isinstance(descriptor.get("abi"), dict) or
            descriptor["abi"].get("composition_semantics") != "guarded-session2-rpc-v1" or descriptor["abi"].get("fixture_only")):
        raise ValueError("unsupported version 2 native ABI")
    if digest({k: v for k, v in descriptor.items() if k != "descriptor_id"}) != descriptor.get("descriptor_id"):
        raise ValueError("native descriptor hash differs")
    if descriptor.get("engine") != "compiled-skill-rpc" or descriptor.get("learned_delegation") is not False:
        raise ValueError("unsupported native execution engine")
    if not isinstance(descriptor.get("abi"), dict) or not isinstance(descriptor.get("pins"), dict) or \
            not isinstance(descriptor.get("skills"), list):
        raise ValueError("malformed native descriptor fields")
    if digest(descriptor["abi"]) != descriptor.get("abi_sha256"):
        raise ValueError("native ABI hash differs")
    abi = descriptor["abi"]
    if descriptor["version"] == 1 and abi.get("composition_semantics") == "guarded-session2-rpc-v1":
        raise ValueError("guarded service requires descriptor version 2")
    if abi.get("fixture_only") is not True:
        if descriptor["version"] == 2:
            from .native_abi2 import validate_abi
            validate_abi(descriptor)
        if abi.get("artifact_version") != 2 or abi.get("composition_semantics") not in ("source-isolated-v1", "guarded-session2-rpc-v1") or \
                abi.get("service_kind") != "explicit-single-circuit" or \
                abi.get("ticket_layer") != "typed-rpc-host-transport" or \
                abi.get("wire_protocol") != "ttl/0.1" or abi.get("payload_codec") != "native-token-ids/v1":
            raise ValueError("unsupported native execution ABI")
        if type(abi.get("base_vocabulary")) is not int or type(abi.get("vocabulary")) is not int or \
                not 0 < abi["base_vocabulary"] < abi["vocabulary"] < 2 ** 24:
            raise ValueError("invalid native vocabulary ABI")
        if descriptor.get("tokenizer_sha256") != descriptor["pins"].get("tokenizer_sha256"):
            raise ValueError("native tokenizer alias differs")
    if type(abi.get("capacity")) is not int or not 1 <= abi["capacity"] <= 32768:
        raise ValueError("invalid native context capacity")
    if digest({"pins": descriptor["pins"], "abi": descriptor["abi"]}) != descriptor.get("identity_sha256"):
        raise ValueError("native identity hash differs")
    names = []
    for skill in descriptor["skills"]:
        if not isinstance(skill, dict) or not isinstance(skill.get("name"), str) or \
                not isinstance(skill.get("evidence"), list) or type(skill.get("certified")) is not bool:
            raise ValueError("malformed native skill evidence")
        names.append(skill["name"])
        if skill["name"] not in SUPPORTED:
            raise ValueError("unsupported remotely callable skill")
        if abi.get("fixture_only") is True and (skill["certified"] or skill["evidence"]):
            raise ValueError("fixture capabilities cannot carry native certification evidence")
        for receipt in skill["evidence"]:
            validate_evidence(receipt, descriptor["identity_sha256"])
        if skill.get("certified") != any(e["backend"] == "native-tern-metal" for e in skill["evidence"]):
            raise ValueError("certification has no native positive evidence")
        if skill["certified"] and "executable_sha256" not in descriptor["pins"]:
            raise ValueError("native certification requires a pinned executable")
    if not names or len(set(names)) != len(names):
        raise ValueError("duplicate or missing native skills")
    return descriptor

def attach_card(body, descriptor):
    verify_descriptor(descriptor)
    return {**body, "ext": {**body.get("ext", {}), EXT: copy.deepcopy(descriptor)}}

def bind_package(body, package_id):
    """Detached signed binding avoids package/capability content-hash cycles."""
    if not isinstance(package_id, str) or len(package_id) != 64 or \
            any(c not in "0123456789abcdef" for c in package_id):
        raise ValueError("invalid package identity")
    descriptor = verify_descriptor(body.get("ext", {}).get(EXT, {}))
    return {**body, "ext": {**body["ext"], PACKAGE_EXT: {
        "version": 1, "package_id": package_id, "capability_id": descriptor["descriptor_id"]}}}

def package_of(card, descriptor):
    binding = card.get("ext", {}).get(PACKAGE_EXT)
    if binding is None:
        return None  # explicit provisional fixture; never complete-package evidence
    if not isinstance(binding, dict):
        raise ValueError("malformed native package binding")
    if binding.get("version") != 1 or binding.get("capability_id") != descriptor["descriptor_id"]:
        raise ValueError("package/capability binding differs")
    bind_package({"ext": {EXT: descriptor}}, binding.get("package_id"))
    return binding["package_id"]

def discover(card, pinned, *, certified=False, verifier_pins=()):
    why = MR.verify_card(card, pinned=set(pinned))
    if why:
        raise ValueError(f"TTL card: {why}")
    if not isinstance(card.get("versions"), list) or MR.TTL not in card["versions"] or \
            not isinstance(card.get("kinds"), list) or "ask" not in card["kinds"]:
        raise ValueError("TTL card does not support this native transport version/kind")
    descriptor = verify_descriptor(card.get("ext", {}).get(EXT, {}))
    package_of(card, descriptor)
    if certified and not any(e["backend"] == "native-tern-metal" and e["verifier_sha256"] in verifier_pins
                             for s in descriptor["skills"] for e in s["evidence"]):
        raise ValueError("no native replay evidence from a pinned verifier")
    return copy.deepcopy(descriptor)
