"""Versioned immutable Session2/actor binding around ordinary full-weight training.

Host packaging only: the existing Tern trainer owns numerical updates. This
profile does not reuse an old native seal or imply actor policy competence.
"""
import copy
import argparse
import json
from pathlib import Path

from crowd import agent_package as P

FORMAT = "tern-agent-session2-package-v1"
STATE_ABI = "integer-hybrid-session2-full-v1"
BINDING = "runtime-binding.json"
PATHS = dict(session="native_session", calls="native_calls", binding="native_binding_adapter",
             filesystem="native_fs_profile", actors="actor_runtime")
MANIFESTS = {k: v + ("/actor_stage1.json" if k == "actors" else "/manifest.json") for k, v in PATHS.items()}
SOURCE_TOOLS = "runtime_sources/tools.json"
SOURCE_EXPORT = "runtime_sources/export-manifest.json"
FIELDS = {"version", "kind", "paths", "pins", "source_tools_sha256", "tokenizer_sha256",
          "actor_namespace_sha256", "export_manifest_sha256", "training", "serving_qualified"}


def _read(path):
    return json.loads(Path(path).read_text())


def _check_exports(directory, metadata, exported):
    P._require(exported["vocabulary"] == metadata["V"] and
               [r["kind"] for r in exported["circuits"]] == [r["kind"] for r in metadata["tools"]],
               "compiled export component order/schema differs")
    for tool, record in zip(metadata["tools"], exported["circuits"], strict=True):
        P._require(record["source_files"], "compiled export lacks raw operand provenance")
        for name, pin in record["source_files"].items():
            P._relative(name)
            P._require(P.J.file_sha(Path(directory) / tool["dir"] / name) == pin,
                       "raw tool differs from normalized runtime source: " + tool["kind"] + "/" + name)


def _check_inputs(checkpoint, roots, pins, export_manifest):
    """Check the independently selected assets before copying a large model."""
    from tfs.session2 import verify_bundle, verify_fs_profile
    from tfs.skill_bind_adapter import verify
    checkpoint = Path(checkpoint)
    P._require(set(roots) == set(PATHS) == set(pins), "complete Session2/actor asset roots and pins required")
    P._pins(pins)
    for key, directory in roots.items():
        name = "actor_stage1.json" if key == "actors" else "manifest.json"
        P._require(P.J.file_sha(Path(directory) / name) == pins[key], "runtime source pin differs: " + key)
    session = verify_bundle(roots["session"], pins["session"])
    calls = verify_bundle(roots["calls"], pins["calls"])
    verify(roots["binding"], pins["binding"], pins["session"])
    fs_files = verify_fs_profile(roots["filesystem"])
    fs = _read(Path(roots["filesystem"]) / "manifest.json")
    tools = _read(checkpoint / "tools.json")
    exported = _read(export_manifest)
    P._require(P.J.file_sha(export_manifest) == session["source_native_manifest_sha256"]
               and exported["source_tools_sha256"] == session["source_tools_sha256"], "compiled export identity differs")
    from tfs.tools import weight_source
    _check_exports(weight_source(checkpoint, tools), tools, exported)
    tokenizer = P.J.file_sha(checkpoint / "tokenizer.json")
    P._require(session["version"] == 2 and tools["V"] == session["vocabulary"] == fs["vocabulary"],
               "Session2 vocabulary/profile differs")
    P._require(session["source_tools_sha256"] == P.J.file_sha(checkpoint / "tools.json")
               and fs["tokenizer_sha256"] == tokenizer, "Session2 source schema/tokenizer differs")
    P._require(session["canonical_fs_profile_sha256"] == pins["filesystem"]
               and calls["session2_manifest_sha256"] == pins["session"], "runtime dependency identities differ")
    for name, pin in fs_files.items():
        P._require(P.J.file_sha(Path(roots["session"]) / "canonical_fs" / name) == pin,
                   "Session2 filesystem differs from its standalone profile: " + name)
    actor = _read(Path(roots["actors"]) / "actor_stage1.json")
    namespace = _read(checkpoint / "actor_v2.json")
    P._require(actor["version"] == 3 and actor["kind"] == "actor-native-stage1-control"
               and actor["actor_lo"] == namespace["v0"]
               and actor["namespace_actors"] == namespace["actors"]
               and actor["namespace_counts"] == namespace["count_values"], "actor namespace/profile differs")
    P._require(actor["config"]["actors"] == calls["actors"]
               and actor["config"]["calls"] == calls["max_calls"], "actor/call ledger bounds differ")
    P._require(actor["latent"]["capable"] is False, "latent state needs a separately qualified training profile")
    P._require(P.digest({k: v for k, v in actor.items() if k != "sha256"}) == actor["sha256"],
               "actor profile identity differs")
    for name, pin in actor["files"].items():
        P._relative(name)
        P._require(P.J.file_sha(Path(roots["actors"]) / name) == pin, "actor operand identity differs: " + name)
    return dict(version=1, kind="session2-actor-full-training-binding", paths=dict(PATHS), pins=dict(pins),
                source_tools_sha256=P.J.file_sha(checkpoint / "tools.json"), tokenizer_sha256=tokenizer,
                actor_namespace_sha256=P.J.file_sha(checkpoint / "actor_v2.json"),
                export_manifest_sha256=P.J.file_sha(export_manifest),
                training="ordinary-autoregressive-policy; fixed-runtime-outputs-masked", serving_qualified=False)


def create_package(checkpoint, out, *, runtime_roots, runtime_pins, export_manifest, learned, optimizer,
                   capabilities, replay_pins, evaluation_pins):
    checkpoint = Path(checkpoint)
    P._require(not any((checkpoint / n).exists() for n in ("BOUND.sha256", "native_binding.json")),
               "initial/native training seals require their own archive migration")
    binding = _check_inputs(checkpoint, runtime_roots, runtime_pins, export_manifest)
    assets = {PATHS[k]: runtime_roots[k] for k in PATHS}
    assets[SOURCE_TOOLS] = checkpoint / "tools.json"
    assets[SOURCE_EXPORT] = export_manifest
    capabilities = copy.deepcopy(capabilities)
    capabilities["asset_paths"] = sorted(set(capabilities.get("asset_paths", [])) | set(PATHS.values())
                                          | {BINDING, SOURCE_TOOLS, SOURCE_EXPORT, "actor_v2.json"})
    return P._create_package(checkpoint, out, learned=learned, optimizer=optimizer, capabilities=capabilities,
                             replay_pins=replay_pins, evaluation_pins=evaluation_pins,
                             protected_assets=assets, session_binding=binding)


def runtime_metadata(binding):
    """Current relative pointers; stale source-runtime pins remain provenance only."""
    return dict(version=3, required="skill-session-v2", profile="session2-actor-full-training-v1",
                bundle_dir=PATHS["session"], bundle_manifest_sha256=binding["pins"]["session"],
                call_profile_dir=PATHS["calls"], call_manifest_sha256=binding["pins"]["calls"],
                binding_adapter_dir=PATHS["binding"], binding_adapter_sha256=binding["pins"]["binding"],
                canonical_fs_profile_dir=PATHS["filesystem"],
                canonical_fs_profile_sha256=binding["pins"]["filesystem"],
                actor_profile_dir=PATHS["actors"], actor_profile_sha256=binding["pins"]["actors"],
                tokenizer_sha256=binding["tokenizer_sha256"], training_state_abi=STATE_ABI,
                binding_file=BINDING, serving_qualified=False)


def write_binding(directory, binding):
    directory = Path(directory)
    tools = _read(directory / "tools.json")
    tools["native_runtime"] = runtime_metadata(binding)
    (directory / "tools.json").write_bytes(P.canonical(tools) + b"\n")
    (directory / BINDING).write_bytes(P.canonical(binding) + b"\n")


def validate_binding(directory, manifest):
    directory = Path(directory)
    b = _read(directory / BINDING)
    P._require(set(b) == FIELDS and b["version"] == 1
               and b["kind"] == "session2-actor-full-training-binding" and b["paths"] == PATHS
               and b["training"] == "ordinary-autoregressive-policy; fixed-runtime-outputs-masked"
               and b["serving_qualified"] is False, "unsupported Session2 training binding")
    P._pins(b["pins"])
    P._require(set(b["pins"]) == set(PATHS), "incomplete runtime pins")
    for path in [BINDING, SOURCE_TOOLS, SOURCE_EXPORT, "actor_v2.json", *MANIFESTS.values()]:
        P._require(manifest["files"].get(path, {}).get("role") == "protected", "runtime binding must be protected: " + path)
    for root in PATHS.values():
        rows = [entry for name, entry in manifest["files"].items() if name.startswith(root + "/")]
        P._require(rows and all(e["role"] == "protected" for e in rows), "runtime operands must be protected")
    P._require(P.J.file_sha(directory / "tokenizer.json") == b["tokenizer_sha256"]
               and P.J.file_sha(directory / "actor_v2.json") == b["actor_namespace_sha256"]
               and P.J.file_sha(directory / SOURCE_TOOLS) == b["source_tools_sha256"], "binding tokenizer/source identity differs")
    tools, source = _read(directory / "tools.json"), _read(directory / SOURCE_TOOLS)
    P._require(tools.get("native_runtime") == runtime_metadata(b), "current runtime metadata differs")
    # Only runtime provenance and materialized tool paths may differ from source.
    def schema(value):
        result = {k: v for k, v in value.items() if k != "native_runtime"}
        result["tools"] = [{k: v for k, v in row.items() if k != "dir"} for row in value["tools"]]
        return result
    P._require(schema(tools) == schema(source), "runtime rebuild changed tool schema or token IDs")
    # Reuse the source schema without mutating the package or manufacturing an old seal.
    from tfs.session2 import verify_bundle, verify_fs_profile
    from tfs.skill_bind_adapter import verify
    session = verify_bundle(directory / PATHS["session"], b["pins"]["session"])
    P._require(P.J.file_sha(directory / SOURCE_EXPORT) == b["export_manifest_sha256"]
               == session["source_native_manifest_sha256"], "runtime export provenance differs")
    exported = _read(directory / SOURCE_EXPORT)
    P._require(exported["source_tools_sha256"] == b["source_tools_sha256"], "export source schema differs")
    _check_exports(directory, tools, exported)
    calls = verify_bundle(directory / PATHS["calls"], b["pins"]["calls"])
    verify(directory / PATHS["binding"], b["pins"]["binding"], b["pins"]["session"])
    P._require(session["source_tools_sha256"] == b["source_tools_sha256"]
               and session["vocabulary"] == manifest["vocab_size"]
               and calls["session2_manifest_sha256"] == b["pins"]["session"], "current runtime identity differs")
    for key, path in MANIFESTS.items():
        P._require(P.J.file_sha(directory / path) == b["pins"][key], "runtime manifest differs: " + key)
    fs = _read(directory / MANIFESTS["filesystem"])
    P._require(fs["tokenizer_sha256"] == b["tokenizer_sha256"]
               and fs["vocabulary"] == manifest["vocab_size"]
               and session["canonical_fs_profile_sha256"] == b["pins"]["filesystem"], "filesystem/tokenizer binding differs")
    for name, pin in verify_fs_profile(directory / PATHS["filesystem"]).items():
        P._require(P.J.file_sha(directory / PATHS["session"] / "canonical_fs" / name) == pin,
                   "runtime filesystem operand differs: " + name)
    actor = _read(directory / MANIFESTS["actors"])
    namespace = _read(directory / "actor_v2.json")
    P._require(actor["version"] == 3 and actor["actor_lo"] == namespace["v0"]
               and actor["namespace_actors"] == namespace["actors"]
               and actor["namespace_counts"] == namespace["count_values"]
               and actor["config"]["actors"] == calls["actors"]
               and actor["config"]["calls"] == calls["max_calls"]
               and actor["latent"]["capable"] is False, "actor namespace/ledger binding differs")
    P._require(P.digest({k: v for k, v in actor.items() if k != "sha256"}) == actor["sha256"], "actor profile differs")
    for name, pin in actor["files"].items():
        P._relative(name)
        P._require(P.J.file_sha(directory / PATHS["actors"] / name) == pin, "actor operand differs: " + name)
    P._require(not any((directory / n).exists() for n in ("BOUND.sha256", "native_binding.json", "operator_profile.json")),
               "training binding must not reuse an old native serving seal/profile")
    return b


def parameter_roles(checkpoint):
    """Existing trainer serializer roles; no tensor conversion or new optimizer."""
    from grow import core as G
    from tern import intref_hybrid as H
    checkpoint = Path(checkpoint)
    cfg = G.load_cfg(checkpoint)
    bases = list(H.gain_names(cfg))
    learned = {name + ".npy" for name in bases}
    for name, _, _ in H.mat_names(cfg):
        learned.update((name + ".npy", name + ".e.npy"))
        bases.append(name)
    optimizer = {name + suffix for name in bases for suffix in (".m.npy", ".ct.npy", ".r2hi.npy", ".r2lo.npy")}
    if (checkpoint / "E.tacc.npy").exists():
        optimizer |= {"E.tacc.npy", "E.tst.npy", "E.tr2hi.npy", "E.tr2lo.npy"}
    return learned, optimizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Verify an already rebuilt package")
    parser.add_argument("--expected-package-id")
    for name in ("checkpoint", "runtime", "actors", "output", "runtime-pins", "replay-pins", "evaluation-pins"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        if not args.expected_package_id:
            parser.error("--expected-package-id is required for verification")
        manifest = P.check_package(args.verify, args.expected_package_id)
        P._require(manifest["format"] == FORMAT, "not a Session2 training package")
        P._check_native_roles(args.verify, manifest)
    else:
        required = ("checkpoint", "runtime", "actors", "output", "runtime_pins", "replay_pins", "evaluation_pins")
        if not all(getattr(args, name) for name in required):
            parser.error("rebuild requires checkpoint, runtime, actors, output and all three external pin files")
        roots = {key: args.runtime / sub for key, sub in
                 dict(session="session", calls="calls", binding="binding", filesystem="fs").items()}
        roots["actors"] = args.actors
        learned, optimizer = parameter_roles(args.checkpoint)
        manifest = create_package(args.checkpoint, args.output, runtime_roots=roots,
            runtime_pins=_read(args.runtime_pins), export_manifest=args.runtime / "base/manifest.json",
            learned=learned, optimizer=optimizer,
            capabilities=dict(abi_version="session2-actor-training-v1", serving_qualified=False),
            replay_pins=_read(args.replay_pins), evaluation_pins=_read(args.evaluation_pins))
        P._check_native_roles(args.output, manifest)
        P._require(all(P.J.file_sha(args.checkpoint / name) == manifest["files"][name]["sha256"]
                       for name in learned | optimizer), "rebuild changed source learned/optimizer state")
    print(json.dumps(dict(package_id=manifest["package_id"], format=manifest["format"],
                         files=len(manifest["files"]), bytes=sum(e["size"] for e in manifest["files"].values()),
                         serving_qualified=False), indent=2))


if __name__ == "__main__":
    main()
