"""Structural binding fixtures, not actor competence or native graph execution."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from crowd import agent_package as P, agent_session2 as S
from test_agent_package import package  # noqa: F401
from test_agent_package import dataset


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(P.canonical(value) + b"\n")


@pytest.fixture
def inputs(package, tmp_path):
    source, old = package
    tools = json.loads((source / "tools.json").read_text())
    tools.update(V=8, v0=4, native_runtime={"required": "skill-session-v2", "old": "missing-and-stale"})
    write(source / "tools.json", tools)
    write(source / "actor_v2.json", dict(v0=4, actors=2, count_values=3))
    exported = tmp_path / "export-manifest.json"
    write(exported, dict(vocabulary=8, source_tools_sha256=P.J.file_sha(source / "tools.json"),
                        circuits=[dict(kind=t["kind"], source_files={n:e["sha256"] for n,e in P._files(source/t["dir"]).items()})
                                  for t in tools["tools"]]))
    roots = {k: tmp_path / ("fixture-" + k) for k in S.PATHS}
    for path in roots.values():
        path.mkdir()
    fs = roots["filesystem"]
    np.save(fs / "config.npy", np.arange(3, dtype=np.int64))
    np.save(fs / "fs.npy", np.arange(4, dtype=np.int64))
    write(fs / "codec/manifest.json", dict(tables={}))
    write(fs / "manifest.json", dict(vocabulary=8, tokenizer_sha256=P.J.file_sha(source / "tokenizer.json"),
          graphs={"fs": P.J.file_sha(fs / "fs.npy")}, config_sha256=P.J.file_sha(fs / "config.npy"),
          codec_manifest_sha256=P.J.file_sha(fs / "codec/manifest.json")))
    shutil.copytree(fs, roots["session"] / "canonical_fs")
    files = P._files(roots["session"])
    write(roots["session"] / "manifest.json", dict(version=2, vocabulary=8,
          source_tools_sha256=P.J.file_sha(source / "tools.json"),
          source_native_manifest_sha256=P.J.file_sha(exported),
          canonical_fs_profile_sha256=P.J.file_sha(fs / "manifest.json"),
          artifacts={n: e["sha256"] for n, e in files.items()}))
    sid = P.J.file_sha(roots["session"] / "manifest.json")
    for k in ("calls", "binding"):
        np.save(roots[k] / "graph.npy", np.arange(2, dtype=np.int64))
        write(roots[k] / "manifest.json", dict(session2_manifest_sha256=sid, actors=2, max_calls=4,
              artifacts={"graph.npy": P.J.file_sha(roots[k] / "graph.npy")}))
    np.save(roots["actors"] / "system.npy", np.arange(3, dtype=np.int64))
    actor = dict(version=3, kind="actor-native-stage1-control", actor_lo=4, namespace_actors=2,
                 namespace_counts=3, config=dict(actors=2, calls=4), latent=dict(capable=False),
                 files={"system.npy": P.J.file_sha(roots["actors"] / "system.npy")})
    actor["sha256"] = P.digest(actor)
    write(roots["actors"] / "actor_stage1.json", actor)
    pins = {k: P.J.file_sha(v / ("actor_stage1.json" if k == "actors" else "manifest.json")) for k, v in roots.items()}
    return source, old, roots, pins


def build(inputs, target):
    source, old, roots, pins = inputs
    return S.create_package(source, target, runtime_roots=roots, runtime_pins=pins,
                            export_manifest=target.parent / "export-manifest.json",
                            learned=["learned.npy"], optimizer=["learned.m.npy"],
                            capabilities={"abi_version": "session2-actor-training-v1"},
                            replay_pins=old["replay_pins"], evaluation_pins=old["evaluation_pins"])


def rehash(path, manifest):
    for name, entry in P._files(path, package=True).items():
        manifest["files"][name] = {**entry, "role": manifest["files"].get(name, {}).get("role", "protected")}
    return P._write_manifest(path, manifest)


def test_rebuild_relocates_preserves_weights_and_replaces_stale_binding(inputs, tmp_path):
    source, _, roots, _ = inputs
    original = {n: (source / n).read_bytes() for n in ("learned.npy", "learned.m.npy", "tokenizer.json", "actor_v2.json")}
    target = tmp_path / "rebuilt"
    manifest = build(inputs, target)
    assert manifest["format"] == S.FORMAT and manifest["training_state_abi"] == S.STATE_ABI
    for name, contents in original.items():
        assert (target / name).read_bytes() == contents
    assert json.loads((target / S.SOURCE_TOOLS).read_text())["native_runtime"]["old"] == "missing-and-stale"
    assert "old" not in json.loads((target / "tools.json").read_text())["native_runtime"]
    moved = tmp_path / "relocated"
    target.rename(moved)
    shutil.rmtree(source)
    for root in roots.values():
        shutil.rmtree(root)
    assert P.check_package(moved, manifest["package_id"]) == manifest
    assert not (moved / "native_bundle.json").exists()


@pytest.mark.parametrize("change", ["tokenizer", "ledger", "source-schema", "operand", "raw-operand", "actor-namespace"])
def test_rebuild_refuses_incompatible_inputs_before_copy(inputs, tmp_path, change):
    source, _, roots, pins = inputs
    if change == "tokenizer":
        (source / "tokenizer.json").write_text('{"changed":true}')
    elif change == "source-schema":
        tools = json.loads((source / "tools.json").read_text())
        tools["V"] = 9
        write(source / "tools.json", tools)
    elif change == "operand":
        np.save(roots["actors"] / "system.npy", np.arange(5, dtype=np.int64))
    elif change == "raw-operand":
        np.save(source / "circuits/0/fixed.npy", np.array([1, 1, 1], np.int8))
    else:
        path = roots["actors"] / "actor_stage1.json"
        actor = json.loads(path.read_text())
        if change == "ledger":
            actor["config"]["calls"] = 3
        else:
            actor["actor_lo"] = 5
        actor["sha256"] = P.digest({k: v for k, v in actor.items() if k != "sha256"})
        write(path, actor)
        pins["actors"] = P.J.file_sha(path)
    with pytest.raises(ValueError):
        build(inputs, tmp_path / "must-not-copy")
    assert not (tmp_path / "must-not-copy").exists()


@pytest.mark.parametrize("change", ["stale-pointer", "source-schema", "mutable-runtime", "downgrade", "runtime-operand"])
def test_current_binding_rejects_changes_even_with_rehashed_manifest(inputs, tmp_path, change):
    target = tmp_path / "rebuilt"
    manifest = build(inputs, target)
    if change in ("stale-pointer", "source-schema"):
        tools = json.loads((target / "tools.json").read_text())
        if change == "stale-pointer":
            tools["native_runtime"]["bundle_dir"] = "old_missing_runtime"
        else:
            tools["tools"][0]["lo"] = 7
        write(target / "tools.json", tools)
    elif change == "mutable-runtime":
        manifest["files"][S.BINDING]["role"] = "learned"
    elif change == "downgrade":
        manifest.update(format=P.FORMAT, training_state_abi=P.NATIVE_STATE_ABI)
    else:
        np.save(target / S.PATHS["calls"] / "graph.npy", np.arange(5, dtype=np.int64))
    rehash(target, manifest)
    with pytest.raises(ValueError):
        P.check_package(target)


def test_session_job_preserves_abi_and_requires_autoregressive_tapes(inputs, tmp_path, monkeypatch):
    target = tmp_path / "rebuilt"
    manifest = build(inputs, target)
    # This test concerns dispatch, not the fixture's non-model parameter names.
    monkeypatch.setattr(P, "_check_native_roles", lambda *_: None)
    data, pin = dataset(tmp_path, manifest)
    kwargs = dict(job_id="session-fixture", steps=1, seq=4, seed=1, expires_at=100,
                  curriculum_sha256=pin)
    for options in ("", "mixed=4", "mixed=1"):
        with pytest.raises(ValueError, match="explicit autoregressive"):
            P.make_job(target, data, opts=options, **kwargs)
    job = P.make_job(target, data, opts="mixed=0", **kwargs)
    assert job["training_state_abi"] == S.STATE_ABI
    assert P.validate_job(job, target, data, opted_in=True, expected_job_sha256=job["job_sha256"],
                          current_package_id=manifest["package_id"], now=1) == manifest


@pytest.mark.parametrize("storage", [False, True])
def test_browser_verifies_training_view_and_rejects_stale_or_missing_metadata(inputs, tmp_path, storage):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    target = tmp_path / "rebuilt"
    build(inputs, target)
    script = r"""
const fs=require('fs'),path=require('path'),A=require('./crowd/static/agent_package.js');
(async()=>{
  const root=process.argv[1],m=JSON.parse(fs.readFileSync(path.join(root,'agent-package.json')));
  const stored=process.argv[2]==='blob',source=b=>stored?new Blob([b]):b;
  const assets=new Map(Object.keys(m.files).map(n=>[n,source(new Uint8Array(fs.readFileSync(path.join(root,n))))]));
  await A.checkPackage(m,assets,m.package_id);
  const names=A.trainingFiles(m),view=new Map(names.map(n=>[n,assets.get(n)]));
  await A.checkPackage(m,view,m.package_id,{forTraining:true});
  let rejected=0;
  const missing=new Map(view);missing.delete('runtime-binding.json');
  try {await A.checkPackage(m,missing,m.package_id,{forTraining:true});} catch(e) {rejected++;}
  const legacy=structuredClone(m);legacy.format='tern-agent-package-v1';legacy.training_state_abi='integer-hybrid-full-v1';
  delete legacy.package_id;legacy.package_id=await A.digest(legacy);
  try {await A.checkPackage(legacy,assets,legacy.package_id);} catch(e) {rejected++;}
  const changed=structuredClone(m),bad=new Map(view),tools=JSON.parse(fs.readFileSync(path.join(root,'tools.json'),'utf8'));
  tools.native_runtime.bundle_dir='missing_old_runtime';bad.set('tools.json',source(new TextEncoder().encode(JSON.stringify(tools))));
  changed.files['tools.json']={...(await A.files(new Map([['tools.json',bad.get('tools.json')]])))['tools.json'],role:'protected'};
  delete changed.package_id;changed.package_id=await A.digest(changed);
  try {await A.checkPackage(changed,bad,changed.package_id,{forTraining:true});} catch(e) {rejected++;}
  console.log(JSON.stringify({full:assets.size,view:view.size,rejected}));
})().catch(e=>{console.error(e.stack);process.exitCode=1});
"""
    result = subprocess.run([node, "-e", script, str(target), "blob" if storage else "memory"], cwd=P.J.ROOT, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["rejected"] == 3
    assert receipt["view"] < receipt["full"]
