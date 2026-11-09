"""Whole-byte mixed-v4 and teacher-v5 source snapshots; no job, browser or serving admission.

Large-source hash/copy work requires an external resource-owner lease. Existing
full-v1 and positive-only joint package formats keep their original semantics.
"""
import json
from pathlib import Path
import shutil

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_mixed_contract as M

FORMAT = "tern-agent-mixed-source-package-v1"
KIND = "unqualified-mixed-v4-source"
TEACHER_FORMAT = "tern-agent-mixed-source-package-v2"
TEACHER_KIND = "unqualified-mixed-teacher-v5-source"
FIELDS = J.FIELDS | {"gradient_counter_profile"}


def _container(abi):
    if abi==M.ABI:
        return FORMAT,KIND
    P._require(abi==M.TEACHER_ABI,"unsupported mixed source snapshot ABI")
    return TEACHER_FORMAT,TEACHER_KIND


def _profile(directory, description):
    meta = C._small(directory/"latent/meta.npy","int64",(10,)).tolist()
    train = C._small(directory/"latent/train.meta.npy","int64",(8,)).tolist()
    rule = C._small(directory/"latent/trit.meta.npy","int64",(10,)).tolist()
    abi = description["proposed_training_state_abi"]
    teacher = abi==M.TEACHER_ABI
    lr_details = (dict(learning_rate_peak_i64_decimal=description["learning_rate_peak_i64_decimal"])
                  if teacher else {})
    return dict(version=2 if teacher else 1,native_source_profile=description["native_continuation_profile"],
        training_profile=abi,gradient_counter_profile=M.GRADIENT,D=description["D"],V=description["V"],
        layers=description["layers"],schedule_sha256=description["schedule_sha256"],
        data_profile_sha256=description["data_profile_sha256"],
        fixed_capture_profile=description["fixed_capture_profile"],
        seeds_i64_decimal=description["seeds_i64_decimal"],
        learning_rate_i64_decimal=description["learning_rate_i64_decimal"],
        latent_meta_fixed=[meta[i] for i in (0,1,2,4,5,8,9)],
        latent_train_fixed_i64_decimal=[str(train[i]) for i in (0,2,5,6,7)],
        latent_rule_fixed_i64_decimal=[str(rule[i]) for i in (6,7)],embedding_fraction_bits=5, **lr_details)


def _continuation(directory, description):
    train = C._small(directory/"latent/train.meta.npy","int64",(8,)).tolist()
    return {key:description[key] for key in ("base_rule_domains","embedding_u_steps","global_steps",
        "class_steps","latent_offset","next_schedule_position","bucket_cursors","seeds_i64_decimal")} | {
        "latent_u_steps":description["latent"]["optimizer_steps"],
        "latent_effective_flips":description["latent"]["effective_flips"],
        "latent_observed_eta_gamma_i64_decimal":[str(train[i]) for i in (3,4)]}


def create_source_package(checkpoint, out, *, expected_source_inventory_sha256,
                          protected_source_files, capabilities, replay_pins, evaluation_pins,
                          protected_assets=None, max_source_bytes=64<<20, max_package_bytes=64<<20,
                          training_state_abi=M.ABI):
    """Copy exact raw mixed state and separately pinned fixed runtime assets.

    This preserves the existing source objective, not an RNG restart or a claim
    that the source's training history has been independently authenticated.
    Fixed capture-profile package IDs remain distinct from this learner's ID.
    """
    checkpoint, out = Path(checkpoint), Path(out)
    J._flat_source_layout(checkpoint)
    M._pin(expected_source_inventory_sha256)
    P._require(not out.exists() and not out.is_symlink() and not (checkpoint/P.MANIFEST).exists(),
               "fresh raw mixed source and output required")
    P._disjoint(checkpoint,out)
    assets = dict(protected_assets or {})
    J._size_bound([checkpoint],max_source_bytes)
    J._size_bound(J._materialization_roots(checkpoint,assets),max_package_bytes)
    description = M.describe_checkpoint(checkpoint)
    fmt, kind = _container(training_state_abi)
    P._require(description["proposed_training_state_abi"]==training_state_abi,
               "mixed checkpoint differs from explicitly requested source ABI")
    protected_source_files = set(protected_source_files)
    for name in protected_source_files:P._relative(name)
    P._require(protected_source_files==set(description["unclassified_source_files"]),
               "every unclassified mixed source file requires explicit protected classification")
    P._require((checkpoint/"tokenizer.json").is_file(),"mixed source must carry its own tokenizer")
    source_files = P._files(checkpoint)
    P._require(P.digest(source_files)==expected_source_inventory_sha256,"mixed source differs from external byte pin")
    roles = J._roles(description)
    owned = False
    try:
        manifest = P.create_package(checkpoint,out,
            learned=[n for n,r in roles.items() if r=="learned" and "/" not in n],
            optimizer=[n for n,r in roles.items() if r=="optimizer" and "/" not in n],
            capabilities=capabilities,replay_pins=replay_pins,evaluation_pins=evaluation_pins,
            protected_assets=assets)
        owned = True
        for name, entry in manifest["files"].items():entry["role"] = roles.get(name,"protected")
        manifest.update(format=fmt,kind=kind,training_state_abi=training_state_abi,
            proposed_training_state_abi=training_state_abi,
            gradient_counter_profile=M.GRADIENT,source_files=source_files,
            source_inventory_sha256=expected_source_inventory_sha256,
            explicitly_protected_source_files=sorted(protected_source_files),explicit_asset_paths=sorted(assets),
            profile=_profile(out,description),continuation=_continuation(out,description),
            qualification="unqualified-source-snapshot")
        J._require_static_pins(out,manifest,assets)
        manifest = P._write_manifest(out,manifest)
        check_source_package(out,manifest["package_id"],max_package_bytes=max_package_bytes,
                             expected_training_state_abi=training_state_abi)
        P._require(P._files(checkpoint)==source_files,"mixed source changed during packaging")
        return manifest
    except Exception:
        if owned and out.exists():shutil.rmtree(out)
        raise


def check_source_package(directory, expected_id, *, max_package_bytes=64<<20,
                         expected_training_state_abi=M.ABI):
    """Verify current snapshot bytes/roles, without enabling a training executor."""
    directory = Path(directory)
    J._flat_source_layout(directory)
    J._size_bound([directory],max_package_bytes)
    path = directory/P.MANIFEST
    P._require(path.stat().st_size<=1<<20,"mixed manifest exceeds metadata budget")
    manifest = json.loads(path.read_text(),object_pairs_hook=J._unique_object)
    fmt,kind = _container(expected_training_state_abi)
    P._require(set(manifest)==FIELDS and manifest.get("format")==fmt and manifest.get("kind")==kind and
        manifest.get("training_state_abi")==manifest.get("proposed_training_state_abi")==expected_training_state_abi and
        manifest.get("gradient_counter_profile")==M.GRADIENT and
        manifest.get("qualification")=="unqualified-source-snapshot","unsupported mixed container profile")
    P._require(manifest.get("package_id")==expected_id==P.digest({k:v for k,v in manifest.items() if k!="package_id"}),
               "mixed package differs from external identity")
    P._require(P.digest(manifest["source_files"])==manifest["source_inventory_sha256"],"mixed source inventory differs")
    for name,entry in manifest["source_files"].items():
        P._relative(name)
        P._require(set(entry)=={"size","sha256"} and type(entry["size"]) is int and entry["size"]>=0 and
            isinstance(entry["sha256"],str) and P.SHA.fullmatch(entry["sha256"]),"invalid mixed source file identity")
    for key in ("explicitly_protected_source_files","explicit_asset_paths"):
        P._require(manifest[key]==sorted(set(manifest[key])),"mixed source classifications must be unique and sorted")
        for name in manifest[key]:P._relative(name)
    P._pins(manifest["replay_pins"]); P._pins(manifest["evaluation_pins"])
    P._require(manifest["capabilities"].get("abi_version"),"versioned mixed actor ABI required")
    P._capability_assets(manifest["capabilities"])
    actual = P._files(directory,package=True)
    P._require(actual.keys()==manifest["files"].keys(),"mixed package inventory differs")
    description = M.describe_checkpoint(directory)
    P._require(description["proposed_training_state_abi"]==expected_training_state_abi,
               "mixed snapshot profile disagrees with checkpoint ABI")
    roles = J._roles(description)
    known = set(description["headers"]) | {"latent/"+n for n in J.LATENT_ROLES} | M.STATIC_FILES
    P._require(set(manifest["explicitly_protected_source_files"])==set(manifest["source_files"])-known,
               "mixed protected source classification differs")
    for name,entry in manifest["files"].items():
        P._relative(name)
        P._require(set(entry)=={"size","sha256","role"} and entry["role"]==roles.get(name,"protected"),
                   "mixed package file role differs: "+name)
        P._require(actual[name]=={k:entry[k] for k in ("size","sha256")},"mixed package file bytes differ: "+name)
    for name,entry in manifest["source_files"].items():
        if name=="native_bundle.json":P._require(name not in actual,"mixed package retains borrowing pointer")
        elif name=="tools.json":P._require(name in actual,"mixed package lost its tool schema")
        else:P._require(actual.get(name)==entry,"mixed source snapshot changed bytes: "+name)
    P._require("native_bundle.json" not in actual and "tokenizer.json" in actual,"mixed package is not portable")
    for name,pin in manifest["capabilities"].get("asset_pins",{}).items():
        P._require(manifest["files"].get(name,{}).get("role")=="protected" and
            actual.get(name,{}).get("sha256")==pin,"mixed protected capability pin differs")
    for prefix in manifest["capabilities"].get("asset_paths",[]):
        members=[n for n in actual if n==prefix or n.startswith(prefix+"/")]
        P._require(members and all(manifest["files"][n]["role"]=="protected" for n in members),
                   "mixed capability asset is absent or mutable")
    J._require_static_pins(directory,manifest,manifest["explicit_asset_paths"])
    P._require(manifest["vocab_size"]==description["V"] and manifest["profile"]==_profile(directory,description) and
        manifest["continuation"]==_continuation(directory,description),"mixed profile/continuation binding differs")
    return manifest
