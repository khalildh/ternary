"""Whole-byte unqualified joint source packages, separate from full-v1 jobs.

This reuses the existing portable circuit materializer. No trainer, merger,
job admission, continuation transition, browser executor or serving is enabled.
Large-source hash/copy work requires the caller's external resource lease.
"""
import json
import shutil
from pathlib import Path

from crowd import agent_package as P
from crowd import agent_joint_contract as C

FORMAT = "tern-agent-joint-source-package-v1"
KIND = "unqualified-raw-bucket-source"
PORTABLE_KIND = "unqualified-logical-bucket-source"
LATENT_ROLES = {"lat.npy":"learned", "lat.e.npy":"protected", "lat.g.npy":"protected",
    "trit.acc.npy":"optimizer", "trit.meta.npy":"optimizer", "train.meta.npy":"optimizer",
    "meta.npy":"continuation", "latent.json":"continuation"}
FIELDS = {"format","kind","training_state_abi","proposed_training_state_abi","package_id","files",
    "vocab_size","capabilities","replay_pins","evaluation_pins","source_files","source_inventory_sha256",
    "explicitly_protected_source_files","explicit_asset_paths","profile","continuation","qualification"}


def _flat_source_layout(directory):
    # The local-native bound format authenticates relative runtime paths and
    # every model byte. Flattening it, dropping its pointer or adding our flat
    # manifest makes that seal stale. Trained state also needs a new binding.
    directory=Path(directory)
    P._require(not any((directory / name).exists() or (directory / name).is_symlink()
                       for name in ("native_binding.json","BOUND.sha256")),
               "sealed native binding needs a separately versioned joint adapter")


def _unique_object(pairs):
    result = {}
    for key,value in pairs:
        P._require(key not in result,"duplicate joint manifest key")
        result[key] = value
    return result


def _roles(description):
    result = {n:e["role"] for n,e in description["headers"].items()}
    result.update({"latent/"+n:r for n,r in LATENT_ROLES.items()})
    return result


def _profile(directory, description):
    meta = C._small(directory / "latent/meta.npy","int64",(10,)).tolist()
    train = C._small(directory / "latent/train.meta.npy","int64",(8,)).tolist()
    rule = C._small(directory / "latent/trit.meta.npy","int64",(10,)).tolist()
    bucket = C._small(directory / "bucket.meta.npy","int64",(7,)).tolist()
    return dict(version=1,native_source_profile=description["native_continuation_profile"],
        candidate_operation="single-donor-exact-continuation",D=description["D"],V=description["V"],
        layers=description["layers"],schedule_sha256=description["schedule_sha256"],
        latent_offset=description["latent_offset"],seeds_i64_decimal=description["seeds_i64_decimal"],
        lr=bucket[4],latent_meta_fixed=[meta[i] for i in (0,1,2,4,5,8,9)],
        latent_train_fixed_i64_decimal=[str(train[i]) for i in (0,2,3,4,5,6,7)],
        latent_rule_fixed_i64_decimal=[str(rule[i]) for i in (6,7)],embedding_fraction_bits=5)


def _continuation(description):
    return {k:description[k] for k in ("base_rule_domains","embedding_u_steps","phase_steps",
        "latent_offset","next_schedule_position","bucket_cursors","seeds_i64_decimal") } | {
        "latent_u_steps":description["latent"]["optimizer_steps"],
        "latent_effective_flips":description["latent"]["effective_flips"]}


def _size_bound(roots, budget):
    """Conservative copy upper bound; this profile requires symlink-free inputs."""
    P._require(type(budget) is int and budget > 0,"positive explicit package byte budget required")
    total,count = 0,0
    for root in roots:
        root = Path(root)
        P._require(root.exists() and not root.is_symlink(),"missing/symlinked joint materialization source")
        entries = root.rglob("*") if root.is_dir() else [root]
        for path in entries:
            P._require(not path.is_symlink() and (path.is_file() or path.is_dir()),
                       "joint materialization inputs must be regular and symlink-free")
            if path.is_file():
                total += path.stat().st_size
                count += 1
                P._require(total <= budget and count <= 4096,"joint materialization exceeds explicit resource budget")
    return total


def _materialization_roots(checkpoint, protected_assets):
    roots = [checkpoint]
    tj = checkpoint / "tools.json"
    if tj.exists():
        from tfs.tools import weight_source
        tools = json.loads(tj.read_text())
        weights = weight_source(checkpoint,tools)
        for entry in tools["tools"]:
            name = entry["dir"]
            roots.append(Path(name) if Path(name).is_absolute() else weights / P._relative(name))
        descriptors = weights / "actor_descriptors"
        if descriptors.is_dir() and not (checkpoint / "actor_descriptors").exists():
            roots.append(descriptors)
    roots.extend(Path(p) for p in protected_assets.values())
    return roots


def _require_static_pins(directory, manifest, explicit_assets=()):
    required = set()
    tj = directory / "tools.json"
    if tj.exists():
        required.add("tools.json")
        for entry in json.loads(tj.read_text())["tools"]:
            prefix = P._relative(entry["dir"])+"/"
            files = {n for n in manifest["files"] if n.startswith(prefix)}
            P._require(files,"joint circuit assets are missing")
            required |= files
    for prefix in ("actor_descriptors",*explicit_assets):
        prefix = P._relative(prefix)
        members = {n for n in manifest["files"] if n==prefix or n.startswith(prefix+"/")}
        P._require(prefix not in explicit_assets or members,"explicit joint asset is empty/missing")
        required |= members
    pins = manifest["capabilities"].get("asset_pins",{})
    P._require(required <= pins.keys(),"complete independently pinned joint runtime/circuit assets required")
    for name in required:
        entry = manifest["files"][name]
        P._require(entry["role"]=="protected" and pins[name]==entry["sha256"],
                   "joint materialization differs from protected capability pin: "+name)


def create_source_package(checkpoint, out, *, expected_source_inventory_sha256,
                          protected_source_files, capabilities, replay_pins, evaluation_pins,
                          protected_assets=None, max_source_bytes=64<<20, max_package_bytes=64<<20):
    """Materialize an exact, unqualified joint-bucket source snapshot.

    Source and capability pins must come from independently trusted publisher
    state; computing a self-hash alone is not authorization or native admission.
    This does not perform a logical-v2/bucket-v3 transition. Already-portable
    source bytes can be archived, without authenticating their parent history.
    """
    checkpoint,out = Path(checkpoint),Path(out)
    _flat_source_layout(checkpoint)
    P._require(isinstance(expected_source_inventory_sha256,str) and P.SHA.fullmatch(expected_source_inventory_sha256),
               "external source byte-inventory pin required")
    P._require(not out.exists() and not (checkpoint / P.MANIFEST).exists(),"fresh raw source and output required")
    P._disjoint(checkpoint,out)
    assets = dict(protected_assets or {})
    _size_bound([checkpoint],max_source_bytes)
    _size_bound(_materialization_roots(checkpoint,assets),max_package_bytes)
    description = C.describe_checkpoint(checkpoint)
    protected_source_files = set(protected_source_files)
    for name in protected_source_files:
        P._relative(name)
    P._require(protected_source_files==set(description["unclassified_source_files"]),
               "every unclassified source file requires explicit protected classification")
    P._require((checkpoint / "tokenizer.json").is_file(),"joint source must carry its own tokenizer")
    source_files = P._files(checkpoint)
    P._require(P.digest(source_files)==expected_source_inventory_sha256,"source byte inventory differs from external pin")
    roles = _roles(description)
    try:
        m = P.create_package(checkpoint,out,learned=[n for n,r in roles.items() if r=="learned" and "/" not in n],
            optimizer=[n for n,r in roles.items() if r=="optimizer" and "/" not in n],
            capabilities=capabilities,replay_pins=replay_pins,evaluation_pins=evaluation_pins,protected_assets=assets)
        for name,entry in m["files"].items():
            entry["role"] = roles.get(name,"protected")
        m.update(format=FORMAT,kind=PORTABLE_KIND if description["schedule_version"]==2 else KIND,
            proposed_training_state_abi=C.PROPOSED_ABI,
            training_state_abi=C.PROPOSED_ABI,source_files=source_files,
            source_inventory_sha256=expected_source_inventory_sha256,
            explicitly_protected_source_files=sorted(protected_source_files),
            explicit_asset_paths=sorted(assets),profile=_profile(out,description),
            continuation=_continuation(description),qualification="unqualified-source-snapshot")
        _require_static_pins(out,m,assets)
        m = P._write_manifest(out,m)
        check_source_package(out,m["package_id"],max_package_bytes=max_package_bytes)
        P._require(P._files(checkpoint)==source_files,"source changed during joint packaging")
        return m
    except Exception:
        if out.exists():
            shutil.rmtree(out)
        raise


def check_source_package(directory, expected_id, *, max_package_bytes=64<<20):
    """Check complete snapshot bytes/roles/continuation, without donor admission."""
    directory = Path(directory)
    _flat_source_layout(directory)
    _size_bound([directory],max_package_bytes)
    manifest_path = directory / P.MANIFEST
    P._require(manifest_path.stat().st_size <= 1<<20,"joint manifest exceeds metadata budget")
    m = json.loads(manifest_path.read_text(),object_pairs_hook=_unique_object)
    P._require(set(m)==FIELDS,"unknown/missing joint source manifest fields")
    P._require(m.get("format")==FORMAT and m.get("kind") in (KIND,PORTABLE_KIND) and
               m.get("training_state_abi")==m.get("proposed_training_state_abi")==C.PROPOSED_ABI and
               m.get("qualification")=="unqualified-source-snapshot","unsupported/unqualified joint container profile")
    P._require(m.get("package_id")==expected_id==P.digest({k:v for k,v in m.items() if k!="package_id"}),
               "joint package identity differs from external pin")
    P._require(P.digest(m["source_files"])==m["source_inventory_sha256"],"joint source inventory pin differs")
    for entry in m["source_files"].values():
        P._require(set(entry)=={"size","sha256"} and type(entry["size"]) is int and entry["size"] >= 0
                   and isinstance(entry["sha256"],str) and P.SHA.fullmatch(entry["sha256"]),
                   "invalid joint source file identity")
    for key in ("explicitly_protected_source_files","explicit_asset_paths"):
        P._require(m[key]==sorted(set(m[key])),"joint source classifications must be unique and sorted")
        for name in m[key]:
            P._relative(name)
    P._pins(m["replay_pins"]);P._pins(m["evaluation_pins"])
    P._require(m["capabilities"].get("abi_version"),"versioned actor ABI required")
    P._capability_assets(m["capabilities"])
    actual = P._files(directory,package=True)
    P._require(actual.keys()==m["files"].keys(),"joint package inventory differs")
    description = C.describe_checkpoint(directory)
    P._require(m["kind"]==(PORTABLE_KIND if description["schedule_version"]==2 else KIND),
               "joint source kind differs from native continuation profile")
    roles = _roles(description)
    known = set(description["headers"]) | {"latent/"+n for n in LATENT_ROLES}
    known |= {"cfg.npy","schedule.json","schedule.pin","latent_origin.json"}
    P._require(set(m["explicitly_protected_source_files"])==set(m["source_files"])-known,
               "joint protected source classification differs")
    for name,entry in m["files"].items():
        P._relative(name)
        P._require(set(entry)=={"size","sha256","role"},"unknown/missing joint file fields")
        P._require(entry.get("role")==roles.get(name,"protected"),"joint file role differs: "+name)
        P._require(actual[name]=={k:entry[k] for k in ("size","sha256")},"joint file bytes differ: "+name)
    for name,entry in m["source_files"].items():
        P._relative(name)
        if name=="native_bundle.json":
            P._require(name not in actual,"joint package retains active borrowing pointer")
        elif name=="tools.json":
            P._require(name in actual,"joint package lost its functional tool schema")
        else:
            P._require(actual.get(name)==entry,"joint source snapshot changed bytes: "+name)
    P._require("native_bundle.json" not in actual and "tokenizer.json" in actual,"joint package is not portable")
    for name,pin in m["capabilities"].get("asset_pins",{}).items():
        P._require(m["files"].get(name,{}).get("role")=="protected" and
                   actual.get(name,{}).get("sha256")==pin,"protected joint capability pin differs")
    for prefix in m["capabilities"].get("asset_paths",[]):
        members=[n for n in actual if n==prefix or n.startswith(prefix+"/")]
        P._require(members and all(m["files"][n]["role"]=="protected" for n in members),"missing/mutable joint asset scope")
    _require_static_pins(directory,m,m["explicit_asset_paths"])
    P._require(m["vocab_size"]==description["V"] and m["profile"]==_profile(directory,description)
               and m["continuation"]==_continuation(description),"joint profile/continuation binding differs")
    return m
