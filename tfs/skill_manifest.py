"""Offline binding/evidence manifest for a Stage1 compiled-skill bundle.

Exported files are not execution evidence. Historical profiles are retained but
cannot populate the current profile's coverage counts. This module performs no
production dispatch, capability execution or parameter updates.
"""
import hashlib
import json
import re
from . import skill_abi as ABI

VERSION = 1
CLAIMS = ("implemented", "loaded", "positive", "failure", "policy_trained", "policy_success",
          "live_io", "quotation", "call_accounting")
PIN_HASHES = ("checkpoint_sha256", "tokenizer_sha256", "artifact_manifest_sha256",
              "registry_sha256", "capability_contract_sha256", "evaluation_suite_sha256")

# Declarations are a requested catalogue, not support claims. IDs/order and enabled
# profiles are supplied by the compiled registry owner. Internal components share
# the canonical parent capability and never create extra accepted call starts.
DECLARATIONS = {
    "bind": dict(components=["bind"], operations=["expand"], fields="operand-reference-skeleton",
                 io="none", accounting="requires explicit destination ownership adapter; unavailable in Session2"),
    "fs": dict(components=["fs"], operations=["write", "read", "list", "delete"],
               fields="path/literal-text", io="optional-physical-files", accounting="opener"),
    "calc": dict(components=["calc"], operations=["add", "sub", "mul", "div"],
                 fields="decimal-operands", io="none", accounting="opener"),
    "sort": dict(components=["sort"], operations=["sort", "desc", "uniq", "rev", "min", "max", "kth", "count"],
                 fields="integer-list/argument", io="none", accounting="opener"),
    "spell": dict(components=["spell"], operations=["spell", "rev", "len", "count", "at"],
                  fields="word/index/letter", io="none", accounting="opener"),
    "big": dict(components=["big"], operations=["add", "sub", "mul", "cmp", "div"],
                fields="decimal-operands", io="none", accounting="opener"),
    "vm.execute": dict(components=["vm"], operations=["execute"], fields="instruction-program",
                       io="none", accounting="RUN-only; instructions/trace are not calls"),
    "sha": dict(components=["sha"], operations=["sha256"], fields="byte-message",
                io="none", accounting="CALL-only; rounds/blocks are not calls"),
    "json": dict(components=["json"], operations=["region"], fields="exclusive-grammar-region",
                 io="none", accounting="BEGIN-even-without-forcing"),
    "echo": dict(components=["echo"], operations=["copy_latest"], fields="result-span",
                 io="none", accounting="model-RES-only"),
    "web.fetch": dict(components=["dns", "fetch", "fetch2", "fetch3", "fetch3_mask"],
                      operations=["fetch", "follow"], fields="URL/link; opaque network result",
                      io="network", accounting="one-ticket-across-DNS/HTTP/internal-replay"),
    "dns.resolve": dict(components=["dns"], operations=["resolve"], fields="name/query",
                        io="network", accounting="explicit-standalone-intent; not internal-web-DNS"),
    "find": dict(components=["find", "find_mask"], operations=["search"], fields="keyword/current-page",
                 io="none", accounting="FIND-opener"),
    "ask": dict(components=["ask", "ask_copy", "ask_mask"], operations=["invoke"], fields="opaque-child-task/result",
                io="model-provider", accounting="model-opener; reply-copy is not another call"),
    "msg": dict(components=["msg", "msg_copy", "msg_mask"], operations=["ask", "get", "list", "put"],
                fields="peer/kind/opaque-body", io="peer-provider", accounting="model-opener; transport phases are not calls"),
    "dictionary.lookup": dict(components=["dictionary"], operations=["define"], fields="key/definition",
                              io="none", accounting="DEFINE-opener"),
    "wire.execute": dict(components=["wire_vm"], operations=["execute"], fields="pinned-program/inputs",
                         io="profile-dependent", accounting="explicit-request; root-owned adapter"),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _hash(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} is not a pinned SHA256")


def validate_retention_guard(guard):
    for name in ("suite_sha256", "fixed_generations_sha256"):
        _hash(guard[name], name)
    if guard.get("candidate_delta") != 0.03 or guard.get("original_delta") != 0.08:
        raise ValueError("Stage1 retention thresholds differ from the predeclared guard")
    for name in ("starting_candidate_ce", "original_prepared_ce"):
        value = guard[name]
        if not isinstance(value, (float, int)) or isinstance(value, bool) or not 0 < value < 100:
            raise ValueError("invalid sealed retention baseline")
    return min(guard["starting_candidate_ce"] + 0.03, guard["original_prepared_ce"] + 0.08)


def build(pins, component_order, capability_order, *, retention, evidence=(), declarations=None):
    """Build a deterministic requested-skill matrix; no export implies support.

    evidence items identify capability, operation, claim, profile_sha256,
    witness_sha256, pass, and backend. Model-chosen and live-I/O claims have
    additional required scope fields. A caller must separately verify witnesses.
    """
    for name in PIN_HASHES:
        _hash(pins[name], name)
    if pins.get("model") != {"D": 768, "layers": 12} or type(pins.get("vocabulary")) is not int:
        raise ValueError("Stage1 requires a pinned real D768/L12 vocabulary")
    if len(set(component_order)) != len(component_order) or len(set(capability_order)) != len(capability_order):
        raise ValueError("duplicate component/capability identifier")
    declarations = DECLARATIONS if declarations is None else declarations
    for name in capability_order:
        if name not in declarations:
            raise ValueError(f"unbound public capability {name}")
    selected = {name: declarations[name] for name in capability_order}
    guard_limit = validate_retention_guard(retention)
    identity = dict(version=VERSION, pins=pins, component_order=list(component_order),
                    capability_order=list(capability_order), declarations=selected,
                    interface=ABI.schema(), interface_sha256=ABI.schema_sha256(), retention=retention)
    profile = digest(identity)
    capabilities = []
    for cid, name in enumerate(capability_order):
        declaration = selected[name]
        capabilities.append(dict(id=cid, name=name, declaration=declaration,
                                 missing_components=[x for x in declaration["components"] if x not in component_order],
                                 operation_evidence={op: {claim: {"pass": 0, "fail": 0, "witnesses": []}
                                                          for claim in CLAIMS}
                                                     for op in declaration["operations"]}))
    by_name = {row["name"]: row for row in capabilities}
    historical = []
    for item in evidence:
        if item["capability"] not in by_name or item["claim"] not in CLAIMS:
            raise ValueError("evidence references an undeclared capability/claim")
        row = by_name[item["capability"]]
        if item["operation"] not in row["operation_evidence"]:
            raise ValueError("evidence references an undeclared operation")
        _hash(item["witness_sha256"], "witness")
        _hash(item["profile_sha256"], "evidence profile")
        if type(item["pass"]) is not bool:
            raise ValueError("evidence outcome is not explicit")
        if item["profile_sha256"] != profile:
            historical.append(dict(item))
            continue
        claim = item["claim"]
        if claim in ("loaded", "positive", "failure", "policy_success", "live_io", "quotation", "call_accounting"):
            if item.get("backend") != "native-gpu-full-model":
                raise ValueError("current GPU coverage requires a real full-model native witness")
        if claim == "policy_success":
            if item.get("input_origin") != "model" or item.get("supplied_call") is not False:
                raise ValueError("supplied calls are not model-chosen policy evidence")
            outcomes = [item.get(x) for x in ("invocation_exact", "arguments_exact", "result_exact")]
            if any(type(x) is not bool for x in outcomes):
                raise ValueError("policy result lacks invocation/argument/result separation")
            if item["pass"] != all(outcomes):
                raise ValueError("policy result contradicts invocation/argument/result outcomes")
        if claim == "live_io" and item.get("transport") != "live":
            raise ValueError("recorded bytes are not live I/O coverage")
        if claim == "policy_trained":
            _hash(item["training_run_sha256"], "training run")
            if type(item.get("supervised_call_targets")) is not int or item["supervised_call_targets"] <= 0:
                raise ValueError("training exposure lacks supervised call targets")
        bucket = row["operation_evidence"][item["operation"]][claim]
        bucket["pass" if item["pass"] else "fail"] += 1
        bucket["witnesses"].append(item["witness_sha256"])
    return {**identity, "profile_sha256": profile, "capabilities": capabilities,
            "historical_evidence": historical, "language_ce_limit": guard_limit,
            "support_claim": "evidence matrix only; no automatic promotion from loading/export or historical results"}
