"""The shared numeric maps are declarations; live support needs separate proof."""
import json

from ternary.paths import ROOT
from tfs.actor_external import manifest as external_manifest
from tfs.actor_registry import CAPABILITY_ID, CAPABILITY_ORDER, COMPONENT_CAPABILITY, OPERATIONS, catalog, tern_catalog
from tfs.actor_provider_map import ARENAS, SERVICE_IDS, mapping, tern_mapping
from tfs.skill_abi import SourceRole
from tfs.skill_manifest import DECLARATIONS


def test_fixed_slots_and_operations_match_component_contracts():
    assert len(CAPABILITY_ORDER) == len(set(CAPABILITY_ORDER)) == 19
    assert CAPABILITY_ID["fs"] == 0 and CAPABILITY_ID["web.fetch"] == 7 and CAPABILITY_ID["wire.execute"] == 17
    assert OPERATIONS["fs"] == {"write": 0, "read": 1, "list": 2, "delete": 3}
    for name in set(CAPABILITY_ORDER) & set(DECLARATIONS):
        assert list(OPERATIONS[name]) == DECLARATIONS[name]["operations"]
    assert COMPONENT_CAPABILITY["fetch3_mask"] == CAPABILITY_ID["web.fetch"]
    assert COMPONENT_CAPABILITY["dns"] == CAPABILITY_ID["dns.resolve"]
    assert catalog()["reserved_unadvertised"] == ["wire.execute", "bind"]


def test_generated_registry_artifacts_are_exact_and_source_roles_agree():
    assert json.loads((ROOT / "docs/actor_registry_catalog_v1.json").read_text()) == catalog()
    assert (ROOT / "examples/actor_registry_ids.tern").read_text() == tern_catalog()
    assert external_manifest()["source_roles"] == {x.name: int(x) for x in SourceRole}


def test_provider_mapping_pins_physical_verbs_byte_spans_and_separate_bootstrap():
    value = mapping()
    assert json.loads((ROOT / "docs/actor_provider_map_v1.json").read_text()) == value
    assert (ROOT / "examples/actor_provider_ids.tern").read_text() == tern_mapping()
    assert value["external_abi_sha256"] == external_manifest()["sha256"]
    assert value["registry_catalog_sha256"] == catalog()["sha256"]
    assert len(set(SERVICE_IDS.values())) == 14
    assert SERVICE_IDS["TCP_CONNECT"] == 2 and SERVICE_IDS["TCP_SEND"] == 3 and SERVICE_IDS["TCP_CLOSE"] == 5
    assert value["total_arena_bytes"] < 8 * 1024 * 1024
    for arena in ARENAS:
        assert arena["capacity"] == arena["slots"] * arena["slot_bytes"]
    assert value["physical_limits"]["udp_max_payload_bytes"] == 65507
    assert "provider_bindings_sha256" in value["bootstrap_required"]
