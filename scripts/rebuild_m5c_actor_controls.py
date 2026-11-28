"""Host orchestration for the existing Tern ABI3 actor graph exporter.

This compiles immutable control weights, not learned decisions or serving
admission. No language-model parameter is loaded or changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tfs.actor_ref import Config
from tfs.actor_stage1 import export_control
from tfs.native import file_sha256
from tfs.session2 import verify_bundle, verify_fs_profile


def build(checkpoint, runtime, output, expected_session_sha256):
    checkpoint, runtime, output = map(Path, (checkpoint, runtime, output))
    session = verify_bundle(runtime / "session", expected_session_sha256)
    calls = json.loads((runtime / "calls/manifest.json").read_text())
    fs = json.loads((runtime / "fs/manifest.json").read_text())
    verify_fs_profile(runtime / "fs")
    if (calls["session2_manifest_sha256"] != expected_session_sha256
            or session["source_tools_sha256"] != file_sha256(checkpoint / "tools.json")
            or session["canonical_fs_profile_sha256"] != file_sha256(runtime / "fs/manifest.json")
            or fs["tokenizer_sha256"] != file_sha256(checkpoint / "tokenizer.json")):
        raise ValueError("checkpoint/runtime identities differ")
    metadata = json.loads((checkpoint / "actor_v2.json").read_text())
    if calls["actors"] != metadata["actors"]:
        raise ValueError("runtime actor count differs from immutable namespace")
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    descriptor = tok.encode(json.dumps(dict(interface="M5c Session2 with actor coordination",
        local_native_components=session["enabled_native"], external_providers=False, latent_module=False),
        separators=(",", ":")), add_special_tokens=False).ids
    cfg = Config(actors=metadata["actors"], inbox=metadata["inbox"], context=1024,
                 work=4096, calls=calls["max_calls"], quantum=8)
    return export_control(output, cfg, metadata["v0"], np.load(runtime / "fs/codec/byte_token_ids.npy"),
        descriptor, [(i, min(64, len(descriptor) - i)) for i in range(0, len(descriptor), 64)],
        max_field=128, max_reply=128, result_capacity=128,
        namespace_actors=metadata["actors"], namespace_counts=metadata["count_values"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "runtime", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--session-sha256", required=True)
    args = parser.parse_args()
    profile = build(args.checkpoint, args.runtime, args.output, args.session_sha256)
    print(json.dumps(dict(profile_sha256=profile["sha256"], advertised=False, runtime_bound=False), indent=2))
