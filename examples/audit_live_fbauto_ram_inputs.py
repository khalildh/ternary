"""Check live RAM resplit input paths and hashes against committed manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    here = Path(__file__).parent
    runtime = json.loads((here / "fbauto_resplit_ram_runtime.json").read_text())
    runner = Path("/tmp/tern_ram_reference/main_mps.py")
    assert sha256(runner) == runtime["device_only_runner_sha256"]
    output: dict[str, object] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_sha256": sha256(runner),
        "splits": {},
    }
    splits = output["splits"]
    assert isinstance(splits, dict)
    for seed in (903101, 903102, 903103):
        manifest = json.loads((here / f"fbauto_resplit_{seed}_manifest.json").read_text())
        expected = Path(f"/tmp/tern_fbauto_resplit_{seed}")
        link = Path(f"/tmp/ram_eval_{seed}/data/FB-AUTO")
        assert link.is_symlink()
        assert link.resolve() == expected.resolve()
        hashes = {}
        for split in ("train", "valid", "test"):
            hashes[split] = sha256(link / f"{split}.txt")
            assert hashes[split] == manifest["split_sha256"][split]
        for name in ("entity", "relation"):
            hashes[name] = sha256(link / f"{name}.txt")
            assert hashes[name] == manifest[f"{name}_sha256"]
        splits[str(seed)] = {
            "ram_data_symlink": str(link),
            "resolved_data_directory": str(link.resolve()),
            "hashes": hashes,
            "manifest_match": True,
        }
    (here / "fbauto_resplit_live_ram_input_audit.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
