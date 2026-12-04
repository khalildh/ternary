"""Prepare the complete pinned HypE M-FB15K split for Tern masked-role ranking."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


SOURCE_COMMIT = "2fecf70ecc312ded4cc3f2539e34b41436a2a5a0"
SOURCE_URL = "https://github.com/ServiceNow/HypE"
SOURCE_SHA256 = {
    "train": "89e882954c4da0366a1f05089451a2651f23a7a2be029a36ec06163b9fa7b1e7",
    "valid": "a8ed3b053c3a346cbc641f35e90a39984926472fcfe620b91ea4def0a15582c5",
    "test": "1148386d8514b39f0f73bcbd27874c37e2410046cade5de6370caaf360ffc4a9",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    relation_arity = {}
    entities = set()
    for split in ("train", "valid", "test"):
        path = args.source / f"{split}.txt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256[split], split
        for line in path.read_text().splitlines():
            fields = line.split("\t")
            assert len(fields) >= 3 and all(fields)
            relation, values = fields[0], fields[1:]
            old = relation_arity.setdefault(relation, len(values))
            assert old == len(values), f"varying arity: {relation}"
            entities.update(values)
    with tempfile.TemporaryDirectory(prefix="mfb15k_tern_") as temp_dir:
        temporary = Path(temp_dir)
        for split in ("train", "valid", "test"):
            (temporary / f"{split}.txt").symlink_to(
                (args.source / f"{split}.txt").resolve())
        (temporary / "entity.txt").write_text("\n".join(sorted(entities)) + "\n")
        (temporary / "relation.txt").write_text(
            "\n".join(f"{name} {arity}" for name, arity in sorted(relation_arity.items())) + "\n")
        adapter = Path(__file__).with_name("prepare_fbauto_nary.py")
        subprocess.run([sys.executable, str(adapter), str(temporary), str(args.output),
                        "--dataset-name", "M-FB15K"], check=True, capture_output=True)
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({"source": SOURCE_URL, "source_commit": SOURCE_COMMIT,
                     "source_metadata": "entity and relation files derived from all three pinned source splits",
                     "relation_count": len(relation_arity),
                     "protocol": "one masked entity per relation-position occurrence; full source vocabulary; train/valid/test filters"})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
