"""Encode official CLEVR-CoGenT scene graphs for the Tern relation-memory probe.

Only data preparation happens here. Tern learns the rules, writes the
scene-specific memory, forms damaged cues, and evaluates answer sets.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ZIP_SHA256 = "1b3a7de7624e4204cea9eb91c9125ebcebea8e92a9088606f6114ab39cedb9e5"
ZIP_URL = "https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0_no_images.zip"
VOCAB = {
    "size": ("small", "large"),
    "color": ("gray", "blue", "brown", "yellow", "red", "green", "purple", "cyan"),
    "material": ("rubber", "metal"),
    "shape": ("cube", "sphere", "cylinder"),
    "relation": ("left", "right", "front", "behind"),
}
ZIP_PREFIX = "CLEVR_CoGenT_v1.0/scenes/"


def records(archive, split, limit):
    name = f"{ZIP_PREFIX}CLEVR_{split}_scenes.json"
    data = json.loads(archive.read(name))
    scenes = data["scenes"][:limit]
    out = [str(len(scenes))]
    stats = {"scenes": len(scenes), "objects": 0, "relations": 0}
    for scene in scenes:
        objects = scene["objects"]
        n = len(objects)
        assert 2 <= n <= 10
        out.append(str(n))
        for obj in objects:
            attrs = [VOCAB[field].index(obj[field]) for field in
                     ("size", "color", "material", "shape")]
            out.append(" ".join(map(str, attrs)))
        edges = []
        for rel, targets_by_source in scene["relationships"].items():
            rid = VOCAB["relation"].index(rel)
            assert len(targets_by_source) == n
            for src, targets in enumerate(targets_by_source):
                for dst in targets:
                    assert 0 <= dst < n and dst != src
                    edges.append((src, rid, dst))
        edges.sort()
        out.append(str(len(edges)))
        out.extend(" ".join(map(str, edge)) for edge in edges)
        stats["objects"] += n
        stats["relations"] += len(edges)
    return "\n".join(out) + "\n", stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train-scenes", type=int, default=1024)
    p.add_argument("--validation-scenes", type=int, default=128)
    args = p.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        raise ValueError(f"unexpected CLEVR-CoGenT archive SHA-256: {digest}")
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    with zipfile.ZipFile(args.archive) as archive:
        for split, limit in (("trainA", args.train_scenes),
                             ("valA", args.validation_scenes),
                             ("valB", args.validation_scenes)):
            content, stats = records(archive, split, limit)
            path = args.output / f"{split}.scene.txt"
            path.write_text(content)
            files[split] = {**stats, "sha256": hashlib.sha256(content.encode()).hexdigest()}
    manifest = {"source_url": ZIP_URL, "archive_sha256": digest,
                "selection": "first scenes in official order", "vocabulary": VOCAB,
                "files": files}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
