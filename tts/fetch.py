"""Download the parts of PiVo-1.4M the voice uses into data/pivo (docs/tts.md): the four ONNX graphs and their
metadata (checked against the release's model_manifest.json hashes), the CMU pronouncing dictionary, a sample, the
licences. Python: a Hugging Face download. The release's Python package is not fetched or run; tts/teacher.py is our
own driver for the graphs.

    uv run python -m tts.fetch [--out data/pivo]
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from ternary.paths import DATA

REPO = "https://huggingface.co/empero-ai/PiVo-1.4M/resolve/main/"
FILES = ["model_manifest.json", "onnx/metadata.json", "onnx/encoder.onnx", "onnx/decoder.onnx",
         "onnx/conditioning.onnx", "onnx/vocoder_step.onnx", "pivo/resources/cmudict.dict", "samples/pi.wav",
         "samples/vo.wav", "README.md", "LICENSE", "NOTICE", "THIRD_PARTY.md", "LICENSES/CMUDICT_LICENSE",
         "LICENSES/Opus-BSD-3-Clause.txt"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(DATA / "pivo"))
    a = p.parse_args(argv)
    out = Path(a.out)
    for f in FILES:
        dst = out / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(REPO + f, dst)
            print(f"fetched {f}")
    for row in json.loads((out / "model_manifest.json").read_text())["files"]:
        if hashlib.sha256((out / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"hash mismatch: {row['path']}")
    print(f"PiVo-1.4M in {out}: hashes match the manifest")


if __name__ == "__main__":
    sys.exit(main())
