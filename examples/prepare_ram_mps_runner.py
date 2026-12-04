"""Make a device-only MPS runner from the pinned RAM main.py.

All model, training, validation selection, and evaluation code is unchanged.
"""

import argparse
import hashlib
from pathlib import Path

MAIN_SHA256 = "b9bedb1a38a22eb0aa3a7d7a47b430d54e02c00a7ce5d2a3a7c871e2b40e6486"
OLD = "device = torch.device('cuda:0')"
NEW = "device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ram_checkout", type=Path)
    args = parser.parse_args()
    source = args.ram_checkout / "main.py"
    data = source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == MAIN_SHA256, "unexpected RAM source"
    text = data.decode()
    assert text.count(OLD) == 1
    output = args.ram_checkout / "main_mps.py"
    output.write_text(text.replace(OLD, NEW))
    print(output)
