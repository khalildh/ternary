"""python -m tern.ptxsim run DIR

DIR holds module.ptx and launch.json:
    {"entry": "tk_scale", "grid": [4, 1, 1], "block": [256, 1, 1],
     "params": [{"kind": "buf", "file": "p0.bin"}, {"kind": "s64", "value": -3}, {"kind": "f32", "value": 0.5}]}
The buffers are raw little-endian bytes; each is overwritten with its contents after the launch.
Exit status 0 on success, 1 with the error message on stderr."""

import json
import os
import sys

import numpy as np

SCALAR_KINDS = {"s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64", "f32", "f64"}


def run_dir(d):
    from . import PtxError, run
    with open(os.path.join(d, "module.ptx")) as f:
        text = f.read()
    with open(os.path.join(d, "launch.json")) as f:
        spec = json.load(f)
    params, bufs, files = [], [], {}
    for i, p in enumerate(spec.get("params", [])):
        k = p.get("kind")
        if k == "buf":
            path = os.path.join(d, p["file"])
            if path not in files:  # parameters naming one file (at offsets) are views of one array: aliased
                files[path] = np.fromfile(path, np.uint8)
                bufs.append((path, files[path]))
            off = int(p.get("offset", 0))
            if not 0 <= off <= files[path].size:
                raise PtxError(f"launch.json: parameter {i}: offset {off} outside {p['file']}")
            params.append(files[path][off:])
        elif k in SCALAR_KINDS:
            v = p["value"]
            if k[0] == "f":
                v = float(np.float32(v)) if k == "f32" else float(v)
            else:
                v = int(v)
            params.append(v)
        else:
            raise PtxError(f"launch.json: parameter {i} has an unknown kind {k!r}")
    run(text, spec["entry"], grid=spec.get("grid", [1, 1, 1]), block=spec.get("block", [1, 1, 1]),
        params=params)
    for path, a in bufs:
        a.tofile(path)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "run":
        sys.stderr.write("usage: python -m tern.ptxsim run DIR\n")
        return 2
    from . import PtxError
    try:
        run_dir(argv[1])
    except PtxError as e:
        sys.stderr.write(f"{e}\n")
        return 1
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        sys.stderr.write(f"ptxsim: {type(e).__name__}: {e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
