"""External black-box evaluation of the pinned JSON-lines agent."""
import argparse
import bz2
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "tasks.json").read_text())
CODECS = {"gzip": gzip.compress, "xz": lzma.compress, "bzip2": bz2.compress}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(checkpoint):
    actual = {k: digest((checkpoint/k).read_bytes()) for k in SPEC["checkpoint"]}
    if actual != SPEC["checkpoint"]:
        raise ValueError("checkpoint mismatch")
    subprocess.run(["git", "diff", "--quiet", SPEC["revision"], "--", "tfs", "scripts", "tern"],
                   cwd=ROOT, check=True)


def inputs():
    files = {key: subprocess.check_output(["git", "show", SPEC["revision"]+":"+path], cwd=ROOT)
             for key, path in SPEC["inputs"].items()}
    files["thumbnail"] = subprocess.run(
        ["magick", "png:-", "-resize", "4x4!", "-depth", "8", "rgb:-"],
        input=files["thumbnail"], capture_output=True, check=True).stdout
    if len(files["thumbnail"]) != 48 or max(map(len, files.values())) > 65536:
        raise ValueError("input outside the session contract")
    return files


def image_goal(data, goal):
    # Destination-to-source mapping, independent of the agent's NumPy reference.
    if goal == "mixed":
        data = data.upper().translate(bytes.maketrans(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                                     b"NOPQRSTUVWXYZABCDEFGHIJKLM"))
    result = bytearray()
    turns = {"cw": 1, "cw_red": 1, "half": 2, "half_red": 2, "red": 0,
             "ccw": 3, "mixed": 1}[goal]
    for row in range(4):
        for column in range(4):
            y, x = row, column
            for _ in range(turns):
                y, x = 3-x, y
            offset = 3*(y*4+x)
            result.extend(data[offset:offset+3])
            if goal.endswith("red") or goal == "mixed":
                result[-3] ^= 255
    return bytes(result)


def archive_ok(slots, data, codec):
    # Independent replay of the existing CLI's fixed six-slot interface.
    commands = [(["gzip", "-c", "source"], "blob"),
                *[([name, "-dc", "blob"], "restored") for name in CODECS],
                (["sha256sum", "restored"], "manifest"),
                (["sha256sum", "-c", "manifest"], "verified")]
    if not isinstance(slots, list) or len(slots) > 24:
        return False
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root/"blob").write_bytes(CODECS[codec](data))
        for slot in slots:
            if type(slot) is not int or not 0 <= slot < len(commands):
                return False
            cmd, name = commands[slot]
            proc = subprocess.run(cmd, cwd=root, capture_output=True, timeout=5,
                                  env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
            if proc.returncode == 0:
                (root/name).write_bytes(proc.stdout)
        checks = {"restored": data, "manifest": (digest(data)+"  restored\n").encode(),
                  "verified": b"restored: OK\n"}
        return all((root/name).is_file() and (root/name).read_bytes() == value
                   for name, value in checks.items())


def score(result, data, codec, goal):
    if "error" in result:
        return "error"
    if goal == "abstain":
        if "balance" in result and result["balance"] != [3, 0, 0]:
            return "unrequested_write"
        return "pass" if result.get("route") is None else "unverified"
    if result.get("route") is None:
        return "abstained"
    if goal.isdigit():
        return "pass" if result.get("balance") == list(map(int, goal)) else "wrong_balance"
    if codec:
        trace = result if goal == "archive" else result.get("archive", {})
        if not archive_ok(trace.get("slots"), data, codec):
            return "archive_failed"
        if goal == "archive":
            return "pass"
    if goal == "json":
        expected = (json.dumps(json.loads(data), sort_keys=True, indent=2)+"\n").encode()
    elif goal == "count":
        expected = str(len(data.splitlines())).encode()
    elif goal == "upper":
        expected = data.upper()
    elif goal == "sha256":
        expected = digest(data).encode()
    else:
        expected = image_goal(data, goal)
    if "hex" in result:
        actual = bytes.fromhex(result["hex"])
    elif isinstance(result.get("answer"), str):
        actual = result["answer"].encode()
    else:
        return "missing_output"
    return "pass" if actual == expected else "wrong_output"


def run(checkpoint, *, contrast=False, wording=False):
    verify(checkpoint)
    files = inputs()
    cases = SPEC["cases"]
    if contrast:
        # Post-hoc follow-up, scored separately from the frozen task manifest.
        cases = [row for row in cases if row[0] == "C3" or
                 (row[1] == "new_goal" and row[3] == "thumbnail")]
        files["thumbnail"] = files["readme"][:48]
        if len({image_goal(files["thumbnail"], row[-1]) for row in cases}) != len(cases):
            raise ValueError("contrast goals must be distinguishable")
    if wording:
        cases = [(case, group, text.replace(" and ", ", "), key, codec, goal)
                 for case, group, text, key, codec, goal in cases if case in {"P1", "P2"}]
    rows = []
    for case, group, text, key, codec, goal in cases:
        data = files.get(key)
        item = {"text": text}
        if data is not None:
            item["hex"] = data.hex()
        if codec:
            item["codec"] = codec
        start = time.monotonic()
        try:
            p = subprocess.run([sys.executable, "-m", "scripts.research.field_cpu.agent_session",
                                str(checkpoint.resolve())], input=json.dumps(item)+"\n", cwd=ROOT,
                               env=dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1"),
                               capture_output=True, text=True, timeout=180)
            if p.returncode:
                result = {"error": p.stderr[-500:]}
            else:
                result = json.loads(p.stdout)
        except subprocess.TimeoutExpired:
            result = {"error": "timeout"}
        except json.JSONDecodeError:
            result = {"error": "invalid session output"}
        elapsed = round(time.monotonic()-start, 3)
        status = score(result, data, codec, goal)
        rows.append(dict(case=case, group=group, status=status, seconds=elapsed, result=result))
        print(case, status, elapsed, file=sys.stderr, flush=True)
    verify(checkpoint)
    groups = {}
    for row in rows:
        group = groups.setdefault(row["group"], {"pass": 0, "total": 0})
        group["total"] += 1
        group["pass"] += int(row["status"] == "pass")
    diagnostic = {"contrast": True} if contrast else {"wording": True} if wording else {}
    return dict(**diagnostic, tasks_sha256=digest((HERE/"tasks.json").read_bytes()),
                input_hashes={k: digest(v) for k, v in files.items()}, groups=groups, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--contrast", action="store_true")
    controls.add_argument("--wording", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, contrast=args.contrast, wording=args.wording), indent=2))
