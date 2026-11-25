"""The curriculum in the unified format (docs/tools_unified.md "M4"). The calculator, list-tool and chain families regenerated with
references (bind) and the echo on the real tokenizer (chat-rendered prompts), the other groups of the 44k curriculum
(spell, big, vm, fs, json, sha, dictionary) copied as they are from build/stage1/full_skill_curriculum_v1 (their
token tapes and masks are verified and hold no retyped operands), plus the native corpus' echo/dictionary rows.

    uv run python scripts/research_tools/unified_data.py STEP OUT [--sessions 16000]   (STEP: bind_step.py's)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ternary.paths import MAIN  # noqa: E402

STAGE = MAIN / "build/stage1"
KEEP = ("spell", "big", "vm", "fs", "json", "sha", "dictionary")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("out")
    ap.add_argument("--sessions", type=int, default=16000)
    ap.add_argument("--valid", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261109)
    a = ap.parse_args()
    from tfs import tooleval as TE, tooleval_native as TN, data as D
    step, out = Path(a.step), Path(a.out)
    ts = TN.layouts(step)
    tok_path = step / "tokenizer.json"
    render = TN.chat_prompt(tok_path)
    # the teacher's specs: the four tools these records use, with the full toolset's declarations (the echo's and
    # bind's specs read only their decl, so they force exactly what the full toolset forces on these streams; the
    # other 19 tools' specs never fire here and cost most of the time)
    from tfs import tools as TL
    keep = [t for t in ts.tools if t.kind in ("calc", "sort", "echo", "bind")]
    tsr = TL.Toolset(ts.v0, keep, V=ts.V, padding=ts.padding)
    for k in ("echo", "bind"):
        tsr.get(k).decl = ts.get(k).decl
    st = TE.write_data(tsr, tok_path, out / "tools", a.sessions, a.valid, seed=a.seed, bind=True, prompt_fn=render)
    print("tools:", json.dumps(st), flush=True)
    # 2. the other curriculum groups, copied (documents are contiguous spans of train.bin)
    src = STAGE / "full_skill_curriculum_v1"
    ids = np.memmap(src / "train.bin", dtype="<u4", mode="r")
    mask = np.memmap(src / "train.mask.bin", dtype="u1", mode="r")
    keep_ids, keep_mask, n = [], [], 0
    with (src / "train.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["family"].split(".")[0] not in KEEP:
                continue
            lo, hi = r["span"]
            keep_ids.append(np.asarray(ids[lo:hi]))
            keep_mask.append(np.asarray(mask[lo:hi]))
            n += 1
    kid = np.concatenate(keep_ids)
    kms = np.concatenate(keep_mask)
    assert kid.max() < ts.V
    (out / "skills").mkdir(parents=True, exist_ok=True)
    D.write_tokens(out / "skills" / "train.bin", kid.astype(np.int64))
    kms.astype(np.uint8).tofile(out / "skills" / "train.mask.bin")
    # a small valid split: the last 2% of the documents
    cut = int(len(keep_ids) * 0.98)
    vid = np.concatenate(keep_ids[cut:])
    vms = np.concatenate(keep_mask[cut:])
    D.write_tokens(out / "skills" / "valid.bin", vid.astype(np.int64))
    vms.astype(np.uint8).tofile(out / "skills" / "valid.mask.bin")
    D.write_meta(out / "skills", {"kind": "curriculum-kept", "groups": list(KEEP), "documents": n,
                                  "tokens": int(len(kid)), "trained": int(kms.sum()), "source": str(src)})
    import shutil
    shutil.copyfile(tok_path, out / "skills" / "tokenizer.json")
    print("skills kept:", n, "documents", len(kid), "tokens", int(kms.sum()), "trained", flush=True)


if __name__ == "__main__":
    main()
