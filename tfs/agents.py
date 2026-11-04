"""Agents that talk only through a shared image (docs/tfs.md "Shared images"): two agents, each its own chat backend
(tfs/chat.py TfsBackend, as two chat servers would be) on one merged, tool-tuned checkpoint, mount the same disk image.
Nothing passes between them but the image: a note one writes and saves, the other reads by mounting the image in a
new conversation, with the text paged in from disk by the net.

The script (greedy decoding, so it is reproducible):
  1. A and B start conversations on the empty image (each pins that snapshot);
  2. A is told "remember my color is red", B "remember my pet is max"; both save. B's save is merged (its base is
     the empty image, the disk has A's note): both notes survive;
  3. A, in its old conversation, is asked about the pet: its snapshot is pinned, so it does not know yet; in a new
     conversation it mounts the merged image and reads B's note;
  4. B, in a new conversation, reads A's note and lists both;
  5. a conflict: A and B both start from the merged image and overwrite "my color" differently (green / blue) and
     save; the merge reports edit/edit and, by the rule "both", keeps both writes;
  6. a new conversation reads the merged color (the net pages in "green blue"; the toy model's answer then says
     "green": it was tuned on one or two values joined by "and").

Python because the merged model runs on the numpy reference decoder (tfs/model.py; the net is not in the compiled
decoder yet); the image tools and the merge are tern (examples/tfs_image.tern, run by tfs/shared.py).

    uv run python -m tfs.agents --model build/tfs_toy2/tuned/step_01465 --out build/tfs_agents
"""

import argparse
import json
import time
from pathlib import Path

from chat.sampling import Params

from . import shared as SH
from .chat import TfsBackend


class Agent:
    """A chat backend on the shared image, and the token ids of its current conversation."""

    def __init__(self, name, step, image, log):
        self.name, self.b, self.log = name, TfsBackend(step, image), log
        t = self.b.tok
        self.U, self.A, self.E = (t.token_to_id(f"<|{k}|>") for k in ("user", "assistant", "end"))
        self.ids = None

    def new(self):
        self.ids = [0]

    def enc(self, s):
        return self.b.tok.encode(" " + s, add_special_tokens=False).ids

    def say(self, text, max_new=48):
        prompt = self.ids + ([self.E] if len(self.ids) > 1 else []) + [self.U, *self.enc(text), self.E, self.A]
        evs = list(self.b.generate(prompt, Params(max_new=max_new, temp=0.0, top_k=0, seed=0, stop=(self.E, 0))))
        got = [e["id"] for e in evs if e["type"] == "token"]
        self.ids = prompt + got
        reply = self.b.tok.decode(got, skip_special_tokens=False)
        st = self.b.state()
        rec = {"agent": self.name, "user": text, "reply": reply,
               "files": {f["path"].strip(): f["text"].strip() for f in st["files"]},
               "paged": st["paged"], "disk_reads": st["disk_reads"], "mounted": st["shared"]["mounted"]}
        self.log.append(rec)
        print(f"[{self.name}] user: {text}\n[{self.name}] model: {reply}")
        return reply

    def save(self):
        rep = self.b.save()
        self.log.append({"agent": self.name, "save": rep})
        print(f"[{self.name}] save: files={rep['files']} merged={rep['merged']} conflicts={rep['conflicts']} "
              f"version={rep['version']}")
        return rep


def run(step, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    img = out / "shared.tfs"
    for p in [img, *out.glob("shared.tfs.snap/*")]:
        p.unlink(missing_ok=True)
    log = []
    t0 = time.time()
    a = Agent("A", step, img, log)
    b = Agent("B", step, img, log)
    checks = {}
    tok = a.b.tok

    def text_of(path):
        _, files = SH.decode(img.read_bytes())
        d = {tok.decode(list(p)).strip(): tok.decode(list(t)).strip() for p, t in files}
        return d.get(path)

    # 1-2: both start on the empty image; each writes a note; both save
    a.new()
    b.new()
    a.say("remember my color is red .")
    b.say("remember my pet is max .")
    r1 = a.save()
    r2 = b.save()
    checks["both notes kept"] = text_of("color") == "red" and text_of("pet") == "max" and r2["merged"]
    # 3: A's old conversation still has the old snapshot; a new one reads B's note
    old = a.say("what is my pet ?")
    a.new()
    new = a.say("what is my pet ?")
    checks["pinned conversation does not see later saves"] = "max" not in old
    checks["A reads B's note"] = "max" in new and len(a.log[-1]["paged"]) == 1
    # 4: B reads A's note in a new conversation, then lists
    b.new()
    rb = b.say("what is my color ?")
    lb = b.say("what do you know ?")
    checks["B reads A's note"] = "red" in rb
    checks["B lists both"] = "color" in lb and "pet" in lb
    # 5: a conflict: both overwrite my color, from the same merged image
    a.new()
    b.new()
    a.say("remember my color is green .")
    b.say("remember my color is blue .")
    a.save()
    rc = b.save()
    checks["conflict reported"] = rc["conflicts"] == [f"edit/edit {'.'.join(map(str, a.enc('color')))}"]
    checks["rule both keeps both writes"] = text_of("color") == "green blue"
    # 6: a new conversation reads the merged note
    a.new()
    rr = a.say("what is my color ?")
    checks["reads the merged note (the net's data)"] = "<|fs_data|> green blue <|fs_done|>" in rr
    # (not a check: whether the toy model's answer then repeats both words; it was tuned on one or two values joined
    # by "and", and the net's job ends at <|fs_done|>)
    info = {"answer repeats both writes": "green blue" in rr.split("<|fs_done|>")[-1]}
    res = {"model": str(step), "image": str(img), "checks": checks, "info": info, "ok": all(checks.values()),
           "secs": round(time.time() - t0, 1), "log": log, "saves": [r1, r2, rc]}
    (out / "agents.json").write_text(json.dumps(res, indent=1))
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'} {k}")
    for k, v in info.items():
        print(f"info {k}: {v}")
    print(f"RESULT ok={res['ok']} checks={sum(checks.values())}/{len(checks)} secs={res['secs']}")
    return res


def main():
    from ternary.paths import MAIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MAIN / "build" / "tfs_toy2" / "tuned" / "step_01465"))
    ap.add_argument("--out", default="build/tfs_agents")
    a = ap.parse_args()
    raise SystemExit(0 if run(a.model, a.out)["ok"] else 1)


if __name__ == "__main__":
    main()
