"""A run of the always-on loop, summarized from its directory (docs/tfs_loop.md "A scripted day"): the reflections
(what they asked, what they missed, by kind), each sleep's gate report (the judge's before / after, kept or rolled
back), the scripted day's chat turns (right answers, stale ones, by tag), and the ledger's chain.

    uv run python -m tfs.loop_report --dir build/tfs_loop/day [--day build/tfs_loop/day/day.json] [--json]
"""

import argparse
import json
from pathlib import Path

ROWS = [("stale.fs.stale_rate", "stale answers after an overwrite (fs)"),
        ("stale.fs.recall", "overwritten file recalled (fs)"),
        ("stale.nofs.recall", "overwritten file recalled (nofs)"),
        ("user.fs.target.recall", "targeted files, fs"),
        ("user.nofs.target.recall", "targeted files, nofs (consolidation)"),
        ("user.fs.other.recall", "other files, fs"),
        ("user.nofs.other.recall", "other files, nofs"),
        ("generic.call", "generic sessions: call"),
        ("generic.recall", "generic sessions: recall"),
        ("ask.answer", "self-call questions, held out"),
        ("loss.fs", "tool-use val loss"),
        ("loss.ask", "self-call val loss")]


def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fmt(x):
    return "–" if x is None else f"{x:.4f}" if isinstance(x, float) and x < 0.1 else f"{x:.3f}" if isinstance(x, float) else str(x)


def summarize(d, day=None):
    d = Path(d)
    st = json.loads((d / "state" / "state.json").read_text())
    out = {"reflections": [], "rounds": [], "misses": {}}
    for r in st.get("reflections", []):
        out["reflections"].append({k: r.get(k) for k in ("period", "used", "budget", "asked", "misses", "miss_kinds")})
    mf = d / "state" / "misses.jsonl"
    if mf.exists():
        for x in mf.read_text().splitlines():
            m = json.loads(x)
            out["misses"][m["kind"]] = out["misses"].get(m["kind"], 0) + 1
    led = d / "state" / "ledger.jsonl"
    for x in (led.read_text().splitlines() if led.exists() else []):
        e = json.loads(x)["entry"]
        if e.get("kind") != "sleep" or "judge" not in e:
            if e.get("kind") == "stop":
                out["rounds"].append({"stop": e["error"][:300]})
            continue
        b = json.loads(Path(e["judge"]["before"]).read_text())
        a = json.loads(Path(e["judge"]["after"]).read_text())
        out["rounds"].append({"round": e["round"], "mode": e["mode"], "planted": e["planted"], "kept": e["kept"],
                              "targets": len(e["verified_examples"]), "train_s": e["trainer"]["seconds"],
                              "paused_s": e["trainer"]["paused_seconds"], "data_job": e.get("data_job"),
                              "failed": [g["name"] for g in e["gate"]["gates"] if not g["pass"]],
                              "metrics": {k: (get(b, k), get(a, k)) for k, _ in ROWS}})
    if day and Path(day).exists():
        dj = json.loads(Path(day).read_text())
        tags = {}
        for t in dj["turns"]:
            if not t["expect"]:
                continue
            g = tags.setdefault(t["tag"] or "-", {"n": 0, "ok": 0, "stale": 0})
            g["n"] += 1
            g["ok"] += int(t["ok"])
            g["stale"] += int(t["stale"])
        out["day"] = {"expected": dj["expected"], "ok": dj["ok"], "stale": dj["stale"], "by_tag": tags,
                      "preempt_ms": get(dj, "status.preempt_ms"), "sleep_pauses": get(dj, "status.sleep")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--day", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    s = summarize(a.dir, a.day or Path(a.dir) / "day.json")
    if a.json:
        print(json.dumps(s, indent=1))
        return
    print("reflections (period: decoder steps used / budget, questions, misses by kind):")
    for r in s["reflections"]:
        print(f"  {r['period']}: {r['used']} / {r['budget']}, {r['asked']} asked, {r['misses']} misses {r['miss_kinds']}")
    print("misses logged:", s["misses"])
    for r in s["rounds"]:
        if "stop" in r:
            print("stopped:", r["stop"])
            continue
        print(f"round {r['round']} ({r['mode']}{', planted' if r['planted'] else ''}): "
              f"{'KEPT' if r['kept'] else 'ROLLED BACK'}; {r['targets']} targets; train {r['train_s']} s "
              f"(+{r['paused_s']} s paused); data job {r['data_job']}; failed: {r['failed']}")
        for k, name in ROWS:
            b, a_ = r["metrics"][k]
            print(f"    {name:40s} {fmt(b):>8s} -> {fmt(a_):>8s}")
    if "day" in s:
        print("the day's chat:", json.dumps(s["day"]))


if __name__ == "__main__":
    main()
