"""Compare finished Phase 0 runs: summary table plus val-loss curves vs tokens and wall-clock."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train import RUNS_DIR


def load_runs():
    runs = {}
    for d in sorted(RUNS_DIR.iterdir()):
        if not (d / "log.jsonl").exists():
            continue
        rows = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
        summary = d / "summary.json"
        runs[d.name] = dict(
            evals=[r for r in rows if "val_loss" in r],
            summary=json.loads(summary.read_text()) if summary.exists() else None,
        )
    return runs


def main():
    runs = load_runs()
    header = f"{'run':<18}{'params':>8}{'val loss':>10}{'ppl':>8}{'hours':>7}{'tok/s':>9}{'peak GB':>9}{'B/param':>9}"
    print(header + "\n" + "-" * len(header))
    for name, r in runs.items():
        s = r["summary"]
        if s is None:
            last = r["evals"][-1]
            print(f"{name:<18}{'(running)':>8}{last['val_loss']:>10.4f}{last['val_ppl']:>8.2f}")
            continue
        print(f"{name:<18}{s['n_params'] / 1e6:>7.1f}M{s['final_val_loss']:>10.4f}{s['final_val_ppl']:>8.2f}"
              f"{s['train_time_h']:>7.2f}{s['tokens_per_s']:>9,.0f}{s['peak_mem_gb']:>9.2f}"
              f"{s['bytes_per_param']['total']:>9.2f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for name, r in runs.items():
        e = r["evals"]
        a.plot([x["tokens"] / 1e6 for x in e], [x["val_loss"] for x in e], label=name)
        b.plot([x["train_time_s"] / 60 for x in e], [x["val_loss"] for x in e], label=name)
    a.set(xlabel="tokens (M)", ylabel="val loss", title="vs tokens")
    b.set(xlabel="training minutes", title="vs wall-clock")
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.set_ylim(top=min(6, ax.get_ylim()[1]))
    a.legend()
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "compare.png", dpi=120)
    print(f"\nplot: {RUNS_DIR / 'compare.png'}")


if __name__ == "__main__":
    main()
