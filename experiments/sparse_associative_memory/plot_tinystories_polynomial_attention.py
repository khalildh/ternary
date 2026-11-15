#!/usr/bin/env python3
"""Plot the controlled position-aware attention results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
GROUPS = [
    ("Cross-entropy, seed 1", ["softmax_pos_ce", "cubic_pos_ce", "cubic_pos_dynamic_ce"]),
    ("Cross-entropy, seed 2", ["softmax_pos_ce_seed20261110", "cubic_pos_dynamic_ce_seed20261110"]),
    ("Energy loss, seed 1", ["softmax_pos_energy", "cubic_pos_dynamic_energy", "cubic_pos_dynamic_energy_norm"]),
    ("Energy loss, seed 2", ["softmax_pos_energy_seed20261110", "cubic_pos_dynamic_energy_norm_seed20261110"]),
]


def label(name):
    if "softmax" in name:
        return "Softmax"
    if "norm" in name:
        return "Cubic + norm penalty"
    if "dynamic" in name:
        return "Cubic, learned scale"
    return "Cubic, fixed scale"


fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
for ax, (title, names) in zip(axes.ravel(), GROUPS):
    x = np.arange(2)
    width = .8 / len(names)
    for j, name in enumerate(names):
        data = json.loads((HERE / f"tinystories_attention_{name}_results.json").read_text())
        rates = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        bars = ax.bar(x - .4 + (j + .5) * width, rates, width, label=label(name))
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + .006, f"{rate:.1%}",
                    ha="center", fontsize=7)
    ax.set_title(title)
    ax.set_xticks(x, ["Nearby", "Distant"])
    ax.set_ylim(0, .53)
    ax.legend(fontsize=7, loc="upper right")
for ax in axes[:, 0]:
    ax.set_ylabel("Next-token top-1 accuracy")
fig.suptitle("TinyStories: causal attention activation comparison", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention.png", dpi=180)
plt.close(fig)

mixtures = [
    ("Seed 20261109", ["softmax_pos_ce", "cubic_pos_ce", "mixed23_pos_ce",
                         "mixed23_centered_pos_ce"]),
    ("Seed 20261110", ["softmax_pos_ce_seed20261110",
                         "cubic_pos_ce_seed20261110",
                         "mixed23_pos_ce_seed20261110"]),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (title, names) in zip(axes, mixtures):
    for name in names:
        data = json.loads((HERE / f"tinystories_attention_{name}_results.json").read_text())
        values = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        display = ("Softmax" if "softmax" in name else
                   "Cubic" if "mixed23" not in name else
                   "Cubic + square − 1" if "centered" in name else "Cubic + square")
        ax.plot([0, 1], values, marker="o", label=display)
    ax.set_xticks([0, 1], ["Nearby", "Distant"])
    ax.set_title(title)
    ax.set_ylim(.30, .48)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Next-token top-1 accuracy")
fig.suptitle("Adding a quadratic term to cubic attention")
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention_mixtures.png", dpi=180)
plt.close(fig)

quartic = [
    ("Seed 20261109", [
        ("softmax_pos_ce", "Softmax"),
        ("mixed23_pos_ce", "Square + cubic"),
        ("mixed234_pos_ce", "Square + cubic + quartic"),
        ("mixed234_pos_dynamic_ce", "Three powers, learned scale")]),
    ("Seed 20261110", [
        ("softmax_pos_ce_seed20261110", "Softmax"),
        ("mixed23_pos_ce_seed20261110", "Square + cubic"),
        ("mixed234_pos_ce_seed20261110", "Square + cubic + quartic")]),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (title, names) in zip(axes, quartic):
    for name, display in names:
        data = json.loads((HERE / f"tinystories_attention_{name}_results.json").read_text())
        values = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        ax.plot([0, 1], values, marker="o", label=display)
    ax.set_xticks([0, 1], ["Nearby", "Distant"])
    ax.set_title(title)
    ax.set_ylim(.30, .48)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Next-token top-1 accuracy")
fig.suptitle("Adding a quartic term to the mixed polynomial")
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention_quartic.png", dpi=180)
plt.close(fig)

quintic = [
    ("Seed 20261109", ""),
    ("Seed 20261110", "_seed20261110"),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (title, suffix) in zip(axes, quintic):
    for stem, display in (("softmax_pos_ce", "Softmax"),
                          ("mixed23_pos_ce", "Powers 2–3"),
                          ("mixed234_pos_ce", "Powers 2–4"),
                          ("mixed2345_pos_ce", "Powers 2–5")):
        data = json.loads((HERE / f"tinystories_attention_{stem}{suffix}_results.json").read_text())
        values = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        ax.plot([0, 1], values, marker="o", label=display)
    ax.set_xticks([0, 1], ["Nearby", "Distant"])
    ax.set_title(title)
    ax.set_ylim(.30, .48)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Next-token top-1 accuracy")
fig.suptitle("Adding a fifth-power term")
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention_quintic.png", dpi=180)
plt.close(fig)

drop_square = [
    ("Seed 20261109", ""),
    ("Seed 20261110", "_seed20261110"),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (title, suffix) in zip(axes, drop_square):
    for stem, display in (("softmax_pos_ce", "Softmax"),
                          ("cubic_pos_ce", "Cubic"),
                          ("mixed23_pos_ce", "Powers 2–3"),
                          ("mixed2345_pos_ce", "Powers 2–5"),
                          ("mixed345_pos_ce", "Powers 3–5")):
        data = json.loads((HERE / f"tinystories_attention_{stem}{suffix}_results.json").read_text())
        values = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        ax.plot([0, 1], values, marker="o", label=display)
    ax.set_xticks([0, 1], ["Nearby", "Distant"])
    ax.set_title(title)
    ax.set_ylim(.30, .48)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Next-token top-1 accuracy")
fig.suptitle("Removing the square term from powers 2–5")
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention_drop_square.png", dpi=180)
plt.close(fig)

only_high_powers = [("Seed 20261109", ""), ("Seed 20261110", "_seed20261110")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, (title, suffix) in zip(axes, only_high_powers):
    for stem, display in (("softmax_pos_ce", "Softmax"),
                          ("cubic_pos_ce", "Cubic"),
                          ("mixed345_pos_ce", "Powers 3–5"),
                          ("mixed45_pos_ce", "Powers 4–5")):
        data = json.loads((HERE / f"tinystories_attention_{stem}{suffix}_results.json").read_text())
        values = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        ax.plot([0, 1], values, marker="o", label=display)
    ax.set_xticks([0, 1], ["Nearby", "Distant"])
    ax.set_title(title)
    ax.set_ylim(.30, .48)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Next-token top-1 accuracy")
fig.suptitle("Testing only fourth- and fifth-power attention terms")
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention_45.png", dpi=180)
plt.close(fig)
