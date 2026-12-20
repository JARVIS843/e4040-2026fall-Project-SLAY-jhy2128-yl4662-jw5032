"""Compare the five archived CIFAR-10 histories without requiring checkpoints or a GPU."""
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results/full-500"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np


ARCHIVES = [
    ROOT / "results/cifar110/cifar10-d110-linear-p050/seed-1",
    ROOT / "results/cifar10-p045/cifar10-d110-linear-p045/seed-1",
    ROOT / "0.9-0.3 depth/results/cifar10-d110-linear-p090-to-p030/seed-1",
    HERE / "results",
    OUT,
]
LABELS = ["Fixed 0.50", "Fixed 0.45", "0.90 → 0.30", "0.90 → 0.40 · stop at 415",
          "0.90 → 0.40 · continued"]
COLORS = ["#235fb6", "#ac7100", "#008473", "#8252ac", "#d64228"]
STYLES = ["-", (0, (4, 1.6)), (0, (6, 1.6, 1, 1.6)), "-", "-"]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def histories():
    runs = [read_csv(folder / "metrics.csv") for folder in ARCHIVES]
    if runs[3] != runs[4][:415]:
        raise ValueError("The two 0.40 records must share the first 415 epochs")
    for i, (folder, rows) in enumerate(zip(ARCHIVES, runs)):
        cfg = json.loads((folder / "config.json").read_text())["config"]
        n = 415 if i == 3 else 500
        if [int(r["epoch"]) for r in rows] != list(range(1, n + 1)):
            raise ValueError(f"Incomplete history in {folder}")
        for row in rows:
            row.setdefault("final_survival", cfg["survival_end"])
    return runs


def setup(axes):
    for ax in axes.flat:
        ax.grid(axis="y", color="#dce3e9", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#acb9c4")
        ax.tick_params(length=0, pad=6)
        for epoch in (251, 376):
            ax.axvline(epoch, color="#8997a6", ls=":", lw=1.1)
        ax.axvline(415, color="#8252ac", ls="--", lw=1, alpha=.8)
        ax.set_xticks([1, 100, 200, 251, 300, 376, 415, 500])
        ax.set_xlim(-3, 504)
    handles = [Line2D([], [], color=c, ls=s, lw=2.6, label=l)
               for c, s, l in zip(COLORS, STYLES, LABELS)]
    axes.flat[0].figure.legend(handles=handles, ncol=5, loc="upper center",
                               frameon=False, columnspacing=1.5, borderaxespad=1)


def draw(ax, runs, key, first_epoch=1):
    for i, rows in enumerate(runs):
        if key not in rows[0]:
            continue
        y = np.array([float(r[key]) for r in rows])
        x = np.arange(1, len(y) + 1)
        if key != "final_survival":
            # Keep each trailing mean inside its learning-rate phase.
            start = np.maximum(x - 10, np.select([x > 375, x > 250], [375, 250], 0))
            sums = np.r_[0, y.cumsum()]
            y = (sums[x] - sums[start]) / (x - start)
        # Join at 415, drawing the shared history only once.
        first = 414 if i == 4 else first_epoch - 1
        ax.plot(x[first:], y[first:], color=COLORS[i], ls=STYLES[i], lw=2 if i >= 3 else 1.7)
        if i == 3:
            ax.scatter(415, y[-1], c=COLORS[i], s=43, edgecolors="white", zorder=5)


def learning_curves(runs):
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 9.5), sharex="col")
    setup(axes)
    axes[0, 0].set_title("Full history  ·  logarithmic scale", loc="left", pad=12)
    axes[0, 1].set_title("Epochs 251–500  ·  linear scale", loc="left", pad=12)
    for (left, right), key, label in zip(axes, ("train_loss", "val_error", "test_error"),
                                         ("Training loss", "Validation error", "Test error")):
        left.set_ylabel(label, fontweight="bold", labelpad=10)
        left.set_yscale("log")
        left.yaxis.set_minor_locator(NullLocator())
        right.set_xticks([251, 300, 350, 376, 415, 450, 500])
        right.set_xlim(249, 502)
        draw(left, runs, key)
        draw(right, runs, key, first_epoch=251)
        if key == "train_loss":
            ticks = [.01, .03, .1, .3, 1, 2]
            left.set_yticks(ticks, [str(t) for t in ticks])
            right.set_ylim(0, .12)
        else:
            left.set_yticks([5, 7, 10, 20, 40, 80])
            left.set_ylim(4.8, 86)
            left.yaxis.set_major_formatter(PercentFormatter(100, 0))
            right.set_ylim(5, 6.85)
            right.yaxis.set_major_formatter(PercentFormatter(100, 1))
    # The 0.40 runs evaluated the test set at saved checkpoints only.
    seen = set()
    for r in read_csv(OUT / "comparison.csv"):
        epoch = int(r["epoch"])
        if epoch in seen:
            continue
        seen.add(epoch)
        color = COLORS[3 if epoch <= 415 else 4]
        for ax, size in zip(axes[2], (18, 54)):
            ax.scatter(epoch, float(r["test_error"]), color=color, marker="D",
                       s=size, edgecolors="white", zorder=6, clip_on=False)
    for ax in axes[2]:
        ax.set_xlabel("Epoch", labelpad=8)
    fig.subplots_adjust(top=.89, left=.082, right=.98, bottom=.075, hspace=.16, wspace=.17)
    fig.savefig(OUT / "training-histories.png", dpi=165)
    plt.close(fig)


def schedules(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.1))
    setup(axes)
    for ax, key, label in zip(axes, ("final_survival", "active_blocks"),
                              ("Final-block survival probability", "Active residual branches per batch")):
        ax.set_title(label, loc="left", pad=12)
        draw(ax, runs, key)
        ax.set_xlabel("Epoch", labelpad=8)
    fig.subplots_adjust(top=.75, left=.055, right=.98, bottom=.17, wspace=.13)
    fig.savefig(OUT / "survival-histories.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.titlesize": 13,
                         "text.color": "#1d3046", "axes.labelcolor": "#1d3046",
                         "xtick.color": "#45576b", "ytick.color": "#45576b"})
    data = histories()
    learning_curves(data)
    schedules(data)
