"""Plot the two CIFAR-10 histories using read-only CSV snapshots, without PyTorch."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
LIVE = HERE / "runs/seed-1/metrics.csv"
REFERENCE = HERE.parents[1] / "0.9-0.4 Optimizations/results/full-500/metrics.csv"
OUT = HERE / "results"
COLORS = ("#1265a3", "#c25120")


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(int(r["epoch"]) != i for i, r in enumerate(rows, 1)):
        raise ValueError(f"Missing or out-of-order epochs in {path}")
    return rows


def smooth(values):
    # Never mix observations on opposite sides of a learning-rate drop.
    start = 0
    for i in range(len(values)):
        if i in (250, 375):
            start = i
        yield mean(values[max(start, i - 9):i + 1])


def render(current, reference, split):
    end = len(current)
    losses = split == "Loss"
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6 if losses else 6.7), sharex="col")
    fig.subplots_adjust(left=.075, right=.978, top=.815, bottom=.17 if losses else .105,
                        hspace=.39, wspace=.18)
    title = "Cross-entropy loss" if losses else f"{split.capitalize()} history"
    fig.text(.075, .946, title, fontsize=16, weight="bold", color="#19334a")
    fig.text(.075, .898, f"C0 through epoch {end} of 500", fontsize=11, color="#41556b")
    handles = [Line2D([], [], color=c, lw=2.8, label=name)
               for c, name in zip(COLORS, ("C0 baseline", "0.90 → 0.40 reference"))]
    fig.legend(handles=handles, ncol=2, frameon=False, loc="upper right",
               bbox_to_anchor=(.99, .974), fontsize=11)
    prefix = "val" if split == "Validation" else "train"
    metrics = (("train_loss", "Training"), ("val_loss", "Validation")) if losses else (
        (f"{prefix}_accuracy", "Accuracy"), (f"{prefix}_loss", "Cross-entropy"))
    for i, (key, label) in enumerate(metrics):
        for j, ax in enumerate(axes[i]):
            start, stop = (1, 500) if j == 0 else (261 if losses else 251, end)
            ax.set_title(f"{label}   ·   epochs {start}–{stop}", loc="left",
                         fontsize=12, weight="bold", color="#19334a", pad=8)
            for boundary in (251, 376):
                if start < boundary <= stop:
                    ax.axvline(boundary, ls=":", lw=1.2, color="#808c9a")
            ax.axvline(300, ls="--", color="#546377", alpha=.85, lw=1.1)
            if j == 0 and end < 500:
                ax.axvspan(end + .5, 500, color="#eff2f5", lw=0)
            for rows, color in zip((reference, current), reversed(COLORS)):
                series = [float(r[key]) for r in rows[:stop]]
                x = range(start, len(series) + 1)
                y = list(smooth(series))[start-1:]
                ax.plot(x, series[start-1:], color=color, alpha=.27, lw=1)
                ax.plot(x, y, color=color, lw=2.1)
                ax.scatter(x[-1], y[-1], s=36, color=color, edgecolors="white", zorder=4)
            if key.endswith("accuracy"):
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1 if j else 0))
            elif not j:
                ax.set_yscale("log")
                ticks = [.2, .3, .5, 1, 2] if key == "val_loss" else [.01, .03, .1, .3, 1, 2]
                ax.set_yticks(ticks, [str(v) for v in ticks])
                ax.minorticks_off()
            ax.grid(axis="y", color="#dce3e9", lw=.8)
            ax.set_axisbelow(True)
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#b0bfce")
            ax.tick_params(length=0, pad=5, colors="#465c70")
            if not j:
                ax.set_xticks([1, 100, 200, 251, 300, 376, 450, 500])
            ax.set_xlim(start - (stop-start)*.012, stop + (stop-start)*.012)
            if i:
                ax.set_xlabel("Epoch")
    if losses:
        fig.text(.075, .045, f"Mean over epochs {end-19}–{end}", color="#19334a",
                 weight="bold", fontsize=11)
        for x, rows, name, color in zip((.32, .66), (current, reference), ("C0", "Reference"), COLORS):
            train, val = [mean(float(r[k]) for r in rows[end-20:end]) for k, _ in metrics]
            fig.text(x, .045, f"{name}   {train:.5f} train  /  {val:.5f} validation",
                     color=color, fontsize=10.5, weight="bold")
    path = OUT / f"{split.lower()}-comparison.png"
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, format="png", dpi=160)
    plt.close(fig)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Refresh once a minute through epoch 500")
    parser.add_argument("--loss-only", action="store_true", help="Refresh only the paired loss figure")
    args = parser.parse_args()
    reference = read(REFERENCE)
    OUT.mkdir(exist_ok=True)
    previous = 0
    while True:
        current = read(LIVE if LIVE.exists() else OUT / "metrics.csv")
        if not 300 <= len(current) <= len(reference) == 500:
            raise ValueError("Expected at least 300 C0 epochs and a full reference")
        if len(current) != previous:
            for split in (("Loss",) if args.loss_only else ("Loss", "Validation", "Training")):
                render(current, reference, split)
            previous = len(current)
            print(f"Compared through epoch {previous}", flush=True)
        if not args.follow or previous == 500 or not LIVE.exists() or time.time() - LIVE.stat().st_mtime > 600:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
