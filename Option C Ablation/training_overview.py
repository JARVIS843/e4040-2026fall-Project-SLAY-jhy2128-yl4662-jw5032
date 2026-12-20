"""Rebuild the training review from archived CSV and JSON files only."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
# Explicit paths keep the original C6.5 distinct and exclude the retired C7–C9 folders.
RUNS = {
    "C0": "C0 - Linear baseline/seed-screen",
    "C1": "C1 - Survival plateau",
    "C2": "C2 - Cosine learning rate",
    "C3": "C3 - Plateau and cosine",
    "C4": "C4 - Self-distillation",
    "C5": "C5 - Plateau cosine and distillation",
    "C6": "C6 - Immediate plateau",
    "C6.5 original": "C6.5 - Two-step plateau",
    "C6.5": "C6.5 - Two-step plateau 0.40 to 0.30",
    "C7": "C7 - 0.40 to 0.30 and decaying distillation",
    "C7.5": "C7.5 - 0.40 to 0.30 and delayed distillation",
    "C8": "C8 - 0.40 to 0.30 and earlier learning rate",
    "C9": "C9 - 0.40 to 0.30 and ensemble teacher",
    "C9.5": "C9.5 - 0.40 to 0.30 and delayed ensemble distillation",
}
INK, MUTED, BLUE, TEAL, ORANGE = "#162f46", "#4c6376", "#295b9a", "#00786c", "#bd511c"


def average(rows, key, first, last):
    return mean(float(row[key]) for row in rows[first-1:last])


def first_crossing(rows, target):
    # Exact image counts avoid floating point ties at the threshold.
    correct = [round(float(r["val_accuracy"]) * 50) for r in rows]
    return next((t for t in range(320, 501) if sum(correct[t-20:t]) >= round(target * 1000)), None)


def load():
    histories, records = {}, []
    for case, name in RUNS.items():
        path = ROOT / name / "results"
        cfg = json.loads((path / "config.json").read_text())
        summary = json.loads((path / "summary.json").read_text())
        with (path / "metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        if (cfg["seed"] != 7 or cfg["split_seed"] != 1 or summary["smoke"]
                or summary["case"] != case.split()[0] or summary["completed_epochs"] != 500
                or [int(row["epoch"]) for row in rows] != list(range(1, 501))
                or any(int(row["val_examples"]) != 5000 for row in rows)):
            raise ValueError(f"Unexpected run in {path}")
        if case == "C0":
            shared = summary["shared_sha256"]
        else:
            source = cfg.get("resume_case", "C0")
            through = 500 - summary["trained_here"]
            if (summary["shared_sha256"] != shared or cfg["parent_sha256"] != shared
                    or rows[:through] != histories[source][:through]):
                raise ValueError(f"Wrong shared prefix for {case}")
        histories[case] = rows
        best, loss, last = (summary["checkpoints"][k] for k in ("accuracy", "loss", "last"))
        if (best["epoch"] != int(min(rows, key=lambda r: float(r["val_error"]))["epoch"])
                or loss["epoch"] != int(min(rows, key=lambda r: float(r["val_loss"]))["epoch"])
                or last["epoch"] != 500):
            raise ValueError(f"Checkpoint selection mismatch for {case}")
        item = dict(case=case, selected_epoch=best["epoch"],
                    peak_val_accuracy_pct=best["validation"]["accuracy"],
                    minimum_val_loss_epoch=loss["epoch"], minimum_val_loss=loss["validation"]["loss"])
        for key, ck in (("selected", best), ("final", last)):
            for metric in ("accuracy", "error", "loss", "ece_pct"):
                unit = "_pct" if metric in ("accuracy", "error") else ""
                item[f"{key}_test_{metric}{unit}"] = ck["test"][metric]
        for metric in ("val_accuracy", "val_loss", "val_ece_pct", "train_loss"):
            item[f"{metric}_461_500"] = round(average(rows, metric, 461, 500), 9)
        for threshold in (94.5, 94.7, 94.8):
            epoch = first_crossing(rows, threshold)
            item[f"first_20_epoch_mean_ge_{threshold}_pct"] = epoch
            item[f"training_min_from_301_to_{threshold}_pct"] = (
                sum(float(r["training_seconds"]) for r in rows[300:epoch]) / 60 if epoch else None)
        item.update(training_min_301_500=sum(float(r["training_seconds"]) for r in rows[300:])/60,
                    local_epochs=summary["trained_here"], local_training_min=summary["local_training_seconds"]/60,
                    local_with_validation_min=summary["local_epoch_seconds"]/60,
                    local_student_blocks=summary["local_block_executions"], source=name + "/results")
        records.append(item)
    return histories, records


def clean(ax, axis):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#dbe4ea", linewidth=.8)
    ax.tick_params(length=0, pad=6, colors=MUTED)


def overview(records):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 7.3), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    fig.subplots_adjust(left=.23, right=.972, top=.80, bottom=.112, wspace=.22)
    fig.text(.035, .943, "CIFAR-10   /   ResNet-110   /   Seed 7", color=TEAL, weight="bold", fontsize=10)
    fig.text(.035, .89, "Checkpoint choice changes which run leads", color=INK, weight="bold", fontsize=18)
    labels = ["Linear baseline", "Survival ramp", "Cosine LR", "Ramp + cosine", "One teacher",
              "Ramp + cosine + KD", "Immediate 0.40", "0.50 → 0.40", "0.40 → 0.30",
              "Early single", "Delayed single", "Earlier LR drop", "Early ensemble", "Delayed ensemble"]
    for ax, title in zip(axes, ("Test error (%)", "Late validation loss", "Training minutes")):
        clean(ax, "x")
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=10)
        ax.set_ylim(len(records)-.45, -.55)
        ax.set_yticks([])
        for y in (5.5, 7.5):
            ax.axhline(y, color="#afbfcc", lw=.8)
    for i, (r, label) in enumerate(zip(records, labels)):
        case = r["case"].split()[0]
        if case in ("C9", "C1"):
            for ax in axes:
                ax.axhspan(i-.46, i+.46, color="#eaf4f2", zorder=-2)
        axes[0].text(-.68, i, case, transform=axes[0].get_yaxis_transform(), va="center",
                     color=INK, weight="bold", fontsize=10)
        axes[0].text(-.51, i, label, transform=axes[0].get_yaxis_transform(), va="center",
                     color=MUTED, fontsize=10)
        a, b = r["selected_test_error_pct"], r["final_test_error_pct"]
        axes[0].plot([a, b], [i, i], color="#a5b4c1", lw=1.8)
        axes[0].scatter(a, i, marker="o", s=54, color=BLUE, edgecolor="white", zorder=3)
        axes[0].scatter(b, i, marker="D", s=44, color=ORANGE, edgecolor="white", zorder=4)
        ce, minutes = r["val_loss_461_500"], r["training_min_301_500"]
        axes[1].scatter(ce, i, s=52, color=TEAL, zorder=3)
        axes[1].text(ce+.003, i, f"{ce:.3f}", va="center", color=INK, fontsize=9)
        axes[2].barh(i, minutes, height=.43, color="#608298")
        axes[2].text(minutes+2, i, f"{minutes:.1f}", va="center", color=INK, fontsize=9)
    axes[0].set(xlim=(5.16, 5.59), xticks=[5.2, 5.3, 5.4, 5.5])
    axes[1].set(xlim=(.211, .288), xticks=[.22, .24, .26, .28])
    axes[2].set(xlim=(0, 119), xticks=[0, 25, 50, 75, 100])
    handles = [Line2D([], [], marker=m, markersize=7, color=c, linestyle="", label=s)
               for m, c, s in [("o", BLUE, "First validation accuracy peak"), ("D", ORANGE, "Epoch 500")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.024, .003), ncol=2, frameon=False,
               labelcolor=INK, fontsize=10, handletextpad=.25)
    fig.text(.976, .022, "Loss averages epochs 461–500. Time covers training at epochs 301–500.",
             ha="right", fontsize=9, color=MUTED)
    fig.savefig(OUT / "training-overview.png", dpi=160)
    plt.close(fig)


def teachers(histories):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=.09, right=.97, top=.784, bottom=.11, wspace=.10, hspace=.20)
    fig.text(.04, .93, "One teacher versus two on the 0.40 → 0.30 schedule", color=INK,
             fontsize=17, weight="bold")
    fig.text(.04, .876, "Each point averages the last 10 epochs. The dotted line marks the survival drop at 401.",
             color=MUTED, fontsize=10)
    for column, (one, pair, title) in enumerate([("C7", "C9", "Early distillation from epoch 301"),
                                                ("C7.5", "C9.5", "Delayed distillation from epoch 411")]):
        for row, metric in enumerate(["val_loss", "val_accuracy"]):
            ax = axes[row, column]
            clean(ax, "y")
            ax.set_xlim(310, 501)
            ax.set_xticks([310, 350, 376, 401, 425, 450, 475, 500])
            ax.axvline(401, color=MUTED, lw=1.2, ls=":")
            if column:
                ax.axvspan(411, 475, color="#f6efe2", zorder=-2)
            for key, color, style in [(pair, TEAL, "-"), (one, ORANGE, "--"), ("C6.5", INK, ":")]:
                epochs = range(310, 501)
                ax.plot(epochs, [average(histories[key], metric, t-9, t) for t in epochs],
                        color=color, lw=2, ls=style, label=key)
            if not row:
                ax.set_title(title, loc="left", fontsize=12, pad=10, color=INK, weight="bold")
                ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=9, columnspacing=.95)
            else:
                ax.set_xlabel("Epoch", color=MUTED)
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f%%"))
    axes[0, 0].set_ylabel("Validation cross-entropy", color=INK)
    axes[1, 0].set_ylabel("Validation accuracy", color=INK)
    axes[0, 0].set_ylim(.19, .315)
    fig.savefig(OUT / "teacher-histories.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    histories, records = load()
    OUT.mkdir(exist_ok=True)
    with (OUT / "training-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    overview(records)
    teachers(histories)
