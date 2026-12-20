"""Compare the two C6.5 passes and their controls without changing any other report."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
START, END = "<!-- COMPARISON:START -->", "<!-- COMPARISON:END -->"
LABELS = ("C0 · Linear", "C6 · 0.40", "C6.5 · 0.50 → 0.40", "C6.5 · 0.40 → 0.30")


def read_runs(root):
    sources = [root.parent / "C0 - Linear baseline/seed-screen", root.parent / "C6 - Immediate plateau",
               root.parent / "C6.5 - Two-step plateau", root]
    runs = []
    for source, case, plateaus in zip(sources, ("C0", "C6", "C6.5", "C6.5"),
                                       (None, (.4, .4), (.5, .4), (.4, .3))):
        out = source / "results"
        summary = json.loads((out / "summary.json").read_text())
        cfg = json.loads((out / "config.json").read_text())
        with (out / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if (summary["case"] != case or summary["smoke"] or summary["completed_epochs"] != 500
                or cfg["seed"] != 7 or cfg["split_seed"] != 1
                or [int(row["epoch"]) for row in rows] != list(range(1, 501))):
            raise ValueError(f"Expected a verified 500-epoch Seed 7 run in {out}")
        if runs and (summary["shared_sha256"] != runs[0][1]["shared_sha256"]
                     or rows[:300] != runs[0][0][:300]):
            raise ValueError(f"Shared training history mismatch in {out}")
        if plateaus and any(float(row["final_survival"]) != plateaus[i // 100]
                            for i, row in enumerate(rows[300:])):
            raise ValueError(f"Incorrect survival schedule in {out}")
        runs.append((rows, summary))
    return runs


def avg(rows, key, start=461, stop=500):
    return mean(float(row[key]) for row in rows[start - 1:stop])


def plot(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.subplots_adjust(left=.08, right=.97, top=.85, bottom=.10, hspace=.38, wspace=.20)
    for ax, (key, title) in zip(axes.flat, (
            ("val_accuracy", "Validation accuracy"), ("val_loss", "Validation cross-entropy"),
            ("train_loss", "Training cross-entropy"), ("val_ece_pct", "Validation calibration error"))):
        ax.set_title(title, loc="left", weight="bold", color="#18344a", pad=10)
        ax.axvspan(401, 500, color="#eaf6f4", zorder=-2)
        ax.axvline(376, ls=":", lw=1.3, color="#697f92")
        ax.axvline(401, ls="--", lw=1.1, color="#50806f")
        ax.set_xlim(300, 501)
        ax.set_xticks([301, 350, 376, 401, 450, 500])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe3ea")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        if key in ("val_accuracy", "val_ece_pct"):
            ax.yaxis.set_major_formatter(PercentFormatter(100, 1))
        for (rows, _), label, color, style in zip(runs, LABELS,
                ("#54657c", "#135ca6", "#c25811", "#00705b"), ("--", "-.", ":", "-")):
            values = [avg(rows, key, end - 9, end) for end in range(310, 501)]
            ax.plot(range(310, 501), values, label=label, color=color, ls=style,
                    lw=2.4 if style == "-" else 1.8)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               frameon=False, ncol=4, borderaxespad=1.4)
    tmp = path.with_suffix(".png.tmp")
    fig.savefig(tmp, dpi=150, format="png")
    plt.close(fig)
    tmp.replace(path)


def comparison(runs):
    rows, summary = runs[-1]
    lines = ["## Comparison with the controls", "",
             "| Schedule | Peak epoch | Selected test error | Final test error | Late validation accuracy "
             "| Late validation loss | Late calibration error |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, (history, record) in zip(LABELS, runs):
        peak = record["checkpoints"]["accuracy"]
        final = record["checkpoints"]["last"]
        lines.append(f"| {label} | {peak['epoch']} | {peak['test']['error']:.2f}% | "
                     f"{final['test']['error']:.2f}% | {avg(history, 'val_accuracy'):.3f}% | "
                     f"{avg(history, 'val_loss'):.5f} | {avg(history, 'val_ece_pct'):.3f}% |")
    lines += ["", "Late metrics average epochs 461–500. Calibration error uses 15 equal-width bins. "
              "The selected checkpoint is the first maximum of validation accuracy across all 500 epochs.", "",
              "![Four schedules compared after epoch 300](results/comparison.png)", "",
              "Lines show trailing 10-epoch means. The dotted line marks the learning-rate reduction "
              "at epoch 376. Shading starts at the second survival change at epoch 401.", "",
              "## Effect of the second step", ""]
    for label, (reference, record) in zip(("C6", "the original C6.5"), runs[1:3]):
        def change(role):
            a, b = (s["checkpoints"][role]["test"]["error"] for s in (summary, record))
            return round((a - b) * 100)
        lines += [f"Against {label}, the rerun changed the number of mistakes on 10,000 test images "
                  f"by **{change('accuracy'):+d}** at the selected checkpoints and **{change('last'):+d}** "
                  f"at epoch 500. The late validation accuracy difference was "
                  f"{avg(rows, 'val_accuracy') - avg(reference, 'val_accuracy'):+.3f} percentage points "
                  f"and the late validation loss difference was "
                  f"{avg(rows, 'val_loss') - avg(reference, 'val_loss'):+.5f}.", ""]
    lines += ["These differences subtract the reference from the rerun. Negative changes in mistakes "
              "or loss favor the rerun. The following windows use only the rerun.", "",
              "| Epochs | Survival | Training loss | Validation loss | Validation accuracy | Calibration error |",
              "|---|---:|---:|---:|---:|---:|"]
    for a, b in [(301, 375), (376, 390), (391, 400), (401, 410), (411, 460), (461, 500)]:
        lines.append(f"| {a}–{b} | {float(rows[a-1]['final_survival']):.2f} | "
                     f"{avg(rows, 'train_loss', a, b):.5f} | {avg(rows, 'val_loss', a, b):.5f} | "
                     f"{avg(rows, 'val_accuracy', a, b):.3f}% | {avg(rows, 'val_ece_pct', a, b):.3f}% |")
    lines += ["", "## Interpretation limits", "",
              "[C6](<../C6 - Immediate plateau/README.md>) holds 0.40 through epoch 500, so it is the "
              "closest control for the change at epoch 401. The two runs share the first 300 epochs "
              "and use the same schedule through 400. Numerical variation can still lead to different "
              "weights before the second step. Both plateaus differ from the original C6.5. "
              "A lower cross-entropy can reflect more cautious predictions even when accuracy falls. "
              "One screened seed cannot establish that a difference will repeat."]
    return "\n".join(lines)


def main():
    runs = read_runs(HERE)
    path = HERE / "README.md"
    before, rest = path.read_text().split(START)
    _, after = rest.split(END)
    updated = before + START + "\n" + comparison(runs) + "\n" + END + after
    plot(runs, HERE / "results/comparison.png")
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(updated)
    tmp.replace(path)


if __name__ == "__main__":
    main()
