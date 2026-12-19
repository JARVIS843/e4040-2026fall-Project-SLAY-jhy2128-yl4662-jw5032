"""Generate the validated summary, comparison table, and learning curves locally."""
import csv
import json
import shutil
from statistics import mean, pstdev

from experiment import BASE, EXPERIMENT_C, HERE, RUN, sha, write_csv, save_json


def comparison(original, scores):
    labels = [("Original C, best accuracy", original["best"]), ("Original C, final", original["last"]),
              ("0.90–0.40, best loss", scores["loss"]), ("0.90–0.40, best accuracy", scores["accuracy"]),
              ("0.90–0.40, final", scores["last"])]
    return [dict(checkpoint=name, epoch=record["epoch"], final_survival=record["q"],
                 val_loss=record["validation"]["loss"], val_accuracy=record["validation"]["accuracy"],
                 val_ece_pct=record["validation"]["ece_pct"]) for name, record in labels]


def change(delta, suffix=""):
    if abs(delta) < 1e-10:
        return "unchanged"
    return f"{abs(delta):.4f}{suffix} {'higher' if delta > 0 else 'lower'}"


def interpret(rows, summary, table, original_rows):
    original_best, original_last, primary, accuracy, final = table
    scores = summary["checkpoints"]["loss"]
    total = summary["total_block_executions"]
    count = len(rows)
    stop_reason = ("Validation loss went 40 consecutive epochs without a new minimum."
                   if summary["early_stopped"] else "The run reached the 500-epoch cap.")
    text = ["## Results", "",
            f"The model completed **{count} epochs**. {stop_reason} The final block’s survival "
            f"probability at the stop was **{final['final_survival']:.4f}**. "
            f"The minimum-loss checkpoint at **epoch {primary['epoch']}** achieved "
            f"**{primary['val_loss']:.6f} validation cross-entropy**, **{primary['val_accuracy']:.2f}% "
            f"validation accuracy**, and **{scores['test']['accuracy']:.2f}% test accuracy** "
            f"({scores['test']['error']:.2f}% test error).", "",
            "| Model and selection | Epoch | Survival | Validation loss | Accuracy | Calibration error |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in table:
        text.append(f"| {row['checkpoint']} | {row['epoch']} | {row['final_survival']:.4f} | "
                    f"{row['val_loss']:.6f} | {row['val_accuracy']:.2f}% | {row['val_ece_pct']:.2f}% |")
    text += ["", "## Did the schedule and stopping rule help?", "",
             f"**Loss.** Compared with the lower-loss of the two saved original C models (epoch 500), "
             f"validation loss at the new primary checkpoint was {change(primary['val_loss'] - original_last['val_loss'])}. "
             "The original run retained only the accuracy-selected and final checkpoints. Its full loss trajectory "
             "cannot be reconstructed, so this comparison favors the new run’s ability to select directly on loss.", "",
             f"**Accuracy.** Compared with original C’s 94.84% peak validation accuracy, the new loss-selected "
             f"checkpoint was {change(primary['val_accuracy'] - original_best['val_accuracy'], ' percentage points')}. "
             f"Comparing like-for-like accuracy-selected checkpoints, the new peak was "
             f"{change(accuracy['val_accuracy'] - original_best['val_accuracy'], ' percentage points')}. "
             f"At the end of each run, validation accuracy was "
             f"{change(final['val_accuracy'] - original_last['val_accuracy'], ' percentage points')} for the new run. "
             "Only the loss-selected checkpoint was scored on the test set for this experiment.", "",
             f"**Generalization.** At the primary checkpoint the clean training loss was "
             f"{scores['clean_train']['loss']:.6f} and clean training accuracy was "
             f"{scores['clean_train']['accuracy']:.2f}%. The validation minus training loss gap was "
             f"{primary['val_loss'] - scores['clean_train']['loss']:.6f}. "
             "A gap at one epoch cannot identify when overfitting began.", "",
             "## Convergence and cost", ""]
    tail = rows[-50:]
    reference = original_rows[count-50:count]
    vals = [r["val_loss"] for r in tail]
    accs = [r["val_accuracy"] for r in tail]
    original_accs = [100 - float(r["val_error"]) for r in reference]
    text += [f"Over epochs {count-49}–{count}, validation loss averaged {mean(vals):.5f} "
             f"(SD {pstdev(vals):.5f}). Validation accuracy averaged {mean(accs):.3f}% "
             f"(SD {pstdev(accs):.3f} percentage points), versus {mean(original_accs):.3f}% "
             f"(SD {pstdev(original_accs):.3f}) for original C over the same epochs. "
             "These describe fluctuations across epochs in one run. They do not estimate variation across seeds.", "",
             f"Training took {summary['training_seconds']/3600:.3f} hours and training plus validation took "
             f"{summary['train_validation_seconds']/3600:.3f} hours. The run used {summary['optimizer_steps']:,} "
             f"updates and {total:,} training branch executions ({total / summary['optimizer_steps']:.3f} per batch). "
             f"It used {count} of the 500 available epochs. Original C used 7,567,630 branch executions. "
             "Branch counts approximate training work and exclude evaluation.", "",
             "![Validation metrics and branch activity by epoch](results/curves.png)", "",
             "The loss panel shows the last training phase because early loss can be much larger. "
             "Dots for original C mark the only two recoverable validation losses. The other panels compare "
             "observed metrics over each run’s actual duration.", "",
             "See the [checkpoint comparison](results/comparison.csv), [epoch log](results/metrics.csv), "
             "[summary](results/summary.json), [settings](results/config.json), [original C reference](baseline.json) "
             "and [file hashes](results/provenance.json)."]
    return "\n".join(text)


def curves(rows, reference, table, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    late, acc, loss, active = axes.flat
    colors = ["#737887", "#006b65"]
    for i, series in enumerate((reference, rows)):
        x = [int(r["epoch"]) for r in series]
        label = ("Original C", "0.90 to 0.40")[i]
        for ax, values in ((acc, [100 - float(r["val_error"]) for r in series]),
                           (loss, [float(r["train_loss"]) for r in series]),
                           (active, [float(r["active_blocks"]) for r in series])):
            ax.plot(x, values, color=colors[i], label=label, lw=1.1)
    after = [r for r in rows if r["epoch"] >= 376]
    late.plot([r["epoch"] for r in after], [r["val_loss"] for r in after], color=colors[1], lw=1.2)
    for r in table[:2]:
        late.scatter(r["epoch"], r["val_loss"], color=colors[0], zorder=4)
    if table[2]["epoch"] >= 376:
        late.scatter(table[2]["epoch"], table[2]["val_loss"], color="#ce5b12", zorder=4,
                     label="Selected on loss")
        late.legend(frameon=False)
    for r, color in zip((table[0], table[3]), colors):
        acc.scatter(r["epoch"], r["val_accuracy"], color=color, zorder=4, edgecolor="black")
    acc.set_xlim(376, 505)
    acc.set_ylim(min(100-float(r["val_error"]) for s in (reference, rows) for r in s[375:]) - .2,
                 max(r["val_accuracy"] for r in table) + .2)
    loss.set_yscale("log")
    active.legend(frameon=False)
    for ax, title, ylabel in zip(axes.flat,
            ("Validation loss from epoch 376", "Validation accuracy from epoch 376",
             "Training loss under stochastic depth", "Executed training branches"),
            ("Cross-entropy", "Accuracy (%)", "Cross-entropy (log scale)", "Mean per batch")):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def publish(rows, cfg, summary):
    if summary["smoke"] or len(rows) != summary["completed_epochs"]:
        raise ValueError("Only verified full runs can be published")
    original = json.loads((HERE / "baseline.json").read_text())
    source = BASE / "results" / EXPERIMENT_C / "seed-1/metrics.csv"
    with source.open(newline="") as f:
        reference = list(csv.DictReader(f))
    table = comparison(original, summary["checkpoints"])
    destination = HERE / "results"
    destination.mkdir(exist_ok=True)
    for name in ("config.json", "summary.json", "metrics.csv"):
        shutil.copyfile(RUN / name, destination / name)
    write_csv(destination / "comparison.csv", table)
    curves(rows, reference, table, destination / "curves.png")
    readme = HERE / "README.md"
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    before, rest = readme.read_text().split(start, 1)
    _, after = rest.split(end, 1)
    result = interpret(rows, summary, table, reference)
    tmp = readme.with_suffix(".md.tmp")
    tmp.write_text(before + start + "\n" + result + "\n" + end + after)
    tmp.replace(readme)
    files = [readme, HERE / "baseline.json", HERE / "analysis.py", HERE / "report.py",
             *(destination / n for n in ("metrics.csv", "summary.json", "config.json", "curves.png", "comparison.csv"))]
    save_json(destination / "provenance.json", dict(original_metrics_sha256=sha(source),
              training_sources=cfg["source_sha256"], files={str(p.relative_to(HERE)): sha(p) for p in files}))
