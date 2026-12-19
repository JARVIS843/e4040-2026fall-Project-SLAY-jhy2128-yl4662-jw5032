"""Verify the continued trajectory and compare losses, accuracies and endpoint models."""
import json
import math
from statistics import mean

from analysis import load, verify_history
from experiment import (CONFIG, HERE, RUN, STOP, data, decisions, evaluate, on_device,
                        save_json, sha, survival_at_epoch, timestamp, write_csv)
from stochastic_depth.model import build_checkpoint_model


def verify_trajectory(original, full):
    if not verify_history(original)[1] or original["epoch"] != 415:
        raise ValueError("Expected the original epoch-415 early stop")
    rows = full["metrics"]
    cfg = full["run_config"]
    if (full["epoch"] != 500 or len(rows) != 500 or rows[:415] != original["metrics"]
            or cfg["config"] != CONFIG or cfg["continuation"]["enforce_early_stopping"]
            or cfg["continuation"]["source_sha256"] != sha(RUN / "last.pt")):
        raise ValueError("Unexpected continuation history or source")
    for i, r in enumerate(rows[415:], 416):
        counts = json.loads(r["block_execution_counts"])
        q = survival_at_epoch(CONFIG, i)
        _, wait, _ = decisions(rows[:i], STOP)
        if (r["epoch"] != i or r["step"] != 352*i or r["optimizer_steps"] != 352
                or r["train_examples"] != 45000 or r["val_examples"] != 5000
                or r["final_survival"] != q or not math.isclose(r["lr"], 0.001)
                or r["epochs_without_improvement"] != wait or len(counts) != 54
                or any(not 0 <= n <= 352 for n in counts)
                or sum(counts) != r["block_executions"]
                or not math.isclose(r["active_blocks"], sum(counts)/352)
                or not math.isclose(r["expected_active_blocks"], 54 - 27.5*(1-q))
                or not all(math.isfinite(r[key]) for key in ("val_loss", "train_loss", "val_accuracy"))):
            raise ValueError(f"Invalid record at epoch {i}")


def evaluate_choices(folder, rows, device):
    # All six choices depend only on validation scores or a fixed epoch.
    _, validation, test = data(device, augment=False)
    records = []
    for end, root in [(415, RUN), (500, folder)]:
        selected, _, _ = decisions(rows[:end], STOP)
        for name, row in [*selected.items(), ("last", rows[end-1])]:
            path = root / ("last.pt" if name == "last" else f"best_{name}.pt")
            ck = load(path)
            if ck["epoch"] != row["epoch"] or ck["run_config"]["config"] != CONFIG:
                raise ValueError(f"Wrong checkpoint for {end} / {name}")
            model = on_device(build_checkpoint_model(ck), device)
            val = evaluate(model, validation, device)
            if val["accuracy"] != row["val_accuracy"] or not math.isclose(
                    val["loss"], row["val_loss"], rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"Validation did not reproduce at epoch {ck['epoch']}")
            score = evaluate(model, test, device)
            prior = next((r for r in records if r["epoch"] == ck["epoch"]), None)
            if prior and prior["test_error"] != score["error"]:
                raise ValueError("Inconsistent test error for repeated checkpoint")
            records.append(dict(budget=end, selection=name, epoch=ck["epoch"],
                                survival=row["final_survival"], val_loss=val["loss"],
                                val_accuracy=val["accuracy"], test_loss=score["loss"],
                                test_accuracy=score["accuracy"], test_error=score["error"],
                                sha256=sha(path)))
            print(f"Budget {end}, {name}, epoch {ck['epoch']}, validation {val['accuracy']:.2f}%, "
                  f"test {score['accuracy']:.2f}%")
    return records


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    subset = rows[250:]
    x = [r["epoch"] for r in subset]
    for ax, key, title, optimum in zip(axes, ["val_loss", "val_accuracy"],
                                     ["Validation cross-entropy", "Validation accuracy"], [min, max]):
        y = [r[key] for r in subset]
        ax.axvspan(415.5, 500, color="#def1ef", alpha=.75)
        ax.plot(x, y, color="#54748d", linewidth=.9, alpha=.75)
        ax.plot(x[9:], [mean(y[i-9:i+1]) for i in range(9, len(y))], color="#006354", lw=2)
        ax.axvline(415, color="#904020", linestyle="--", lw=1)
        ax.axvline(376, color="0.45", linestyle=":", lw=1)
        best = optimum(subset, key=lambda r: r[key])
        ax.scatter(best["epoch"], best[key], s=40, color="#a73e18", zorder=5)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_xlim(249, 502)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    axes[1].set_xticks([251, 300, 350, 376, 415, 450, 500])
    axes[1].set_xlabel("Training epoch")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def delta(value, unit="", digits=2):
    if abs(value) < 1e-10:
        return "unchanged"
    return f"{abs(value):.{digits}f}{unit} {'higher' if value > 0 else 'lower'}"


def render(rows, records, extra):
    a, b, c, d, e, f = records
    low = min(rows[415:], key=lambda r: r["val_loss"])
    high = max(rows[415:], key=lambda r: r["val_accuracy"])
    points = " percentage points"
    before, after = rows[375:415], rows[-40:]
    block = [
        "## What changed after epoch 415?", "",
        f"Training reached **epoch 500** and final-block survival **0.40**. The epoch-500 model scored "
        f"**{f['test_accuracy']:.2f}% test accuracy** ({f['test_error']:.2f}% error). "
        f"The primary model, selected by lowest validation loss, came from epoch {d['epoch']} "
        f"and scored **{d['test_accuracy']:.2f}%**. Selecting by highest validation accuracy chose "
        f"epoch {e['epoch']} with **{e['test_accuracy']:.2f}%** test accuracy.", "",
        "| Epoch budget | Selection | Epoch | Survival | Validation loss | Validation accuracy | Test accuracy | Test error |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = {"loss": "Lowest loss", "accuracy": "Highest accuracy", "last": "Endpoint"}
    for r in records:
        block.append(f"| {r['budget']} | {labels[r['selection']]} | {r['epoch']} | {r['survival']:.4f} | "
                     f"{r['val_loss']:.6f} | {r['val_accuracy']:.2f}% | {r['test_accuracy']:.2f}% | {r['test_error']:.2f}% |")
    block.extend(["", f"**Checkpoint selection.** During epochs 416–500, the lowest validation loss was "
                  f"{low['val_loss']:.6f} at epoch {low['epoch']} and the highest validation accuracy was "
                  f"{high['val_accuracy']:.2f}% at epoch {high['epoch']}. Across all 500 epochs, the best loss was "
                  f"{delta(d['val_loss']-a['val_loss'], digits=6)} and peak accuracy was "
                  f"{delta(e['val_accuracy']-b['val_accuracy'], points)} compared with the first 415 epochs. "
                  "Rows with the same epoch refer to the same model.", "",
                  f"**Endpoint comparison.** Relative to epoch 415, epoch 500 validation loss was "
                  f"{delta(f['val_loss']-c['val_loss'], digits=6)}, validation accuracy was "
                  f"{delta(f['val_accuracy']-c['val_accuracy'], points)}, and test accuracy was "
                  f"{delta(f['test_accuracy']-c['test_accuracy'], points)}.",
                  "", "### Late training", "",
                  "| Epochs | Mean validation loss | Mean validation accuracy |",
                  "| --- | ---: | ---: |"])
    for group in [before, after]:
        block.append(f"| {group[0]['epoch']}–{group[-1]['epoch']} | {mean(r['val_loss'] for r in group):.6f} | "
                     f"{mean(r['val_accuracy'] for r in group):.3f}% |")
    block.extend(["", "![Validation cross-entropy and accuracy before and after the stop](results/full-500/validation.png)",
                  "", "The light lines show individual epochs and the dark lines show trailing 10-epoch means. "
                  "Dots mark the best validation scores. The dotted line marks the learning-rate drop at epoch 376, "
                  "and shading covers the continuation after the dashed line at 415.", "",
                  f"**Additional cost.** The remaining 85 epochs added 29,920 updates and "
                  f"{extra['block_executions']:,} residual branch executions. They required "
                  f"{extra['training_seconds']/60:.1f} minutes of training and "
                  f"{extra['epoch_seconds']/60:.1f} minutes including validation. The comparison uses the same "
                  "seed and training trajectory. It does not estimate the benefit of extra epochs across seeds.", "",
                  "See the [full metrics](results/full-500/metrics.csv), [checkpoint scores](results/full-500/comparison.csv), "
                  "[summary](results/full-500/summary.json), [configuration](results/full-500/config.json) "
                  "and [provenance](results/full-500/provenance.json)."])
    return "\n".join(block)


def finalize(folder, device):
    original, full = load(RUN / "last.pt"), load(folder / "last.pt")
    verify_trajectory(original, full)
    rows = full["metrics"]
    records = evaluate_choices(folder, rows, device)
    extra = {k: sum(r[k] for r in rows[415:]) for k in
             ("training_seconds", "epoch_seconds", "block_executions", "optimizer_steps")}
    summary = dict(completed_epochs=500, early_stopped=False, original_stop=415, primary="loss",
                   updated_at=timestamp(), additional=extra, checkpoints=records,
                   total={k: sum(r[k] for r in rows) for k in extra})
    out = HERE / "results/full-500"
    out.mkdir(parents=True, exist_ok=True)
    save_json(folder / "summary.json", summary)
    save_json(out / "summary.json", summary)
    save_json(out / "config.json", full["run_config"])
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "comparison.csv", records)
    plot(rows, out / "validation.png")
    readme = HERE / "README.md"
    start, end = "<!-- FULL:START -->", "<!-- FULL:END -->"
    before, rest = readme.read_text().split(start, 1)
    _, after = rest.split(end, 1)
    tmp = readme.with_suffix(".md.tmp")
    tmp.write_text(before + start + "\n" + render(rows, records, extra) + "\n" + end + after)
    tmp.replace(readme)
    files = [readme, HERE / "README-early-stop.md", HERE / "continue_training.py", HERE / "continuation_report.py",
             HERE / "continue.sh", *(out / n for n in ("config.json", "summary.json", "metrics.csv",
                                                       "comparison.csv", "validation.png"))]
    save_json(out / "provenance.json", dict(parent_sha256=sha(RUN / "last.pt"),
              files={str(p.relative_to(HERE)): sha(p) for p in files}))
