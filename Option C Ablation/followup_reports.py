"""Report the two-step survival runs alongside the read-only historical controls."""
import csv
import json
from statistics import mean

from plateau import CASES

REFERENCES = ("C0", "C6", "C6.5")
LABEL = {"C0": "Linear", "C6": "Immediate 0.40", "C6.5": "0.40 → 0.30",
         "C7": "One teacher", "C8": "Earlier LR drop", "C9": "Two teachers"}
COLOR = {"C0": "#364d64", "C6": "#00766c", "C6.5": "#2563aa",
         "C7": "#7446a4", "C8": "#bc502e", "C9": "#b63869"}
CONTROL = {"C7": "C6.5", "C8": "C6.5", "C9": "C7"}
QUESTION = {
    "C7": "Can a frozen teacher improve convergence as survival drops to 0.30?",
    "C8": "Does reducing the learning rate 25 epochs earlier improve late convergence?",
    "C9": "Does adding the epoch-252 teacher to the epoch-283 teacher improve on C7?",
}
METHOD = {
    "C7": "The frozen teacher is the first validation-accuracy peak through epoch 300, at epoch 283. "
          "Compare C7 with C6.5 to measure the effect of adding this teacher and its decaying weight.",
    "C8": "Reuse the complete C6.5 state through epoch 350, including optimizer momentum and random states. "
          "C8 changes only the learning rate in epochs 351–375 relative to C6.5. Both use hard-label "
          "cross-entropy. Differences after epoch 375 can persist even though the rates match again.",
    "C9": "Average the softened class probabilities from the frozen epoch-252 and epoch-283 models "
          "with equal weights. They minimize validation loss and maximize validation accuracy respectively "
          "within the shared prefix. C7 uses only epoch 283. Compare C9 with C7 to isolate the teacher "
          "change and with C6.5 to assess the full cost of distillation.",
}
TRAINING = (
    "This run retains the first 300 epochs of the [Seed 7 baseline](<../C0 - Linear baseline/README.md>) "
    f"and follows the [C6.5 rerun](<../{CASES['C6.5'].name}/README.md>). "
    "The deepest block’s survival probability changes from 0.6004 at epoch 300 to **0.40 for epochs 301–400** "
    "and **0.30 for epochs 401–500**. Survival declines linearly across the 54 blocks. The expected number of "
    "active blocks per training minibatch falls from 43.01 to 37.50 and then 34.75. Evaluation uses all blocks "
    "with checkpoint-specific residual scaling."
)
DISTILLATION = (
    "Teacher and student receive the same augmented images. With temperature 2, the student minimizes "
    "(1 − w) × hard-label cross-entropy + w × 2² × KL(teacher ‖ student) on softened probabilities. "
    "Distillation starts at epoch 301. The weight w is 0.15 through epoch 350 and decreases linearly "
    "to zero at 500. "
    "Only the student is needed at inference."
)
LIMITS = (
    "These comparisons share one screened seed and a validation split already used for selection. "
    "Small differences may reflect numerical variability or checkpoint choice. Confirm them across "
    "matched seeds. A lower cross-entropy can reflect less confident mistakes even when accuracy falls."
)
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def save(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text.rstrip() + "\n")
    tmp.replace(path)


def archive(case):
    folder = CASES[case]
    out = (folder / "seed-screen" if case == "C0" else folder) / "results"
    summary = json.loads((out / "summary.json").read_text())
    with (out / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if (summary["case"] != case or summary["smoke"] or summary["completed_epochs"] != 500
            or [int(r["epoch"]) for r in rows] != list(range(1, 501))):
        raise ValueError(f"Expected a complete {case} trajectory")
    if case in ("C6.5", *CONTROL) and any(float(row["final_survival"]) != (.4 if epoch <= 400 else .3)
                                            for epoch, row in enumerate(rows[300:], 301)):
        raise ValueError(f"Expected the 0.40 to 0.30 schedule in {case}")
    return rows, summary


def average(rows, metric, first=461, last=500):
    return mean(float(r[metric]) for r in rows[first - 1:last])


def comparison(runs):
    lines = ["| Case | Peak epoch | Selected test error | Final test error | Late validation accuracy "
             "| Late validation loss | Late calibration error | Training minutes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, (rows, summary) in runs.items():
        scores = summary["checkpoints"]
        best = scores["accuracy"]
        minutes = sum(float(r["training_seconds"]) for r in rows[300:]) / 60
        lines.append(f"| {case} · {LABEL[case]} | {best['epoch']} | {best['test']['error']:.2f}% | "
                     f"{scores['last']['test']['error']:.2f}% | {average(rows, 'val_accuracy'):.4f}% | "
                     f"{average(rows, 'val_loss'):.5f} | {average(rows, 'val_ece_pct'):.3f}% | {minutes:.1f} |")
    lines.extend(["", "Selection uses the first maximum validation accuracy over all 500 epochs. "
                  "Final scores use epoch 500. Late metrics average epochs 461–500, with calibration error "
                  "measured in 15 equal-width confidence bins. Training minutes cover epochs 301–500, "
                  "including any teacher passes and excluding validation."])
    for case, (_, summary) in runs.items():
        if case in CONTROL and summary["trained_here"] < 200:
            lines[-1] += f" {case}’s time here includes {200 - summary['trained_here']} epochs reused from C6.5."
    return "\n".join(lines)


def curves(runs, case):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True)
    fig.subplots_adjust(left=.083, right=.97, bottom=.11, top=.83, wspace=.22, hspace=.37)
    for ax, (metric, title) in zip(axes.flat, [
            ("val_accuracy", "Validation accuracy"), ("val_loss", "Validation cross-entropy"),
            ("train_loss", "Hard-label training cross-entropy"), ("val_ece_pct", "Validation calibration error")]):
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", pad=9, color="#18344a", weight="bold")
        ax.tick_params(length=0, pad=6, colors="#375367")
        ax.grid(axis="y", color="#dbe3ea")
        ax.set_axisbelow(True)
        ax.axvspan(401, 500, color="#eff7f3", zorder=-1)
        ax.axvline(401, color="#50806f", ls="--", lw=1.1)
        ax.axvline(376, color="#697f92", ls=":", lw=1.3)
        if case == "C8":
            ax.axvspan(351, 376, color="#e6eff7", zorder=-1)
        ax.set_xlim(300, 501)
        ax.set_xticks([301, 351, 376, 401, 450, 500])
        if metric in ("val_accuracy", "val_ece_pct"):
            ax.yaxis.set_major_formatter(PercentFormatter(100, 1))
        for i, (key, (rows, _)) in enumerate(runs.items()):
            vals = [average(rows, metric, end - 9, end) for end in range(310, 501)]
            ax.plot(range(310, 501), vals, label=f"{key}  {LABEL[key]}", color=COLOR[key],
                    lw=2.3 if key == case else 1.5, ls="-" if key == case else ["--", "-.", ":", "--"][i])
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               frameon=False, ncol=len(runs), borderaxespad=1.4)
    path = CASES[case] / "results/comparison.png"
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, dpi=150, format="png")
    plt.close(fig)
    tmp.replace(path)


def findings(runs, case):
    rows, summary = runs[case]
    ref = CONTROL[case]
    notes = []
    if ref in runs:
        other, baseline = runs[ref]
        def difference(role):
            # Each test error percentage point represents 100 images.
            a, b = (s["checkpoints"][role]["test"]["error"] for s in (summary, baseline))
            n = round((a - b) * 100)
            if not n:
                return "the same number of errors"
            return f"{abs(n)} {'more' if n > 0 else 'fewer'} {'error' if abs(n) == 1 else 'errors'}"
        notes.append(f"Compared with {ref}, {case} made **{difference('accuracy')}** at "
                     f"the validation-selected checkpoints and **{difference('last')}** at epoch 500 "
                     f"on 10,000 images. Over epochs 461–500, the difference ({case} − {ref}) was "
                     f"{average(rows, 'val_accuracy') - average(other, 'val_accuracy'):+.3f} percentage "
                     f"points in validation accuracy and {average(rows, 'val_loss') - average(other, 'val_loss'):+.5f} "
                     "in validation cross-entropy.")
    else:
        notes.append(f"The planned comparison needs verified results for {ref}.")
    loss = summary["checkpoints"]["loss"]["epoch"]
    first = 501 - summary["trained_here"]
    if loss < first:
        notes.append(f"The minimum-loss checkpoint at epoch {loss} predates this intervention.")
    best = min(rows[first - 1:], key=lambda r: float(r["val_loss"]))
    before, after = rows[first - 2:first]
    notes.append(f"After the first full epoch of this intervention ({first}), validation accuracy moved "
                 f"from {float(before['val_accuracy']):.2f}% to {float(after['val_accuracy']):.2f}% "
                 f"and loss moved from {float(before['val_loss']):.5f} to {float(after['val_loss']):.5f}. "
                 f"Within epochs {first}–500, validation loss reached its minimum of "
                 f"{float(best['val_loss']):.5f} at epoch {best['epoch']}.")
    notes.append("Across the second survival change, mean validation accuracy over epochs 391–400 "
                 f"and 401–410 was {average(rows, 'val_accuracy', 391, 400):.3f}% and "
                 f"{average(rows, 'val_accuracy', 401, 410):.3f}% respectively. Mean loss went from "
                 f"{average(rows, 'val_loss', 391, 400):.5f} to {average(rows, 'val_loss', 401, 410):.5f}.")
    table = ["| Epochs | Training loss | Validation loss | Validation accuracy | Calibration error |",
             "|---|---:|---:|---:|---:|"]
    for a, b in [(301, 310), (311, 350), (351, 375), (376, 390), (391, 400), (401, 410), (411, 460), (461, 500)]:
        table.append(f"| {a}–{b} | {average(rows, 'train_loss', a, b):.5f} | "
                     f"{average(rows, 'val_loss', a, b):.5f} | {average(rows, 'val_accuracy', a, b):.3f}% | "
                     f"{average(rows, 'val_ece_pct', a, b):.3f}% |")
    return " ".join(notes) + "\n\n" + "\n".join(table)


def report(case, runs):
    folder = CASES[case]
    path = folder / "README.md"
    drop = 351 if case == "C8" else 376
    parts = [f"# {case} · {folder.name.split(' - ', 1)[1]}", QUESTION[case], "## Design", TRAINING,
             f"The learning rate is 0.01 at epoch 301 and falls to 0.001 at epoch {drop}. " + METHOD[case]]
    if case in ("C7", "C9"):
        parts.append(DISTILLATION)
    if case not in runs:
        if path.exists() and "Results will appear here after checkpoint verification." not in path.read_text():
            return
        parts.append(f"{START}\nResults will appear here after checkpoint verification.\n{END}")
    else:
        _, summary = runs[case]
        table = ["## Verified checkpoints", "",
                 "| Selection | Epoch | Validation accuracy | Validation loss | Test accuracy | Test error |",
                 "|---|---:|---:|---:|---:|---:|"]
        for key, name in [("accuracy", "Highest validation accuracy"), ("loss", "Lowest validation loss"),
                          ("last", "Final epoch")]:
            ck = summary["checkpoints"][key]
            val, test = ck["validation"], ck.get("test")
            scores = f"{test['accuracy']:.2f}% | {test['error']:.2f}%" if test else "— | —"
            table.append(f"| {name} | {ck['epoch']} | {val['accuracy']:.2f}% | {val['loss']:.6f} | {scores} |")
        parts += [START + "\n" + "\n".join(table),
                  f"This branch trained {summary['trained_here']} epochs locally in "
                  f"{summary['local_training_seconds']/60:.1f} minutes, or {summary['local_epoch_seconds']/60:.1f} "
                  f"with validation. It executed {summary['local_block_executions']:,} student residual blocks. "
                  "The complete trajectory includes 176,000 optimizer updates.",
                  "![Full training history](results/history.png)\n\n"
                  "The dashed line marks epoch 300. The loss axes use logarithmic scales. "
                  "See the [metrics](results/metrics.csv), [configuration](results/config.json) "
                  "and [verified scores](results/summary.json).\n" + END]
        refs = {*REFERENCES, CONTROL[case], case}
        controls = {k: run for k, run in runs.items() if k in refs}
        curves(controls, case)
        parts += ["## Comparison with the controls", findings(controls, case), comparison(controls),
                  f"![{case} and controls after the shared checkpoint](results/comparison.png)",
                  "Lines show trailing 10-epoch means. The dotted line marks the original learning-rate drop "
                  "at epoch 376. Green shading starts at the second survival change at epoch 401."
                  + (" Blue shading marks the epochs when C8 uses a lower rate than C6.5."
                                     if case == "C8" else ""), LIMITS]
    parts += ["## Reproduction", f"From the repository root, run `bash 'Option C Ablation/followup.sh' --case {case}`. "
              "See the [follow-up study](../followup.md) and [original ablation](../README.md)."]
    save(path, "\n\n".join(parts))


def publish(completed):
    """Only include branches that passed the queue's verification checks."""
    root = CASES["C0"].parent
    runs = {case: archive(case) for case in (*REFERENCES, *CONTROL) if case in REFERENCES or case in completed}
    if len({summary["shared_sha256"] for _, summary in runs.values()}) != 1:
        raise ValueError("Mismatched shared checkpoint")
    lines = ["# Two-step survival schedule · 0.40 then 0.30 · Seed 7", "",
             "The final block uses 0.40 for epochs 301–400 and 0.30 for epochs 401–500. "
             f"The [C6.5 rerun](<{CASES['C6.5'].name}/README.md>) is the control for C7 and C8. "
             "C9 uses the same decaying teacher weight as C7 and changes only the teacher predictions.", "",
             f"[C6](<{CASES['C6'].name}/README.md>) is the verified historical reference. It switched to "
             "0.40 at epoch 301 and stayed there through epoch 500.", "",
             "| Experiment | Question | Results |", "|---|---|---|"]
    for case in CONTROL:
        folder = CASES[case]
        folder.mkdir(exist_ok=True)
        report(case, runs)
        status = "Verified" if case in runs else "Pending verification"
        lines.append(f"| [{folder.name}](<{folder.name}/README.md>) | {QUESTION[case]} | {status} |")
    lines += ["", "## Verified scores", "", comparison(runs), "", LIMITS, "",
              "## Phase 3", "",
              "After all three branches pass verification, Phase 3 compares the frozen models, "
              "temperature scaling and probability ensembles. These results are reported separately in "
              "`Phase 3 - Inference/README.md` so each training comparison retains its original scores.", "",
              "Run `bash 'Option C Ablation/followup.sh'` from the repository root for the queue and "
              "subsequent inference study. The [original study](README.md) documents the shared Seed 7 "
              "checkpoint and CIFAR-10 split."]
    save(root / "followup.md", "\n".join(lines))
