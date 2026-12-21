"""Frozen C0–C9.5 inference. The comparison plan is fixed before reading any scores."""
import argparse
import csv
from itertools import islice
import json
import math
from pathlib import Path
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Phase 3 - Inference"
TEMPERATURE = 1.5
ORIGINAL = tuple(f"C{i}" for i in range(6))
REPLACEMENTS = ("C6.5", "C7", "C7.5", "C8", "C9", "C9.5")
CASES = (*ORIGINAL, "C6", *REPLACEMENTS)
GROUPS = {"C0–C5": ORIGINAL, "C6.5–C9.5": REPLACEMENTS, "C0–C9.5": CASES}
ROLES = ("accuracy", "last")
PAIR_METHODS = ("plus_loss", "plus_peak", "plus_last")
CONTROL_DIR = "C6.5 - Two-step plateau 0.40 to 0.30"


def final_epoch(case, smoke):
    if not smoke:
        return 500
    if case in ORIGINAL:
        return 4
    return 5 if case == "C6" else 6


def resume_epoch(case, smoke):
    if case in ("C7.5", "C9.5"):
        return 5 if smoke else 400
    if case == "C8":
        return 4 if smoke else 350
    return 3 if smoke else 300


def source_case(case, epoch, smoke):
    if epoch <= (3 if smoke else 300):
        return "C0"
    return "C6.5" if epoch <= resume_epoch(case, smoke) else case


def check_plateau(case, cfg, smoke, handoffs, baseline):
    start, second = (4, 6) if smoke else (301, 401)
    expected = [dict(epoch=start, value=.4), dict(epoch=second, value=.3)]
    schedule = cfg["config"]["survival_time_schedule"]
    resume = resume_epoch(case, smoke)
    if (schedule["steps"] != expected or schedule["through_epoch"] != start - 1
            or (case != "C6.5" and cfg.get("baseline_sha256") != baseline)
            or cfg["resume_epoch"] != resume or cfg["resume_case"] != source_case(case, resume, smoke)
            or (resume >= start and cfg.get("resume_sha256") != handoffs[resume])):
        raise ValueError(f"Wrong plateau or handoff for {case}")


def check_delayed_teacher(cfg, loss, actual_sha):
    teacher = cfg["teacher"]
    if (teacher["epochs"] != [loss["epoch"]] or teacher["sha256"] != actual_sha
            or loss["sha256"] != actual_sha):
        raise ValueError("C7.5 requires the frozen C6.5 minimum-loss teacher")


def check_ensemble(cfg, study, smoke, digest):
    expected = json.loads(json.dumps(study.ensemble_spec(smoke, digest)))
    if cfg.get("parent_sha256") != digest or cfg.get("teacher") != expected:
        raise ValueError("C9.5 parent or ensemble teacher mismatch")


def checkpoints(case, folder):
    roles = (*ROLES, "loss") if case == "C6.5" else ROLES
    return {role: folder / ("last.pt" if role == "last" else f"best_{role}.pt") for role in roles}


def require_files(study, smoke):
    """List all missing inputs before loading any models or dataset."""
    unknown = [case for case in CASES if case not in study.CASES]
    if unknown:
        raise ValueError("Phase 3 requires registered cases " + ", ".join(unknown))
    folders = {case: study.folder(case, smoke) for case in CASES}
    files = [folders["C0"] / name for name in ("shared.pt", "shared.json")]
    for case, folder in folders.items():
        files.extend([folder / "config.json", folder / "summary.json", *checkpoints(case, folder).values()])
        if case in REPLACEMENTS:
            files.append(folder / "status.json")
    for epoch in sorted({resume_epoch(c, smoke) for c in REPLACEMENTS}):
        if epoch > (3 if smoke else 300):
            files.extend(folders["C6.5"] / f"epoch-{epoch}.{ext}" for ext in ("json", "pt"))
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Phase 3 requires all completed runs. Missing files\n" + "\n".join(missing))
    return folders


def check_inputs(study, folders, smoke, digest, sha):
    """Reject interrupted or obsolete runs before creating the evaluation loaders."""
    if study.CASES["C6.5"].name != CONTROL_DIR:
        raise ValueError("Phase 3 requires the 0.40 to 0.30 C6.5 run")
    baseline = sha(folders["C6.5"] / "last.pt")
    handoffs = {}
    for epoch in {resume_epoch(c, smoke) for c in REPLACEMENTS}:
        if epoch > (3 if smoke else 300):
            path = folders["C6.5"] / f"epoch-{epoch}.pt"
            handoffs[epoch] = sha(path)
            if json.loads(path.with_suffix(".json").read_text()) != dict(epoch=epoch, sha256=handoffs[epoch]):
                raise ValueError(f"Invalid C6.5 checkpoint at epoch {epoch}")
    configs, scores = {}, {}
    for case, folder in folders.items():
        cfg = json.loads((folder / "config.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        if (cfg["case"] != case or cfg["experiment"] != study.CASES[case].name
                or cfg["smoke"] != smoke or cfg["epochs"] != final_epoch(case, smoke)
                or summary["case"] != case or summary["smoke"] != smoke
                or summary["completed_epochs"] != cfg["epochs"] or summary["shared_sha256"] != digest):
            raise ValueError(f"Invalid run for {case}")
        if case in REPLACEMENTS:
            status = json.loads((folder / "status.json").read_text())
            if status["status"] != "complete" or status["case"] != case:
                raise ValueError(f"Incomplete run for {case}")
            check_plateau(case, cfg, smoke, handoffs, baseline)
        configs[case], scores[case] = cfg, summary["checkpoints"]
        for role, path in checkpoints(case, folder).items():
            if sha(path) != scores[case][role]["sha256"]:
                raise ValueError(f"Invalid checkpoint digest for {path}")
    if not smoke and [scores["C6.5"][r]["epoch"] for r in ("loss", "accuracy")] != [403, 494]:
        raise ValueError("Expected the frozen epoch-403 and epoch-494 C6.5 pair")
    check_delayed_teacher(configs["C7.5"], scores["C6.5"]["loss"], sha(folders["C6.5"] / "best_loss.pt"))
    check_ensemble(configs["C9.5"], study, smoke, digest)
    return configs, scores


def plan():
    """One label for each inference rule, including both checkpoint selection rules."""
    for case in CASES:
        for role in ROLES:
            for method in ("raw", "scaled"):
                yield case, role, method, [(case, role)]
        for name, other in (("plus_loss", ("prefix", "loss")),
                            ("plus_peak", ("prefix", "accuracy")), ("plus_last", (case, "last"))):
            yield case, "accuracy", name, [(case, "accuracy"), other]
    yield "C6.5", "accuracy", "plus_own_loss", [("C6.5", "accuracy"), ("C6.5", "loss")]
    for group, cases in GROUPS.items():
        for role in ROLES:
            yield group, role, "branches", [(case, role) for case in cases]


def metrics(logp, targets):
    if not torch.isfinite(logp).all():
        raise ValueError("Nonfinite prediction")
    confidence, predicted = logp.max(1)
    confidence = confidence.exp()
    correct = predicted.eq(targets)
    bins = (confidence * 15).long().clamp(max=14)
    residual = logp.new_zeros(15).scatter_add_(0, bins, confidence - correct.to(confidence.dtype))
    n = len(targets)
    return dict(examples=n, accuracy=100 * int(correct.sum()) / n,
                error=100 * int((~correct).sum()) / n,
                loss=torch.nn.functional.nll_loss(logp, targets).item(),
                ece_pct=100 * residual.abs().sum().item() / n)


def verify(actual, saved):
    for field in ("accuracy", "error", "examples", "loss", "ece_pct"):
        if not math.isclose(actual[field], saved[field], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"Failed to reproduce {field}: {actual[field]} vs {saved[field]}")


def compare(logits, targets, aliases, split):
    """Mix probabilities in log space. Count a shared checkpoint once in each mixture."""
    raw = {key: x.log_softmax(1) for key, x in logits.items()}
    rows = []
    for group, role, method, names in plan():
        members = list(dict.fromkeys(aliases[name] for name in names))
        first = members[0]
        if method == "scaled":
            output = (logits[first] / TEMPERATURE).log_softmax(1)
            if not torch.equal(output.argmax(1), raw[first].argmax(1)):
                raise ValueError("Temperature scaling changed a class prediction")
        elif len(members) == 1:
            output = raw[first]
        else:
            output = torch.stack([raw[m] for m in members]).logsumexp(0) - math.log(len(members))
        base = raw[first].argmax(1).eq(targets)
        correct = output.argmax(1).eq(targets)
        rows.append(dict(group=group, selection=role, method=method, split=split,
                         members=" + ".join(members), passes=len(members),
                         temperature=TEMPERATURE if method == "scaled" else 1.,
                         **metrics(output, targets), corrected=int((~base & correct).sum()),
                         introduced=int((base & ~correct).sum())))
    return rows


@torch.inference_mode()
def collect(smoke, device):
    # Import the new study before protocol puts the historical runner on sys.path.
    import delayed_ensemble as study
    from experiment import data, sha, transfer
    from run import load

    fork = 3 if smoke else 300
    seed = 5 if smoke else 7
    folders = require_files(study, smoke)
    shared = folders["C0"] / "shared.pt"
    digest = sha(shared)
    if digest != json.loads(shared.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Invalid parent digest")
    parent = load(shared)
    if parent["epoch"] != fork or (not smoke and
            [parent["selected"][key]["epoch"] for key in ("loss", "accuracy")] != [252, 283]):
        raise ValueError("Unexpected shared checkpoints")

    configs, scores = check_inputs(study, folders, smoke, digest, sha)
    _, val, test = data(device, augment=False)
    loaders = {"validation": val} if smoke else {"validation": val, "test": test}
    batches = {split: [(transfer(x, device, images=True), y) for x, y in islice(loader, 4 if smoke else None)]
               for split, loader in loaders.items()}
    targets = {split: torch.cat([y for _, y in pairs]) for split, pairs in batches.items()}
    expected = {"validation": 512} if smoke else {"validation": 5000, "test": 10000}
    if {split: len(y) for split, y in targets.items()} != expected:
        raise ValueError("Unexpected evaluation split size")
    aliases = {}
    logits = {split: {} for split in batches}

    def predict(case, role, ck, record):
        epoch = ck["epoch"]
        # Historical checkpoints store some sequences as tuples. JSON manifests use lists.
        config = json.loads(json.dumps(ck["run_config"]))
        source = source_case(case, epoch, smoke)
        if (config != configs[source] or config["seed"] != seed or config["split_seed"] != 1
                or config["smoke"] != smoke or epoch != record["epoch"]
                or (source != "C0" and config["parent_sha256"] != digest)):
            raise ValueError(f"Unexpected checkpoint provenance for {case} {role}")
        key = f"{source}@{epoch}"
        aliases[case, role] = key
        if key not in logits["validation"]:
            model = study.model_at(ck, device).eval()
            for split, pairs in batches.items():
                logits[split][key] = torch.cat([model(x) for x, _ in pairs]).cpu().double()
        for split in batches:
            if split == "test" and (case == "prefix" or role == "loss"):
                continue  # Only validation metrics were archived for these ensemble members.
            verify(metrics(logits[split][key].log_softmax(1), targets[split]), record[split])

    for role in ("loss", "accuracy"):
        ck = parent["selected"][role]
        row = parent["metrics"][ck["epoch"] - 1]
        predict("prefix", role, ck, dict(epoch=ck["epoch"], validation={
            k.removeprefix("val_"): v for k, v in row.items() if k.startswith("val_")}))
    for case, folder in folders.items():
        for role, path in checkpoints(case, folder).items():
            predict(case, role, load(path), scores[case][role])
        print(f"Verified {case} selected and final predictions", flush=True)
    return [row for split in batches for row in compare(logits[split], targets[split], aliases, split)]


def plot(path, rows, split):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True)
    fig.subplots_adjust(top=.77, bottom=.10, left=.06, right=.975, wspace=.16)
    styles = [("raw", "Selected", "#364d64", "o"), ("scaled", "T = 1.5", "#057b70", "s"),
              ("plus_loss", "+ early loss minimum", "#c55818", "^"),
              ("plus_peak", "+ early peak accuracy", "#7455ae", "D"),
              ("plus_last", "+ final", "#116db7", "x")]
    for ax, (field, title) in zip(axes, [("error", "Error (%)"), ("loss", "Cross-entropy"),
                                        ("ece_pct", "Calibration error (%)")]):
        for j, (key, label, color, marker) in enumerate(styles):
            values = [rows[c, "accuracy", key, split][field] for c in CASES]
            ax.scatter(values, [i + (j-2)*.14 for i in range(len(CASES))], c=color, s=26, marker=marker, label=label)
        ax.set_title(title, loc="left", pad=10)
        ax.set_yticks(range(len(CASES)), CASES)
        ax.set_ylim(len(CASES) - .4, -.6)
        ax.grid(axis="y", color="#e2e8ed")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.suptitle(f"{split.capitalize()} performance under five inference rules", x=.055, ha="left", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .93),
               ncol=5, frameon=False)
    fig.savefig(path, dpi=160, format="png")
    plt.close(fig)


def gains(rows, split, reference):
    """Accuracy changes in percentage points for the three prespecified pairs."""
    return [[round(rows[case, "accuracy", method, split]["accuracy"]
                   - rows[case, reference, "raw", split]["accuracy"], 2)
             for method in PAIR_METHODS] for case in CASES]


def plot_gains(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted = "#152f47", "#476076"
    colors = LinearSegmentedColormap.from_list("accuracy", ["#ce6939", "#fbfafa", "#008077"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.6), sharey=True)
    fig.subplots_adjust(left=.087, right=.975, top=.754, bottom=.09, wspace=.12)
    fig.text(.035, .93, "Does a second checkpoint improve accuracy?", fontsize=18, weight="bold", color=ink)
    fig.text(.035, .878, "Each pair starts with the validation-selected model. Columns give the epoch added."
             " Values are percentage-point changes.", color=muted, fontsize=10)
    panels = [("validation", "accuracy", "Validation vs. selected"),
              ("test", "accuracy", "Test vs. selected"), ("test", "last", "Test vs. final")]
    for ax, (split, reference, title) in zip(axes, panels):
        values = gains(rows, split, reference)
        ax.imshow(values, aspect="auto", cmap=colors, vmin=-.46, vmax=.46, interpolation="nearest")
        ax.set_title(title, fontsize=12, loc="left", color=ink, pad=10, weight="bold")
        ax.set_xticks(range(3), ["+ 252", "+ 283", "+ 500"])
        ax.set_yticks(range(len(CASES)), CASES)
        ax.xaxis.tick_top()
        ax.tick_params(colors=muted, length=0, pad=6)
        ax.spines[:].set_visible(False)
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:+.2f}" if value else "0.00", va="center", ha="center",
                        fontsize=10, color=ink if abs(value) < .35 else "white")
        ax.set_xticks([.5, 1.5], minor=True)
        ax.set_yticks([i+.5 for i in range(len(CASES)-1)], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1.2)
    fig.text(.035, .032, "Green indicates a gain. Orange indicates a loss. All comparisons use the same images within each split.",
             fontsize=10, color=muted)
    fig.savefig(path, dpi=160, format="png")
    plt.close(fig)


def pair_tables(rows):
    lines = ["## What does each pair add?", "",
             "Each pair averages the selected checkpoint’s probabilities with one other checkpoint’s. "
             "Epochs 252 and 283 come from the shared C0 prefix. Epoch 500 comes from the same branch. "
             "The right panel compares each pair with that branch’s final model alone.", "",
             "![Accuracy differences on validation and test against selected and final models](pair-gains.png)", "",
             "Wins, ties and losses count branches. Each median is the change in accuracy in percentage points.", "",
             "| Added checkpoint | Validation vs selected | Median | Test vs selected | Median | Test vs final | Median |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    groups = [gains(rows, split, role) for split, role in
              (("validation", "accuracy"), ("test", "accuracy"), ("test", "last"))]
    for j, label in enumerate(("C0 at 252", "C0 at 283", "Same branch at 500")):
        cells = [label]
        for group in groups:
            changes = [row[j] for row in group]
            cells += [f"{sum(v > 0 for v in changes)} / {changes.count(0)} / {sum(v < 0 for v in changes)}",
                      f"{median(changes):+.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "### Test accuracy by branch", "",
              "| Case | Selected | Final | Selected + 252 | Selected + 283 | Selected + 500 |",
              "|---|---:|---:|---:|---:|---:|"]
    for case in CASES:
        keys = [(role, "raw") for role in ROLES] + [("accuracy", method) for method in PAIR_METHODS]
        scores = [rows[case, role, method, "test"]["accuracy"] for role, method in keys]
        cells = [f"**{a:.2f}%**" if a == max(scores) else f"{a:.2f}%" for a in scores]
        lines.append("| " + case + " | " + " | ".join(cells) + " |")
    return lines + ["", "Bold marks the highest observed accuracy in each row, including ties. "
                    "Choosing a different method per row using these test scores would bias the result.", ""]


def report(rows, split):
    def score(c, method, role="accuracy"):
        return rows[c, role, method, split]
    change = sum(score(c, "scaled")["loss"] < score(c, "raw")["loss"] for c in CASES)
    lines = ["# Phase 3 · Frozen checkpoint inference", ""]
    if split == "test":
        # Preserve the written analysis when the queue refreshes the measured tables.
        path = OUTPUT / "README.md"
        text = path.read_text() if path.is_file() else ""
        start, end = "<!-- REVIEW:START -->", "<!-- REVIEW:END -->"
        if start in text or end in text:
            if text.count(start) != 1 or text.count(end) != 1 or text.index(end) < text.index(start):
                raise ValueError("Check the Phase 3 review markers")
            lines += [text[text.index(start):text.index(end)+len(end)], ""]
        lines += pair_tables(rows)
    lines += ["## Temperature scaling", "",
             f"Fixed temperature scaling lowered {split} cross-entropy for **{change} of {len(CASES)}** "
             "validation-selected checkpoints. Every top-1 prediction stayed the same. "
             "Each model keeps its own survival scales and BatchNorm statistics.", "",
             "![Classification error, cross-entropy and calibration for all thirteen cases through C9.5](comparison.png)", "",
             f"### {split.capitalize()} results for validation-selected checkpoints", "",
             "| Case | Checkpoint | Accuracy | Raw loss | T = 1.5 loss | Raw ECE | T = 1.5 ECE |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for case in CASES:
        raw, scaled = score(case, "raw"), score(case, "scaled")
        lines.append(f"| {case} | {raw['members']} | {raw['accuracy']:.2f}% | {raw['loss']:.5f} | "
                     f"{scaled['loss']:.5f} | {raw['ece_pct']:.2f}% | {scaled['ece_pct']:.2f}% |")
    lines += ["", f"## {split.capitalize()} changes from each validation-selected model", "",
              "Each row summarizes thirteen paired comparisons on the same images. Positive accuracy changes "
              "are gains in percentage points. Negative loss changes indicate lower cross-entropy. "
              "Ties count as unchanged.", "",
              "| Inference rule | Higher accuracy | Median accuracy change | Lower loss | Median loss change |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("scaled", "Fixed temperature"), ("plus_loss", "Add early loss minimum"),
                       ("plus_peak", "Add early accuracy peak"), ("plus_last", "Add final checkpoint")):
        accuracy = [score(c, key)["accuracy"] - score(c, "raw")["accuracy"] for c in CASES]
        loss = [score(c, key)["loss"] - score(c, "raw")["loss"] for c in CASES]
        lines.append(f"| {label} | {sum(v > 0 for v in accuracy)}/{len(CASES)} | {median(accuracy):+.3f} | "
                     f"{sum(v < 0 for v in loss)}/{len(CASES)} | {median(loss):+.5f} |")
    pair = score("C6.5", "plus_own_loss")
    lines += ["", "## C6.5 accuracy and loss checkpoints", "",
              f"The equal-weight mean of **{pair['members']}** reached {pair['accuracy']:.2f}% {split} "
              f"accuracy with cross-entropy {pair['loss']:.5f} and ECE {pair['ece_pct']:.2f}%. "
              f"Relative to the validation-accuracy checkpoint it corrected {pair['corrected']} mistakes "
              f"and introduced {pair['introduced']}.", ""]
    if split == "test":
        val = rows["C6.5", "accuracy", "plus_own_loss", "validation"]
        lines += [f"On validation the same pair corrected {val['corrected']} mistakes and introduced "
                  f"{val['introduced']}. On test, C6.5 at 500 alone reached "
                  f"{score('C6.5', 'raw', 'last')['accuracy']:.2f}%, and pairing the selected C6.5 model "
                  f"with C0 at 283 reached {score('C6.5', 'plus_peak')['accuracy']:.2f}%. "
                  "The early loss minimum within C6.5 is distinct from the shared C0 minimum at 252.", ""]
    lines += ["## Equal-weight ensembles across branches", "",
              "| Group | Checkpoints | Passes | Accuracy | Error | Loss | ECE | Highest member accuracy |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in GROUPS:
        for role, label in zip(ROLES, ("Selected", "Final")):
            r = score(group, "branches", role)
            best = max(score(case, "raw", role)["accuracy"] for case in GROUPS[group])
            lines.append(f"| {group} | {label} | {r['passes']} | {r['accuracy']:.2f}% | {r['error']:.2f}% | "
                         f"{r['loss']:.5f} | {r['ece_pct']:.2f}% | {best:.2f}% |")
    wins = sum(score(group, "branches", role)["accuracy"] >
               max(score(case, "raw", role)["accuracy"] for case in cases)
               for group, cases in GROUPS.items() for role in ROLES)
    lines += ["", f"Across the six group comparisons, {wins} ensembles exceeded their strongest member’s "
              f"{split} accuracy. The last column gives a retrospective comparison. The models share a "
              "training prefix, so additional passes can combine highly similar predictions.", "",
              "## How to interpret the comparison", "",
              "The full group includes C0–C6 and the six cases on the 0.40 → 0.30 schedule. The latter "
              "group comprises C6.5, C7, C7.5, C8, C9 and C9.5. C7 and C9 branch from C0 at epoch 300. "
              "C8 inherits C6.5 through epoch 350. C7.5 and C9.5 branch from C6.5 at epoch 400. "
              "C7.5 trains with the frozen C6.5 epoch-403 teacher. C9.5 uses a weighted mean of softened "
              "teacher probabilities, with 25% from C0 epoch 283 and 75% from C6.5 epoch 403. Only the "
              "students contribute predictions for these two cases.", "",
              "The [score table](scores.csv) includes both selection rules. The selected model is the first "
              "maximum of validation accuracy. The final model uses the last epoch. The three within-run pairs "
              "combine the selected prediction with the shared early loss minimum, early accuracy peak or final "
              "checkpoint. Every ensemble averages class probabilities. Repeated copies of the same snapshot "
              "count once. Passes measure forward evaluations per image. Corrected and introduced errors use "
              "the first listed member as the reference.", "",
              "ECE is expected calibration error in 15 equal-width confidence bins. Lower values indicate closer "
              "agreement between confidence and accuracy. The fixed temperature divides logits before softmax. "
              "Ensembles use unscaled probabilities.", "",
              "These comparisons share a screened seed and a common training trajectory. Earlier validation "
              "checks informed the plan, and the same test images have been used in earlier reports. "
              "The inference rules and temperature were fixed before this comparison. No test scores were used "
              "to select members, adjust weights or fit a temperature. Independent seeds would help establish "
              "whether the differences repeat.", "",
              "## Reproduction", "",
              "From the [ablation directory](../README.md), run `../.venv/bin/python -B -u phase3.py --verify-only` "
              "to recompute the fixed plan with the local checkpoints and compare every measurement with "
              "[scores.csv](scores.csv). The check leaves the published results in place. "
              "Use `--report-only` to rebuild the figures and tables from that CSV without model evaluation. "
              "Omitting both flags reruns inference and publishes the scores and report."]
    return "\n".join(lines) + "\n"


def archived_rows(path, smoke=False):
    """Read the fixed comparison grid, rejecting missing and duplicate measurements."""
    splits = ("validation",) if smoke else ("validation", "test")
    expected = {(c, role, method, split) for c, role, method, _ in plan() for split in splits}
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("group", "selection", "method", "split"))
            if key in rows or key not in expected:
                raise ValueError(f"Duplicate or unexpected score {key}")
            for field in ("passes", "examples", "corrected", "introduced"):
                row[field] = int(row[field])
            for field in ("temperature", "accuracy", "error", "loss", "ece_pct"):
                row[field] = float(row[field])
                if not math.isfinite(row[field]):
                    raise ValueError(f"Nonfinite {field} for {key}")
            rows[key] = row
    if expected != rows.keys():
        raise ValueError(f"Missing measurements {expected - rows.keys()}")
    return rows


def verify_replay(rows, saved):
    """Compare every score, checkpoint label, pass count and paired error count."""
    if rows.keys() != saved.keys():
        raise ValueError("Replay does not match the archived measurement grid")
    for key, actual in rows.items():
        for field, value in actual.items():
            previous = saved[key][field]
            if field in ("loss", "ece_pct"):
                if math.isclose(value, previous, rel_tol=1e-5, abs_tol=1e-7):
                    continue
            if value != previous:
                raise ValueError(f"Replay mismatch for {key} {field}: {value} vs {previous}")


def publish_report(out, rows, smoke):
    from run import atomic_write
    split = "validation" if smoke else "test"
    text = report(rows, split)
    atomic_write(out / "comparison.png", lambda p: plot(p, rows, split))
    if not smoke:
        atomic_write(out / "pair-gains.png", lambda p: plot_gains(p, rows))
    atomic_write(out / "README.md", lambda p: p.write_text(text))


def main(smoke, verify_only=False, report_only=False):
    out = HERE / ".cache/phase3-smoke" if smoke else OUTPUT
    if report_only:
        publish_report(out, archived_rows(out / "scores.csv", smoke), smoke)
        print(f"Rebuilt report from {out / 'scores.csv'}")
        return
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = collect(smoke, device)
    rows = {(r["group"], r["selection"], r["method"], r["split"]): r for r in results}
    if verify_only:
        saved = archived_rows(out / "scores.csv", smoke)
        verify_replay(rows, saved)
        exact = sum(row == saved[key] for key, row in rows.items())
        print(f"Reproduced {len(rows)} measurements, including {exact} exact matches. No files replaced.")
        return
    from experiment import write_csv
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", results)
    publish_report(out, rows, smoke)
    print(f"Published {len(rows)} measurements in {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true",
                      help="Recompute predictions and check the archived scores without replacing them")
    mode.add_argument("--report-only", action="store_true",
                      help="Rebuild figures and tables from the archived scores without running inference")
    try:
        args = parser.parse_args()
        main(args.smoke, args.verify_only, args.report_only)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
