"""Summarize the paper's benchmarks from local training outputs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .experiments import EXPERIMENTS


@dataclass
class Run:
    experiment: str
    seed: str
    metrics: list
    summary: dict
    settings: dict
    status: str

    @property
    def config(self):
        return EXPERIMENTS[self.experiment]

    @property
    def method(self):
        if "survival_time_schedule" in self.config:
            time = self.config["survival_time_schedule"]
            return f"Time-dependent stochastic depth ({time['start']:.2f} to {time['end']:.2f})"
        if self.config["survival_end"] == 1:
            return "Constant depth"
        return self.config["schedule"].capitalize() + " stochastic depth"

    @property
    def error(self):
        return number(self.summary.get("selected_error")) if self.status == "complete" else None


def number(value):
    """Treat empty, truncated, or nonfinite observations as missing."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_runs(runs_dir):
    for experiment in EXPERIMENTS:
        for run_dir in sorted((runs_dir / experiment).glob("seed-*")):
            if not run_dir.is_dir():
                continue
            metrics_path = run_dir / "metrics.csv"
            summary_path = run_dir / "summary.json"
            config_path = run_dir / "config.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
            settings = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
            if metrics_path.is_file():
                with metrics_path.open(encoding="utf-8", newline="") as stream:
                    metrics = list(csv.DictReader(stream))
            else:
                metrics = []
            status = "smoke" if summary.get("smoke", settings.get("smoke")) else "complete" if summary else "partial"
            yield Run(experiment, run_dir.name.removeprefix("seed-"), metrics, summary, settings, status)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def difference(observed, expected):
    return round(observed - expected, 6) if observed is not None and expected is not None else None


def comparisons(runs, output_dir):
    runs_by_experiment = defaultdict(list)
    for run in runs:
        runs_by_experiment[run.experiment].append(run)
    rows = []
    for experiment, config in EXPERIMENTS.items():
        for run in runs_by_experiment[experiment] or [Run(experiment, "", [], {}, {}, "pending")]:
            expected = config.get("expected_error")
            expected_90 = config.get("expected_error_90")
            observed_90 = number(run.summary.get("epoch90_error")) if run.status == "complete" else None
            rows.append({
                "experiment": experiment,
                "seed": run.seed,
                "status": run.status,
                "protocol": run.summary.get("protocol", run.settings.get("protocol")),
                "dataset": config["dataset"],
                "depth": config["depth"],
                "schedule": config["schedule"],
                "survival_end": config["survival_end"],
                "survival_time_schedule": json.dumps(config.get("survival_time_schedule")),
                "augmentation": config["augmentation"],
                "batch_size": run.settings.get("batch_size"),
                "micro_batch_size": run.settings.get("micro_batch_size"),
                "split_seed": run.settings.get("split_seed"),
                "error_metric": "validation_top1" if config["dataset"] == "imagenet" else "test_top1",
                "paper_error_pct": expected,
                "observed_error_pct": run.error,
                "delta_percentage_points": difference(run.error, expected),
                "selected_epoch": run.summary.get("selected_epoch"),
                "selected_step": run.summary.get("best_step"),
                "paper_epoch90_error_pct": expected_90,
                "observed_epoch90_error_pct": observed_90,
                "epoch90_delta_percentage_points": difference(observed_90, expected_90),
                "paper_training_seconds": config.get("expected_seconds"),
                "training_seconds": run.summary.get("training_seconds"),
                "elapsed_seconds": run.summary.get("elapsed_seconds"),
            })
    write_csv(output_dir / "comparison.csv", list(rows[0]), rows)


def main_case(run, dataset, depth):
    config = run.config
    return (
        config["dataset"] == dataset
        and config["depth"] == depth
        and (dataset == "svhn" or config["augmentation"])
        and (
            config["survival_end"] == 1
            or (config["survival_end"] == 0.5 and config["schedule"] == "linear")
        )
    )


def timing_comparisons(runs, output_dir):
    cases = defaultdict(dict)
    for run in runs:
        if run.status != "complete" or run.config.get("expected_seconds") is None:
            continue
        key = (run.config["dataset"], run.seed, run.summary.get("protocol"))
        cases[key][run.config["survival_end"]] = run

    columns = [
        "dataset", "seed", "protocol", "paper_constant_seconds", "paper_stochastic_seconds",
        "observed_constant_seconds", "observed_stochastic_seconds",
        "observed_speedup", "observed_time_reduction_pct",
    ]
    rows = []
    for (dataset, seed, protocol), pair in cases.items():
        if 1 not in pair or 0.5 not in pair:
            continue
        constant, stochastic = pair[1], pair[0.5]
        compare_fields = (
            "batch_size", "micro_batch_size", "eval_batch_size", "split_seed", "workers", "deterministic",
            "device", "data_dir", "torch_version", "cuda_version", "gpu", "cpu_threads",
        )
        if any(constant.settings.get(key) != stochastic.settings.get(key) for key in compare_fields):
            continue
        baseline = number(constant.summary.get("training_seconds"))
        result = number(stochastic.summary.get("training_seconds"))
        if not baseline or not result:
            continue
        rows.append(dict(zip(columns, (
            dataset, seed, protocol, constant.config["expected_seconds"],
            stochastic.config["expected_seconds"], baseline, result,
            round(baseline / result, 6), round(100 * (1 - result / baseline), 6),
        ))))
    write_csv(output_dir / "timing.csv", columns, rows)


def epoch_at_step(run, epoch, step):
    step = number(step)
    if step is not None and run.config["dataset"] == "svhn":
        batch_size = run.settings.get("batch_size", run.config["batch_size"])
        return step / math.ceil(598388 / batch_size)
    return number(epoch)


def series(run, field):
    points = []
    for record in run.metrics:
        step = record.get("step") if record.get("event") == "interval" else None
        epoch = epoch_at_step(run, record.get("epoch"), step)
        value = number(record.get(field))
        if epoch is not None and value is not None:
            points.append((epoch, value))
    return points


def line_label(run):
    protocol = run.summary.get("protocol")
    detail = f", {protocol}" if protocol else ""
    return f"{run.method}, seed {run.seed}{detail}"


def mark_lr_drops(axis, candidates):
    drops = set()
    for run in candidates:
        rates = series(run, "lr")
        drops.update(epoch for (_, previous), (epoch, rate) in zip(rates, rates[1:]) if rate < previous)
    for epoch in sorted(drops):
        axis.axvline(epoch, color="0.45", linestyle=":", linewidth=0.9)


def save_plot(plt, fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def curve_figure(plt, runs, output_dir, filename, panels, field, ylabel, show_loss=False):
    panel_runs = [
        [run for run in runs if main_case(run, dataset, depth) and series(run, field)]
        for dataset, depth, _ in panels
    ]
    if not any(panel_runs):
        return
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.2 * len(panels), 4.2), squeeze=False, layout="constrained"
    )
    for axis, (_, _, title), candidates in zip(axes[0], panels, panel_runs):
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=0.2)
        if not candidates:
            axis.text(0.5, 0.5, "Awaiting measurements", ha="center", transform=axis.transAxes)
            continue
        loss_axis = None
        for run in candidates:
            epochs, values = zip(*series(run, field))
            line, = axis.plot(epochs, values, marker="." if len(epochs) == 1 else None, label=line_label(run))
            if field == "test_error" and run.error is not None:
                selected_epoch = epoch_at_step(run, run.summary.get("selected_epoch"), run.summary.get("best_step"))
                if selected_epoch is not None:
                    axis.scatter([selected_epoch], [run.error], color=line.get_color(), s=24)
            if show_loss:
                loss = [(epoch, value) for epoch, value in series(run, "train_loss") if value > 0]
                if loss:
                    if loss_axis is None:
                        loss_axis = axis.twinx()
                        loss_axis.set(yscale="log", ylabel="Training loss (dashed)")
                    loss_axis.plot(*zip(*loss), color=line.get_color(), linestyle="--", alpha=0.5)
        if field == "gradient_mean":
            mark_lr_drops(axis, candidates)
        axis.legend(fontsize="small")
    save_plot(plt, fig, output_dir / filename)


def depth_figure(plt, runs, output_dir):
    runs = [run for run in runs if run.error is not None and (
        main_case(run, "cifar10", 110) or main_case(run, "cifar10", 1202)
    )]
    if not runs:
        return
    fig, axis = plt.subplots(figsize=(6.2, 4.2), layout="constrained")
    groups = defaultdict(list)
    for run in runs:
        groups[run.config["survival_end"], run.summary.get("protocol") or ""].append(run)
    for (survival, protocol), group in sorted(groups.items(), reverse=True):
        offset = -0.14 if survival == 1 else 0.14
        label = group[0].method + (f" ({protocol})" if protocol else "")
        axis.scatter(
            [int(run.config["depth"] == 1202) + offset for run in group],
            [run.error for run in group],
            label=label,
        )
    axis.set(xticks=[0, 1], xticklabels=["110", "1202"], xlim=(-0.4, 1.4),
             xlabel="ResNet depth", ylabel="Test error (%)", title="CIFAR-10 depth comparison")
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    save_plot(plt, fig, output_dir / "figure5-depth.png")


def sensitivity_panels(fig, axis, heat, points, protocol):
    depths = (20, 38, 56, 74, 92, 110)
    survivals = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)

    def mean(depth, schedule, survival):
        values = points.get((depth, schedule, survival))
        return sum(values) / len(values) if values else None

    baseline = mean(110, "constant", 1.0)
    for schedule, label in [("linear", "Linear"), ("uniform", "Uniform")]:
        probabilities = sorted({p for depth, s, p in points if depth == 110 and s == schedule})
        if probabilities:
            errors = [mean(110, schedule, p) for p in probabilities]
            if baseline is not None:
                probabilities.append(1.0)
                errors.append(baseline)
            axis.plot(probabilities, errors, marker="o", label=label)
    if baseline is not None:
        axis.axhline(baseline, color="0.45", linestyle="--", label="Constant depth")
    suffix = f" ({protocol})" if protocol else ""
    axis.set(xlim=(0.075, 1.025), title=f"CIFAR-10 · ResNet-110{suffix}", xlabel="Final survival probability",
             ylabel="Mean test error (%)")
    if axis.lines:
        axis.legend()
    axis.grid(alpha=0.2)

    cells = [
        [mean(depth, "constant" if p == 1 else "linear", p) for depth in depths]
        for p in survivals
    ]
    matrix = [[math.nan if value is None else value for value in row] for row in cells]
    image = heat.imshow(matrix, cmap="YlGnBu", aspect="auto")
    for y, row in enumerate(cells):
        for x, value in enumerate(row):
            if value is not None:
                color = "white" if image.norm(value) > 0.55 else "black"
                heat.text(x, y, f"{value:.2f}", ha="center", va="center", color=color)
    heat.set(title=f"CIFAR-10 · Linear schedule{suffix}", xlabel="ResNet depth", ylabel="Final survival probability",
             xticks=range(len(depths)), xticklabels=depths, yticks=range(len(survivals)),
             yticklabels=[f"{p:.1f}" for p in survivals])
    if any(value is not None for row in cells for value in row):
        fig.colorbar(image, ax=heat, label="Mean test error (%)")


def sensitivity_figure(plt, runs, output_dir):
    # Average completed seeds within each protocol. Missing cells remain blank.
    cases = defaultdict(lambda: defaultdict(list))
    for run in runs:
        config = run.config
        if (run.error is not None and config["dataset"] == "cifar10" and config["augmentation"]
                and "survival_time_schedule" not in config):
            survival = config["survival_end"]
            schedule = "constant" if survival == 1 else config["schedule"]
            protocol = run.summary.get("protocol") or ""
            cases[protocol][config["depth"], schedule, survival].append(run.error)
    cases = [
        (protocol, points) for protocol, points in sorted(cases.items())
        if any(depth <= 110 and survival < 1 for depth, _, survival in points)
    ]
    if not cases:
        return
    fig, axes = plt.subplots(
        len(cases), 2, figsize=(11.8, 4.5 * len(cases)), layout="constrained", squeeze=False
    )
    for (axis, heat), (protocol, points) in zip(axes, cases):
        sensitivity_panels(fig, axis, heat, points, protocol)
    save_plot(plt, fig, output_dir / "figure8-sensitivity.png")


def plots(runs, output_dir):
    candidates = [run for run in runs if run.status == "complete"]
    if not candidates:
        return
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cifar10 = ("cifar10", 110, "CIFAR-10 · ResNet-110")
    cifar100 = ("cifar100", 110, "CIFAR-100 · ResNet-110")
    svhn = ("svhn", 152, "SVHN · ResNet-152")
    cifar1202 = ("cifar10", 1202, "CIFAR-10 · ResNet-1202")
    imagenet = ("imagenet", 152, "ImageNet · ResNet-152")
    curve_figure(plt, candidates, output_dir, "figure3-cifar.png", [cifar10, cifar100],
                 "test_error", "Test error (%)", show_loss=True)
    curve_figure(plt, candidates, output_dir, "figure4-svhn-cifar1202.png", [svhn, cifar1202],
                 "test_error", "Test error (%)", show_loss=True)
    depth_figure(plt, candidates, output_dir)
    curve_figure(plt, candidates, output_dir, "figure6-imagenet.png", [imagenet],
                 "val_error", "Validation error (%)")
    curve_figure(plt, candidates, output_dir, "figure7-gradients.png", [cifar10],
                 "gradient_mean", "Mean absolute gradient")
    sensitivity_figure(plt, candidates, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = list(read_runs(args.runs_dir))
    comparisons(runs, args.output_dir)
    timing_comparisons(runs, args.output_dir)
    plots(runs, args.output_dir)
    print(f"Report written to {args.output_dir.resolve()} ({len(runs)} local runs).")


if __name__ == "__main__":
    main()
