"""Validate the saved history and generate a report only after the budget is complete."""
import json
import math
import torch

from protocol import CASES, schedule
from experiment import atomic_write, evaluate, save_json, sha, timestamp, write_csv


def finalize(folder, cfg, device, loaders, model_at, read_fork, *, report_dir=None,
             epoch_schedule=schedule):
    smoke, case = cfg["smoke"], cfg["case"]
    state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
    rows = state["metrics"]
    parent, digest = read_fork(CASES["C0"] / "runs" / folder.name, device, smoke)
    if (state["run_config"] != cfg or len(rows) != cfg["epochs"]
            or rows[:cfg["fork_epoch"]] != parent["metrics"]
            or (case != "C0" and digest != cfg["parent_sha256"])):
        raise ValueError("Run or common history mismatch")
    for epoch, row in enumerate(rows, 1):
        q, lr = epoch_schedule(case, epoch)
        counts = json.loads(row["block_execution_counts"])
        steps = cfg["limit"] or 352
        if (row["epoch"] != epoch or row["lr"] != lr or row["final_survival"] != q
                or row["step"] != epoch * steps or row["optimizer_steps"] != steps
                or len(counts) != 54 or any(n < 0 or n > steps for n in counts)
                or row["block_executions"] != sum(counts)
                or row["train_examples"] != (512 if smoke else 45000)
                or row["val_examples"] != (512 if smoke else 5000)):
            raise ValueError(f"Invalid epoch {epoch}")
    scores = {}
    for name, row in [("accuracy", min(rows, key=lambda r: r["val_error"])),
                      ("loss", min(rows, key=lambda r: r["val_loss"])), ("last", rows[-1])]:
        path = folder / ("last.pt" if name == "last" else f"best_{name}.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = model_at(ck, device)
        val = evaluate(model, loaders[1], device, cfg["limit"])
        if (ck["epoch"] != row["epoch"] or val["accuracy"] != row["val_accuracy"]
                or not math.isclose(val["loss"], row["val_loss"], rel_tol=1e-5, abs_tol=1e-7)):
            raise ValueError(f"Failed to reproduce {name} validation metrics")
        scores[name] = dict(epoch=row["epoch"], validation=val, sha256=sha(path))
        if not smoke and name in ("accuracy", "last"):
            scores[name]["test"] = evaluate(model, loaders[2], device)
        print(f"Verified {name} checkpoint at epoch {row['epoch']}", flush=True)
    start = 0 if case == "C0" else cfg.get("resume_epoch", cfg["fork_epoch"])
    summary = dict(case=case, smoke=smoke, verified_at=timestamp(), completed_epochs=len(rows),
                   primary="accuracy", checkpoints=scores, shared_sha256=digest,
                   optimizer_steps=rows[-1]["step"], trained_here=len(rows)-start)
    for key in ("training_seconds", "epoch_seconds", "block_executions"):
        summary[key] = sum(r[key] for r in rows)
        summary["local_" + key] = sum(r[key] for r in rows[start:])
    save_json(folder / "summary.json", summary)
    if smoke:
        return
    publish(report_dir or folder.parent.parent, rows, cfg, summary)


def publish(case_dir, rows, cfg, summary):
    out = case_dir / "results"
    out.mkdir(exist_ok=True)
    save_json(out / "summary.json", summary)
    save_json(out / "config.json", cfg)
    write_csv(out / "metrics.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    for ax, key, title in zip(axes.flat, ["train_loss", "val_accuracy", "val_loss", "final_survival"],
                              ["Training cross-entropy", "Validation accuracy (%)",
                               "Validation cross-entropy", "Final-block survival probability"]):
        ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], color="#146c7c", lw=1.2)
        ax.axvline(300, ls="--", color="#a54a20")
        if key.endswith("loss"):
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=.2)
        ax.set_title(title, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.savefig(out / "history.png", dpi=150)
    plt.close(fig)
    block = [f"## Completed results for training seed {cfg['seed']}", "",
             "| Selection | Epoch | Validation loss | Validation accuracy | Test accuracy | Test error |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in [("accuracy", "Highest validation accuracy"), ("loss", "Lowest validation loss"),
                       ("last", "Final epoch")]:
        ck = summary["checkpoints"][key]
        val, test = ck["validation"], ck.get("test")
        values = f"{test['accuracy']:.2f}% | {test['error']:.2f}%" if test else "— | —"
        block.append(f"| {label} | {ck['epoch']} | {val['loss']:.6f} | {val['accuracy']:.2f}% | {values} |")
    block.extend(["", f"The full trajectory used {summary['optimizer_steps']:,} updates and "
                  f"{summary['block_executions']:,} student branch executions. This run trained "
                  f"{summary['trained_here']} epochs locally in {summary['local_training_seconds']/60:.1f} "
                  f"minutes ({summary['local_epoch_seconds']/60:.1f} including validation).", "",
                  "![Training and validation history](results/history.png)", "",
                  "The dashed line marks the shared checkpoint. Loss axes are logarithmic.", "",
                  "See the [metrics](results/metrics.csv), [configuration](results/config.json) "
                  "and [verified scores](results/summary.json)."])
    path = case_dir / "README.md"
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    before, rest = path.read_text().split(start, 1)
    _, after = rest.split(end, 1)
    atomic_write(path, lambda tmp: tmp.write_text(before + start + "\n" + "\n".join(block) + "\n" + end + after))
