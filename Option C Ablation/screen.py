"""Resumable C0 validation screen. The five follow-ups require an explicit --case."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import random
import os
import shutil
from statistics import mean, pstdev

import numpy as np
import torch
from filelock import FileLock

import run
from protocol import CASES, ROOT, HERE, settings
from experiment import atomic_write, build_loaders, save_json, sha, timestamp, write_csv
from publish import finalize

SEEDS = tuple(range(2, 12))
CONTROL = CASES["C0"]
REPORT = CONTROL / "seed-screen"
REFERENCE = ROOT / "0.9-0.4 Optimizations/results/full-500/metrics.csv"


def config(case, device, smoke, *, seed):
    cfg = settings(case, device, smoke)
    cfg.update(seed=seed, split_seed=1, epochs=4 if smoke else 500,
               fork_epoch=3 if smoke else 300)
    cfg["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    return cfg


def inputs(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    loaders = build_loaders("cifar10", ROOT / "data/cifar10", batch_size=128, eval_batch_size=128,
                            seed=seed, split_seed=1, workers=0, augmentation=True,
                            download=False, pin_memory=device.type == "cuda")
    if [len(loader.dataset) for loader in loaders] != [45000, 5000, 10000]:
        raise ValueError("Unexpected data split")
    return loaders


def scores(rows, end):
    window = rows[max(0, end - 10):end]
    if len(rows) < end or [int(r["epoch"]) for r in window] != list(range(max(1, end-9), end+1)):
        raise ValueError("Incomplete scoring window")
    acc = [float(r["val_accuracy"]) for r in window]
    return dict(accuracy=round(mean(acc), 8), loss=mean(float(r["val_loss"]) for r in window),
                accuracy_sd=pstdev(acc), train_loss=mean(float(r["train_loss"]) for r in window))


def ranking(records):
    return sorted(records, key=lambda s: (-records[s]["accuracy"], records[s]["loss"], s))


def folder(case, seed, smoke):
    return CASES[case] / "runs" / (f"screen-smoke-{seed}" if smoke else f"seed-{seed}")


class StageComplete(Exception):
    """The existing trainer calls its progress hook after saving the complete epoch."""


def verify(path, cfg, target):
    state = run.load(path)
    rows = state["metrics"]
    if (state["run_config"] != cfg or state["epoch"] != target or len(rows) != target
            or rows[-1]["step"] != (cfg["limit"] or 352) * target
            or not state["optimizer"]["state"] or len(state["rng"]["loaders"]) != 3
            or state["rng"]["cuda"] is None or set(state["selected"]) != {"loss", "accuracy"}):
        raise ValueError(f"Invalid saved stage {path}")
    return rows


def train(case, seed, target, device, smoke, log):
    # Bind the existing runner's configuration lookup for its shared-state check.
    # Only this CLI process uses the selected seed. The seed-1 launcher is unchanged.
    run.settings = partial(config, seed=seed)
    cfg = run.settings(case, device, smoke)
    work = folder(case, seed, smoke)
    work.mkdir(parents=True, exist_ok=True)
    last = work / "last.pt"
    stage = work / f"epoch-{target}.pt"
    with FileLock(work / ".lock", timeout=0):
        if target < cfg["epochs"] and stage.exists():
            return verify(stage, cfg, target)
        resume = last.exists()
        completed = run.load(last)["epoch"] if resume else 0
        if completed > target:
            raise ValueError(f"Missing earlier checkpoint {stage}")
        loaders = inputs(seed, device)
        def progress(message, epoch=None):
            log(message, seed, target, epoch)
            if epoch == target and target < cfg["epochs"]:
                raise StageComplete
        progress(f"Training through epoch {target}, resume={resume}", completed)
        try:
            # A stop can fall between the atomic last.pt write and the stage copy.
            if completed < target or target == cfg["epochs"]:
                run.fit(work, cfg, device, loaders, resume, progress)
        except StageComplete:
            pass
        rows = verify(last, cfg, target)
        if target < cfg["epochs"]:
            atomic_write(stage, lambda tmp: shutil.copyfile(last, tmp))
            if sha(stage) != sha(last):
                raise ValueError("Stage checkpoint copy mismatch")
        else:
            progress("Verifying the full trajectory and selected checkpoints", target)
            finalize(work, cfg, device, loaders, run.model_at, run.read_fork,
                     report_dir=REPORT if case == "C0" else CASES[case])
        return rows


def record_stage(out, target, records, promote, smoke):
    order = ranking(records)
    result = dict(epoch=target, ranked=order, promoted=order[:promote], scores=records)
    if not smoke:
        for name, csv_path in (("reference", REFERENCE), ("paused", CONTROL / "runs/seed-1/metrics.csv")):
            with csv_path.open(newline="") as f:
                result[name] = scores(list(csv.DictReader(f)), target)
        write_csv(out / f"ranking-{target}.csv", [
            dict(rank=i, seed=s, **records[s], promoted=i <= promote,
                 accuracy_vs_reference_pp=round(records[s]["accuracy"]-result["reference"]["accuracy"], 8))
            for i, s in enumerate(order, 1)])
    path = out / f"stage-{target}.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(result)):
        raise ValueError("Stored promotion decision has changed")
    save_json(path, result)
    print(f"Epoch {target} ranking {order}, promoted {order[:promote]}", flush=True)
    return order[:promote]


def screen(out, device, smoke, log):
    first, second, end = (1, 2, 4) if smoke else (30, 100, 500)
    seeds = SEEDS
    for target, keep in [(first, 3), (second, 1)]:
        records = {}
        for seed in seeds:
            rows = train("C0", seed, target, device, smoke, log)
            records[seed] = scores(rows, target)
            save_json(out / f"progress-{target}.json", records)
            if not smoke:
                write_csv(out / f"seed-{seed}.csv", rows)
        seeds = record_stage(out, target, records, keep, smoke)
    winner = seeds[0]
    work = folder("C0", winner, smoke)
    save_json(out / "winner.json", dict(seed=winner, split_seed=1,
              fork=str((work / "shared.pt").relative_to(ROOT))))
    rows = train("C0", winner, end, device, smoke, log)
    if not smoke:
        write_csv(out / f"seed-{winner}.csv", rows)
    totals = dict(epochs=0, training_seconds=0., epoch_seconds=0., block_executions=0)
    for seed in SEEDS:
        history = run.load(folder("C0", seed, smoke) / "last.pt")["metrics"]
        totals["epochs"] += len(history)
        for key in ("training_seconds", "epoch_seconds", "block_executions"):
            totals[key] += sum(r[key] for r in history)
    if totals["epochs"] != len(SEEDS) * first + 3 * (second - first) + (end - second):
        raise ValueError(f"Unexpected screening budget {totals}")
    save_json(out / "total-cost.json", totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case", choices=list(CASES), default="C0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    smoke, case = args.smoke, args.case
    out = CONTROL / "runs/screen-smoke" if smoke else REPORT
    out.mkdir(exist_ok=True, parents=True)
    status_dir = CASES[case] / "runs" / ("screen-smoke" if smoke else "screen")
    status_dir.mkdir(exist_ok=True, parents=True)
    status = status_dir / "status.json"
    with FileLock(status_dir / ".lock", timeout=0):
        if status.exists() and json.loads(status.read_text())["status"] == "complete":
            print(f"{case} already complete")
            return
        info = dict(status="training", case=case, started_at=timestamp(), pid=os.getpid(), smoke=smoke)
        def log(message, seed, target, epoch=None):
            info.update(seed=seed, target=target, completed_epoch=epoch, latest=message, updated=timestamp())
            save_json(status, info)
            print(info["updated"], f"{case} seed {seed}", message, flush=True)
        try:
            if case == "C0":
                screen(out, device, smoke, log)
            else:
                winner = json.loads((out / "winner.json").read_text())["seed"]
                train(case, winner, 4 if smoke else 500, device, smoke, log)
            info.update(status="complete", completed_at=timestamp())
            log("Complete", info["seed"], info["target"], info["target"])
        except BaseException as exc:
            info.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=repr(exc), updated=timestamp())
            save_json(status, info)
            raise


if __name__ == "__main__":
    main()
