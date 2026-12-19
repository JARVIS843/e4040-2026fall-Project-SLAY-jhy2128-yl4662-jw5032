"""Option C with linear survival 0.90 to 0.40 and validation-loss early stopping."""
import csv
from datetime import datetime
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from stochastic_depth.data import build_loaders
from stochastic_depth.experiments import EXPERIMENTS, EXPERIMENT_C, learning_rate, survival_at_epoch
from stochastic_depth.model import build_model
from stochastic_depth.train import atomic_write, save_json, restore_rng, rng_state, synchronize, transfer

CONFIG = dict(EXPERIMENTS[EXPERIMENT_C], survival_end=0.40,
              survival_time_schedule=dict(kind="linear", start=0.90, end=0.40, epochs=500))
STOP = dict(monitor="val_loss", after_epoch=375, patience=40, min_delta=0.0)
RUN = HERE / "runs" / "seed-1"
BASE = ROOT / "0.9-0.3 depth"
SELECTORS = {"loss": "val_loss", "accuracy": "val_error"}


def timestamp():
    return datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    def write(tmp):
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic_write(path, write)


def settings(device, smoke):
    sources = [HERE / "run.py", HERE / "experiment.py", *(ROOT / "stochastic_depth" / f"{name}.py"
               for name in ("model", "train", "data", "experiments"))]
    return dict(experiment="cifar10-d110-linear-p090-to-p040-early-stop", config=CONFIG,
                early_stopping=STOP, protocol="paper", seed=1, split_seed=1, batch_size=128,
                eval_batch_size=128, micro_batch_size=128, workers=0, cpu_threads=4,
                epochs=2 if smoke else 500, smoke=smoke, limit=4 if smoke else None,
                data_dir="data/cifar10", device=str(device), gpu=torch.cuda.get_device_name(device)
                if device.type == "cuda" else None, torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, python=sys.version.split()[0],
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources})


def data(device, augment=True):
    return build_loaders("cifar10", ROOT / "data/cifar10", batch_size=128, eval_batch_size=128,
                         seed=1, split_seed=1, workers=0, augmentation=augment,
                         download=False, pin_memory=device.type == "cuda")


def on_device(model, device):
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


@torch.inference_mode()
def evaluate(model, loader, device, limit=None):
    """One vote per image, including the short last batch. ECE uses 15 equal-width bins."""
    model.eval()
    predictions, labels = [], []
    for x, y in islice(loader, limit):
        predictions.append(model(transfer(x, device, images=True)))
        labels.append(y)
    scores = torch.cat(predictions).cpu().double()
    targets = torch.cat(labels)
    confidence, predicted = scores.softmax(1).max(1)
    correct = predicted.eq(targets)
    bins = (confidence * 15).long().clamp(max=14)
    ece = torch.zeros(15, dtype=torch.float64).scatter_add_(0, bins, confidence - correct.double())
    incorrect = int((~correct).sum())
    loss = F.cross_entropy(scores, targets).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    return dict(loss=loss, error=100 * incorrect / len(targets),
                accuracy=100 * (len(targets) - incorrect) / len(targets),
                ece_pct=100 * ece.abs().sum().item() / len(targets), examples=len(targets))


def decisions(rows, rule):
    """First minimum wins. Reconstruct patience from history on every resume."""
    best = {key: min(rows, key=lambda row: row[field]) for key, field in SELECTORS.items()}
    wait = max(0, rows[-1]["epoch"] - max(rule["after_epoch"], best["loss"]["epoch"]))
    return best, wait, wait >= rule["patience"]


def train_epoch(model, loader, optimizer, device, limit):
    model.train()
    counts = [0] * len(model.blocks)
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    seen = steps = 0
    for x, y in islice(loader, limit):
        optimizer.zero_grad(set_to_none=True)
        mask = model.sample_mask()
        for i, active in enumerate(mask):
            counts[i] += int(active)
        y = transfer(y, device)
        logits = model(transfer(x, device, images=True), mask=mask)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        totals[0] += loss.detach() * len(y)
        totals[1] += logits.detach().argmax(1).eq(y).sum()
        grad = model.blocks[0].residual[0].weight.grad
        if grad is not None:
            totals[2] += grad.detach().abs().mean()
        optimizer.step()
        steps += 1
        seen += len(y)
    loss_sum, correct, gradient = totals.tolist()
    if not math.isfinite(loss_sum):
        raise ValueError("Nonfinite training loss")
    return dict(train_loss=loss_sum / seen, train_accuracy=100 * correct / seen,
                train_examples=seen, gradient_mean=gradient / steps, optimizer_steps=steps,
                active_blocks=sum(counts) / steps, block_executions=sum(counts),
                block_execution_counts=json.dumps(counts))


def save_selected(folder, selected):
    for label, checkpoint in selected.items():
        atomic_write(folder / f"best_{label}.pt", lambda tmp: torch.save(checkpoint, tmp))


def fit(folder, cfg, device, loaders, resume, progress=print):
    config = cfg["config"]
    model = on_device(build_model(config["dataset"], config["depth"], survival_at_epoch(config, 1),
                                  config["schedule"]), device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["base_lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"], nesterov=True, foreach=True)
    last = folder / "last.pt"
    rows, selected = [], {}
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["run_config"] != cfg:
            raise ValueError("Resume settings or training sources differ from the checkpoint.")
        rows, selected = state["metrics"], state["selected"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        model.set_survival(survival_at_epoch(config, state["epoch"]), config["schedule"])
        if state["epoch"] != len(rows) or list(model.survival_probabilities) != state["survival_state"]["probabilities"]:
            raise ValueError("Checkpoint epoch or survival metadata mismatch")
        restore_rng(state["rng"], loaders, device)
        save_selected(folder, selected)
        write_csv(folder / "metrics.csv", rows)
        del state
    elif last.exists():
        raise FileExistsError(f"{last} exists. Use --resume.")
    save_json(folder / "config.json", cfg)
    for epoch in range(len(rows) + 1, cfg["epochs"] + 1):
        if rows and decisions(rows, cfg["early_stopping"])[2]:
            break
        q = survival_at_epoch(config, epoch)
        model.set_survival(q, config["schedule"])
        lr = learning_rate(config, epoch, cfg["protocol"])
        optimizer.param_groups[0]["lr"] = lr
        synchronize(device)
        start = time.perf_counter()
        row = train_epoch(model, loaders[0], optimizer, device, cfg["limit"])
        synchronize(device)
        training = time.perf_counter() - start
        val = evaluate(model, loaders[1], device, cfg["limit"])
        row = dict(epoch=epoch, step=(rows[-1]["step"] if rows else 0) + row["optimizer_steps"],
                   lr=lr, final_survival=q, expected_active_blocks=sum(model.survival_probabilities),
                   **row, **{"val_" + key: value for key, value in val.items()},
                   training_seconds=training, epoch_seconds=time.perf_counter() - start)
        rows.append(row)
        best, wait, stopped = decisions(rows, cfg["early_stopping"])
        row["epochs_without_improvement"] = wait
        checkpoint = dict(run_config=cfg, epoch=epoch, model=model.state_dict(),
                          survival_state=dict(epoch=epoch, final_survival=q,
                                              probabilities=list(model.survival_probabilities)))
        changed = [k for k in best if best[k]["epoch"] == epoch]
        if changed:
            snapshot = dict(checkpoint, model={k: v.detach().to("cpu", copy=True)
                                               for k, v in model.state_dict().items()})
            selected.update(dict.fromkeys(changed, snapshot))
        state = dict(checkpoint, optimizer=optimizer.state_dict(), metrics=rows, selected=selected,
                     rng=rng_state(loaders, device), epochs_without_improvement=wait)
        atomic_write(last, lambda tmp: torch.save(state, tmp))
        write_csv(folder / "metrics.csv", rows)
        save_selected(folder, {k: selected[k] for k in changed})
        progress(f"Epoch {epoch}/{cfg['epochs']}  q={q:.5f}  train CE={row['train_loss']:.5f}  "
                 f"val CE={val['loss']:.5f}  val accuracy={val['accuracy']:.2f}%  "
                 f"wait={wait}/{cfg['early_stopping']['patience']}  {row['epoch_seconds']:.1f}s")
        if stopped:
            break
    return rows
