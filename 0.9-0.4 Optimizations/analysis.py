"""Verify saved checkpoints and compare with the two retained Option C models."""
import json
import math

import torch

from experiment import (HERE, BASE, EXPERIMENT_C, RUN, STOP, CONFIG, data, decisions, evaluate,
                        on_device, save_json, sha, survival_at_epoch, timestamp, write_csv)
from stochastic_depth.model import build_checkpoint_model


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def baseline(device):
    _, validation, _ = data(device, augment=False)
    source = BASE / "runs" / EXPERIMENT_C / "seed-1"
    original = json.loads((BASE / "provenance.json").read_text())
    records = {}
    for name in ("best", "last"):
        path = source / f"{name}.pt"
        checksum = sha(path)
        if checksum != original["source_files_sha256"][path.name]:
            raise ValueError(f"Original checkpoint checksum mismatch for {name}")
        checkpoint = load(path)
        model = on_device(build_checkpoint_model(checkpoint), device)
        val = evaluate(model, validation, device)
        epoch = checkpoint["epoch"]
        records[name] = dict(epoch=epoch, q=model.blocks[-1].probability, validation=val,
                             source_sha256=checksum)
        print(f"Original C epoch {epoch}, validation CE {val['loss']:.6f}, accuracy {val['accuracy']:.2f}%")
    save_json(HERE / "baseline.json", records)
    return records


def verify_history(state):
    cfg, rows = state["run_config"], state["metrics"]
    smoke = cfg["smoke"]
    if cfg["config"] != CONFIG or cfg["early_stopping"] != STOP:
        raise ValueError("Unexpected optimization protocol")
    for i, row in enumerate(rows, 1):
        q = survival_at_epoch(CONFIG, i)
        counts = json.loads(row["block_execution_counts"])
        _, wait, stopped = decisions(rows[:i], STOP)
        steps = 4 if smoke else 352
        if (row["epoch"] != i or row["final_survival"] != q or row["step"] != steps * i
                or row["train_examples"] != (512 if smoke else 45000)
                or row["val_examples"] != (512 if smoke else 5000)
                or len(counts) != 54 or sum(counts) != row["block_executions"]
                or any(not 0 <= x <= steps for x in counts) or row["optimizer_steps"] != steps
                or not math.isclose(row["expected_active_blocks"], 54 - 27.5 * (1 - q))
                or wait != row["epochs_without_improvement"] or (stopped and i < len(rows))):
            raise ValueError(f"Invalid training record at epoch {i}")
    best, _, stopped = decisions(rows, STOP)
    if state["epoch"] != len(rows) or not (stopped or len(rows) == cfg["epochs"]):
        raise ValueError("Training has not reached its stopping condition.")
    return best, stopped


def finalize(folder, device):
    state = load(folder / "last.pt")
    best, stopped = verify_history(state)
    cfg, rows = state["run_config"], state["metrics"]
    smoke = cfg["smoke"]
    if smoke != (folder != RUN):
        raise ValueError("Smoke/full run directory mismatch")
    clean_train, val, test = data(device, augment=False)
    scores = {}
    for role, row in [*best.items(), ("last", rows[-1])]:
        path = folder / ("last.pt" if role == "last" else f"best_{role}.pt")
        ck = load(path)
        if ck["epoch"] != row["epoch"] or ck["run_config"] != cfg:
            raise ValueError(f"Inconsistent {role} checkpoint")
        model = on_device(build_checkpoint_model(ck), device)
        checked = evaluate(model, val, device, cfg["limit"])
        if checked["error"] != row["val_error"] or not math.isclose(
                checked["loss"], row["val_loss"], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"Reloaded validation scores differ for {role}")
        scores[role] = dict(epoch=row["epoch"], q=row["final_survival"], validation=checked,
                            checkpoint_sha256=sha(path))
        if not smoke:
            scores[role]["clean_train"] = evaluate(model, clean_train, device)
            if role == "loss":
                scores[role]["test"] = evaluate(model, test, device)
        print(f"Verified {role} at epoch {row['epoch']} (validation CE {checked['loss']:.6f})")
    summary = dict(smoke=smoke, completed_epochs=len(rows), early_stopped=stopped,
                   selection="loss", checkpoints=scores, training_seconds=sum(r["training_seconds"] for r in rows),
                   train_validation_seconds=sum(r["epoch_seconds"] for r in rows),
                   total_block_executions=sum(r["block_executions"] for r in rows),
                   optimizer_steps=rows[-1]["step"], verified_at=timestamp())
    save_json(folder / "summary.json", summary)
    if not smoke:
        from report import publish
        publish(rows, cfg, summary)
