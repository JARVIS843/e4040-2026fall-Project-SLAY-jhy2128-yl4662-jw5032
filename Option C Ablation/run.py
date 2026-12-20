"""Run one CIFAR-10 ablation. C0 owns the shared checkpoint, C1–C5 only read it."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
from itertools import islice
import time

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from protocol import CASES, HERE, schedule, settings
from experiment import (atomic_write, build_model, data, evaluate, on_device, restore_rng,
                        rng_state, save_json, save_selected, sha, synchronize, timestamp,
                        train_epoch, transfer, write_csv)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def model_at(ck, device):
    case = ck["run_config"]["case"]
    q, _ = schedule(case, ck["epoch"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if ck["survival_state"] != dict(epoch=ck["epoch"], final_survival=q,
                                    probabilities=list(model.survival_probabilities)):
        raise ValueError("Wrong checkpoint survival probabilities")
    model.load_state_dict(ck["model"])
    return model.eval()


def check_fork(state, cfg):
    epoch = cfg["fork_epoch"]
    steps = cfg["limit"] or 352
    if (state["run_config"] != cfg or state["epoch"] != epoch or len(state["metrics"]) != epoch
            or state["metrics"][-1]["step"] != steps * epoch or not state["optimizer"]["state"]
            or len(state["rng"]["loaders"]) != 3 or state["rng"]["cuda"] is None):
        raise ValueError("Invalid shared training state")
    for role, key in (("accuracy", "val_error"), ("loss", "val_loss")):
        best = min(state["metrics"], key=lambda r: r[key])
        if state["selected"][role]["epoch"] != best["epoch"]:
            raise ValueError(f"Incorrect shared {role} checkpoint")


def freeze(folder, cfg):
    # Called before any later epoch, including on recovery from an interrupted save.
    target = folder / "shared.pt"
    if not target.exists():
        atomic_write(target, lambda tmp: shutil.copyfile(folder / "last.pt", tmp))
    digest = sha(target)
    if digest != sha(folder / "last.pt"):
        raise ValueError("Refusing to replace a different shared checkpoint")
    state = load(target)
    check_fork(state, cfg)
    save_json(folder / "shared.json", dict(epoch=state["epoch"], sha256=digest,
              selected={k: v["epoch"] for k, v in state["selected"].items()}))


def read_fork(folder, device, smoke):
    path = folder / "shared.pt"
    manifest = json.loads((folder / "shared.json").read_text())
    if sha(path) != manifest["sha256"]:
        raise ValueError("Shared checkpoint checksum mismatch")
    state = load(path)
    check_fork(state, settings("C0", device, smoke))
    return state, manifest["sha256"]


# Match experiment.train_epoch, with an extra frozen teacher forward on the same crop.
def distilled_epoch(model, loader, optimizer, device, limit, teacher, params):
    model.train()
    counts = [0] * len(model.blocks)
    totals = torch.zeros(4, device=device)
    seen = steps = 0
    temp, weight = params["temperature"], params["weight"]
    for x, y in islice(loader, limit):
        optimizer.zero_grad(set_to_none=True)
        mask = model.sample_mask()
        for i, active in enumerate(mask):
            counts[i] += int(active)
        x, y = transfer(x, device, images=True), transfer(y, device)
        logits = model(x, mask=mask)
        with torch.no_grad():
            target = (teacher(x) / temp).softmax(1)
        ce = F.cross_entropy(logits, y)
        kl = F.kl_div((logits / temp).log_softmax(1), target, reduction="batchmean")
        loss = (1 - weight) * ce + weight * temp**2 * kl
        loss.backward()
        totals[0] += ce.detach() * len(y)
        totals[1] += logits.detach().argmax(1).eq(y).sum()
        grad = model.blocks[0].residual[0].weight.grad
        if grad is not None:
            totals[2] += grad.detach().abs().mean()
        totals[3] += loss.detach() * len(y)
        optimizer.step()
        seen += len(y)
        steps += 1
    ce, correct, grad, objective = totals.tolist()
    return dict(train_loss=ce / seen, train_accuracy=100 * correct / seen, train_examples=seen,
                gradient_mean=grad / steps, optimizer_steps=steps, active_blocks=sum(counts) / steps,
                block_executions=sum(counts), block_execution_counts=json.dumps(counts),
                objective=objective / seen)


def fit(folder, cfg, device, loaders, resume, log):
    case, fork = cfg["case"], cfg["fork_epoch"]
    parent = CASES["C0"] / "runs" / folder.name
    last = folder / "last.pt"
    model = on_device(build_model("cifar10", 110, .9, "linear"), device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4,
                                nesterov=True, foreach=True)
    teacher = None
    rows, selected = [], {}
    state = None
    if case != "C0":
        state, cfg["parent_sha256"] = read_fork(parent, device, cfg["smoke"])
        if cfg["teacher"]:
            source = state["selected"]["accuracy"]
            teacher = model_at(source, device).requires_grad_(False)
            cfg["teacher"]["epoch"] = source["epoch"]
    if resume:
        state = load(last)
        if state["run_config"] != cfg:
            raise ValueError("Configuration or training source mismatch")
    if state is not None:
        rows, selected = state["metrics"], state["selected"]
        if len(rows) != state["epoch"]:
            raise ValueError("Inconsistent saved history")
        if case == "C0" and len(rows) == fork:
            freeze(folder, cfg)
        if case == "C0" and len(rows) > fork:
            read_fork(parent, device, cfg["smoke"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], loaders, device)
        save_selected(folder, selected)
        write_csv(folder / "metrics.csv", rows)
        del state
    save_json(folder / "config.json", cfg)
    for epoch in range(len(rows) + 1, cfg["epochs"] + 1):
        q, lr = schedule(case, epoch)
        model.set_survival(q, "linear")
        optimizer.param_groups[0]["lr"] = lr
        synchronize(device)
        start = time.perf_counter()
        args = (model, loaders[0], optimizer, device, cfg["limit"])
        if teacher is None:
            row = train_epoch(*args)
            row["objective"] = row["train_loss"]
        else:
            row = distilled_epoch(*args, teacher, cfg["teacher"])
        synchronize(device)
        training = time.perf_counter() - start
        val = evaluate(model, loaders[1], device, cfg["limit"])
        if not math.isfinite(row["objective"]):
            raise ValueError("Nonfinite training objective")
        row.update(epoch=epoch, step=(rows[-1]["step"] if rows else 0) + row["optimizer_steps"],
                   final_survival=q, lr=lr, expected_active_blocks=sum(model.survival_probabilities),
                   training_seconds=training, epoch_seconds=time.perf_counter() - start,
                   **{"val_" + k: v for k, v in val.items()})
        rows.append(row)
        ck = dict(run_config=cfg, epoch=epoch, model=model.state_dict(),
                  survival_state=dict(epoch=epoch, final_survival=q,
                                      probabilities=list(model.survival_probabilities)))
        changed = [role for role, key in (("accuracy", "val_error"), ("loss", "val_loss"))
                   if min(rows, key=lambda r: r[key]) is row]
        if changed:
            snapshot = dict(ck, model={k: v.detach().to("cpu", copy=True) for k, v in ck["model"].items()})
            selected.update(dict.fromkeys(changed, snapshot))
        state = dict(ck, optimizer=optimizer.state_dict(), metrics=rows, selected=selected,
                     rng=rng_state(loaders, device))
        atomic_write(last, lambda tmp: torch.save(state, tmp))
        if epoch == fork:
            freeze(folder, cfg)
            log(f"Verified shared checkpoint at epoch {epoch}", epoch)
        save_selected(folder, {k: selected[k] for k in changed})
        write_csv(folder / "metrics.csv", rows)
        log(f"Epoch {epoch}/{cfg['epochs']}  q={q:.5f}  lr={lr:.6f}  train CE={row['train_loss']:.5f}"
            f"  val CE={val['loss']:.5f}  val accuracy={val['accuracy']:.2f}%  {row['epoch_seconds']:.1f}s", epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    cfg = settings(args.case, device, args.smoke)
    folder = CASES[args.case] / "runs" / ("smoke" if args.smoke else "seed-1")
    folder.mkdir(exist_ok=True, parents=True)
    status = folder / "status.json"
    with FileLock(folder / ".lock", timeout=0):
        if args.resume != (folder / "last.pt").exists():
            parser.error("Use --resume only for an existing run. Existing checkpoints are protected.")
        info = dict(pid=os.getpid(), started_at=timestamp(), status="training", case=args.case, smoke=args.smoke)
        def log(message, epoch=None):
            if epoch is not None:
                info["completed_epochs"] = epoch
            info.update(updated=timestamp(), latest=message)
            print(info["updated"], message, flush=True)
            save_json(status, info)
        try:
            random.seed(1)
            np.random.seed(1)
            torch.manual_seed(1)
            torch.cuda.manual_seed_all(1)
            log(f"Starting {cfg['experiment']} on {cfg['gpu']}, resume={args.resume}, smoke={args.smoke}")
            loaders = data(device)
            if [len(x.dataset) for x in loaders] != [45000, 5000, 10000]:
                raise RuntimeError("Unexpected data split")
            fit(folder, cfg, device, loaders, args.resume, log)
            info.update(status="verifying", completed_epochs=cfg["epochs"])
            log("Verifying saved checkpoints")
            from publish import finalize
            finalize(folder, cfg, device, loaders, model_at, read_fork)
            info.update(status="complete", completed_at=timestamp())
            log("Checkpoint verification and reporting complete")
        except BaseException as exc:
            info.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        updated=timestamp(), error=repr(exc))
            save_json(status, info)
            raise


if __name__ == "__main__":
    main()
