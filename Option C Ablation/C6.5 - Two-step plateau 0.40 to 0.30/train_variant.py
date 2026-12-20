"""Run the 0.40 / 0.30 pass of C6.5 independently of the original follow-up queue."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import time

from filelock import FileLock
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import followup as study
from experiment import (atomic_write, build_model, evaluate, on_device, restore_rng, rng_state,
                        save_json, save_selected, sha, synchronize, timestamp, train_epoch, write_csv)
from overnight import awake, preflight
from publish import finalize

CASE = "C6.5"
FIRST, SECOND = .40, .30


def schedule(case, epoch, *, smoke=False):
    if case != CASE:
        raise ValueError(case)
    fork, _, end = study.milestones(smoke)
    if not 1 <= epoch <= end:
        raise ValueError(epoch)
    if epoch <= fork:
        return study.protocol.schedule("C0", epoch)
    lr = study.schedule(CASE, epoch, smoke=smoke)[1]
    return (FIRST if epoch < study.second_step(smoke) else SECOND), lr


def config(device, smoke, parent, digest):
    cfg = study.config(CASE, device, smoke, parent, digest)
    cfg["experiment"] = HERE.name
    cfg["config"]["survival_end"] = SECOND
    cfg["config"]["survival_time_schedule"]["steps"] = [
        dict(epoch=cfg["plateau_epoch"], value=FIRST),
        dict(epoch=cfg["second_plateau_epoch"], value=SECOND)]
    cfg["source_sha256"][str(Path(__file__).resolve().relative_to(study.ROOT))] = sha(Path(__file__))
    return cfg


def model_at(ck, device):
    cfg = ck["run_config"]
    if cfg["case"] == "C0":
        return study.run.model_at(ck, device)
    epoch = ck["epoch"]
    q, _ = schedule(cfg["case"], epoch, smoke=cfg["smoke"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if cfg["experiment"] != HERE.name or ck["survival_state"] != dict(
            epoch=epoch, final_survival=q, probabilities=list(model.survival_probabilities)):
        raise ValueError("Mismatched C6.5 pass or survival probabilities")
    model.load_state_dict(ck["model"])
    return model.eval()


def preserve_boundary(last, epoch):
    path = last.with_name(f"epoch-{epoch}.pt")
    if not path.exists():
        atomic_write(path, lambda tmp: shutil.copyfile(last, tmp))
    digest = sha(path)
    if digest != sha(last):
        raise ValueError(f"Refusing to replace an existing epoch-{epoch} checkpoint")
    save_json(path.with_suffix(".json"), dict(epoch=epoch, sha256=digest))


def fit(work, device, smoke, log):
    seed, expected = preflight(smoke)
    fork, handoff, end = study.milestones(smoke)
    boundaries = {handoff, study.second_step(smoke) - 1}
    parent, digest = study.read_fork(study.folder("C0", smoke), device, smoke)
    cfg = config(device, smoke, parent, digest)
    if digest != expected or seed != cfg["seed"] or HERE == study.CASES[CASE]:
        raise ValueError("Incorrect C0 parent or output location")
    last = work / "last.pt"
    state = study.run.load(last) if last.exists() else parent
    epoch = state["epoch"]
    rows, selected = state["metrics"], state["selected"]
    if (state is not parent and state["run_config"] != cfg) or not fork <= epoch <= end:
        raise ValueError("Resume checkpoint does not match this pass")
    if (len(rows) != epoch or rows[:fork] != parent["metrics"] or not state["optimizer"]["state"]
            or state["rng"]["cuda"] is None or len(state["rng"]["loaders"]) != 3):
        raise ValueError("Incomplete training state")
    for i, row in enumerate(rows, 1):
        if (row["epoch"] != i or (row["final_survival"], row["lr"]) != schedule(CASE, i, smoke=smoke)
                or row["step"] != i * (cfg["limit"] or 352)):
            raise ValueError(f"Inconsistent history at epoch {i}")
    if epoch in boundaries:
        preserve_boundary(last, epoch)
    loaders = study.screen.inputs(seed, device)
    model = model_at(state, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4,
                                nesterov=True, foreach=True)
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"], loaders, device)
    del state, parent
    save_json(work / "config.json", cfg)
    save_selected(work, selected)
    write_csv(work / "metrics.csv", rows)
    log(f"Restored Seed {seed} through epoch {epoch} on {cfg['gpu']}. Training to {end}", epoch)
    for t in range(epoch + 1, end + 1):
        q, lr = schedule(CASE, t, smoke=smoke)
        model.set_survival(q, "linear")
        optimizer.param_groups[0]["lr"] = lr
        synchronize(device)
        start = time.perf_counter()
        row = train_epoch(model, loaders[0], optimizer, device, cfg["limit"])
        synchronize(device)
        elapsed = time.perf_counter() - start
        val = evaluate(model, loaders[1], device, cfg["limit"])
        row.update(objective=row["train_loss"], epoch=t, step=rows[-1]["step"] + row["optimizer_steps"],
                   final_survival=q, lr=lr, expected_active_blocks=sum(model.survival_probabilities),
                   training_seconds=elapsed, epoch_seconds=time.perf_counter()-start,
                   **{"val_" + key: value for key, value in val.items()})
        rows.append(row)
        ck = dict(run_config=cfg, epoch=t, model=model.state_dict(),
                  survival_state=dict(epoch=t, final_survival=q, probabilities=list(model.survival_probabilities)))
        changed = [role for role, key in (("accuracy", "val_error"), ("loss", "val_loss"))
                   if min(rows, key=lambda r: r[key]) is row]
        if changed:
            snapshot = dict(ck, model={k: v.detach().to("cpu", copy=True) for k, v in ck["model"].items()})
            selected.update(dict.fromkeys(changed, snapshot))
        checkpoint = dict(ck, optimizer=optimizer.state_dict(), metrics=rows, selected=selected,
                          rng=rng_state(loaders, device))
        atomic_write(last, lambda tmp: torch.save(checkpoint, tmp))
        if t in boundaries:
            preserve_boundary(last, t)
        save_selected(work, {role: selected[role] for role in changed})
        write_csv(work / "metrics.csv", rows)
        log(f"Epoch {t}/{end}  q={q:.5f}  lr={lr:.6f}  train CE={row['train_loss']:.5f}  "
            f"val CE={val['loss']:.5f}  val accuracy={val['accuracy']:.2f}%  {row['epoch_seconds']:.1f}s", t)
    log("Verifying saved checkpoints", end)
    finalize(work, cfg, device, loaders, model_at, study.read_fork, report_dir=HERE,
             epoch_schedule=partial(schedule, smoke=smoke))


def main(smoke):
    work = HERE / "runs" / ("screen-smoke-5" if smoke else "seed-7")
    work.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    status = work / "status.json"
    with FileLock(study.HERE / "logs/overnight.lock", timeout=0), FileLock(work / ".lock", timeout=0):
        if status.exists() and json.loads(status.read_text())["status"] == "complete":
            print("This pass is already complete.")
            return
        info = dict(case=CASE, experiment=HERE.name, pid=os.getpid(), started=timestamp(), status="training")
        def log(message, epoch=None):
            if epoch is not None:
                info["completed_epoch"] = epoch
            info.update(updated=timestamp(), latest=message)
            save_json(status, info)
            print(info["updated"], CASE, message, flush=True)
        try:
            with awake(not smoke):
                fit(work, torch.device("cuda"), smoke, log)
                if not smoke:
                    import subprocess
                    subprocess.run([sys.executable, "-B", str(HERE / "report.py")], cwd=HERE, check=True)
            info["status"] = "complete"
            log("Complete")
        except BaseException as exc:
            info["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            log(repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
