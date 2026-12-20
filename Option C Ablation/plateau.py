"""Train C7–C9 using the verified 0.40 → 0.30 C6.5 protocol and Seed 7 prefix."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
import time

from filelock import FileLock
import torch

# Import the ablation runner before protocol adds the historical experiments to sys.path.
import followup as original
from followup import (CONTROL, HERE, ROOT, TEACHERS, ensemble_logits, milestones, protocol,
                      read_fork, run, screen, second_step, teacher_weight)
from experiment import (atomic_write, build_model, evaluate, on_device, restore_rng, rng_state,
                        save_json, save_selected, sha, synchronize, timestamp, train_epoch, write_csv)
from publish import finalize

BASE = HERE / "C6.5 - Two-step plateau 0.40 to 0.30"
sys.path.insert(0, str(BASE))
import train_variant as baseline
sys.path.remove(str(BASE))

NEW = {
    "C7": HERE / "C7 - 0.40 to 0.30 and decaying distillation",
    "C8": HERE / "C8 - 0.40 to 0.30 and earlier learning rate",
    "C9": HERE / "C9 - 0.40 to 0.30 and ensemble teacher",
}
CASES = {**original.CASES, CONTROL: BASE, **NEW}


def folder(case, smoke):
    return CASES[case] / "runs" / ("screen-smoke-5" if smoke else "seed-7")


def handoff_path(smoke):
    return folder(CONTROL, smoke) / f"epoch-{milestones(smoke)[1]}.pt"


def schedule(case, epoch, *, smoke=False):
    if case not in NEW and case != CONTROL:
        return original.schedule(case, epoch, smoke=smoke)
    q, lr = baseline.schedule(CONTROL, epoch, smoke=smoke)
    if case == "C8" and epoch > milestones(smoke)[1]:
        lr = protocol.schedule("C0", 376)[1]
    return q, lr


def config(case, device, smoke, parent, digest):
    if case not in NEW:
        raise ValueError(case)
    # Reuse the original interventions, replacing only their survival schedule and paths.
    cfg = original.config(case, device, smoke, parent, digest)
    base = baseline.config(device, smoke, parent, digest)
    cfg["experiment"] = NEW[case].name
    cfg["config"] = dict(base["config"], drops=cfg["config"]["drops"])
    cfg["source_sha256"].update(base["source_sha256"])
    cfg["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    return cfg


def model_at(ck, device):
    cfg = ck["run_config"]
    case = cfg["case"]
    if case == CONTROL:
        return baseline.model_at(ck, device)
    if case not in NEW:
        return original.model_at(ck, device)
    epoch = ck["epoch"]
    q, _ = schedule(case, epoch, smoke=cfg["smoke"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if cfg["experiment"] != NEW[case].name or ck["survival_state"] != dict(
            epoch=epoch, final_survival=q, probabilities=list(model.survival_probabilities)):
        raise ValueError("Wrong experiment or checkpoint survival probabilities")
    model.load_state_dict(ck["model"])
    return model.eval()


def check_state(state, expected, through, prefix):
    rows = state["metrics"]
    if (state["run_config"] != expected or state["epoch"] != through or len(rows) != through
            or rows[:len(prefix)] != prefix or not state["optimizer"]["state"]
            or state["rng"]["cuda"] is None or len(state["rng"]["loaders"]) != 3):
        raise ValueError("Training state or shared history mismatch")
    for i, row in enumerate(rows, 1):
        if (row["epoch"] != i or row["step"] != i * (expected["limit"] or 352)
                or (row["final_survival"], row["lr"]) != schedule(expected["case"], i, smoke=expected["smoke"])):
            raise ValueError(f"Unexpected training history at epoch {i}")


def verify_baseline(smoke, digest):
    """Pin the finished control and C8 handoff before any branch starts."""
    work = folder(CONTROL, smoke)
    _, change, end = milestones(smoke)
    status, cfg, summary = (json.loads((work / name).read_text())
                            for name in ("status.json", "config.json", "summary.json"))
    if (status["status"] != "complete" or status["completed_epoch"] != end
            or cfg["experiment"] != BASE.name or cfg["case"] != CONTROL or cfg["smoke"] != smoke
            or cfg["parent_sha256"] != digest or summary["shared_sha256"] != digest
            or summary["completed_epochs"] != end or summary["case"] != CONTROL
            or cfg["config"]["survival_time_schedule"]["steps"] != [
                dict(epoch=milestones(smoke)[0] + 1, value=.4), dict(epoch=second_step(smoke), value=.3)]):
        raise ValueError("Expected the completed 0.40 to 0.30 control with the shared C0 prefix")
    for role in ("loss", "accuracy", "last"):
        path = work / ("last.pt" if role == "last" else f"best_{role}.pt")
        if sha(path) != summary["checkpoints"][role]["sha256"]:
            raise ValueError(f"C6.5 {role} digest mismatch")
    path = handoff_path(smoke)
    if json.loads(path.with_suffix(".json").read_text()) != dict(epoch=change, sha256=sha(path)):
        raise ValueError("Invalid C6.5 learning-rate handoff")
    return summary["checkpoints"]["last"]["sha256"]


def start_state(case, device, smoke):
    parent, digest = read_fork(folder("C0", smoke), device, smoke)
    cfg = config(case, device, smoke, parent, digest)
    cfg["baseline_sha256"] = verify_baseline(smoke, digest)
    expected = baseline.config(device, smoke, parent, digest)
    last = run.load(folder(CONTROL, smoke) / "last.pt")
    check_state(last, expected, cfg["epochs"], parent["metrics"])
    if case != "C8":
        # Teachers affect epoch 301, so neither distillation run can reuse epochs 301–350.
        return cfg, parent
    path = handoff_path(smoke)
    cfg["resume_sha256"] = sha(path)
    state = run.load(path)
    check_state(state, expected, cfg["resume_epoch"], last["metrics"][:cfg["resume_epoch"]])
    return cfg, state


def fit(case, device, smoke, log):
    work = folder(case, smoke)
    last = work / "last.pt"
    cfg, source = start_state(case, device, smoke)
    loaders = screen.inputs(cfg["seed"], device)
    teachers = [model_at(source["selected"][role], device).requires_grad_(False)
                for role in TEACHERS.get(case, ())]
    if teachers:
        teacher = partial(ensemble_logits, teachers, temperature=cfg["teacher"]["temperature"])
    state = run.load(last) if last.exists() else source
    if state is not source:
        check_state(state, cfg, state["epoch"], source["metrics"])
    rows, selected = state["metrics"], state["selected"]
    model = model_at(state, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4,
                                nesterov=True, foreach=True)
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"], loaders, device)
    del state, source
    save_json(work / "config.json", cfg)
    save_selected(work, selected)
    write_csv(work / "metrics.csv", rows)
    log(f"Restored through epoch {len(rows)}. Training to {cfg['epochs']} on {cfg['gpu']}", len(rows))
    for epoch in range(len(rows)+1, cfg["epochs"]+1):
        q, lr = schedule(case, epoch, smoke=smoke)
        weight = teacher_weight(case, epoch, smoke=smoke)
        model.set_survival(q, "linear")
        optimizer.param_groups[0]["lr"] = lr
        synchronize(device)
        start = time.perf_counter()
        args = (model, loaders[0], optimizer, device, cfg["limit"])
        if weight:
            row = run.distilled_epoch(*args, teacher, dict(cfg["teacher"], weight=weight))
        else:
            row = train_epoch(*args)
            row["objective"] = row["train_loss"]
        synchronize(device)
        elapsed = time.perf_counter() - start
        val = evaluate(model, loaders[1], device, cfg["limit"])
        if not math.isfinite(row["objective"]):
            raise ValueError("Nonfinite training objective")
        row.update(epoch=epoch, step=rows[-1]["step"] + row["optimizer_steps"], final_survival=q,
                   lr=lr, expected_active_blocks=sum(model.survival_probabilities),
                   training_seconds=elapsed, epoch_seconds=time.perf_counter()-start,
                   **{"val_" + key: value for key, value in val.items()})
        rows.append(row)
        ck = dict(run_config=cfg, epoch=epoch, model=model.state_dict(),
                  survival_state=dict(epoch=epoch, final_survival=q,
                                      probabilities=list(model.survival_probabilities)))
        changed = [role for role, metric in (("accuracy", "val_error"), ("loss", "val_loss"))
                   if min(rows, key=lambda r: r[metric]) is row]
        if changed:
            snapshot = dict(ck, model={k: v.detach().to("cpu", copy=True) for k, v in ck["model"].items()})
            selected.update(dict.fromkeys(changed, snapshot))
        checkpoint = dict(ck, optimizer=optimizer.state_dict(), metrics=rows, selected=selected,
                          rng=rng_state(loaders, device))
        atomic_write(last, lambda tmp: torch.save(checkpoint, tmp))
        save_selected(work, {k: selected[k] for k in changed})
        write_csv(work / "metrics.csv", rows)
        log(f"Epoch {epoch}/{cfg['epochs']}  q={q:.5f}  lr={lr:.6f}  teacher={weight:.4f}  "
            f"train CE={row['train_loss']:.5f}  val CE={val['loss']:.5f}  "
            f"val accuracy={val['accuracy']:.2f}%  {row['epoch_seconds']:.1f}s", epoch)
    log("Verifying the saved models and shared training history", len(rows))
    finalize(work, cfg, device, loaders, model_at, read_fork, report_dir=NEW[case],
             epoch_schedule=partial(schedule, smoke=smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=NEW)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    work = folder(args.case, args.smoke)
    work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    with FileLock(work / ".lock", timeout=0):
        info = dict(case=args.case, experiment=NEW[args.case].name, pid=os.getpid(), started=timestamp(), status="training")
        def log(message, epoch=None):
            if epoch is not None:
                info["completed_epoch"] = epoch
            info.update(updated=timestamp(), latest=message)
            save_json(work / "status.json", info)
            print(info["updated"], args.case, message, flush=True)
        try:
            fit(args.case, torch.device("cuda"), args.smoke, log)
            info["status"] = "complete"
            log("Complete")
        except BaseException as exc:
            info["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            log(repr(exc))
            raise


if __name__ == "__main__":
    main()
