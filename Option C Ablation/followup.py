"""Train one of the two-step plateau branches from the verified Seed 7 state."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import time

from filelock import FileLock
import torch

# Import the local runner before protocol adds the older experiment to sys.path.
import run
import screen
import protocol
from protocol import HERE, ROOT
from experiment import (atomic_write, build_model, evaluate, on_device, restore_rng, rng_state,
                        save_json, save_selected, sha, synchronize, timestamp, train_epoch, write_csv)
from publish import finalize

CONTROL = "C6.5"
NEW = {
    CONTROL: HERE / "C6.5 - Two-step plateau",
    "C7": HERE / "C7 - Two-step plateau and decaying distillation",
    "C8": HERE / "C8 - Two-step plateau and earlier learning rate",
    "C9": HERE / "C9 - Two-step plateau and ensemble teacher",
}
CASES = {**protocol.CASES, "C6": HERE / "C6 - Immediate plateau", **NEW}
TEACHERS = {"C7": ("accuracy",), "C9": ("loss", "accuracy")}


def milestones(smoke):
    # Shared C0 prefix, C6.5/C8 common prefix, last epoch.
    return (3, 4, 6) if smoke else (300, 350, 500)


def second_step(smoke):
    return 6 if smoke else 401


def schedule(case, epoch, *, smoke=False):
    if case in protocol.CASES:
        return protocol.schedule(case, epoch)
    if case not in NEW and case != "C6":
        raise ValueError(case)
    fork, change, end = milestones(smoke)
    if not 1 <= epoch <= end:
        raise ValueError(epoch)
    if epoch <= fork:
        return protocol.schedule("C0", epoch)
    reduced = epoch > (change if case == "C8" else 375)
    # Legacy C6 remains available for frozen inference with its original scaling.
    q = .4 if case == "C6" or epoch >= second_step(smoke) else .5
    return q, protocol.schedule("C0", 376 if reduced else 301)[1]


def teacher_weight(case, epoch, *, smoke=False):
    fork, change, end = milestones(smoke)
    if case not in TEACHERS or epoch <= fork:
        return 0.
    return .15 * min(1., max(0., (end - epoch) / (end - change)))


def folder(case, smoke):
    return CASES[case] / "runs" / ("screen-smoke-5" if smoke else "seed-7")


def model_at(ck, device):
    cfg = ck["run_config"]
    if cfg["case"] in protocol.CASES:
        return run.model_at(ck, device)
    epoch = ck["epoch"]
    q, _ = schedule(cfg["case"], epoch, smoke=cfg["smoke"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if ck["survival_state"] != dict(epoch=epoch, final_survival=q,
                                    probabilities=list(model.survival_probabilities)):
        raise ValueError("Inconsistent survival state")
    model.load_state_dict(ck["model"])
    return model.eval()


def read_fork(path, device, smoke):
    manifest = json.loads((path / "shared.json").read_text())
    digest = sha(path / "shared.pt")
    if digest != manifest["sha256"]:
        raise ValueError("C0 checkpoint digest mismatch")
    seed = 5 if smoke else 7
    parent = run.load(path / "shared.pt")
    run.check_fork(parent, screen.config("C0", device, smoke, seed=seed))
    selected = {key: ck["epoch"] for key, ck in parent["selected"].items()}
    if (manifest["epoch"] != parent["epoch"] or selected != manifest["selected"] or
            (not smoke and selected != {"loss": 252, "accuracy": 283})):
        raise ValueError("Unexpected C0 teacher checkpoints")
    return parent, digest


def config(case, device, smoke, parent, digest):
    fork, change, end = milestones(smoke)
    cfg = screen.config("C0", device, smoke, seed=5 if smoke else 7)
    # Preserve the original base config without mutating the historical protocol.
    cfg["config"] = dict(cfg["config"], drops=[250, 350 if case == "C8" else 375],
                         survival_time_schedule=dict(kind="two_step_plateau",
                             prefix=cfg["config"]["survival_time_schedule"],
                             through_epoch=fork, steps=[
                                 dict(epoch=fork+1, value=.5),
                                 dict(epoch=second_step(smoke), value=.4)]))
    cfg.update(case=case, experiment=NEW[case].name, epochs=end, parent_sha256=digest,
               plateau_epoch=fork+1, resume_epoch=change if case == "C8" else fork,
               resume_case=CONTROL if case == "C8" else "C0", protocol="two_step_plateau",
               second_plateau_epoch=second_step(smoke),
               treatment=dict(plateau=True, cosine=False, distillation=case in TEACHERS,
                              earlier_lr=case == "C8", ensemble_teacher=case == "C9"))
    cfg["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    if case in TEACHERS:
        cfg["teacher"] = dict(epochs=[parent["selected"][key]["epoch"] for key in TEACHERS[case]],
                              temperature=2., aggregation="equal mean of softened probabilities",
                              weight=.15, constant_through=change, linear_to_zero_at=end)
    return cfg


def ensemble_logits(teachers, images, temperature):
    # run.distilled_epoch applies softmax(target_logits / T). Return logits
    # representing the arithmetic mean of probabilities at T, in log space.
    if len(teachers) == 1:
        return teachers[0](images)
    log_probs = [(model(images) / temperature).log_softmax(1) for model in teachers]
    return temperature * (torch.logsumexp(torch.stack(log_probs), 0) - math.log(len(teachers)))


def handoff_path(smoke):
    return folder(CONTROL, smoke) / f"epoch-{milestones(smoke)[1]}.pt"


def preserve_handoff(last, smoke):
    path = handoff_path(smoke)
    if not path.exists():
        atomic_write(path, lambda tmp: shutil.copyfile(last, tmp))
    if sha(last) != sha(path):
        raise ValueError("C6.5 learning-rate fork differs from the saved state")
    save_json(path.with_suffix(".json"), dict(sha256=sha(path), epoch=milestones(smoke)[1]))


def check_state(state, expected, through, prefix):
    rows = state["metrics"]
    if (state["run_config"] != expected or state["epoch"] != through or len(rows) != through
            or rows[:len(prefix)] != prefix or rows[-1]["step"] != through * (expected["limit"] or 352)
            or not state["optimizer"]["state"] or state["rng"]["cuda"] is None
            or len(state["rng"]["loaders"]) != 3):
        raise ValueError("Training state or shared history mismatch")
    for row in rows:
        if (row["final_survival"], row["lr"]) != schedule(expected["case"], row["epoch"],
                                                           smoke=expected["smoke"]):
            raise ValueError("Unexpected training schedule")


def start_state(case, device, smoke):
    parent, digest = read_fork(folder("C0", smoke), device, smoke)
    cfg = config(case, device, smoke, parent, digest)
    if case != "C8":
        return cfg, parent
    path = handoff_path(smoke)
    manifest = json.loads(path.with_suffix(".json").read_text())
    cfg["resume_sha256"] = sha(path)
    if manifest != dict(epoch=cfg["resume_epoch"], sha256=cfg["resume_sha256"]):
        raise ValueError("Invalid C6.5 handoff")
    state = run.load(path)
    check_state(state, config(CONTROL, device, smoke, parent, digest), cfg["resume_epoch"], parent["metrics"])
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
    if case == CONTROL and state["epoch"] == milestones(smoke)[1]:
        preserve_handoff(last, smoke)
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
        if case == CONTROL and epoch == milestones(smoke)[1]:
            preserve_handoff(last, smoke)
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
        info = dict(case=args.case, pid=os.getpid(), started=timestamp(), status="training")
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
