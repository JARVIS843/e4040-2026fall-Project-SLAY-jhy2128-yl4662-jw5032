"""C9.5. Use C7.5's delayed schedule with weighted C0 and C6.5 teacher probabilities."""
import argparse
from functools import partial
import math
import os
from pathlib import Path
import time

from filelock import FileLock
import torch

# Preserve delayed.py exactly as recorded in C7.5's checkpoint metadata.
import delayed as single
from delayed import (BASE, CONTROL, HERE, ROOT, milestones, prior, read_fork, run, screen,
                     second_step, teacher_weight, verify_baseline)
from experiment import (atomic_write, build_model, evaluate, on_device, restore_rng, rng_state,
                        save_json, save_selected, sha, synchronize, timestamp, train_epoch, write_csv)
from overnight import read
from publish import finalize

CASE = "C9.5"
OUTPUT = HERE / "C9.5 - 0.40 to 0.30 and delayed ensemble distillation"
CASES = {**single.CASES, CASE: OUTPUT}
NEW = {**single.NEW, CASE: OUTPUT}


def folder(case, smoke):
    if case != CASE:
        return single.folder(case, smoke)
    return OUTPUT / "runs" / ("screen-smoke-5" if smoke else "seed-7")


def schedule(case, epoch, *, smoke=False):
    return single.schedule(single.CASE if case == CASE else case, epoch, smoke=smoke)


def model_at(ck, device):
    cfg = ck["run_config"]
    if cfg["case"] != CASE:
        return single.model_at(ck, device)
    epoch = ck["epoch"]
    q, _ = schedule(CASE, epoch, smoke=cfg["smoke"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if cfg["experiment"] != OUTPUT.name or ck["survival_state"] != dict(
            epoch=epoch, final_survival=q, probabilities=list(model.survival_probabilities)):
        raise ValueError("Incorrect C9.5 checkpoint or survival scaling")
    model.load_state_dict(ck["model"])
    return model.eval()


def ensemble_spec(smoke, digest):
    shared = read(folder("C0", smoke) / "shared.json")
    early = 3 if smoke else 283
    if (shared["sha256"] != digest or shared["epoch"] != milestones(smoke)[0]
            or shared["selected"]["accuracy"] != early):
        raise ValueError("Expected C0's shared validation-accuracy teacher")
    _, late = single.sources(smoke)
    # The early teacher is embedded in shared.pt. The later one has its own file.
    timing = {k: late[k] for k in ("temperature", "weight", "start_epoch",
                                  "constant_through", "linear_to_zero_at")}
    return dict(**timing, epochs=[early, late["epochs"][0]], weights=[.25, .75],
                aggregation="weighted mean of softened probabilities",
                members=[dict(case="C0", selection="accuracy", shared_sha256=digest),
                         dict(case=CONTROL, selection="loss", sha256=late["sha256"])])


def start_state(device, smoke):
    cfg, student, late = single.start_state(device, smoke)
    parent, digest = read_fork(folder("C0", smoke), device, smoke)
    early = parent["selected"]["accuracy"]
    spec = ensemble_spec(smoke, digest)
    if (cfg["parent_sha256"] != digest or early["run_config"] != parent["run_config"]
            or [early["epoch"], late["epoch"]] != spec["epochs"]):
        raise ValueError("Unexpected C9.5 teachers")
    cfg.update(case=CASE, experiment=OUTPUT.name, teacher=spec)
    cfg["treatment"]["ensemble_teacher"] = True
    cfg["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    return cfg, student, (early, late)


def ensemble_logits(teachers, images, *, weights, temperature):
    # distilled_epoch softmaxes these logits at T. Mix probabilities, not raw logits.
    first, second = teachers
    a = (first(images) / temperature).log_softmax(1) + math.log(weights[0])
    b = (second(images) / temperature).log_softmax(1) + math.log(weights[1])
    return temperature * torch.logaddexp(a, b)


def fit(device, smoke, log):
    case = CASE
    work = folder(case, smoke)
    last = work / "last.pt"
    cfg, source, frozen = start_state(device, smoke)
    loaders = screen.inputs(cfg["seed"], device)
    teachers = [model_at(ck, device).eval().requires_grad_(False) for ck in frozen]
    spec = cfg["teacher"]
    teacher = partial(ensemble_logits, teachers, temperature=spec["temperature"], weights=spec["weights"])
    log(f"Verified frozen C0 and C6.5 teachers at {spec['epochs']} with weights {spec['weights']}. "
        f"Distillation begins at {spec['start_epoch']}, temperature {spec['temperature']}, weight {spec['weight']}.")
    state = run.load(last) if last.exists() else source
    if state is not source:
        # Both delayed runs have the same state layout, schedule and epoch-400 parent.
        single.check_resume(state, cfg, source["metrics"])
    rows, selected = state["metrics"], state["selected"]
    model = model_at(state, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4,
                                nesterov=True, foreach=True)
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"], loaders, device)
    del state, source, frozen
    save_json(work / "config.json", cfg)
    save_selected(work, selected)
    write_csv(work / "metrics.csv", rows)
    log(f"Restored through epoch {len(rows)}. Training to {cfg['epochs']} on {cfg['gpu']}", len(rows))
    for epoch in range(len(rows)+1, cfg["epochs"]+1):
        q, lr = schedule(case, epoch, smoke=smoke)
        weight = teacher_weight(epoch, cfg["teacher"])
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
    parser.add_argument("case", choices=[CASE])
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
            fit(torch.device("cuda"), args.smoke, log)
            info["status"] = "complete"
            log("Complete")
        except BaseException as exc:
            info["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            log(repr(exc))
            raise


if __name__ == "__main__":
    main()
