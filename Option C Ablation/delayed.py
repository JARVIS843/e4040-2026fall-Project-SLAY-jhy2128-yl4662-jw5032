"""C7.5 Option B. Restore the C6.5 student at 400 and distill from its frozen epoch 403."""
import argparse
from functools import partial
import math
import os
from pathlib import Path
import time

from filelock import FileLock
import torch

# Keep the earlier runner intact: its digest is part of the C7, C8 and C9 states.
import plateau as prior
from plateau import (BASE, CONTROL, HERE, ROOT, baseline, milestones, read_fork, run,
                     screen, second_step, verify_baseline)
from experiment import (atomic_write, build_model, evaluate, on_device, restore_rng, rng_state,
                        save_json, save_selected, sha, synchronize, timestamp, train_epoch, write_csv)
from overnight import read
from publish import finalize

CASE = "C7.5"
OUTPUT = HERE / "C7.5 - 0.40 to 0.30 and delayed distillation"
CASES = {**prior.CASES, CASE: OUTPUT}
NEW = {case: CASES[case] for case in ("C7", "C8", CASE, "C9")}


def folder(case, smoke):
    if case != CASE:
        return prior.folder(case, smoke)
    return OUTPUT / "runs" / ("screen-smoke-5" if smoke else "seed-7")


def handoff_path(smoke):
    return folder(CONTROL, smoke) / f"epoch-{second_step(smoke)-1}.pt"


def teacher_spec(smoke, digest):
    # The miniature C6.5 run has just one remaining update. Exercise KD on that update.
    return dict(case=CONTROL, epochs=[5 if smoke else 403], selection="loss", sha256=digest,
                temperature=2., weight=.05, start_epoch=6 if smoke else 411,
                constant_through=6 if smoke else 425, linear_to_zero_at=7 if smoke else 475)


def teacher_weight(epoch, spec):
    if epoch < spec["start_epoch"] or epoch >= spec["linear_to_zero_at"]:
        return 0.
    if epoch <= spec["constant_through"]:
        return spec["weight"]
    return spec["weight"] * (spec["linear_to_zero_at"] - epoch) / (
        spec["linear_to_zero_at"] - spec["constant_through"])


def schedule(case, epoch, *, smoke=False):
    return prior.schedule(CONTROL if case == CASE else case, epoch, smoke=smoke)


def model_at(ck, device):
    cfg = ck["run_config"]
    if cfg["case"] != CASE:
        return prior.model_at(ck, device)
    epoch = ck["epoch"]
    q, _ = schedule(CASE, epoch, smoke=cfg["smoke"])
    model = on_device(build_model("cifar10", 110, q, "linear"), device)
    if cfg["experiment"] != OUTPUT.name or ck["survival_state"] != dict(
            epoch=epoch, final_survival=q, probabilities=list(model.survival_probabilities)):
        raise ValueError("Incorrect C7.5 checkpoint or survival scaling")
    model.load_state_dict(ck["model"])
    return model.eval()


def sources(smoke):
    """Bind the full student checkpoint and the independent teacher file to this C6.5 run."""
    path = handoff_path(smoke)
    resume = sha(path)
    if read(path.with_suffix(".json")) != dict(epoch=second_step(smoke)-1, sha256=resume):
        raise ValueError("C7.5 needs the verified C6.5 second-step handoff")
    record = read(path.parent / "summary.json")["checkpoints"]["loss"]
    spec = teacher_spec(smoke, sha(path.parent / "best_loss.pt"))
    if record["sha256"] != spec["sha256"] or [record["epoch"]] != spec["epochs"]:
        raise ValueError("C7.5 requires the C6.5 minimum-loss teacher")
    return resume, spec


def start_state(device, smoke):
    parent, digest = read_fork(folder("C0", smoke), device, smoke)
    final_hash = verify_baseline(smoke, digest)
    resume_hash, spec = sources(smoke)
    base_cfg = baseline.config(device, smoke, parent, digest)
    base = folder(CONTROL, smoke)
    through = second_step(smoke) - 1
    last = run.load(base / "last.pt")
    prior.check_state(last, base_cfg, base_cfg["epochs"], parent["metrics"])
    student = run.load(handoff_path(smoke))
    prior.check_state(student, base_cfg, through, last["metrics"][:through])
    teacher = run.load(base / "best_loss.pt")
    if (teacher["run_config"] != base_cfg or [teacher["epoch"]] != spec["epochs"]
            or teacher["epoch"] != min(last["metrics"], key=lambda r: r["val_loss"])["epoch"]):
        raise ValueError("Inconsistent C6.5 teacher provenance")
    cfg = dict(base_cfg, case=CASE, experiment=OUTPUT.name, resume_case=CONTROL, resume_epoch=through,
               resume_sha256=resume_hash, baseline_sha256=final_hash, teacher=spec,
               treatment=dict(base_cfg["treatment"], distillation=True, delayed_distillation=True),
               source_sha256=dict(base_cfg["source_sha256"]))
    for path in (Path(prior.__file__).resolve(), Path(__file__).resolve()):
        cfg["source_sha256"][str(path.relative_to(ROOT))] = sha(path)
    return cfg, student, teacher


def check_resume(state, cfg, prefix):
    rows = state["metrics"]
    if (state["run_config"] != cfg or len(rows) != state["epoch"] or rows[:len(prefix)] != prefix
            or not len(prefix) < state["epoch"] <= cfg["epochs"] or not state["optimizer"]["state"]
            or state["rng"]["cuda"] is None or len(state["rng"]["loaders"]) != 3):
        raise ValueError("Incompatible C7.5 resume state")
    for i, row in enumerate(rows[len(prefix):], len(prefix)+1):
        if (row["epoch"] != i or row["step"] != i * (cfg["limit"] or 352)
                or (row["final_survival"], row["lr"]) != schedule(CASE, i, smoke=cfg["smoke"])):
            raise ValueError(f"Unexpected C7.5 history at epoch {i}")


def fit(device, smoke, log):
    case = CASE
    work = folder(case, smoke)
    last = work / "last.pt"
    cfg, source, frozen = start_state(device, smoke)
    loaders = screen.inputs(cfg["seed"], device)
    teacher = model_at(frozen, device).eval().requires_grad_(False)
    log(f"Verified frozen {CONTROL} teacher from epoch {frozen['epoch']}. "
        f"Distillation begins at {cfg['teacher']['start_epoch']}, temperature 2, weight 0.05.")
    state = run.load(last) if last.exists() else source
    if state is not source:
        check_resume(state, cfg, source["metrics"])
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
