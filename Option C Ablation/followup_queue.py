"""Run the Seed 7 two-step plateau series in order, then frozen inference."""
import argparse
import csv
import json
import os
import subprocess
import sys

from filelock import FileLock

import delayed_ensemble as study
from overnight import awake, now, preflight, read, write
from experiment import sha
from phase3 import plan, resume_epoch

HERE = study.HERE
ORDER = (*study.NEW, "phase3")
TRAINERS = {"C7.5": "delayed.py", "C9.5": "delayed_ensemble.py"}


def publish(completed):
    from followup_reports import publish as publish_reports
    publish_reports(completed)


def verified(case, smoke, digest):
    work = study.folder(case, smoke)
    if not (work / "status.json").exists() or read(work / "status.json")["status"] != "complete":
        return False
    cfg, summary = (read(work / filename) for filename in ("config.json", "summary.json"))
    fork, _, end = study.milestones(smoke)
    start = resume_epoch(case, smoke)
    if (cfg["case"] != case or cfg["smoke"] != smoke or cfg["seed"] != (5 if smoke else 7)
            or cfg["experiment"] != study.NEW[case].name
            or cfg["baseline_sha256"] != sha(study.folder(study.CONTROL, smoke) / "last.pt")
            or cfg["config"]["survival_time_schedule"]["steps"] != [
                dict(epoch=fork + 1, value=.4), dict(epoch=study.second_step(smoke), value=.3)]
            or cfg["protocol"] != "two_step_plateau" or cfg["second_plateau_epoch"] != study.second_step(smoke)
            or cfg["resume_case"] != (study.CONTROL if start > fork else "C0")
            or cfg["split_seed"] != 1 or cfg["parent_sha256"] != digest or cfg["resume_epoch"] != start
            or summary["case"] != case or summary["shared_sha256"] != digest or summary["smoke"] != smoke
            or summary["trained_here"] != end - start or summary["completed_epochs"] != end):
        raise ValueError(f"{case} output does not match the shared protocol")
    if case == "C8" and cfg["resume_sha256"] != sha(study.prior.handoff_path(smoke)):
        raise ValueError("C8 did not use the C6.5 state")
    if case in TRAINERS:
        resume, teacher = study.single.sources(smoke)
        if case == study.CASE:
            teacher = study.ensemble_spec(smoke, digest)
        if cfg["resume_sha256"] != resume or cfg["teacher"] != teacher:
            raise ValueError(f"{case} handoff or delayed teacher mismatch")
    if set(summary["checkpoints"]) != {"accuracy", "loss", "last"}:
        raise ValueError(f"Incomplete checkpoint results for {case}")
    for role, ck in summary["checkpoints"].items():
        path = work / ("last.pt" if role == "last" else f"best_{role}.pt")
        if sha(path) != ck["sha256"]:
            raise ValueError(f"Saved {case} {role} checkpoint has changed")
    if not smoke:
        report = study.NEW[case] / "results"
        if (read(report / "summary.json") != summary or read(report / "config.json") != cfg
                or sha(report / "metrics.csv") != sha(work / "metrics.csv")
                or not (report / "history.png").is_file()):
            raise ValueError(f"{case} archive mismatch")
    return True


def execute(case, smoke, digest, update):
    inference = case == "phase3"
    if not inference and verified(case, smoke, digest):
        return "already verified"
    if inference:
        if not all(verified(c, smoke, digest) for c in study.NEW):
            raise ValueError("Phase 3 needs all five verified follow-up runs")
        root, command = HERE, ["phase3.py"]
        log_name = "phase3"
    else:
        root = study.NEW[case]
        command = [TRAINERS.get(case, "plateau.py"), case]
        log_name = "training"
    log = root / "logs" / (log_name + ("-smoke" if smoke else "") + ".log")
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-B", "-u", *command]
    if smoke:
        cmd.append("--smoke")
    with log.open("a") as dest:
        print(now(), "Launching", case, file=dest, flush=True)
        with subprocess.Popen(cmd, cwd=HERE, stdout=dest, stderr=subprocess.STDOUT) as proc:
            update(case, "running", pid=proc.pid, log=str(log.relative_to(HERE)))
            if proc.wait():
                raise RuntimeError(f"Exit {proc.returncode}. See {log.relative_to(HERE)}")
    if inference:
        out = HERE / (".cache/phase3-smoke" if smoke else "Phase 3 - Inference")
        with (out / "scores.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        expected = {(c, role, method, split) for c, role, method, _ in plan()
                    for split in (["validation"] if smoke else ["validation", "test"])}
        measured = {(r["group"], r["selection"], r["method"], r["split"]) for r in rows}
        if (measured != expected or len(rows) != len(expected) or not (out / "comparison.png").is_file()
                or not (out / "README.md").is_file()):
            raise ValueError("Incomplete Phase 3 publication")
        return f"{len(rows)} verified measurements"
    if not verified(case, smoke, digest):
        raise ValueError(f"{case} did not finish")
    return "verified"


def queue(smoke=False, only=None):
    seed, digest = preflight(smoke)
    if seed != (5 if smoke else 7):
        raise ValueError("Unexpected screened winner")
    baseline = study.verify_baseline(smoke, digest)
    steps = (only,) if only else ORDER
    if study.CASE in steps or "phase3" in steps:
        study.ensemble_spec(smoke, digest)
    elif study.single.CASE in steps:
        study.single.sources(smoke)
    path = HERE / "logs" / ("followup-smoke.json" if smoke else "followup.json")
    state = dict(started=now(), pid=os.getpid(), seed=seed, parent_sha256=digest, status="running",
                 baseline=study.BASE.name, baseline_sha256=baseline,
                 cases={c: dict(status="queued") for c in steps})

    def save():
        state["updated"] = now()
        write(path, json.dumps(state, indent=2) + "\n")

    def update(case, status, **details):
        state["cases"][case].update(status=status, updated=now(), **details)
        print(now(), case, status, details, flush=True)
        save()

    save()
    try:
        for case in steps:
            if case == study.CASE and "C9" in state["cases"] and state["cases"]["C9"]["status"] != "complete":
                update(case, "blocked", reason="C9 has not passed verification")
                continue
            if case == "phase3" and any(v["status"] in ("failed", "blocked") for v in state["cases"].values()):
                update(case, "blocked", reason="Missing verified runs")
                break
            for attempt in (1, 2):
                update(case, "starting", attempt=attempt)
                try:
                    result = execute(case, smoke, digest, update)
                    if not smoke and case != "phase3":
                        publish([c for c in study.NEW if verified(c, smoke, digest)])
                except Exception as exc:
                    update(case, "retrying" if attempt == 1 else "failed", last_error=repr(exc))
                    continue
                update(case, "complete", result=result)
                break
        ok = all(v["status"] == "complete" for v in state["cases"].values())
        state["status"] = "complete" if ok else "finished_with_errors"
        return int(not ok)
    except BaseException:
        state["status"] = "interrupted"
        raise
    finally:
        save()
        print(now(), state["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case", choices=ORDER)
    args = parser.parse_args()
    (HERE / "logs").mkdir(exist_ok=True)
    with FileLock(HERE / "logs/overnight.lock", timeout=0), awake(not args.smoke):
        raise SystemExit(queue(args.smoke, args.case))
