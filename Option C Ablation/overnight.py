"""Run C1–C5 serially in separate GPU processes, with bounded recovery."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from filelock import FileLock

HERE = Path(__file__).resolve().parent
CASES = {f"C{i}": next(HERE.glob(f"C{i} - *")) for i in range(6)}
CONTROL = CASES["C0"]
ORDER = list(CASES)[1:]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def preflight(smoke):
    origin = CONTROL / ("runs/screen-smoke" if smoke else "seed-screen")
    winner = read(origin / "winner.json")
    seed = winner["seed"]
    if not smoke and (seed != 7 or winner["split_seed"] != 1):
        raise ValueError("Expected training seed 7 with split seed 1")
    fork = HERE.parent / winner["fork"]
    digest = hashlib.sha256(fork.read_bytes()).hexdigest()
    meta = read(fork.with_suffix(".json"))
    if meta["sha256"] != digest or meta["epoch"] != (3 if smoke else 300):
        raise ValueError("Invalid C0 fork")
    if not smoke:
        if digest != read(origin / "results/summary.json")["shared_sha256"] or meta["selected"]["accuracy"] != 283:
            raise ValueError("Expected the verified C0 parent and teacher")
    return seed, digest


@contextmanager
def awake(enabled):
    # A thread-level request expires automatically when the pipe closes.
    # Allow the screen to turn off. Never modify the Windows power plan.
    ps = shutil.which("powershell.exe")
    proc = None
    if enabled and ps:
        script = """
        $ErrorActionPreference = 'Stop'
        Add-Type -Namespace Wsl -Name Awake -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
        if ([Wsl.Awake]::SetThreadExecutionState([uint32]2147483649) -eq 0) {exit 1}
        Write-Output 'Windows idle sleep request active for this queue'
        [Console]::ReadLine() | Out-Null
        """
        try:
            proc = subprocess.Popen([ps, "-NoProfile", "-NonInteractive", "-Command", script],
                                    stdin=subprocess.PIPE)
        except OSError as exc:
            print(now(), "Unable to request idle sleep prevention", exc)
    try:
        yield
    finally:
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def table(completed):
    lines = ["# C0–C5 · Seed 7 results", "",
             "Each row uses the first peak in validation accuracy and the separate epoch-500 model. "
             "Only verified runs appear. Positive gains mean fewer test errors than C0 under the same rule.", "",
             "| Case | Peak epoch | Validation accuracy | Selected test error | Gain (pp) | Final test error | Gain (pp) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case in ["C0", *completed]:
        root = CASES[case]
        out = root / "seed-screen" if case == "C0" else root
        scores = read(out / "results/summary.json")["checkpoints"]
        best = scores["accuracy"]
        selected, last = best["test"]["error"], scores["last"]["test"]["error"]
        if case == "C0":
            reference = selected, last
        lines.append(f"| [{root.name}](<{root.name}/README.md>) | {best['epoch']} | "
                     f"{best['validation']['accuracy']:.2f}% | {selected:.2f}% | "
                     f"{reference[0]-selected:+.2f} | {last:.2f}% | {reference[1]-last:+.2f} |")
    lines.extend(["", "All branches share the same selected seed and initial 300 epochs. "
                  "Differences describe this trajectory. See the [study design](README.md) for limitations."])
    write(HERE / "comparison.md", "\n".join(lines) + "\n")


def verified(root, seed, digest, smoke):
    folder = root / "runs" / (f"screen-smoke-{seed}" if smoke else f"seed-{seed}")
    summary = read(folder / "summary.json")
    cfg = read(folder / "config.json")
    if (summary["shared_sha256"] != digest or cfg["parent_sha256"] != digest or
            cfg["seed"] != seed or cfg["case"] != root.name[:2] or
            summary["completed_epochs"] != (4 if smoke else 500) or
            summary["trained_here"] != (1 if smoke else 200) or
            summary["smoke"] != smoke):
        raise ValueError("Result does not match the common baseline")
    if not smoke:
        if read(root / "results/summary.json") != summary or not (root / "results/history.png").is_file():
            raise ValueError("Missing publication")
        if root.name[:2] in ("C4", "C5") and cfg["teacher"]["epoch"] != 283:
            raise ValueError("Incorrect teacher")
    return summary["checkpoints"]["accuracy"]["epoch"]


def execute(case, seed, digest, smoke, log):
    root = CASES[case]
    path = root / "logs" / ("smoke.log" if smoke else "training.log")
    path.parent.mkdir(exist_ok=True)
    cmd = ["bash", "screen.sh", "--case", case]
    if smoke:
        cmd.append("--smoke")
    with path.open("a") as stream:
        print(now(), "Launching", case, file=stream, flush=True)
        with subprocess.Popen(cmd, cwd=HERE, stdout=stream, stderr=subprocess.STDOUT) as child:
            log(case, "running", pid=child.pid, log=str(path.relative_to(HERE)))
            code = child.wait()
    if code:
        raise RuntimeError(f"Exit {code}. See {path.relative_to(HERE)}")
    return verified(root, seed, digest, smoke)


def queue(smoke):
    seed, digest = preflight(smoke)
    status = HERE / "logs" / ("smoke.json" if smoke else "overnight.json")
    state = dict(started=now(), pid=os.getpid(), seed=seed, parent_sha256=digest, status="running",
                 cases={case: {"status": "queued"} for case in ORDER})
    def save():
        state["updated"] = now()
        write(status, json.dumps(state, indent=2) + "\n")
    def log(case, phase, **fields):
        state["cases"][case].update(status=phase, updated=now(), **fields)
        print(now(), case, phase, fields, flush=True)
        save()
    complete = []
    save()
    try:
        for case in ORDER:
            for attempt in (1, 2):
                log(case, "starting", attempt=attempt)
                try:
                    selected = execute(case, seed, digest, smoke, log)
                except Exception as exc:
                    log(case, "retrying" if attempt == 1 else "failed", last_error=str(exc))
                    continue
                log(case, "complete", selected_epoch=selected)
                complete.append(case)
                break
            if not smoke:
                try:
                    table(complete)
                except Exception as exc:
                    print(now(), "Comparison update failed", exc)
        state["status"] = "complete" if len(complete) == len(ORDER) else "finished_with_errors"
    except BaseException:
        state["status"] = "interrupted"
        raise
    finally:
        save()
        print(now(), state["status"], complete)
    return int(len(complete) != len(ORDER))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (HERE / "logs").mkdir(exist_ok=True)
    with FileLock(HERE / "logs/overnight.lock", timeout=0), awake(not args.smoke):
        raise SystemExit(queue(args.smoke))
