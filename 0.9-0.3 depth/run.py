"""Run Experiment C and, on successful completion, verify and report results."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from zoneinfo import ZoneInfo

from filelock import FileLock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from stochastic_depth.experiments import EXPERIMENT_C
from stochastic_depth.train import save_json


def now():
    return datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_environment(resume):
    destination = HERE / "provenance"
    destination.mkdir(exist_ok=True)
    manifest = destination / "launch.json"
    sources = sorted((ROOT / "stochastic_depth").glob("*.py"))
    hashes = {str(path.relative_to(ROOT)): fingerprint(path) for path in sources}
    if manifest.exists():
        original = json.loads(manifest.read_text())
        if original["source_sha256"] != hashes:
            raise RuntimeError("Training source changed since launch. Review it before resuming this run.")
        if not resume:
            raise RuntimeError("A launch record already exists. Use --resume for this experiment.")
        return
    for path in sources:
        target = destination / "source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "--no-cache-dir", "freeze"], text=True)
    (destination / "packages.txt").write_text(freeze)
    driver = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    (destination / "nvidia-smi.txt").write_text(driver.stdout + driver.stderr)
    save_json(manifest, dict(started_at=now(), python=sys.version, executable=sys.executable,
                            platform=platform.platform(), source_sha256=hashes,
                            command=[sys.executable, *sys.argv],
                            checkpoint_selection="First minimum validation error; test error is never used for selection."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Four batches per epoch, two epochs, full ResNet-110.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    runs = HERE / "runs" / "smoke" if args.smoke else HERE / "runs"
    command = [sys.executable, "-u", "-m", "stochastic_depth.train", "--experiment", EXPERIMENT_C,
               "--protocol", "paper", "--device", args.device, "--seed", "1", "--split-seed", "1",
               "--batch-size", "128", "--workers", "0", "--cpu-threads", "4",
               "--data-dir", str(args.data_dir.resolve()), "--runs-dir", str(runs), "--download"]
    if args.resume:
        command.append("--resume")
    if args.smoke:
        command.extend(["--smoke-steps", "4", "--smoke-epochs", "2"])
    if args.list:
        subprocess.run([*command, "--list"], cwd=ROOT, check=True)
        return
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "matplotlib"))
    with FileLock(HERE / ".runner.lock", timeout=0):
        if not args.smoke:
            record_environment(args.resume)
        status_path = runs / "status.json" if args.smoke else HERE / "status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status = dict(status="training", started_at=now(), runner_pid=os.getpid(), command=command,
                      experiment=EXPERIMENT_C, smoke=args.smoke)
        child = None

        def stop(signum, frame):
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGINT)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            child = subprocess.Popen(command, cwd=ROOT)
            status["training_pid"] = child.pid
            save_json(status_path, status)
            code = child.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
            if not args.smoke:
                status.update(status="verifying_and_reporting", training_finished_at=now())
                save_json(status_path, status)
                command = [sys.executable, "-u", str(HERE / "report.py"), "--verify-device", args.device]
                child = subprocess.Popen(command, cwd=ROOT)
                status["report_pid"] = child.pid
                save_json(status_path, status)
                code = child.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
            status.update(status="complete", completed_at=now())
            save_json(status_path, status)
            print(f"Experiment C {'smoke test' if args.smoke else 'training and report'} complete at {now()}", flush=True)
        except BaseException as error:
            status.update(status="stopped", stopped_at=now(), error=str(error))
            save_json(status_path, status)
            raise


if __name__ == "__main__":
    main()
