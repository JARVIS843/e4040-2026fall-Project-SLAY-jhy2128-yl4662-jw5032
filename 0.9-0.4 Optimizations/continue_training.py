"""Continue the verified early-stop run in a separate directory, preserving the original."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from filelock import FileLock
import torch

from experiment import HERE, RUN, STOP, data, fit, settings, sha, save_json, atomic_write, timestamp
from analysis import load, verify_history

FULL = HERE / "runs/full-500/seed-1"


def prepare(device):
    source = RUN / "last.pt"
    state = load(source)
    config = settings(device, False)
    summary = json.loads((RUN / "summary.json").read_text())
    fingerprint = sha(source)
    if (fingerprint != summary["checkpoints"]["last"]["checkpoint_sha256"]
            or state["epoch"] != 415 or not verify_history(state)[1]
            or config != state["run_config"]):
        raise ValueError("Expected the verified epoch-415 checkpoint with the original environment.")
    # The existing trainer always checks patience. A threshold beyond the entire
    # budget disables termination while preserving the exact running wait count.
    cfg = dict(config, experiment="cifar10-d110-linear-p090-to-p040-full-500",
               early_stopping=dict(STOP, patience=501),
               continuation=dict(from_epoch=415, source_sha256=fingerprint,
                                 original_rule=STOP, enforce_early_stopping=False,
                                 launcher_sha256=sha(Path(__file__))))
    if not (FULL / "last.pt").exists():
        state["run_config"] = cfg
        for checkpoint in state["selected"].values():
            checkpoint["run_config"] = cfg
        atomic_write(FULL / "last.pt", lambda tmp: torch.save(state, tmp))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    FULL.mkdir(parents=True, exist_ok=True)
    with FileLock(FULL / ".lock", timeout=0):
        status = dict(pid=os.getpid(), started_at=timestamp(), status="initializing")
        def progress(message):
            print(message, flush=True)
            status.update(latest=message, updated=timestamp())
            save_json(FULL / "status.json", status)
        try:
            if not args.report:
                cfg = prepare(device)
                epoch = load(FULL / "last.pt")["epoch"]
                if epoch < 500:
                    status["status"] = "training"
                    progress(f"Restoring epoch {epoch} on {cfg['gpu']}. Early termination disabled.")
                    fit(FULL, cfg, device, data(device), True, progress)
            status["status"] = "verifying"
            progress("Verifying the full trajectory and evaluating the frozen checkpoint choices.")
            from continuation_report import finalize
            finalize(FULL, device)
            status.update(status="complete", completed_at=timestamp())
            progress("Full 500-epoch comparison saved.")
        except BaseException as exc:
            status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          error=repr(exc), updated=timestamp())
            save_json(FULL / "status.json", status)
            raise


if __name__ == "__main__":
    main()
