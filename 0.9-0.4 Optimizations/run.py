"""Run Option C with 0.90 to 0.40 survival and early stopping on validation loss."""
import argparse
import json
import os
import random

from filelock import FileLock
import numpy as np
import torch

from experiment import HERE, RUN, data, fit, save_json, settings, timestamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("resume", "report", "list", "baseline"):
        modes.add_argument("--" + flag, action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    cfg = settings(device, args.smoke)
    if args.list:
        print(json.dumps(cfg, indent=2))
        return
    folder = HERE / "runs/smoke" if args.smoke else RUN
    folder.mkdir(exist_ok=True, parents=True)
    status = folder / "status.json"
    with FileLock(folder / ".lock", timeout=0):
        if args.baseline:
            from analysis import baseline
            baseline(device)
            return
        if not args.resume and not args.report and (folder / "last.pt").exists():
            parser.error("Existing checkpoint. Use --resume or --report.")
        if args.resume and not (folder / "last.pt").is_file():
            parser.error("No saved epoch yet. Start without --resume.")
        if args.report:
            from analysis import finalize
            finalize(folder, device)
            return
        info = dict(status="training", pid=os.getpid(), process_started=timestamp(), smoke=args.smoke)
        def progress(message):
            print(message, flush=True)
            info.update(latest=message, updated=timestamp())
            save_json(status, info)
        try:
            random.seed(1)
            np.random.seed(1)
            torch.manual_seed(1)
            torch.cuda.manual_seed_all(1)
            torch.cuda.reset_peak_memory_stats()
            progress(f"Starting {cfg['experiment']} on {cfg['gpu']}, resume={args.resume}")
            loaders = data(device)
            if [len(x.dataset) for x in loaders] != [45000, 5000, 10000]:
                raise RuntimeError("Unexpected CIFAR-10 splits")
            rows = fit(folder, cfg, device, loaders, args.resume, progress)
            info.update(status="verifying", completed_epochs=len(rows),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated())
            progress(f"Training finished at epoch {len(rows)}. Verifying checkpoints.")
            from analysis import finalize
            finalize(folder, device)
            info.update(status="complete", completed_at=timestamp())
            progress("Verification and reporting complete.")
        except BaseException as exc:
            info.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=repr(exc), updated=timestamp())
            save_json(status, info)
            raise


if __name__ == "__main__":
    main()
