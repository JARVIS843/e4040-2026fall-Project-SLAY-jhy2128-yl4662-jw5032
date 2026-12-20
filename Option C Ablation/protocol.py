"""C0–C5 share the first 300 epochs. All schedules use one-based epoch numbers."""
from pathlib import Path
import math
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Reuse read-only data, evaluation and training utilities from the original run.
sys.path.insert(0, str(ROOT / "0.9-0.4 Optimizations"))
from experiment import CONFIG, learning_rate, survival_at_epoch, sha, settings as base_settings

NAMES = [
    "C0 - Linear baseline",
    "C1 - Survival plateau",
    "C2 - Cosine learning rate",
    "C3 - Plateau and cosine",
    "C4 - Self-distillation",
    "C5 - Plateau cosine and distillation"
]
CASES = {name[:2]: HERE / name for name in NAMES}
FORK = 300
END = 500


def treatment(case):
    if case not in CASES:
        raise ValueError(case)
    return dict(plateau=case in ("C1", "C3", "C5"), cosine=case in ("C2", "C3", "C5"),
                distillation=case in ("C4", "C5"))


def schedule(case, epoch):
    flags = treatment(case)
    q = survival_at_epoch(CONFIG, epoch)
    if flags["plateau"] and epoch > FORK:
        q300 = survival_at_epoch(CONFIG, FORK)
        q = 0.4 + (q300 - 0.4) * max(400 - epoch, 0) / 100
    lr = learning_rate(CONFIG, epoch, "paper")
    if flags["cosine"] and 350 < epoch <= 400:
        lr = 0.001 + 0.0045 * (1 + math.cos(math.pi * (epoch - 350) / 50))
    return q, lr


def settings(case, device, smoke):
    cfg = base_settings(device, smoke)
    cfg.pop("early_stopping")
    cfg["source_sha256"].pop("0.9-0.4 Optimizations/run.py")
    for name in ("protocol.py", "run.py"):
        path = HERE / name
        cfg["source_sha256"][str(path.relative_to(ROOT))] = sha(path)
    flags = treatment(case)
    cfg.update(experiment=CASES[case].name, case=case, treatment=flags,
               fork_epoch=1 if smoke else FORK, early_stopping=False,
               selection="first maximum validation accuracy",
               plateau_epoch=400 if flags["plateau"] else None,
               cosine_interval=[350, 400] if flags["cosine"] else None,
               teacher=dict(selection="accuracy at fork", temperature=2., weight=.15)
               if flags["distillation"] else None)
    return cfg
