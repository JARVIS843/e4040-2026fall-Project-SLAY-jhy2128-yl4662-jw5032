"""Reproduce scores for already evaluated models and compare errors image by image."""
import csv
import itertools
import json
import math
from pathlib import Path

import torch
from scipy.stats import binomtest

import run
from protocol import CASES, HERE, schedule, treatment
from experiment import data, transfer, sha, write_csv


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, validation, test = data(device, augment=False)
    batches = {split: [(transfer(x, device, images=True), y) for x, y in loader]
               for split, loader in [("validation", validation), ("test", test)]}
    shared = CASES["C0"] / "runs/seed-7/shared.pt"
    parent = run.load(shared)
    digest = sha(shared)
    assert parent["epoch"] == 300 and parent["selected"]["accuracy"]["epoch"] == 283
    results = {}
    for case, folder in CASES.items():
        local = folder / "runs/seed-7"
        archive = (folder / "seed-screen" if case == "C0" else folder) / "results"
        summary = json.loads((archive / "summary.json").read_text())
        cfg = json.loads((archive / "config.json").read_text())
        assert summary["shared_sha256"] == digest and summary["case"] == case
        assert cfg["seed"] == 7 and cfg["split_seed"] == 1 and cfg["treatment"] == treatment(case)
        if case != "C0":
            assert cfg["parent_sha256"] == digest
        if case in ("C4", "C5"):
            assert cfg["teacher"]["epoch"] == 283
        history = run.load(local / "last.pt")["metrics"]
        assert len(history) == 500 and history[:300] == parent["metrics"]
        assert read_csv(archive / "metrics.csv") == [{k: str(v) for k,v in r.items()} for r in history]
        for i, r in enumerate(history, 1):
            assert (r["final_survival"], r["lr"]) == schedule(case, i)
            assert r["epoch"] == i and r["step"] == i * 352 and r["val_examples"] == 5000
        for role, row in [("loss", min(history, key=lambda r:r["val_loss"])),
                          ("accuracy", min(history, key=lambda r:r["val_error"])), ("last", history[-1])]:
            file = local / ("last.pt" if role == "last" else f"best_{role}.pt")
            record = summary["checkpoints"][role]
            assert sha(file) == record["sha256"] and record["epoch"] == row["epoch"]
            if role == "loss":
                assert record["epoch"] == 252
                continue
            model = run.model_at(run.load(file), device)
            for split, pairs in batches.items():
                scores = torch.cat([model(x) for x, y in pairs]).cpu().double()
                labels = torch.cat([y for x, y in pairs])
                correct = scores.argmax(1) == labels
                assert 100 * int(correct.sum()) / len(labels) == record[split]["accuracy"]
                assert math.isclose(torch.nn.functional.cross_entropy(scores, labels).item(),
                                    record[split]["loss"], rel_tol=1e-5, abs_tol=1e-7)
                results[case, role, split] = correct
        print(case, "verified", flush=True)

    rows = []
    for a,b in itertools.combinations(CASES, 2):
        for role, split in itertools.product(["accuracy", "last"], ["validation", "test"]):
            x, y = results[a,role,split], results[b,role,split]
            gained, lost = int((~x & y).sum()), int((x & ~y).sum())
            p = binomtest(gained, gained+lost, .5).pvalue if gained+lost else 1.
            rows.append(dict(base=a, comparison=b, selection=role, split=split,
                             corrected=gained, introduced=lost, net_correct=gained-lost,
                             both_wrong=int((~x & ~y).sum()), mcnemar_exact_p=round(p,6)))
    (HERE / "analysis").mkdir(exist_ok=True)
    write_csv(HERE / "analysis/paired-errors.csv", rows)


if __name__ == "__main__":
    main()
