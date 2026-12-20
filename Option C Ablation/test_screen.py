"""Selection and checkpoint tests. No model training or test-set reads."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# Discovery may import protocol first, placing the historical run.py ahead
# of this directory. Match the entry point used by screen.sh.
with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import screen


class ScreenTests(unittest.TestCase):
    def test_recent_window_only(self):
        for end in (30, 100):
            rows = [dict(epoch=t, val_accuracy=90 if t > end-10 else 50, val_loss=1, train_loss=2)
                    for t in range(1, end+1)]
            self.assertEqual(screen.scores(rows, end)["accuracy"], 90)
            with self.assertRaises(ValueError):
                screen.scores(rows[:-1], end)

    def test_accuracy_then_loss_then_seed(self):
        results = {7: dict(accuracy=88., loss=.3), 3: dict(accuracy=88., loss=.4),
                   2: dict(accuracy=88., loss=.3), 4: dict(accuracy=87.99, loss=.2)}
        self.assertEqual(screen.ranking(results), [2, 7, 3, 4])

    def test_reports_and_repeatability(self):
        with tempfile.TemporaryDirectory(dir=screen.HERE) as tmp:
            out = Path(tmp)
            records = {s: dict(accuracy=80+s, loss=.4) for s in screen.SEEDS}
            for _ in range(2):
                self.assertEqual(screen.record_stage(out, 30, records, 3, False), [11, 10, 9])
            with (out / "ranking-30.csv").open() as f:
                table = list(csv.DictReader(f))
            self.assertEqual(len(table), 10)
            self.assertEqual(sum(r["promoted"] == "True" for r in table), 3)
            self.assertAlmostEqual(float(table[0]["accuracy_vs_reference_pp"]), 91-85.038)
            records[2]["accuracy"] = 99
            with self.assertRaises(ValueError):
                screen.record_stage(out, 30, records, 3, False)

    def test_local_smoke_lineage(self):
        root = screen.CONTROL / "runs/screen-smoke"
        if not (root / "total-cost.json").is_file():
            self.skipTest("No local smoke run")
        first, second = [json.loads((root / f"stage-{n}.json").read_text()) for n in (1, 2)]
        self.assertEqual(len(first["ranked"]), 10)
        self.assertEqual(len(first["promoted"]), 3)
        self.assertEqual(set(first["promoted"]), set(second["ranked"]))
        winner, = second["promoted"]
        for seed in screen.SEEDS:
            path = screen.folder("C0", seed, True)
            last = screen.run.load(path / "last.pt")
            self.assertEqual(last["run_config"]["seed"], seed)
            self.assertEqual(last["run_config"]["split_seed"], 1)
            self.assertEqual(last["epoch"], 4 if seed == winner else 2 if seed in first["promoted"] else 1)
            for epoch in range(1, min(2, last["epoch"]) + 1):
                stage = screen.run.load(path / f"epoch-{epoch}.pt")
                self.assertEqual(stage["metrics"], last["metrics"][:epoch])
            if seed == winner:
                self.assertEqual(screen.run.load(path / "shared.pt")["metrics"], last["metrics"][:3])


if __name__ == "__main__":
    unittest.main()
