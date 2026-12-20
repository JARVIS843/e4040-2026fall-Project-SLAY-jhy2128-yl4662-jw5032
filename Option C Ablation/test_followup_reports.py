"""Exercise report promotion in a temporary tree with no model loading or training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import followup_reports as reports


class FollowupReportsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cases = {k: self.root / folder.name for k, folder in reports.CASES.items()}
        # Reuse the shape of verified historical results without copying any checkpoints.
        reference = reports.CASES["C6.5"] / "results"
        metrics = (reference / "metrics.csv").read_text()
        self.summary = json.loads((reference / "summary.json").read_text())
        for k, folder in self.cases.items():
            out = (folder / "seed-screen" if k == "C0" else folder) / "results"
            out.mkdir(parents=True)
            (out / "metrics.csv").write_text(metrics)
            (out / "summary.json").write_text(json.dumps(dict(
                self.summary, case=k, trained_here=150 if k == "C8" else 200)))
        replace = patch.object(reports, "CASES", self.cases)
        replace.start()
        self.addCleanup(replace.stop)

    def test_pending_then_complete(self):
        archived = [self.cases["C6"], self.cases["C6.5"], self.root / "C6.5 - Two-step plateau"]
        for folder in archived:
            folder.mkdir(exist_ok=True)
            (folder / "README.md").write_text("Historical run")
        (self.cases["C7"] / "README.md").write_text(
            "0.50 for epochs 301–400. Results will appear here after checkpoint verification.")
        def snapshot():
            return {f: (f.stat().st_mtime_ns, f.read_bytes()) for d in archived for f in d.rglob("*") if f.is_file()}
        before = snapshot()
        reports.publish([])
        self.assertEqual(snapshot(), before)
        self.assertEqual(list(reports.CONTROL), ["C7", "C8", "C9"])
        for case in reports.CONTROL:
            page = (self.cases[case] / "README.md").read_text()
            self.assertIn(reports.START, page)
            self.assertIn("0.40 for epochs 301–400", page)
            self.assertIn("0.30 for epochs 401–500", page)
            self.assertIn("C6.5 - Two-step plateau 0.40 to 0.30/README.md", page)
            if case in ("C7", "C9"):
                self.assertIn("Distillation starts at epoch 301", page)
            else:
                self.assertIn("Reuse the complete C6.5 state through epoch 350", page)
            self.assertNotIn("![", page)
        self.assertFalse((self.cases["C0"] / "README.md").exists())
        reports.publish(list(reports.CONTROL))
        self.assertEqual(snapshot(), before)
        for case in reports.CONTROL:
            page = (self.cases[case] / "README.md").read_text()
            self.assertEqual(page.count(reports.START), 1)
            self.assertIn("same number of errors", page)
            self.assertIn(f"Compared with {reports.CONTROL[case]}", page)
            self.assertIn("391–400", page)
            self.assertIn("401–410", page)
            self.assertGreater((self.cases[case] / "results/comparison.png").stat().st_size, 1000)
        study = (self.root / "followup.md").read_text()
        self.assertIn("50 epochs reused from C6.5", study)
        self.assertIn("C6 · Immediate 0.40", study)
        self.assertIn("C6.5 · 0.40 → 0.30", study)

    def test_reject_previous_plateau(self):
        metrics = self.cases["C6.5"] / "results/metrics.csv"
        metrics.write_text(metrics.read_text().replace(",0.4,0.01", ",0.5,0.01"))
        with self.assertRaisesRegex(ValueError, "0.40 to 0.30 schedule"):
            reports.publish([])

    def test_reject_wrong_fork(self):
        out = self.cases["C7"] / "results/summary.json"
        out.write_text(json.dumps(dict(self.summary, case="C7", shared_sha256="wrong")))
        with self.assertRaisesRegex(ValueError, "Mismatched shared"):
            reports.publish(["C7"])
