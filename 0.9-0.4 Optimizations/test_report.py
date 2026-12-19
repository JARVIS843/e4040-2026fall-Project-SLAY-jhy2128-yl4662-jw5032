"""Check report generation in an isolated directory using synthetic epoch histories."""
import json
import shutil
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiment import HERE, CONFIG, STOP, survival_at_epoch
from analysis import verify_history
import report


class ReportingTests(unittest.TestCase):
    def test_both_stop_reasons(self):
        for early in (True, False):
            with self.subTest(early=early), tempfile.TemporaryDirectory(dir=HERE) as tmp:
                target = Path(tmp)
                run = target / "fixture"
                run.mkdir()
                for name in ("README.md", "baseline.json", "analysis.py", "report.py"):
                    shutil.copyfile(HERE / name, target / name)
                for name in ("config.json", "summary.json", "metrics.csv"):
                    (run / name).write_text("test fixture only")
                n = 415 if early else 500
                rows = []
                for epoch in range(1, n + 1):
                    q = survival_at_epoch(CONFIG, epoch)
                    wait = max(epoch - 375, 0) if early else 0
                    rows.append(dict(epoch=epoch, step=352 * epoch, final_survival=q, train_loss=1/epoch,
                                     val_loss=1/(epoch-wait), val_error=5., val_accuracy=95.,
                                     train_examples=45000, val_examples=5000, active_blocks=40.5,
                                     optimizer_steps=352, block_execution_counts=str([264]*54),
                                     block_executions=264*54, epochs_without_improvement=wait,
                                     expected_active_blocks=54 - 27.5 * (1 - q)))
                cfg = dict(config=CONFIG, early_stopping=STOP, epochs=500, smoke=False, source_sha256={})
                best, stopped = verify_history(dict(run_config=cfg, metrics=rows, epoch=n))
                self.assertEqual(stopped, early)
                checkpoints = {}
                for key, row in {**best, "last": rows[-1]}.items():
                    checkpoints[key] = dict(epoch=row["epoch"], q=row["final_survival"],
                        validation=dict(loss=row["val_loss"], accuracy=95., ece_pct=2.),
                        clean_train=dict(loss=.0001, accuracy=100.), test=dict(error=5., accuracy=95.))
                summary = dict(checkpoints=checkpoints, smoke=False, completed_epochs=n,
                               early_stopped=early, total_block_executions=264*54*n,
                               optimizer_steps=352*n, training_seconds=9000, train_validation_seconds=9300)
                with patch.object(report, "HERE", target), patch.object(report, "RUN", run):
                    report.publish(rows, cfg, summary)
                readme = (target / "README.md").read_text()
                self.assertIn("40 consecutive epochs" if early else "reached the 500-epoch cap", readme)
                self.assertIn("## Protocol", readme)
                self.assertTrue((target / "results/curves.png").stat().st_size > 10000)
                self.assertIn("README.md", json.loads((target / "results/provenance.json").read_text())["files"])
