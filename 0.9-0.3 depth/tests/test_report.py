"""Exercise report validation and completion in disposable fixture directories."""

from copy import deepcopy
from datetime import datetime
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from stochastic_depth.experiments import EXPERIMENT_C, EXPERIMENTS, survival_at_epoch
from stochastic_depth.model import survival_probabilities

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("experiment_c_report", HERE / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReportTests(unittest.TestCase):
    def fixture(self, destination):
        # These are artificial C records used only to test report plumbing.
        # They live in a TemporaryDirectory and never become research results.
        template = report.load_run(report.CONTROLS[2][1])
        settings = deepcopy(template["settings"])
        settings.update(experiment=EXPERIMENT_C, config=deepcopy(EXPERIMENTS[EXPERIMENT_C]))
        summary = deepcopy(template["summary"])
        metrics = deepcopy(template["metrics"])
        for row in metrics:
            epoch = int(row["epoch"])
            q = survival_at_epoch(settings["config"], epoch)
            probabilities = survival_probabilities(54, q, "linear")
            counts = [round(352 * p) for p in probabilities]
            row.update(final_survival=q, expected_active_blocks=sum(probabilities), optimizer_steps=352,
                       block_executions=sum(counts), block_execution_counts=json.dumps(counts),
                       active_blocks=sum(counts) / 352, training_seconds=summary["training_seconds"] / 500)
        summary.update(completed_epochs=500,
                       selected_final_survival=survival_at_epoch(settings["config"], summary["selected_epoch"]),
                       evaluation_scaling="checkpoint_epoch",
                       total_block_executions=sum(row["block_executions"] for row in metrics))
        path = destination / "runs" / EXPERIMENT_C / "seed-1"
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(settings))
        (path / "summary.json").write_text(json.dumps(summary))
        with (path / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)
        for name in ("best.pt", "last.pt"):
            (path / name).write_bytes(b"UNIT TEST FIXTURE; not a checkpoint")
        shutil.copyfile(HERE / "README.md", destination / "README.md")
        return path

    def test_control_archives_are_complete_and_consistent(self):
        for _, path, _ in report.CONTROLS:
            self.assertEqual(len(report.load_run(path)["metrics"]), 500)

    def test_clock_correction_estimates_finish_without_claiming_exact_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            (destination / "provenance").mkdir()
            correction = dict(started_at="2026-12-06T12:44-05:00", started_at_precision="minute")
            (destination / "provenance/time-correction.json").write_text(json.dumps(correction))
            recorded = datetime.fromisoformat("2026-12-06T20:26:35-05:00")
            with patch.object(report, "HERE", destination):
                timing = report.completion_timing({"summary": {"elapsed_seconds": 10203.507056321014}}, recorded)
            self.assertIsNone(timing["completed_at"])
            self.assertEqual(timing["started_at"], correction["started_at"])
            self.assertEqual(timing["estimated_completed_at"], "2026-12-06T15:34:04-05:00")
            self.assertEqual(timing["recorded_completed_at"], recorded.isoformat())

    def test_incomplete_smoke_and_bad_count_records_are_rejected(self):
        (HERE / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE / "runs", prefix="report-test-") as directory:
            path = self.fixture(Path(directory))
            run = report.load_run(path)
            report.validate_c(run)
            bad = deepcopy(run)
            bad["metrics"][0]["final_survival"] = 0.3
            with self.assertRaises(ValueError):
                report.validate_c(bad)
            bad = deepcopy(run)
            bad["metrics"][0]["block_execution_counts"] = "[1]"
            with self.assertRaises(ValueError):
                report.validate_c(bad)
            settings = json.loads((path / "config.json").read_text())
            settings["smoke"] = True
            (path / "config.json").write_text(json.dumps(settings))
            with self.assertRaises(ValueError):
                report.load_run(path)
            settings["smoke"] = False
            (path / "config.json").write_text(json.dumps(settings))
            lines = (path / "metrics.csv").read_text().splitlines()
            (path / "metrics.csv").write_text("\n".join(lines[:-1]))
            with self.assertRaises(ValueError):
                report.load_run(path)

    def test_completion_generates_archive_figures_and_research_answers(self):
        (HERE / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE / "runs", prefix="report-test-") as directory:
            destination = Path(directory)
            path = self.fixture(destination)
            with patch.object(report, "HERE", destination), patch.object(
                report, "verify_checkpoint", return_value={"unit_test_fixture": True}
            ), patch("sys.argv", ["report.py", "--verify-device", "cpu"]):
                report.main()
            content = (destination / "README.md").read_text()
            self.assertIn("Completed **500 epochs**", content)
            self.assertIn("B vs A", content)
            self.assertIn("C vs A and B", content)
            self.assertIn("laptop GPU", content)
            archive = destination / "results" / EXPERIMENT_C / "seed-1"
            self.assertEqual((path / "metrics.csv").read_bytes(), (archive / "metrics.csv").read_bytes())
            self.assertEqual(json.loads((archive / "config.json").read_text())["data_dir"], "data/cifar10")
            self.assertTrue((destination / "figures/comparison.png").is_file())
            self.assertTrue((destination / "figures/schedule-and-cost.png").is_file())
            provenance = json.loads((destination / "provenance.json").read_text())
            self.assertEqual(provenance["completed_epochs"], 500)
            with (destination / "comparison.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)


if __name__ == "__main__":
    unittest.main()
