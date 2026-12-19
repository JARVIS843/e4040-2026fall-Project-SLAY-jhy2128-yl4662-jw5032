"""Run with ../.venv/bin/python -B -m unittest from this directory."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import experiment as exp
from analysis import load, verify_history
from stochastic_depth.model import build_checkpoint_model
from stochastic_depth.train import synthetic_loaders


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schedule_and_patience(self):
        self.assertEqual(exp.survival_at_epoch(exp.CONFIG, 1), .9)
        self.assertEqual(exp.survival_at_epoch(exp.CONFIG, 500), .4)
        self.assertAlmostEqual(exp.survival_at_epoch(exp.CONFIG, 251), .9 - .5 * 250 / 499)
        rows = [dict(epoch=i, val_loss=1., val_error=99 - i / 10) for i in range(1, 416)]
        self.assertEqual(exp.decisions(rows[:-1], exp.STOP)[1:], (39, False))
        best, wait, stop = exp.decisions(rows, exp.STOP)
        self.assertTrue(stop)
        self.assertEqual(best["loss"]["epoch"], 1)
        self.assertEqual(best["accuracy"]["epoch"], 415)
        rows[-1]["val_loss"] = .99
        self.assertEqual(exp.decisions(rows, exp.STOP)[1:], (0, False))

    def test_sample_weighted_loss(self):
        x = torch.tensor([[5., 0.], [5., 0.], [0., 5.]])
        y = torch.zeros(3, dtype=torch.long)
        result = exp.evaluate(torch.nn.Identity(), DataLoader(TensorDataset(x, y), batch_size=2),
                              torch.device("cpu"))
        self.assertAlmostEqual(result["loss"], torch.nn.functional.cross_entropy(x.double(), y).item())
        self.assertAlmostEqual(result["accuracy"], 200 / 3)

    def test_interruption_restores_rng_best_models_and_stopping_epoch(self):
        device = torch.device("cpu")
        cfg = exp.settings(device, True)
        cfg.update(config=dict(exp.CONFIG, depth=8), early_stopping=dict(exp.STOP, after_epoch=1, patience=2),
                   epochs=6, limit=2)

        def launch(folder, resume=False, pause=False):
            torch.manual_seed(1)
            loaders = synthetic_loaders("cifar10", 4, 4, 2, 1, False)
            def log(message):
                if pause and message.startswith("Epoch 3/"):
                    raise KeyboardInterrupt
            scores = [dict(loss=l, error=e, accuracy=100-e) for l, e in [(2, 30), (1, 25), (1, 20), (1.2, 25)]]
            with patch.object(exp, "evaluate", side_effect=scores[3:] if resume else scores):
                exp.fit(folder, cfg, device, loaders, resume, log)

        with tempfile.TemporaryDirectory(dir=exp.HERE) as temp:
            full, partial = Path(temp) / "full", Path(temp) / "partial"
            full.mkdir()
            partial.mkdir()
            launch(full)
            with self.assertRaises(KeyboardInterrupt):
                launch(partial, pause=True)
            launch(partial, resume=True)
            for name, epoch in [("last", 4), ("best_loss", 2), ("best_accuracy", 3)]:
                left, right = [load(p / f"{name}.pt") for p in (full, partial)]
                self.assertEqual(right["epoch"], epoch)
                torch.testing.assert_close(left["model"], right["model"], rtol=0, atol=0)
                self.assertEqual(build_checkpoint_model(right).blocks[-1].probability,
                                 exp.survival_at_epoch(exp.CONFIG, epoch))
                if name == "last":
                    self.assertEqual(right["epochs_without_improvement"], 2)
                    torch.testing.assert_close(left["optimizer"], right["optimizer"], rtol=0, atol=0)
                    self.assertEqual([r["block_execution_counts"] for r in left["metrics"]],
                                     [r["block_execution_counts"] for r in right["metrics"]])

    def test_report_rejects_incomplete_run(self):
        cfg = exp.settings(torch.device("cpu"), False)
        row = dict(epoch=1, step=352, final_survival=.9, train_examples=45000, val_examples=5000,
                   optimizer_steps=352, block_execution_counts=str([335] * 54), block_executions=335 * 54,
                   expected_active_blocks=51.25, val_loss=1., val_error=30., epochs_without_improvement=0)
        with self.assertRaisesRegex(ValueError, "stopping condition"):
            verify_history(dict(run_config=cfg, epoch=1, metrics=[row]))
