"""Behavioral checks for Experiment C; run with unittest discovery."""

from argparse import Namespace
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from stochastic_depth import train
from stochastic_depth.experiments import EXPERIMENT_C, EXPERIMENTS, survival_at_epoch
from stochastic_depth.model import ResidualBlock, build_checkpoint_model, build_model, survival_probabilities


class ExperimentCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_epoch_and_depth_schedule(self):
        config = EXPERIMENTS[EXPERIMENT_C]
        values = [survival_at_epoch(config, epoch) for epoch in range(1, 501)]
        self.assertEqual(values[0], 0.9)
        self.assertEqual(values[-1], 0.3)
        self.assertAlmostEqual(sum(values) / 500, 0.6)
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
        for epoch in (1, 250, 251, 500):
            q = 0.9 - 0.6 * (epoch - 1) / 499
            probabilities = survival_probabilities(54, survival_at_epoch(config, epoch), "linear")
            for index, value in enumerate(probabilities, 1):
                self.assertAlmostEqual(value, 1 - index / 54 * (1 - q))
            self.assertAlmostEqual(sum(probabilities), 54 - 27.5 * (1 - q))
        for epoch in (0, 501):
            with self.assertRaises(ValueError):
                survival_at_epoch(config, epoch)

    def test_closed_gate_bypasses_convolution_and_batchnorm(self):
        residual = nn.Sequential(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3))
        block = ResidualBlock(residual, nn.Identity(), 0.3).train()
        visits = []
        handle = residual.register_forward_hook(lambda *args: visits.append(True))
        inputs = torch.randn(4, 3, 4, 4, requires_grad=True)
        initial_mean = residual[1].running_mean.clone()
        output = block(inputs, active=False)
        output.sum().backward()
        self.assertEqual(visits, [])
        torch.testing.assert_close(output, inputs.relu())
        torch.testing.assert_close(initial_mean, residual[1].running_mean)
        self.assertEqual(residual[1].num_batches_tracked.item(), 0)
        self.assertIsNone(residual[0].weight.grad)
        block(inputs, active=True)
        self.assertEqual(len(visits), 1)
        handle.remove()

    def test_inference_executes_and_scales_even_with_closed_gate(self):
        block = ResidualBlock(nn.Identity(), nn.Identity(), 0.3).eval()
        inputs = torch.ones(4, 3, 4, 4)
        torch.testing.assert_close(block(inputs, active=False), inputs * 1.3)
        block.probability = 0.9
        torch.testing.assert_close(block(inputs, active=False), inputs * 1.9)

    def test_schedule_updates_gates_and_inference_without_rng_changes(self):
        model = build_model("cifar10", 110, 0.9, "linear")
        rng = torch.get_rng_state().clone()
        model.set_survival(0.3, "linear")
        torch.testing.assert_close(rng, torch.get_rng_state())
        self.assertEqual(model.survival_probabilities[-1], 0.3)
        self.assertEqual(model.blocks[-1].probability, 0.3)
        torch.testing.assert_close(model._sampling_probabilities,
                                   torch.tensor(model.survival_probabilities))
        torch.manual_seed(7)
        masks = torch.tensor([model.sample_mask() for _ in range(10000)], dtype=torch.float32)
        self.assertLess((masks.mean(0) - model._sampling_probabilities).abs().max().item(), 0.025)
        model.eval()
        self.assertTrue(all(model.sample_mask()))

    def test_resume_matches_uninterrupted_training_and_best_epoch_scaling(self):
        # A small network makes an exact CPU trajectory comparison inexpensive.
        config = dict(EXPERIMENTS[EXPERIMENT_C], depth=8)
        args = Namespace(smoke_steps=2, smoke_epochs=3, batch_size=2, micro_batch_size=None,
                         eval_batch_size=None, imagenet_dir=None, data_dir=Path("data"), seed=1,
                         split_seed=1, protocol="paper", synthetic=True, imagenet_subset=False,
                         workers=0, cpu_threads=1, deterministic=True, resume=False, download=False)
        original_write = train.atomic_write

        class Paused(Exception):
            pass

        def pause_after_checkpoint(path, write):
            original_write(path, write)
            if path.name == "last.pt":
                raise Paused()

        with tempfile.TemporaryDirectory() as directory, patch.dict(EXPERIMENTS, {EXPERIMENT_C: config}):
            full = Path(directory) / "full"
            resumed = Path(directory) / "resumed"
            full.mkdir()
            resumed.mkdir()
            # Validation ties deliberately choose epoch 1, so best.pt must use
            # epoch 1's scales even though last.pt is from epoch 3.
            with patch.object(train, "error_rate", return_value=50.0):
                train.train_case(EXPERIMENT_C, args, torch.device("cpu"), full)
                with patch.object(train, "atomic_write", side_effect=pause_after_checkpoint):
                    with self.assertRaises(Paused):
                        train.train_case(EXPERIMENT_C, args, torch.device("cpu"), resumed)
                args.resume = True
                train.train_case(EXPERIMENT_C, args, torch.device("cpu"), resumed)
            left = torch.load(full / "last.pt", weights_only=False)
            right = torch.load(resumed / "last.pt", weights_only=False)
            for key in left["model"]:
                torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)
            for left_row, right_row in zip(left["metrics"], right["metrics"], strict=True):
                for key in set(left_row) - {"epoch_seconds", "training_seconds"}:
                    self.assertEqual(left_row[key], right_row[key], key)
            torch.testing.assert_close(left["rng"]["torch"], right["rng"]["torch"], rtol=0, atol=0)
            for left_state, right_state in zip(left["optimizer"]["state"].values(),
                                               right["optimizer"]["state"].values(), strict=True):
                torch.testing.assert_close(left_state["momentum_buffer"], right_state["momentum_buffer"], rtol=0, atol=0)
            best = torch.load(resumed / "best.pt", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(best["survival_state"]["final_survival"], 0.9)
            selected_model = build_checkpoint_model(best)
            last_model = build_checkpoint_model(right)
            self.assertEqual(selected_model.blocks[-1].probability, 0.9)
            self.assertAlmostEqual(last_model.blocks[-1].probability, 0.9 - 0.6 * 2 / 499)
            bad = deepcopy(best)
            bad["epoch"] = 500
            with self.assertRaises(ValueError):
                build_checkpoint_model(bad)
            with (resumed / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                counts = json.loads(row["block_execution_counts"])
                self.assertEqual(sum(counts), int(row["block_executions"]))
                self.assertEqual(float(row["active_blocks"]), sum(counts) / int(row["optimizer_steps"]))

    def test_fixed_schedules_remain_fixed(self):
        for name in ("cifar10-d110-constant", "cifar10-d110-linear-p050", "cifar10-d110-linear-p045"):
            config = EXPERIMENTS[name]
            for epoch in (1, 250, 500):
                self.assertEqual(survival_at_epoch(config, epoch), config["survival_end"])


if __name__ == "__main__":
    unittest.main()
