"""Read-only checks for the independent C6.5 pass."""
import json
from pathlib import Path
import unittest

import torch
import train_variant as variant


class VariantTests(unittest.TestCase):
    def test_schedule(self):
        for epoch in range(1, 501):
            original, lr = variant.study.protocol.schedule("C0", epoch)
            q = original if epoch <= 300 else .4 if epoch <= 400 else .3
            self.assertEqual(variant.schedule("C6.5", epoch), (q, lr))
        self.assertEqual(variant.study.schedule("C6.5", 301)[0], .5)
        self.assertEqual(variant.study.schedule("C6.5", 401)[0], .4)
        self.assertNotEqual(variant.HERE, variant.study.CASES["C6.5"])

    def test_saved_boundaries(self):
        work = variant.HERE / "runs/screen-smoke-5"
        if not (work / "summary.json").exists():
            self.skipTest("Run run.sh --smoke first")
        for epoch, q in [(4, .4), (5, .4), (6, .3)]:
            path = work / (f"epoch-{epoch}.pt" if epoch < 6 else "last.pt")
            if epoch < 6:
                self.assertEqual(json.loads(path.with_suffix(".json").read_text())["sha256"], variant.sha(path))
            state = variant.study.run.load(path)
            self.assertEqual(state["epoch"], epoch)
            self.assertTrue(state["optimizer"]["state"])
            self.assertEqual(len(state["rng"]["loaders"]), 3)
            self.assertIsNotNone(state["rng"]["cuda"])
            self.assertEqual(state["metrics"][-1]["final_survival"], q)
            model = variant.model_at(state, torch.device("cpu"))
            self.assertAlmostEqual(sum(model.survival_probabilities), 54 - 27.5 * (1-q))
            state["run_config"]["experiment"] = variant.study.CASES["C6.5"].name
            with self.assertRaises(ValueError):
                variant.model_at(state, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
