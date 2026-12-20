"""Check the inference design with synthetic CPU predictions and no checkpoint access."""
import math
import unittest

import torch

import phase3


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_case_lineage_and_smoke_epochs(self):
        self.assertEqual(phase3.CASES, ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C6.5", "C7", "C8", "C9"))
        self.assertEqual(phase3.GROUPS["C6.5–C9"], ("C6.5", "C7", "C8", "C9"))
        self.assertEqual([phase3.final_epoch(c, True) for c in phase3.CASES], [4]*6 + [5] + [6]*4)
        for smoke, fork, handoff in [(True, 3, 4), (False, 300, 350)]:
            self.assertEqual(phase3.source_case("C8", fork, smoke), "C0")
            self.assertEqual(phase3.source_case("C8", handoff, smoke), "C6.5")
            self.assertEqual(phase3.source_case("C8", handoff+1, smoke), "C8")
            self.assertEqual(phase3.source_case("C6", handoff, smoke), "C6")
            for case in ("C7", "C9"):
                self.assertEqual(phase3.source_case(case, fork + 1, smoke), case)

    def test_reject_obsolete_plateau_or_handoff(self):
        schedule = dict(through_epoch=300, steps=[dict(epoch=301, value=.4), dict(epoch=401, value=.3)])
        cfg = dict(config=dict(survival_time_schedule=schedule), resume_epoch=350,
                   resume_case="C6.5", resume_sha256="current", baseline_sha256="latest")
        phase3.check_plateau("C8", cfg, False, {350: "current"}, "latest")
        with self.assertRaises(ValueError):
            phase3.check_plateau("C8", cfg, False, {350: "other"}, "latest")
        with self.assertRaises(ValueError):
            phase3.check_plateau("C8", cfg, False, {350: "current"}, "obsolete")
        schedule["steps"] = [dict(epoch=301, value=.5), dict(epoch=401, value=.4)]
        with self.assertRaises(ValueError):
            phase3.check_plateau("C8", cfg, False, {350: "current"}, "latest")

    def test_scores_and_verification(self):
        targets = torch.tensor([0, 1])
        logp = torch.tensor([[.75, .25], [.6, .4]], dtype=torch.float64).log()
        scores = phase3.metrics(logp, targets)
        self.assertEqual(scores["accuracy"], 50)
        self.assertAlmostEqual(scores["ece_pct"], 42.5)
        self.assertAlmostEqual(scores["loss"], -math.log(.75 * .4) / 2)
        with self.assertRaises(ValueError):
            phase3.verify(scores, dict(scores, loss=2.))
        with self.assertRaises(ValueError):
            phase3.metrics(logp * math.nan, targets)

    def test_fixed_plan_and_probability_mixture(self):
        aliases = {(case, role): f"{case}@500" for case in phase3.CASES for role in phase3.ROLES}
        aliases["prefix", "accuracy"] = "C0@283"
        aliases["prefix", "loss"] = "C0@252"
        aliases["C6.5", "accuracy"] = "C6.5@494"
        aliases["C6.5", "loss"] = "C6.5@403"
        # Simulate a validation peak in the common prefix for two branches.
        aliases["C6", "accuracy"] = aliases["C7", "accuracy"] = "C0@283"
        logits = {key: torch.tensor([[.8, .2], [.9, .1]], dtype=torch.float64).log()
                  for key in aliases.values()}
        logits["C0@283"] = torch.tensor([[.3, .7], [.01, .99]], dtype=torch.float64).log()
        targets = torch.tensor([0, 1])
        results = phase3.compare(logits, targets, aliases, "validation")
        rows = {(r["group"], r["selection"], r["method"], r["split"]): r for r in results}
        self.assertEqual(len(rows), 84)
        own_pair = rows["C6.5", "accuracy", "plus_own_loss", "validation"]
        self.assertEqual(own_pair["members"], "C6.5@494 + C6.5@403")
        self.assertEqual(own_pair["passes"], 2)
        self.assertEqual(len(results), len(rows))
        for r in results:
            if r["method"] == "scaled":
                self.assertEqual(r["temperature"], 1.5)
                self.assertEqual(r["corrected"] + r["introduced"], 0)
        mixture = rows["C0", "accuracy", "plus_peak", "validation"]
        self.assertAlmostEqual(mixture["loss"], -math.log(.55 * .545) / 2)
        self.assertEqual(mixture["corrected"], 1)
        self.assertEqual(rows["C6", "accuracy", "plus_peak", "validation"]["passes"], 1)
        self.assertEqual(rows["C0", "accuracy", "plus_last", "validation"]["passes"], 1)
        self.assertEqual(rows["C0–C9", "accuracy", "branches", "validation"]["passes"], 10)
        self.assertEqual(rows["C6.5–C9", "last", "branches", "validation"]["passes"], 4)
        self.assertIn("C0–C9", phase3.report(rows, "validation"))


if __name__ == "__main__":
    unittest.main()
