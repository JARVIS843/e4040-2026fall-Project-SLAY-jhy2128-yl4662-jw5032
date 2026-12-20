"""Tests for the two-step schedules, mixtures, dependencies and recovery."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import plateau as study
import followup_queue as queue


class ProtocolTests(unittest.TestCase):
    def test_full_schedules(self):
        self.assertEqual(list(study.NEW), ["C7", "C8", "C9"])
        self.assertEqual(queue.ORDER, ("C7", "C8", "C9", "phase3"))
        for case in study.NEW:
            for t in range(1, 301):
                self.assertEqual(study.schedule(case, t), study.protocol.schedule("C0", t))
            for t in range(301, 501):
                q, lr = study.schedule(case, t)
                self.assertEqual(q, .4 if t <= 400 else .3)
                self.assertAlmostEqual(lr, .01 if t <= (350 if case == "C8" else 375) else .001)
        self.assertEqual([t for t in range(1, 501) if study.schedule("C6.5", t) != study.schedule("C8", t)],
                         list(range(351, 376)))

    def test_run_provenance_and_switches(self):
        self.assertEqual(study.schedule("C6", 301)[0], .4)
        self.assertEqual(study.schedule("C6", 400)[0], .4)
        self.assertNotIn("C6", queue.ORDER)
        self.assertNotIn("C6.5", queue.ORDER)
        for case in ("C6.5", *study.NEW):
            self.assertNotEqual(study.folder(case, False), study.original.folder(case, False))
            self.assertEqual(study.schedule(case, 400)[0], .40)
            self.assertEqual(study.schedule(case, 401)[0], .30)
        self.assertEqual(study.handoff_path(False).parent, study.folder("C6.5", False))
        self.assertNotEqual(study.handoff_path(False).parent, study.folder("C6", False))
        parent = {"selected": {"loss": {"epoch": 252}, "accuracy": {"epoch": 283}}}
        for case in study.NEW:
            cfg = study.config(case, torch.device("cpu"), False, parent, "abc")
            self.assertEqual(cfg["config"]["survival_time_schedule"]["steps"],
                             [{"epoch": 301, "value": .4}, {"epoch": 401, "value": .3}])
            self.assertEqual(cfg["resume_case"], "C6.5" if case == "C8" else "C0")
            self.assertEqual(cfg["resume_epoch"], 350 if case == "C8" else 300)
            self.assertEqual(cfg["protocol"], "two_step_plateau")
            self.assertEqual(cfg["config"]["survival_end"], .3)
            self.assertEqual(cfg["config"]["drops"], [250, 350 if case == "C8" else 375])
            self.assertEqual((cfg["teacher"] or {}).get("epochs"),
                             {"C7": [283], "C9": [252, 283]}.get(case))
            self.assertNotIn(".archive", str(study.folder(case, False)))

    def test_teachers(self):
        self.assertEqual(study.TEACHERS, {"C7": ("accuracy",), "C9": ("loss", "accuracy")})
        for case in study.NEW:
            for t, w in [(300, 0.), (301, .15), (350, .15), (351, .149), (400, .10),
                         (450, .05), (499, .001), (500, 0.)]:
                self.assertAlmostEqual(study.teacher_weight(case, t), w if case in ("C7", "C9") else 0.)
        x = torch.tensor([[7., -2., 1.], [-6., 1., 8.]])
        outputs = study.ensemble_logits([lambda a: a, lambda a: -a], x, 2.)
        expected = ((x/2).softmax(1) + (-x/2).softmax(1)) / 2
        torch.testing.assert_close((outputs/2).softmax(1), expected)
        self.assertFalse(torch.allclose(expected, torch.zeros_like(x).softmax(1)))

    def test_local_smoke_checkpoints(self):
        if not all((study.folder(c, True) / "summary.json").exists() for c in study.NEW):
            self.skipTest("No completed local smoke queue")
        _, digest = queue.preflight(True)
        parent = study.run.load(study.folder("C0", True) / "shared.pt")
        handoff = study.run.load(study.handoff_path(True))
        for case in study.NEW:
            self.assertTrue(queue.verified(case, True, digest))
            state = study.run.load(study.folder(case, True) / "last.pt")
            prefix = handoff if case == "C8" else parent
            study.check_state(state, state["run_config"], 6, prefix["metrics"])
            self.assertEqual([r["final_survival"] for r in state["metrics"][3:]], [.4, .4, .3])
            self.assertAlmostEqual(state["metrics"][3]["expected_active_blocks"], 37.50)
            self.assertAlmostEqual(state["metrics"][-1]["expected_active_blocks"], 34.75)


class QueueTests(unittest.TestCase):
    def simulate(self, failures):
        calls = []
        def execute(case, *_):
            calls.append(case)
            if calls.count(case) <= failures.get(case, 0):
                raise RuntimeError("simulated interruption")
            return "ok"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            with patch.object(queue, "HERE", root), patch.object(queue, "execute", execute), \
                 patch.object(queue, "preflight", return_value=(7, "test")), patch.object(study, "verify_baseline", return_value="verified"), \
                 patch.object(queue, "verified", return_value=True), patch.object(queue, "publish"), \
                 redirect_stdout(io.StringIO()):
                code = queue.queue()
            return code, calls, queue.read(root / "logs/followup.json")

    def test_order_and_retry(self):
        code, calls, state = self.simulate({"C7": 1})
        self.assertEqual(calls, ["C7", "C7", "C8", "C9", "phase3"])
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "complete")

    def test_no_partial_inference(self):
        code, calls, state = self.simulate({"C8": 2})
        self.assertEqual(calls, ["C7", "C8", "C8", "C9"])
        self.assertEqual(code, 1)
        self.assertEqual(state["cases"]["phase3"]["status"], "blocked")
