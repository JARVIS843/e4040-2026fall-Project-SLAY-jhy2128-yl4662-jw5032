"""Exercise queue failure handling in temporary directories without running the GPU."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import overnight


class QueueTests(unittest.TestCase):
    def simulate(self, failures):
        calls = []
        def execute(case, *args):
            calls.append(case)
            if calls.count(case) <= failures.get(case, 0):
                raise RuntimeError("simulated process failure")
            return 496
        with tempfile.TemporaryDirectory(dir=overnight.HERE) as tmp:
            base = Path(tmp)
            (base / "logs").mkdir()
            with patch.object(overnight, "HERE", base), patch.object(overnight, "execute", execute), \
                 patch.object(overnight, "preflight", return_value=(7, "example")), \
                 patch.object(overnight, "table"), contextlib.redirect_stdout(io.StringIO()):
                code = overnight.queue(False)
            return code, calls, overnight.read(base / "logs/overnight.json")

    def test_retry_then_progress(self):
        code, calls, state = self.simulate({"C2": 1})
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["C1", "C2", "C2", "C3", "C4", "C5"])
        self.assertEqual(state["status"], "complete")

    def test_bounded_failure(self):
        code, calls, state = self.simulate({"C3": 5})
        self.assertEqual(code, 1)
        self.assertEqual(calls, ["C1", "C2", "C3", "C3", "C4", "C5"])
        self.assertEqual(state["cases"]["C3"]["status"], "failed")
        self.assertEqual(state["cases"]["C5"]["status"], "complete")
        self.assertEqual(state["status"], "finished_with_errors")
