"""Run with ../.venv/bin/python -B -m unittest test_protocol from this directory."""
import math
import unittest

from protocol import CASES, FORK, END, schedule, treatment


class ProtocolTests(unittest.TestCase):
    def test_common_prefix(self):
        for case in CASES:
            for t in range(1, FORK + 1):
                self.assertEqual(schedule(case, t), schedule("C0", t))
                self.assertAlmostEqual(schedule(case, t)[0], .90 - .50 * (t - 1) / 499)
                self.assertAlmostEqual(schedule(case, t)[1], .1 if t <= 250 else .01)

    def test_endpoints_and_treatments(self):
        self.assertEqual(list(CASES), [f"C{i}" for i in range(6)])
        for case in CASES:
            series = [schedule(case, t) for t in range(1, END + 1)]
            # The cosine endpoint and the original multiplicative step differ by one ULP.
            self.assertTrue(all(q >= q1 and lr + math.ulp(lr) >= lr1 for (q, lr), (q1, lr1)
                                in zip(series, series[1:])))
            self.assertAlmostEqual(series[-1][0], .40)
            self.assertAlmostEqual(series[-1][1], .001)
            self.assertEqual(treatment(case)["distillation"], case in {"C4", "C5"})
            plateau = case in {"C1", "C3", "C5"}
            cosine = case in {"C2", "C3", "C5"}
            self.assertAlmostEqual(series[349][0], (series[299][0] + .4) / 2
                                   if plateau else .9 - .5 * 349 / 499)
            self.assertAlmostEqual(series[399][0], .4 if plateau else .9 - .5 * 399 / 499)
            self.assertAlmostEqual(series[349][1], .01)
            self.assertAlmostEqual(series[374][1], .0055 if cosine else .01)
            self.assertAlmostEqual(series[399][1], .001)
            if cosine:
                self.assertGreater(series[375][1], .001)
            else:
                self.assertAlmostEqual(series[375][1], .001)

    def test_paired_interventions(self):
        for t in range(1, END + 1):
            self.assertEqual(schedule("C0", t), schedule("C4", t))
            self.assertEqual(schedule("C3", t), schedule("C5", t))
            self.assertEqual(schedule("C3", t), (schedule("C1", t)[0], schedule("C2", t)[1]))


if __name__ == "__main__":
    unittest.main()
