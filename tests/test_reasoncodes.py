import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from reasoncodes import FEATURES, REASON_TEXT, ReasonCoder, fit_reference, make_loans, render_html  # noqa: E402
from reasoncodes.cli import main  # noqa: E402


def linear_model(coef, intercept):
    coef = np.asarray(coef, float)
    return lambda X: 1 / (1 + np.exp(-(np.asarray(X) @ coef + intercept)))


class LinearExactness(unittest.TestCase):
    def setUp(self):
        self.coef = [2.0, -1.0, 0.5]
        self.ref = {"a": 0.0, "b": 1.0, "c": 2.0}
        self.coder = ReasonCoder(linear_model(self.coef, -1.0), ["a", "b", "c"], self.ref, {"a": "A too high"})

    def test_contributions_equal_coef_times_delta(self):
        x = [1.5, 0.0, 2.0]
        c, zx, zr = self.coder.contributions(x)
        np.testing.assert_allclose(c, [3.0, 1.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(zx - zr, c.sum(), places=9)

    def test_reasons_ranked_and_only_adverse(self):
        e = self.coder.explain([1.5, 0.0, 5.0 - 9.0])  # c lowers risk
        self.assertEqual([r.feature for r in e.reasons], ["a", "b"])
        self.assertEqual(e.reasons[0].text, "A too high")
        self.assertAlmostEqual(sum(r.share for r in e.reasons), 1.0, places=9)
        self.assertAlmostEqual(e.interaction_gap, 0.0, places=9)

    def test_reference_applicant_has_no_reasons(self):
        e = self.coder.explain([0.0, 1.0, 2.0])
        self.assertEqual(e.reasons, [])
        self.assertAlmostEqual(e.probability, e.reference_probability)

    def test_excluded_and_top_k(self):
        coder = ReasonCoder(linear_model(self.coef, -1.0), ["a", "b", "c"], self.ref, excluded=["a"])
        e = coder.explain([1.5, 0.0, 4.0], top_k=1)
        self.assertEqual([r.feature for r in e.reasons], ["b"])

    def test_min_share_drops_trivial_reasons(self):
        e = self.coder.explain([5.0, 0.99, 2.0], min_share=0.05)
        self.assertEqual([r.feature for r in e.reasons], ["a"])

    def test_fidelity_is_one_for_linear(self):
        X = np.random.default_rng(0).normal(size=(50, 3))
        self.assertAlmostEqual(self.coder.fidelity(X)["explained_share"], 1.0, places=6)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            ReasonCoder(linear_model(self.coef, 0), ["a", "b", "c"], {"a": 0})
        with self.assertRaises(ValueError):
            self.coder.explain([1, 2])
        with self.assertRaises(TypeError):
            ReasonCoder(42, ["a"], {"a": 0})


class NonLinear(unittest.TestCase):
    def test_interaction_gap_reported(self):
        f = lambda X: 1 / (1 + np.exp(-(3 * np.asarray(X)[:, 0] * np.asarray(X)[:, 1] - 1)))
        coder = ReasonCoder(f, ["u", "v"], {"u": 0.0, "v": 0.0})
        e = coder.explain([1.0, 1.0])
        # symmetric interaction: each feature gets half of the 3.0 gap, nothing left over
        self.assertAlmostEqual(e.contributions["u"], 1.5, places=6)
        self.assertAlmostEqual(e.contributions["v"], 1.5, places=6)
        self.assertAlmostEqual(e.interaction_gap, 0.0, places=6)

    def test_gbm_end_to_end(self):
        from sklearn.ensemble import GradientBoostingClassifier

        df = make_loans(1500, seed=1)
        X, y = df[FEATURES].to_numpy(float), df["default"].to_numpy()
        clf = GradientBoostingClassifier(n_estimators=40, random_state=0).fit(X, y)
        p = clf.predict_proba(X)[:, 1]
        ref = fit_reference(X, p, FEATURES)
        coder = ReasonCoder(clf, FEATURES, ref, REASON_TEXT)
        worst = X[int(np.argmax(p))]
        e = coder.explain(worst)
        self.assertGreater(e.probability, e.reference_probability)
        self.assertTrue(1 <= len(e.reasons) <= 4)
        self.assertTrue(all(r.contribution > 0 for r in e.reasons))
        self.assertEqual(sorted((r.contribution for r in e.reasons), reverse=True), [r.contribution for r in e.reasons])
        html = render_html(e, "Declined", applicant_id="t-1")
        self.assertIn(e.reasons[0].text, html)
        self.assertIn("<!doctype html>", html)
        fid = coder.fidelity(X[:100])
        self.assertTrue(0.3 < fid["explained_share"] <= 1.0)


class Reference(unittest.TestCase):
    def test_fit_reference_uses_low_risk_rows(self):
        X = np.array([[1.0], [2.0], [3.0], [100.0], [200.0]])
        p = np.array([0.01, 0.02, 0.03, 0.9, 0.95])
        self.assertEqual(fit_reference(X, p, ["x"], quantile=0.6), {"x": 2.0})
        with self.assertRaises(ValueError):
            fit_reference(X, p[:2], ["x"])


class Cli(unittest.TestCase):
    def test_demo_writes_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(main(["demo", "--rows", "1200", "--model", "logistic", "--out", d]), 0)
            for name in ("summary.json", "reason_codes.csv", "decision_explanation.html"):
                self.assertTrue(os.path.exists(os.path.join(d, name)), name)


if __name__ == "__main__":
    unittest.main()
