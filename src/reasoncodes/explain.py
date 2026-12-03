"""Per-applicant reason codes for any probability-of-default model.

Method
------
For one applicant ``x`` and a *reference applicant* ``r`` (a profile the lender
treats as acceptable, e.g. the median of its lowest-risk approved accounts),
the contribution of feature ``j`` is the change in the model's log-odds of
default when only that feature is moved from the reference value to the
applicant's value:

    c_j = logit(p(r with x_j)) - logit(p(r))          ("from reference")

and, to stay honest for models with interactions, the mirror image

    c'_j = logit(p(x)) - logit(p(x with r_j))         ("to reference")

The reported contribution is the average of the two. For a linear model in
log-odds (logistic regression, scorecards) both are exactly
``coef_j * (x_j - r_j)`` and the contributions add up to the full gap between
applicant and reference. For non-linear models (gradient boosting, random
forests) the two-sided average is a first-order Shapley approximation; the
unexplained remainder is reported as ``interaction_gap`` so that a reviewer
can see how much of the decision is *not* captured by single-feature reasons.

Only features that push the applicant's risk *above* the reference are
eligible to be adverse-action reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

_EPS = 1e-9


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class Reason:
    """One adverse-action reason."""

    feature: str
    text: str
    value: float
    reference: float
    contribution: float  # log-odds of default added by this feature
    share: float  # share of all risk-increasing contributions (0..1)


@dataclass
class Explanation:
    """Explanation of one decision."""

    probability: float
    reference_probability: float
    reasons: List[Reason]
    contributions: Dict[str, float]
    interaction_gap: float  # log-odds not explained by single-feature effects
    values: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "probability_of_default": round(self.probability, 6),
            "reference_probability": round(self.reference_probability, 6),
            "interaction_gap_logodds": round(self.interaction_gap, 6),
            "reasons": [
                {
                    "rank": i + 1,
                    "feature": r.feature,
                    "reason": r.text,
                    "applicant_value": r.value,
                    "reference_value": r.reference,
                    "logodds_contribution": round(r.contribution, 6),
                    "share_of_adverse_factors": round(r.share, 4),
                }
                for i, r in enumerate(self.reasons)
            ],
        }


def fit_reference(
    X: np.ndarray,
    probabilities: np.ndarray,
    feature_names: Sequence[str],
    quantile: float = 0.2,
) -> Dict[str, float]:
    """Build a reference applicant: the median of the lowest-risk ``quantile`` of X.

    ``probabilities`` are the model's predicted default probabilities for ``X``.
    """
    X = np.asarray(X, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if X.shape[0] != probabilities.shape[0]:
        raise ValueError("X and probabilities must have the same number of rows")
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    cut = np.quantile(probabilities, quantile)
    best = X[probabilities <= cut]
    return {name: float(np.median(best[:, j])) for j, name in enumerate(feature_names)}


class ReasonCoder:
    """Turn a default-probability model into ranked, plain-language reasons.

    Parameters
    ----------
    predict_proba:
        Callable taking a 2-D array and returning P(default) as a 1-D array, or a
        fitted scikit-learn style classifier (its ``predict_proba[:, 1]`` is used).
    feature_names:
        Column order expected by the model.
    reference:
        Mapping feature -> reference value (see :func:`fit_reference`).
    reason_text:
        Mapping feature -> plain-language adverse-action statement. Features
        without text fall back to the feature name.
    excluded:
        Features that must never be offered as a reason (for example a
        model input kept only for monitoring).
    """

    def __init__(
        self,
        predict_proba,
        feature_names: Sequence[str],
        reference: Mapping[str, float],
        reason_text: Optional[Mapping[str, str]] = None,
        excluded: Sequence[str] = (),
    ) -> None:
        if hasattr(predict_proba, "predict_proba"):
            model = predict_proba
            self._predict: Callable[[np.ndarray], np.ndarray] = lambda X: np.asarray(model.predict_proba(X))[:, 1]
        elif callable(predict_proba):
            self._predict = lambda X: np.asarray(predict_proba(X), dtype=float).reshape(-1)
        else:
            raise TypeError("predict_proba must be a callable or expose .predict_proba")
        self.feature_names = list(feature_names)
        missing = [f for f in self.feature_names if f not in reference]
        if missing:
            raise ValueError(f"reference is missing features: {missing}")
        self.reference = np.array([float(reference[f]) for f in self.feature_names])
        self.reason_text = dict(reason_text or {})
        self.excluded = set(excluded)

    # ------------------------------------------------------------------
    def contributions(self, x: Sequence[float]) -> tuple[np.ndarray, float, float]:
        """Return (per-feature log-odds contributions, logit(p(x)), logit(p(ref)))."""
        x = np.asarray(x, dtype=float).reshape(-1)
        k = len(self.feature_names)
        if x.shape[0] != k:
            raise ValueError(f"expected {k} features, got {x.shape[0]}")
        r = self.reference
        # batch: [x, r, r with x_j (k rows), x with r_j (k rows)]
        batch = np.empty((2 + 2 * k, k))
        batch[0], batch[1] = x, r
        for j in range(k):
            a = r.copy(); a[j] = x[j]
            b = x.copy(); b[j] = r[j]
            batch[2 + j] = a
            batch[2 + k + j] = b
        z = _logit(self._predict(batch))
        zx, zr = z[0], z[1]
        from_ref = z[2 : 2 + k] - zr
        to_ref = zx - z[2 + k :]
        return 0.5 * (from_ref + to_ref), float(zx), float(zr)

    def explain(self, x: Sequence[float], top_k: int = 4, min_share: float = 0.05) -> Explanation:
        """Explain one applicant.

        ``top_k`` defaults to 4, the number of principal reasons customarily
        disclosed on U.S. adverse-action notices. Reasons that account for less
        than ``min_share`` of the risk-increasing total are dropped so that a
        notice never lists a factor that barely mattered.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        c, zx, zr = self.contributions(x)
        adverse_total = float(sum(v for f, v in zip(self.feature_names, c) if v > 0 and f not in self.excluded))
        order = np.argsort(-c)
        reasons: List[Reason] = []
        for j in order:
            name = self.feature_names[j]
            if c[j] <= 0 or name in self.excluded:
                continue
            share = c[j] / adverse_total if adverse_total > 0 else 0.0
            if share < min_share:
                continue
            reasons.append(
                Reason(
                    feature=name,
                    text=self.reason_text.get(name, name),
                    value=float(x[j]),
                    reference=float(self.reference[j]),
                    contribution=float(c[j]),
                    share=float(share),
                )
            )
            if len(reasons) >= top_k:
                break
        p = 1 / (1 + np.exp(-zx))
        pr = 1 / (1 + np.exp(-zr))
        return Explanation(
            probability=float(p),
            reference_probability=float(pr),
            reasons=reasons,
            contributions={n: float(v) for n, v in zip(self.feature_names, c)},
            interaction_gap=float((zx - zr) - c.sum()),
            values={n: float(v) for n, v in zip(self.feature_names, x)},
        )

    def explain_many(self, X: np.ndarray, top_k: int = 4, min_share: float = 0.05) -> List[Explanation]:
        return [self.explain(row, top_k=top_k, min_share=min_share) for row in np.asarray(X, dtype=float)]

    # ------------------------------------------------------------------
    def fidelity(self, X: np.ndarray) -> dict:
        """How well single-feature reasons account for the model on ``X``.

        Returns the mean absolute interaction gap (log-odds) and the share of
        the applicant-vs-reference gap that the contributions explain. A linear
        model scores 1.0; a low value warns that reason codes alone would not
        accurately describe the factors actually scored.
        """
        gaps, totals = [], []
        for row in np.asarray(X, dtype=float):
            c, zx, zr = self.contributions(row)
            gaps.append(abs((zx - zr) - c.sum()))
            totals.append(abs(zx - zr))
        gaps, totals = np.array(gaps), np.array(totals)
        explained = 1 - gaps.sum() / max(totals.sum(), _EPS)
        return {
            "n": int(len(gaps)),
            "mean_abs_interaction_gap": float(gaps.mean()),
            "explained_share": float(explained),
        }
