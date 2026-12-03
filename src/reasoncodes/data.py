"""Synthetic loan data for demos and tests. No real consumer data is included."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "credit_utilization",
    "debt_to_income",
    "months_since_delinquency",
    "credit_history_years",
    "recent_inquiries",
    "annual_income",
    "loan_to_income",
]

REASON_TEXT = {
    "credit_utilization": "Proportion of revolving balances to credit limits is too high",
    "debt_to_income": "Income insufficient for amount of existing debt obligations",
    "months_since_delinquency": "Delinquent past or present credit obligations",
    "credit_history_years": "Length of credit history is too short",
    "recent_inquiries": "Too many recent inquiries for new credit",
    "annual_income": "Income insufficient for amount of credit requested",
    "loan_to_income": "Amount of credit requested is too high relative to income",
}


def make_loans(n: int = 5000, seed: int = 7) -> pd.DataFrame:
    """Generate ``n`` synthetic loan applications with a ``default`` label.

    The data-generating process contains a real interaction (high utilization
    hurts more when debt-to-income is also high) so that non-linear models have
    something to find and the explanation fidelity check is meaningful.
    """
    rng = np.random.default_rng(seed)
    util = rng.beta(2, 3, n)
    dti = np.clip(rng.normal(0.32, 0.12, n), 0.02, 0.9)
    delinq = np.where(rng.random(n) < 0.35, rng.integers(1, 60, n), 120).astype(float)
    hist = np.clip(rng.gamma(4, 3, n), 0.5, 40)
    inq = rng.poisson(1.2, n).astype(float)
    income = np.clip(rng.lognormal(11.0, 0.45, n), 15000, 400000)
    amount = np.clip(rng.lognormal(9.6, 0.6, n), 1000, 80000)
    lti = amount / income

    z = (
        -3.1
        + 2.4 * util
        + 3.0 * dti
        - 0.012 * delinq
        - 0.045 * hist
        + 0.22 * inq
        - 0.35 * np.log(income / 60000)
        + 1.6 * lti
        + 3.5 * np.clip(util - 0.6, 0, None) * np.clip(dti - 0.4, 0, None) * 10
    )
    p = 1 / (1 + np.exp(-z))
    default = (rng.random(n) < p).astype(int)
    return pd.DataFrame(
        {
            "credit_utilization": util.round(4),
            "debt_to_income": dti.round(4),
            "months_since_delinquency": delinq,
            "credit_history_years": hist.round(2),
            "recent_inquiries": inq,
            "annual_income": income.round(0),
            "loan_to_income": lti.round(4),
            "default": default,
        }
    )
