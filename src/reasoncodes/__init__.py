"""reasoncodes: specific, per-applicant reason codes for machine-learning credit models."""

from .explain import Reason, Explanation, ReasonCoder, fit_reference
from .data import make_loans, FEATURES, REASON_TEXT
from .report import render_html

__all__ = [
    "Reason",
    "Explanation",
    "ReasonCoder",
    "fit_reference",
    "make_loans",
    "FEATURES",
    "REASON_TEXT",
    "render_html",
]
__version__ = "0.1.0"
