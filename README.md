# reasoncodes

Specific, per-applicant reason codes for machine-learning credit models.

When a lender declines an application, U.S. law (the Equal Credit Opportunity Act and Regulation B) requires a statement of the specific, principal reasons. The Consumer Financial Protection Bureau has said this applies in full when the decision comes from a complex model (Circular 2023-03): a lender cannot fall back on a generic checklist if it does not reflect what the model actually scored. Gradient-boosted models predict default better than scorecards, but they do not hand you reasons.

`reasoncodes` takes any model that outputs a probability of default and returns, for each applicant:

- the ranked factors that pushed that applicant's risk above an acceptable reference profile,
- a plain-language statement for each factor,
- a measure of how much of the decision those single-factor reasons actually explain, and
- a self-contained HTML page a reviewer or loan officer can read.

## Install

```
pip install .
```

Requires Python 3.9+, NumPy, pandas and scikit-learn.

## Quick start

```
reasoncodes demo --out out
```

This trains a gradient-boosting model on synthetic loan data, then writes:

| File | Content |
|---|---|
| `out/summary.json` | test AUC, number declined, reference profile, explanation fidelity |
| `out/reason_codes.csv` | up to four reasons for every declined applicant |
| `out/decision_explanation.html` | visual explanation of one declined application |
| `out/decision_explanation.json` | the same explanation as data |

Example of one explanation from the demo (synthetic applicant):

```
probability_of_default: 0.966   reference: 0.050
1. Income insufficient for amount of credit requested          (21% of adverse factors)
2. Delinquent past or present credit obligations               (19%)
3. Amount of credit requested is too high relative to income   (18%)
```

On your own data:

```
reasoncodes explain loans.csv --label default --features dti,utilization,inquiries --reason-text reasons.json --out out
```

## Use from Python

```python
from reasoncodes import ReasonCoder, fit_reference

p = model.predict_proba(X_train)[:, 1]
reference = fit_reference(X_train, p, feature_names)        # median of the lowest-risk 20%
coder = ReasonCoder(model, feature_names, reference, reason_text)

e = coder.explain(x_applicant, top_k=4)
for r in e.reasons:
    print(r.text, round(r.share, 2))

coder.fidelity(X_test)   # {'explained_share': 0.97, 'mean_abs_interaction_gap': 0.04, ...}
```

`model` can be any object with `predict_proba`, or any function returning P(default).

## How it works

For applicant `x` and reference profile `r`, the contribution of feature `j` is the change in log-odds of default when only that feature moves between the reference value and the applicant's value, averaged over both directions (starting from `r` and starting from `x`).

- For logistic regression and scorecards this is exactly `coefficient × (x_j − r_j)`, and the contributions add up to the whole gap between applicant and reference.
- For non-linear models the two-sided average is a first-order approximation of Shapley values. Whatever the single-factor contributions do not explain is reported as `interaction_gap`, per applicant, and summarised by `fidelity()`.

Only factors that raise risk relative to the reference can become reasons, and factors that account for under 5% of the adverse total are dropped so a notice never lists something that barely mattered.

The reference profile is a policy choice. `fit_reference` gives a reasonable default; you can pass your own.

## Limits

- This is a research tool. It is not legal advice and has not been reviewed by a regulator. Whether a set of reasons satisfies Regulation B is a decision for the lender and its counsel.
- If `fidelity()` reports a low `explained_share`, the model relies heavily on interactions and single-factor reasons would not describe it accurately. Treat that as a finding about the model.
- Strongly correlated features share credit in ways that depend on the reference profile.
- The bundled data is synthetic. No results here describe real borrowers.

## Tests

```
python -m unittest discover -s tests
```

## License

MIT
