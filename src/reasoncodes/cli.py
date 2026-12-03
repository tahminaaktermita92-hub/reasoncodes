"""Command line: ``reasoncodes demo`` and ``reasoncodes explain``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES, REASON_TEXT, make_loans
from .explain import ReasonCoder, fit_reference
from .report import render_html


def _train(df: pd.DataFrame, features, label: str, model: str, seed: int):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = df[list(features)].to_numpy(float), df[label].to_numpy(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    if model == "logistic":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    else:
        clf = GradientBoostingClassifier(random_state=seed)
    clf.fit(Xtr, ytr)
    auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    return clf, Xtr, Xte, yte, float(auc)


def _run(df, features, label, reason_text, args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clf, Xtr, Xte, yte, auc = _train(df, features, label, args.model, args.seed)
    reference = fit_reference(Xtr, clf.predict_proba(Xtr)[:, 1], features)
    coder = ReasonCoder(clf, features, reference, reason_text)
    p = clf.predict_proba(Xte)[:, 1]
    declined = np.where(p >= args.threshold)[0]
    fid = coder.fidelity(Xte[: min(len(Xte), 300)])

    rows = []
    for i in declined:
        e = coder.explain(Xte[i], top_k=args.top_k)
        row = {"row": int(i), "probability_of_default": round(e.probability, 4)}
        for k, r in enumerate(e.reasons, 1):
            row[f"reason_{k}"] = r.text
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "reason_codes.csv", index=False)

    if len(declined):
        worst = int(declined[np.argmax(p[declined])])
        e = coder.explain(Xte[worst], top_k=args.top_k)
        (out / "decision_explanation.html").write_text(
            render_html(e, "Declined", applicant_id=f"row {worst}", model_name=args.model, threshold=args.threshold),
            encoding="utf-8",
        )
        (out / "decision_explanation.json").write_text(json.dumps(e.to_dict(), indent=2), encoding="utf-8")
    summary = {
        "model": args.model,
        "test_auc": round(auc, 4),
        "threshold": args.threshold,
        "test_rows": int(len(Xte)),
        "declined": int(len(declined)),
        "explanation_fidelity": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fid.items()},
        "reference_profile": reference,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out / 'reason_codes.csv'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reasoncodes", description="Reason codes for ML credit models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", choices=["gbm", "logistic"], default="gbm")
        p.add_argument("--threshold", type=float, default=0.35, help="decline when P(default) >= threshold")
        p.add_argument("--top-k", type=int, default=4)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--out", default="reasoncodes_out")

    d = sub.add_parser("demo", help="run on synthetic loan data")
    d.add_argument("--rows", type=int, default=5000)
    common(d)

    e = sub.add_parser("explain", help="train on your CSV and write reason codes for declined rows")
    e.add_argument("csv")
    e.add_argument("--label", required=True, help="0/1 column, 1 = default")
    e.add_argument("--features", help="comma-separated feature columns (default: all numeric except label)")
    e.add_argument("--reason-text", help="JSON file mapping feature -> adverse-action statement")
    common(e)

    args = ap.parse_args(argv)
    if args.cmd == "demo":
        return _run(make_loans(args.rows, args.seed), FEATURES, "default", REASON_TEXT, args)
    df = pd.read_csv(args.csv)
    if args.features:
        features = [c.strip() for c in args.features.split(",")]
    else:
        features = [c for c in df.select_dtypes("number").columns if c != args.label]
    text = json.loads(Path(args.reason_text).read_text(encoding="utf-8")) if args.reason_text else {}
    return _run(df.dropna(subset=features + [args.label]), features, args.label, text, args)


if __name__ == "__main__":
    raise SystemExit(main())
