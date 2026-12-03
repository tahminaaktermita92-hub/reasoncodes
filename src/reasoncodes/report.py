"""Self-contained HTML decision-explanation page (no JavaScript, no external assets)."""

from __future__ import annotations

from html import escape
from typing import Mapping, Optional

from .explain import Explanation

_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--muted:#5d6b7c;--line:#dfe4ea;--bad:#b3261e;--good:#1b6e3c;--bar:#e9edf2}
@media (prefers-color-scheme:dark){:root{--bg:#12161c;--card:#1a2029;--ink:#e8edf3;--muted:#9aa7b6;--line:#2c3542;--bad:#f2857d;--good:#6fcf97;--bar:#263040}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 12px}
.sub{color:var(--muted);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{flex:1 1 160px;border:1px solid var(--line);border-radius:8px;padding:12px}
.kpi b{display:block;font-size:24px}.kpi span{color:var(--muted);font-size:13px}
ol{margin:0;padding-left:20px}li{margin-bottom:10px}li small{color:var(--muted);display:block}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
th{color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.track{position:relative;height:14px;background:var(--bar);border-radius:3px;min-width:160px}
.track i{position:absolute;top:0;bottom:0;border-radius:3px}.track u{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
.bad{color:var(--bad)}.good{color:var(--good)}.note{color:var(--muted);font-size:13px}
"""


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.3f}".rstrip("0").rstrip(".")


def render_html(
    explanation: Explanation,
    decision: str,
    applicant_id: str = "",
    labels: Optional[Mapping[str, str]] = None,
    model_name: str = "",
    threshold: Optional[float] = None,
) -> str:
    """Render one decision as a standalone HTML page."""
    labels = dict(labels or {})
    e = explanation
    width = max((abs(v) for v in e.contributions.values()), default=1.0) or 1.0
    rows = []
    for name, c in sorted(e.contributions.items(), key=lambda kv: -kv[1]):
        pct = min(abs(c) / width, 1.0) * 50
        if c >= 0:
            bar = f'<i style="left:50%;width:{pct:.1f}%;background:var(--bad)"></i>'
            cls = "bad"
        else:
            bar = f'<i style="left:{50 - pct:.1f}%;width:{pct:.1f}%;background:var(--good)"></i>'
            cls = "good"
        rows.append(
            f"<tr><td>{escape(name)}</td><td class='num'>{_fmt(e.values.get(name, float('nan')))}</td>"
            f"<td><div class='track'><u></u>{bar}</div></td><td class='num {cls}'>{c:+.3f}</td></tr>"
        )
    if e.reasons:
        reasons = "".join(
            f"<li><b>{escape(r.text)}</b><small>{escape(r.feature)}: applicant {_fmt(r.value)} vs. reference "
            f"{_fmt(r.reference)} &middot; {r.share:.0%} of adverse factors</small></li>"
            for r in e.reasons
        )
        reasons = f"<ol>{reasons}</ol>"
    else:
        reasons = "<p class='note'>No feature raised this applicant's risk above the reference profile.</p>"
    thr = f"<div class='kpi'><b>{threshold:.1%}</b><span>Decision threshold</span></div>" if threshold is not None else ""
    dec_cls = "bad" if decision.lower().startswith(("decl", "den", "adverse")) else "good"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Decision explanation {escape(applicant_id)}</title><style>{_CSS}</style></head><body><main>
<h1>Credit decision explanation</h1>
<p class="sub">Applicant {escape(applicant_id) or "&mdash;"}{(" &middot; model " + escape(model_name)) if model_name else ""}</p>
<div class="card"><div class="kpis">
<div class="kpi"><b class="{dec_cls}">{escape(decision)}</b><span>Decision</span></div>
<div class="kpi"><b>{e.probability:.1%}</b><span>Estimated probability of default</span></div>
<div class="kpi"><b>{e.reference_probability:.1%}</b><span>Reference profile</span></div>{thr}
</div></div>
<div class="card"><h2>Principal reasons</h2>{reasons}</div>
<div class="card"><h2>All factors</h2>
<table><thead><tr><th>Factor</th><th style="text-align:right">Applicant value</th><th>Lowers risk &larr; &rarr; raises risk</th><th style="text-align:right">Log-odds</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">Contributions are changes in the log-odds of default relative to the reference profile.
Unexplained by single factors (interactions): {e.interaction_gap:+.3f} log-odds.</p></div>
</main></body></html>"""
