"""Prediction drift vs a baseline label distribution."""

from __future__ import annotations

from collections import Counter
from typing import Any


def drift_report(recent: list[str], baseline: list[str]) -> dict[str, Any]:
    r = Counter(recent)
    b = Counter(baseline)
    labels = sorted(set(r) | set(b))
    r_n = max(1, sum(r.values()))
    b_n = max(1, sum(b.values()))
    l1 = 0.0
    rows = []
    for lab in labels:
        rp = r[lab] / r_n
        bp = b[lab] / b_n
        delta = rp - bp
        l1 += abs(delta)
        rows.append({"label": lab, "recent": round(rp, 3), "baseline": round(bp, 3), "delta": round(delta, 3)})
    score = min(1.0, l1 / 2)
    return {
        "l1_distance": round(l1, 3),
        "drift_score": round(score, 3),
        "alert": score >= 0.25,
        "distribution": rows,
    }
