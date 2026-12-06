"""Business layer: revenue at risk, segmentation and prioritisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PLAYS: dict[str, dict[str, str]] = {
    "billing": {
        "play": "Payment recovery",
        "owner": "Billing operations",
        "channel": "email + in-app banner",
        "action": "Send a card-update link, retry the invoice after the update and offer a call if it fails again.",
    },
    "usage": {
        "play": "Re-engagement review",
        "owner": "Customer success manager",
        "channel": "email, then 30-minute call",
        "action": "Book a usage review, show the workflows they stopped using and agree on one success milestone.",
    },
    "support": {
        "play": "Support escalation",
        "owner": "Support lead",
        "channel": "personal email from support lead",
        "action": "Escalate open issues, confirm a resolution date and follow up personally once fixed.",
    },
    "plan": {
        "play": "Plan-fit review",
        "owner": "Account manager",
        "channel": "email + call",
        "action": "Review seats and features actually used and propose the plan that fits before renewal.",
    },
    "lifecycle": {
        "play": "Onboarding acceleration",
        "owner": "Onboarding specialist",
        "channel": "email + guided session",
        "action": "Run a guided setup session and share a 30-day adoption checklist.",
    },
    "profile": {
        "play": "Proactive health check",
        "owner": "Customer success manager",
        "channel": "email",
        "action": "Send a value recap with recent wins and offer a short roadmap call.",
    },
}
DEFAULT_PLAY = PLAYS["profile"]


@dataclass(frozen=True)
class SegmentPolicy:
    high_risk: float = 0.15  # roughly 5x the synthetic monthly base churn rate
    medium_risk: float = 0.06
    strategic_mrr: float = 1000.0
    core_mrr: float = 200.0


def revenue_at_risk(prob: np.ndarray | pd.Series | float, mrr: np.ndarray | pd.Series | float):
    """Expected monthly recurring revenue lost = churn probability x MRR."""
    prob = np.asarray(prob, dtype=float)
    mrr = np.asarray(mrr, dtype=float)
    if np.any((prob < 0) | (prob > 1)):
        raise ValueError("probabilities must be within [0, 1]")
    if np.any(mrr < 0):
        raise ValueError("MRR must be non-negative")
    result = prob * mrr
    return float(result) if result.ndim == 0 else result


def risk_band(p: float, policy: SegmentPolicy = SegmentPolicy()) -> str:
    if p >= policy.high_risk:
        return "High"
    if p >= policy.medium_risk:
        return "Medium"
    return "Low"


def value_tier(mrr: float, policy: SegmentPolicy = SegmentPolicy()) -> str:
    if mrr >= policy.strategic_mrr:
        return "Strategic"
    if mrr >= policy.core_mrr:
        return "Core"
    return "Long tail"


def segment(p: float, mrr: float, policy: SegmentPolicy = SegmentPolicy()) -> str:
    """Action segment combining risk and value.

    Save now   high risk, worth a human touch (Core or Strategic)
    Automate   high risk, long-tail value: automated, personalised outreach
    Watch      medium risk: nudge and monitor
    Healthy    low risk
    """
    band = risk_band(p, policy)
    if band == "High":
        return "Save now" if mrr >= policy.core_mrr else "Automate"
    if band == "Medium":
        return "Watch"
    return "Healthy"


def play_for(category: str | None) -> dict[str, str]:
    return PLAYS.get(category or "", DEFAULT_PLAY)


def enrich(scores: pd.DataFrame, policy: SegmentPolicy = SegmentPolicy()) -> pd.DataFrame:
    """Add revenue at risk, bands, segments and a priority rank to scored customers.

    Expects columns: customer_id, churn_probability, mrr and optionally primary_driver_category.
    """
    out = scores.copy()
    out["revenue_at_risk_monthly"] = revenue_at_risk(out["churn_probability"], out["mrr"])
    out["revenue_at_risk_annualized"] = out["revenue_at_risk_monthly"] * 12
    out["risk_band"] = [risk_band(p, policy) for p in out["churn_probability"]]
    out["value_tier"] = [value_tier(m, policy) for m in out["mrr"]]
    out["segment"] = [segment(p, m, policy) for p, m in zip(out["churn_probability"], out["mrr"], strict=False)]
    cats = out.get("primary_driver_category", pd.Series([None] * len(out), index=out.index))
    out["recommended_play"] = [play_for(c)["play"] for c in cats]
    out = out.sort_values("revenue_at_risk_monthly", ascending=False, kind="stable").reset_index(drop=True)
    out["priority_rank"] = np.arange(1, len(out) + 1)
    return out


def portfolio_kpis(enriched: pd.DataFrame) -> dict:
    total_mrr = float(enriched["mrr"].sum())
    rar = float(enriched["revenue_at_risk_monthly"].sum())
    return {
        "active_customers": int(len(enriched)),
        "total_mrr": round(total_mrr, 2),
        "expected_mrr_at_risk": round(rar, 2),
        "expected_mrr_at_risk_pct": round(rar / total_mrr, 4) if total_mrr else 0.0,
        "expected_churned_customers": round(float(enriched["churn_probability"].sum()), 1),
        "customers_by_segment": enriched["segment"].value_counts().to_dict(),
        "mrr_at_risk_by_segment": enriched.groupby("segment")["revenue_at_risk_monthly"].sum().round(2).to_dict(),
    }
