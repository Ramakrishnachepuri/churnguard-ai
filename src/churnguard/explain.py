"""Per-customer explanations: which features push this customer's churn risk up.

With LightGBM we use its built-in TreeSHAP (``pred_contrib=True``), which returns
exact SHAP values in log-odds space without needing the ``shap`` package. With the
scikit-learn fallback we use a baseline-substitution contribution: how much the raw
score drops when one feature is replaced by its training median.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from churnguard.model import ChurnModel

# feature -> (category, human readable template). {v} is the customer's value.
DRIVER_TEXT: dict[str, tuple[str, str]] = {
    "usage_trend_30d": ("usage", "Sessions changed {v:+.0%} vs the previous 30 days"),
    "usage_vs_6m_avg": ("usage", "Last-30-day usage at {v:.0%} of the customer's 6-month average"),
    "sessions_30d": ("usage", "Only {v:.0f} sessions in the last 30 days"),
    "sessions_90d": ("usage", "{v:.0f} sessions in the last 90 days"),
    "core_actions_30d": ("usage", "{v:.0f} core actions in the last 30 days"),
    "exports_30d": ("usage", "{v:.0f} report exports in the last 30 days"),
    "days_since_last_activity": ("usage", "{v:.0f} days since the last active week"),
    "active_weeks_8w": ("usage", "Active in {v:.0f} of the last 8 weeks"),
    "payment_failures_30d": ("billing", "{v:.0f} failed payment attempt(s) in the last 30 days"),
    "payment_failures_90d": ("billing", "{v:.0f} failed payment attempt(s) in the last 90 days"),
    "days_since_last_payment_failure": ("billing", "Last failed payment {v:.0f} day(s) ago"),
    "open_unpaid_invoices": ("billing", "{v:.0f} unpaid invoice(s) from the last 60 days"),
    "tickets_90d": ("support", "{v:.0f} support tickets in the last 90 days"),
    "negative_tickets_90d": ("support", "{v:.0f} negative-sentiment ticket(s) in the last 90 days"),
    "low_csat_tickets_90d": ("support", "{v:.0f} ticket(s) rated CSAT 1-2 in the last 90 days"),
    "avg_csat_90d": ("support", "Average CSAT {v:.1f}/5 over the last 90 days"),
    "open_tickets": ("support", "{v:.0f} support ticket(s) still open"),
    "downgrades_90d": ("plan", "Downgraded {v:.0f} time(s) in the last 90 days"),
    "upgrades_90d": ("plan", "Upgraded {v:.0f} time(s) in the last 90 days"),
    "plan_tier": ("profile", "Plan tier {v:.0f} (0 = Starter)"),
    "mrr": ("profile", "MRR ${v:,.0f}"),
    "tenure_days": ("lifecycle", "Customer for {v:.0f} days"),
    "company_size_code": ("profile", "Company size segment {v:.0f} (0 = SMB)"),
    "is_paid_search": ("profile", "Acquired via paid search"),
}


@dataclass
class Driver:
    feature: str
    category: str
    value: float | None
    contribution: float
    description: str


def contributions(model: ChurnModel, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row, per-feature contribution to the raw (log-odds) score."""
    Xf = X[model.features].astype(float)
    if model.backend == "lightgbm":
        contrib = model.booster.predict(Xf, pred_contrib=True)[:, :-1]  # drop bias column
        return pd.DataFrame(contrib, columns=model.features, index=X.index)
    base = model.raw_score(Xf)
    out = {}
    for feat in model.features:
        swapped = Xf.copy()
        swapped[feat] = model.reference.get(feat, np.nan)
        out[feat] = base - model.raw_score(swapped)
    return pd.DataFrame(out, index=X.index)


def describe(feature: str, value) -> str:
    category, template = DRIVER_TEXT.get(feature, ("other", feature + " = {v}"))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{feature} not available"
    if feature == "days_since_last_payment_failure" and value >= 999:
        return "No failed payments on record"
    try:
        return template.format(v=float(value))
    except (ValueError, TypeError):
        return f"{feature} = {value}"


def top_drivers(model: ChurnModel, X: pd.DataFrame, k: int = 3) -> list[list[Driver]]:
    """The ``k`` features that increase each customer's risk the most."""
    contrib = contributions(model, X)
    result = []
    for idx, row in contrib.iterrows():
        ranked = row[row > 0].sort_values(ascending=False).head(k)
        drivers = []
        for feat, c in ranked.items():
            value = X.at[idx, feat]
            value = None if pd.isna(value) else float(value)
            drivers.append(
                Driver(feat, DRIVER_TEXT.get(feat, ("other", ""))[0], value, float(c), describe(feat, value))
            )
        result.append(drivers)
    return result


def primary_category(drivers: list[Driver] | list[dict]) -> str | None:
    """Category of the strongest *actionable* driver.

    Static profile attributes (plan tier, MRR, company size, channel) explain risk but
    are not something a retention play can change, so they are skipped here.
    """
    for d in drivers:
        category = d["category"] if isinstance(d, dict) else d.category
        if category != "profile":
            return category
    return "profile" if drivers else None


def drivers_to_dicts(drivers: list[Driver]) -> list[dict]:
    return [asdict(d) for d in drivers]
