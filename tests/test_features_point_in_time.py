"""Point-in-time correctness: features at snapshot S must not change when we add
information that only became available at or after S."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from churnguard.generate import PLANS
from churnguard.pipeline import FEATURE_COLUMNS, run_pipeline

S = date(2024, 7, 1)
TS = pd.Timestamp


def _write(raw: Path, tables: dict[str, pd.DataFrame]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(raw / f"{name}.parquet", index=False)


def _base_tables() -> dict[str, pd.DataFrame]:
    customers = pd.DataFrame(
        {
            "customer_id": ["C1"],
            "company_name": ["Acme"],
            "contact_email": ["ops@acme.example.com"],
            "industry": ["Software"],
            "country": ["US"],
            "company_size": ["SMB"],
            "acquisition_channel": ["organic"],
            "signup_date": [TS("2024-01-15")],
        }
    )
    subscriptions = pd.DataFrame(
        {
            "subscription_id": ["S1", "S2"],
            "customer_id": ["C1", "C1"],
            "plan_id": ["growth", "starter"],
            "start_date": [TS("2024-01-15"), TS("2024-06-10")],
            "end_date": [TS("2024-06-10"), pd.NaT],
            "mrr": [149.0, 49.0],
            "end_reason": ["downgrade", None],
        }
    )
    invoices = pd.DataFrame(
        {
            "invoice_id": ["I1", "I2"],
            "customer_id": ["C1", "C1"],
            "subscription_id": ["S1", "S2"],
            "invoice_date": [TS("2024-05-15"), TS("2024-06-15")],
            "amount": [149.0, 49.0],
        }
    )
    payments = pd.DataFrame(
        {
            "payment_id": ["P1", "P2", "P3"],
            "invoice_id": ["I1", "I2", "I2"],
            "customer_id": ["C1", "C1", "C1"],
            "attempted_at": [TS("2024-05-15"), TS("2024-06-15"), TS("2024-06-18")],
            "amount": [149.0, 49.0, 49.0],
            "status": ["succeeded", "failed", "failed"],
            "failure_reason": [None, "card_declined", "card_declined"],
        }
    )
    # Weeks (Mondays). The week of 2024-06-24 ends on 2024-06-30 -> complete at S.
    weeks = pd.date_range("2024-01-15", "2024-06-24", freq="W-MON")
    usage = pd.DataFrame({"customer_id": "C1", "event_date": weeks, "event_type": "session", "event_count": 10})
    # T2 was opened just before S and is still unresolved as of S.
    tickets = pd.DataFrame(
        {
            "ticket_id": ["T1", "T2"],
            "customer_id": ["C1", "C1"],
            "created_at": [TS("2024-06-01 10:00"), TS("2024-06-29 09:00")],
            "category": ["bug", "billing"],
            "priority": ["high", "normal"],
            "subject": ["Dashboard broken again, team cannot work", "Question about my latest invoice"],
            "first_response_hours": [2.0, 50.0],
            "resolved_at": [TS("2024-06-03 10:00"), pd.NaT],
            "csat_score": pd.array([2, None], dtype="Int64"),
        }
    )
    return {
        "customers": customers,
        "plans": PLANS.copy(),
        "subscriptions": subscriptions,
        "invoices": invoices,
        "payments": payments,
        "usage_events": usage,
        "support_tickets": tickets,
    }


def _features(tmp_path: Path, tables: dict[str, pd.DataFrame], name: str) -> pd.Series:
    raw = tmp_path / name / "raw"
    _write(raw, tables)
    df = run_pipeline(raw, tmp_path / name / "wh.duckdb", dates=[S])
    assert len(df) == 1
    return df.iloc[0]


def test_hand_computed_features(tmp_path):
    f = _features(tmp_path, _base_tables(), "base")
    assert f["tenure_days"] == (S - date(2024, 1, 15)).days
    assert f["mrr"] == 49.0 and f["plan_tier"] == 0  # downgraded plan is the current one
    assert f["downgrades_90d"] == 1
    # complete weeks starting on/after S-30 (2024-06-01): 06-03, 06-10, 06-17, 06-24
    assert f["sessions_30d"] == 40
    assert f["payment_failures_30d"] == 2
    assert f["open_unpaid_invoices"] == 1  # I2 never succeeded before S
    assert f["tickets_90d"] == 2 and f["open_tickets"] == 1
    assert f["negative_tickets_90d"] == 1  # sentiment proxy flags T1 only
    assert f["low_csat_tickets_90d"] == 1
    assert f["avg_csat_90d"] == pytest.approx(2.0)
    assert f["days_since_last_activity"] == 0
    assert f["churned_30d"] == 0


def test_future_information_does_not_leak(tmp_path):
    base = _base_tables()
    before = _features(tmp_path, base, "before")

    leaky = {k: v.copy() for k, v in base.items()}
    # 1) an incomplete week that straddles the snapshot (starts 2024-07-01) and later weeks
    future_weeks = pd.DataFrame(
        {
            "customer_id": "C1",
            "event_date": pd.date_range("2024-07-01", periods=4, freq="W-MON"),
            "event_type": "session",
            "event_count": 10_000,
        }
    )
    leaky["usage_events"] = pd.concat([leaky["usage_events"], future_weeks], ignore_index=True)
    # 2) a payment that succeeds after the snapshot
    leaky["payments"] = pd.concat(
        [
            leaky["payments"],
            pd.DataFrame(
                {
                    "payment_id": ["P4"],
                    "invoice_id": ["I2"],
                    "customer_id": ["C1"],
                    "attempted_at": [TS("2024-07-02")],
                    "amount": [49.0],
                    "status": ["succeeded"],
                    "failure_reason": [None],
                }
            ),
        ],
        ignore_index=True,
    )
    # 3) T2 gets resolved and rated 1/5 after S, and a brand-new angry ticket arrives after S
    tix = leaky["support_tickets"]
    tix.loc[tix.ticket_id == "T2", "resolved_at"] = TS("2024-07-03 09:00")
    tix["csat_score"] = pd.array([2, 1], dtype="Int64")
    extra = pd.DataFrame(
        {
            "ticket_id": ["T3"],
            "customer_id": ["C1"],
            "created_at": [TS("2024-07-05 09:00")],
            "category": ["account"],
            "priority": ["urgent"],
            "subject": ["Want to cancel our subscription"],
            "first_response_hours": [1.0],
            "resolved_at": [TS("2024-07-06 09:00")],
            "csat_score": pd.array([1], dtype="Int64"),
        }
    )
    leaky["support_tickets"] = pd.concat([tix, extra], ignore_index=True)
    # 4) a plan change after S and the customer churning later
    subs = leaky["subscriptions"]
    subs.loc[subs.subscription_id == "S2", ["end_date", "end_reason"]] = [TS("2024-07-20"), "churn"]

    after = _features(tmp_path, leaky, "after")

    for col in FEATURE_COLUMNS:
        b, a = before[col], after[col]
        if pd.isna(b):
            assert pd.isna(a), col
        else:
            assert a == pytest.approx(b), f"{col} changed: {b} -> {a}"
    # the label is the only column allowed to look forward
    assert after["churned_30d"] == 1 and before["churned_30d"] == 0


def test_open_ticket_counted_until_resolved(tmp_path):
    tables = _base_tables()
    tables["support_tickets"].loc[0, "resolved_at"] = TS("2024-07-10")
    f = _features(tmp_path, tables, "open")
    assert f["open_tickets"] == 2
    assert pd.isna(f["avg_csat_90d"])  # rating only exists after resolution
    assert f["low_csat_tickets_90d"] == 0
