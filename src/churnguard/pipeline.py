"""DuckDB pipeline: raw -> staging -> features.

Layers
------
raw       Parquet landing files loaded 1:1 into DuckDB (no transformations).
staging   Typed, trimmed, de-duplicated tables plus a ticket sentiment proxy.
features  One row per (snapshot_date, customer_id) for every customer active at the
          snapshot, with point-in-time-correct features and a 30-day churn label.

Point-in-time rules (enforced in SQL and covered by tests):
  * every event used for a feature happened strictly before the snapshot date;
  * weekly usage rows are dated by week start, so a week is only counted once it has
    fully completed (week_start + 7 days <= snapshot);
  * CSAT is only known once a ticket is resolved, first-response time only once the
    first response was sent;
  * the current plan/MRR comes from the latest subscription that started before the
    snapshot, never from end dates that lie in the future;
  * the label (churn within the next 30 days) is the only column that looks forward.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

RAW_TABLES = ["customers", "plans", "subscriptions", "invoices", "payments", "usage_events", "support_tickets"]

NEGATIVE_TERMS = [
    "frustrat",
    "unacceptable",
    "broken",
    "disappoint",
    "cancel",
    "confus",
    "poor",
    "alternative",
    "too expensive",
    "failing",
    "critical",
    "competitor",
    "missing basic",
    "nobody explained",
]
POSITIVE_TERMS = ["thanks", "great", "love"]

FEATURE_COLUMNS = [
    "tenure_days",
    "mrr",
    "plan_tier",
    "company_size_code",
    "is_paid_search",
    "sessions_30d",
    "sessions_90d",
    "usage_trend_30d",
    "usage_vs_6m_avg",
    "core_actions_30d",
    "exports_30d",
    "days_since_last_activity",
    "active_weeks_8w",
    "payment_failures_30d",
    "payment_failures_90d",
    "days_since_last_payment_failure",
    "open_unpaid_invoices",
    "tickets_90d",
    "negative_tickets_90d",
    "low_csat_tickets_90d",
    "avg_csat_90d",
    "open_tickets",
    "downgrades_90d",
    "upgrades_90d",
]
LABEL = "churned_30d"


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path))


def load_raw(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    for name in RAW_TABLES:
        path = (raw_dir / f"{name}.parquet").as_posix()
        con.execute(f"CREATE OR REPLACE TABLE raw.{name} AS SELECT * FROM read_parquet('{path}')")


def _regex(terms: list[str]) -> str:
    return "|".join(terms)


def build_staging(con: duckdb.DuckDBPyConnection) -> None:
    neg, pos = _regex(NEGATIVE_TERMS), _regex(POSITIVE_TERMS)
    con.execute("CREATE SCHEMA IF NOT EXISTS staging")
    con.execute(
        """
        CREATE OR REPLACE TABLE staging.customers AS
        SELECT customer_id,
               trim(company_name)                    AS company_name,
               lower(trim(contact_email))            AS contact_email,
               industry, country, company_size, acquisition_channel,
               CAST(signup_date AS DATE)             AS signup_date
        FROM raw.customers
        QUALIFY row_number() OVER (PARTITION BY customer_id ORDER BY signup_date) = 1;

        CREATE OR REPLACE TABLE staging.plans AS
        SELECT plan_id, plan_name, CAST(plan_tier AS INTEGER) AS plan_tier,
               CAST(list_price_monthly AS DOUBLE) AS list_price_monthly
        FROM raw.plans;

        CREATE OR REPLACE TABLE staging.subscriptions AS
        SELECT s.subscription_id, s.customer_id, s.plan_id, p.plan_tier,
               CAST(s.start_date AS DATE) AS start_date,
               CAST(s.end_date AS DATE)   AS end_date,
               CAST(s.mrr AS DOUBLE)      AS mrr,
               s.end_reason
        FROM raw.subscriptions s JOIN staging.plans p USING (plan_id);

        CREATE OR REPLACE TABLE staging.invoices AS
        SELECT invoice_id, customer_id, subscription_id,
               CAST(invoice_date AS DATE) AS invoice_date, CAST(amount AS DOUBLE) AS amount
        FROM raw.invoices;

        CREATE OR REPLACE TABLE staging.payments AS
        SELECT payment_id, invoice_id, customer_id,
               CAST(attempted_at AS DATE) AS attempted_at, CAST(amount AS DOUBLE) AS amount,
               status, failure_reason
        FROM raw.payments;

        CREATE OR REPLACE TABLE staging.usage_events AS
        SELECT DISTINCT customer_id, CAST(event_date AS DATE) AS week_start, event_type,
               CAST(event_count AS INTEGER) AS event_count
        FROM raw.usage_events
        WHERE customer_id IS NOT NULL;
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE staging.support_tickets AS
        SELECT ticket_id, customer_id,
               CAST(created_at AS TIMESTAMP)  AS created_at,
               lower(trim(category))          AS category,
               priority, subject,
               CAST(first_response_hours AS DOUBLE) AS first_response_hours,
               CAST(created_at AS TIMESTAMP) + to_microseconds(CAST(first_response_hours * 3600e6 AS BIGINT))
                                              AS first_response_at,
               CAST(resolved_at AS TIMESTAMP) AS resolved_at,
               csat_score,
               len(regexp_extract_all(lower(subject), '{pos}'))
                 - len(regexp_extract_all(lower(subject), '{neg}')) AS sentiment_score
        FROM raw.support_tickets
        """
    )


def snapshot_dates(con: duckdb.DuckDBPyConnection, warmup_months: int = 6) -> list[date]:
    """Month starts from (first observed week + warm-up) to the last observed month."""
    lo, hi = con.execute(
        "SELECT date_trunc('month', min(week_start)), date_trunc('month', max(week_start)) FROM staging.usage_events"
    ).fetchone()
    dates = pd.date_range(pd.Timestamp(lo) + pd.DateOffset(months=warmup_months), pd.Timestamp(hi), freq="MS")
    return [d.date() for d in dates]


FEATURE_SQL = """
CREATE OR REPLACE TABLE features.customer_snapshots AS
WITH snaps AS (
    SELECT CAST(snapshot_date AS DATE) AS snapshot_date FROM features.snapshot_dates
),
churn AS (
    SELECT customer_id, min(end_date) AS churn_date
    FROM staging.subscriptions WHERE end_reason = 'churn' GROUP BY 1
),
spine AS (
    SELECT s.snapshot_date, c.customer_id, c.signup_date, c.company_size,
           c.acquisition_channel, ch.churn_date
    FROM snaps s
    JOIN staging.customers c ON c.signup_date < s.snapshot_date
    LEFT JOIN churn ch USING (customer_id)
    WHERE ch.churn_date IS NULL OR ch.churn_date >= s.snapshot_date
),
cur_sub AS (
    SELECT sp.snapshot_date, sp.customer_id, sub.plan_tier, sub.mrr
    FROM spine sp
    JOIN staging.subscriptions sub
      ON sub.customer_id = sp.customer_id AND sub.start_date < sp.snapshot_date
    QUALIFY row_number() OVER (PARTITION BY sp.snapshot_date, sp.customer_id
                               ORDER BY sub.start_date DESC, sub.subscription_id DESC) = 1
),
usage AS (
    SELECT sp.snapshot_date, sp.customer_id,
        sum(CASE WHEN e.event_type = 'session' AND e.week_start >= sp.snapshot_date - 30 THEN e.event_count END) AS s30,
        sum(CASE WHEN e.event_type = 'session' AND e.week_start >= sp.snapshot_date - 60
                  AND e.week_start < sp.snapshot_date - 30 THEN e.event_count END)                       AS s_prev30,
        sum(CASE WHEN e.event_type = 'session' AND e.week_start >= sp.snapshot_date - 90 THEN e.event_count END) AS s90,
        sum(CASE WHEN e.event_type = 'session' THEN e.event_count END)                                     AS s180,
        min(e.week_start)                                                                                  AS first_week_180,
        sum(CASE WHEN e.event_type = 'core_action' AND e.week_start >= sp.snapshot_date - 30 THEN e.event_count END) AS ca30,
        sum(CASE WHEN e.event_type = 'report_export' AND e.week_start >= sp.snapshot_date - 30 THEN e.event_count END) AS ex30,
        count(DISTINCT CASE WHEN e.event_type = 'session' AND e.week_start >= sp.snapshot_date - 56 THEN e.week_start END) AS aw8
    FROM spine sp
    JOIN staging.usage_events e
      ON e.customer_id = sp.customer_id
     AND e.week_start + INTERVAL 7 DAY <= sp.snapshot_date      -- completed weeks only
     AND e.week_start >= sp.snapshot_date - 180
    GROUP BY 1, 2
),
last_activity AS (
    SELECT sp.snapshot_date, sp.customer_id, max(e.week_start) AS last_active_week
    FROM spine sp
    JOIN staging.usage_events e
      ON e.customer_id = sp.customer_id AND e.week_start + INTERVAL 7 DAY <= sp.snapshot_date
    GROUP BY 1, 2
),
pay AS (
    SELECT sp.snapshot_date, sp.customer_id,
        count(*) FILTER (WHERE p.status = 'failed' AND p.attempted_at >= sp.snapshot_date - 30) AS f30,
        count(*) FILTER (WHERE p.status = 'failed' AND p.attempted_at >= sp.snapshot_date - 90) AS f90,
        max(p.attempted_at) FILTER (WHERE p.status = 'failed') AS last_fail
    FROM spine sp
    JOIN staging.payments p ON p.customer_id = sp.customer_id AND p.attempted_at < sp.snapshot_date
    GROUP BY 1, 2
),
inv AS (
    SELECT sp.snapshot_date, sp.customer_id, i.invoice_id,
        bool_or(p.status = 'succeeded' AND p.attempted_at < sp.snapshot_date) AS paid_by_snapshot
    FROM spine sp
    JOIN staging.invoices i
      ON i.customer_id = sp.customer_id
     AND i.invoice_date < sp.snapshot_date AND i.invoice_date >= sp.snapshot_date - 60
    LEFT JOIN staging.payments p ON p.invoice_id = i.invoice_id
    GROUP BY 1, 2, 3
),
unpaid AS (
    SELECT snapshot_date, customer_id, count(*) FILTER (WHERE NOT coalesce(paid_by_snapshot, false)) AS open_unpaid
    FROM inv GROUP BY 1, 2
),
tix AS (
    SELECT sp.snapshot_date, sp.customer_id,
        count(*) FILTER (WHERE t.created_at >= sp.snapshot_date - 90)                                AS t90,
        count(*) FILTER (WHERE t.created_at >= sp.snapshot_date - 90 AND t.sentiment_score < 0)      AS neg90,
        count(*) FILTER (WHERE t.resolved_at < sp.snapshot_date AND t.created_at >= sp.snapshot_date - 90
                           AND t.csat_score <= 2)                                                    AS lowcsat90,
        avg(t.csat_score) FILTER (WHERE t.resolved_at < sp.snapshot_date
                                    AND t.created_at >= sp.snapshot_date - 90)                       AS csat90,
        count(*) FILTER (WHERE t.resolved_at IS NULL OR t.resolved_at >= sp.snapshot_date)           AS open_t
    FROM spine sp
    JOIN staging.support_tickets t ON t.customer_id = sp.customer_id AND t.created_at < sp.snapshot_date
    GROUP BY 1, 2
),
changes AS (
    SELECT sp.snapshot_date, sp.customer_id,
        count(*) FILTER (WHERE sub.end_reason = 'downgrade') AS down90,
        count(*) FILTER (WHERE sub.end_reason = 'upgrade')   AS up90
    FROM spine sp
    JOIN staging.subscriptions sub
      ON sub.customer_id = sp.customer_id
     AND sub.end_date < sp.snapshot_date AND sub.end_date >= sp.snapshot_date - 90
    GROUP BY 1, 2
)
SELECT
    sp.snapshot_date,
    sp.customer_id,
    datediff('day', sp.signup_date, sp.snapshot_date)                         AS tenure_days,
    cs.mrr,
    cs.plan_tier,
    CASE sp.company_size WHEN 'SMB' THEN 0 WHEN 'Mid-Market' THEN 1 ELSE 2 END AS company_size_code,
    CAST(sp.acquisition_channel = 'paid_search' AS INTEGER)                    AS is_paid_search,
    coalesce(u.s30, 0)                                                        AS sessions_30d,
    coalesce(u.s90, 0)                                                        AS sessions_90d,
    least((coalesce(u.s30, 0) - coalesce(u.s_prev30, 0)) / (coalesce(u.s_prev30, 0) + 1.0), 5.0) AS usage_trend_30d,
    -- last 30 days vs the customer's own average 30-day volume over the trailing ~6 months
    coalesce(u.s30, 0) / (coalesce(u.s180, 0) * 30.0
        / greatest(datediff('day', u.first_week_180, sp.snapshot_date), 30) + 1.0) AS usage_vs_6m_avg,
    coalesce(u.ca30, 0)                                                       AS core_actions_30d,
    coalesce(u.ex30, 0)                                                       AS exports_30d,
    CASE WHEN la.last_active_week IS NULL
         THEN datediff('day', sp.signup_date, sp.snapshot_date)
         ELSE datediff('day', la.last_active_week + INTERVAL 7 DAY, sp.snapshot_date) END AS days_since_last_activity,
    coalesce(u.aw8, 0)                                                        AS active_weeks_8w,
    coalesce(p.f30, 0)                                                        AS payment_failures_30d,
    coalesce(p.f90, 0)                                                        AS payment_failures_90d,
    coalesce(datediff('day', p.last_fail, sp.snapshot_date), 999)             AS days_since_last_payment_failure,
    coalesce(un.open_unpaid, 0)                                               AS open_unpaid_invoices,
    coalesce(t.t90, 0)                                                        AS tickets_90d,
    coalesce(t.neg90, 0)                                                      AS negative_tickets_90d,
    coalesce(t.lowcsat90, 0)                                                  AS low_csat_tickets_90d,
    t.csat90                                                                  AS avg_csat_90d,
    coalesce(t.open_t, 0)                                                     AS open_tickets,
    coalesce(ch.down90, 0)                                                    AS downgrades_90d,
    coalesce(ch.up90, 0)                                                      AS upgrades_90d,
    la.last_active_week                                                       AS last_active_week,
    CAST(coalesce(sp.churn_date < sp.snapshot_date + 30, false) AS INTEGER)       AS churned_30d
FROM spine sp
JOIN cur_sub cs USING (snapshot_date, customer_id)
LEFT JOIN usage u USING (snapshot_date, customer_id)
LEFT JOIN last_activity la USING (snapshot_date, customer_id)
LEFT JOIN pay p USING (snapshot_date, customer_id)
LEFT JOIN unpaid un USING (snapshot_date, customer_id)
LEFT JOIN tix t USING (snapshot_date, customer_id)
LEFT JOIN changes ch USING (snapshot_date, customer_id)
ORDER BY 1, 2
"""


def build_features(con: duckdb.DuckDBPyConnection, dates: list[date] | None = None) -> list[date]:
    con.execute("CREATE SCHEMA IF NOT EXISTS features")
    dates = dates or snapshot_dates(con)
    values = ", ".join(f"(DATE '{d.isoformat()}')" for d in dates)
    con.execute(f"CREATE OR REPLACE TABLE features.snapshot_dates AS SELECT * FROM (VALUES {values}) v(snapshot_date)")
    con.execute(FEATURE_SQL)
    return dates


def load_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("SELECT * FROM features.customer_snapshots").df()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def run_pipeline(raw_dir: Path, db_path: Path, dates: list[date] | None = None) -> pd.DataFrame:
    """Build raw, staging and feature layers; return the feature table."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = connect(db_path)
    try:
        load_raw(con, raw_dir)
        build_staging(con)
        build_features(con, dates)
        return load_features(con)
    finally:
        con.close()
