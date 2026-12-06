"""Declarative data quality checks over the staging and feature layers.

Each check is a SQL query that returns the number of offending rows. ``error``
checks stop the pipeline; ``warn`` checks are reported but do not block.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import duckdb


@dataclass(frozen=True)
class Check:
    name: str
    layer: str
    severity: str  # "error" | "warn"
    sql: str  # must return a single integer: number of failing rows
    description: str


@dataclass
class CheckResult:
    name: str
    layer: str
    severity: str
    failing_rows: int
    passed: bool
    description: str


class DataQualityError(RuntimeError):
    pass


CHECKS: list[Check] = [
    Check(
        "customers_pk_unique",
        "staging",
        "error",
        "SELECT count(*) - count(DISTINCT customer_id) FROM staging.customers",
        "customer_id is unique",
    ),
    Check(
        "fact_keys_not_null",
        "staging",
        "error",
        """SELECT (SELECT count(*) FROM staging.payments WHERE invoice_id IS NULL OR customer_id IS NULL)
                + (SELECT count(*) FROM staging.usage_events WHERE week_start IS NULL)
                + (SELECT count(*) FROM staging.support_tickets WHERE customer_id IS NULL OR created_at IS NULL)""",
        "foreign keys and event timestamps are populated",
    ),
    Check(
        "payments_reference_invoices",
        "staging",
        "error",
        """SELECT count(*) FROM staging.payments p
           LEFT JOIN staging.invoices i USING (invoice_id) WHERE i.invoice_id IS NULL""",
        "every payment attempt belongs to a known invoice",
    ),
    Check(
        "usage_references_customers",
        "staging",
        "error",
        """SELECT count(*) FROM staging.usage_events e
           LEFT JOIN staging.customers c USING (customer_id) WHERE c.customer_id IS NULL""",
        "every usage row belongs to a known customer",
    ),
    Check(
        "amounts_non_negative",
        "staging",
        "error",
        """SELECT (SELECT count(*) FROM staging.invoices WHERE amount < 0)
                + (SELECT count(*) FROM staging.subscriptions WHERE mrr < 0)""",
        "invoice amounts and MRR are non-negative",
    ),
    Check(
        "subscription_dates_ordered",
        "staging",
        "error",
        "SELECT count(*) FROM staging.subscriptions WHERE end_date IS NOT NULL AND end_date < start_date",
        "subscriptions never end before they start",
    ),
    Check(
        "usage_after_signup",
        "staging",
        "warn",
        """SELECT count(*) FROM staging.usage_events e JOIN staging.customers c USING (customer_id)
           WHERE e.week_start + INTERVAL 7 DAY < c.signup_date""",
        "no usage recorded in weeks that ended before the customer signed up",
    ),
    Check(
        "contact_email_missing_rate",
        "staging",
        "warn",
        """SELECT CASE WHEN avg(CAST(contact_email IS NULL AS DOUBLE)) > 0.05
                       THEN count(*) FILTER (WHERE contact_email IS NULL) ELSE 0 END
           FROM staging.customers""",
        "fewer than 5% of customers are missing a contact email",
    ),
    Check(
        "usage_duplicates_removed",
        "staging",
        "error",
        """SELECT count(*) FROM (SELECT customer_id, week_start, event_type FROM staging.usage_events
                                 GROUP BY ALL HAVING count(*) > 1)""",
        "staging usage has one row per customer/week/event type",
    ),
    Check(
        "ticket_categories_clean",
        "staging",
        "error",
        """SELECT count(*) FROM staging.support_tickets
           WHERE category NOT IN ('billing', 'bug', 'how_to', 'feature_request', 'account')""",
        "ticket categories are normalised to the known set",
    ),
    Check(
        "features_grain_unique",
        "features",
        "error",
        """SELECT count(*) - count(DISTINCT (snapshot_date, customer_id)) FROM features.customer_snapshots""",
        "one feature row per snapshot and customer",
    ),
    Check(
        "features_point_in_time",
        "features",
        "error",
        """SELECT count(*) FROM features.customer_snapshots
           WHERE last_active_week + INTERVAL 7 DAY > snapshot_date OR tenure_days <= 0""",
        "no feature uses activity from an incomplete or future week",
    ),
    Check(
        "features_non_negative",
        "features",
        "error",
        """SELECT count(*) FROM features.customer_snapshots
           WHERE sessions_30d < 0 OR sessions_90d < sessions_30d OR payment_failures_90d < payment_failures_30d
              OR mrr IS NULL OR mrr <= 0""",
        "counts are non-negative, windows are nested and every row has MRR",
    ),
    Check(
        "label_rate_sane",
        "features",
        "warn",
        """SELECT count(*) FROM (SELECT snapshot_date, avg(churned_30d) r FROM features.customer_snapshots
                                 GROUP BY 1 HAVING r < 0.005 OR r > 0.25)""",
        "monthly churn label rate stays between 0.5% and 25% for every snapshot",
    ),
]


def run_checks(con: duckdb.DuckDBPyConnection, raise_on_error: bool = True) -> list[CheckResult]:
    results = []
    for check in CHECKS:
        failing = int(con.execute(check.sql).fetchone()[0] or 0)
        results.append(CheckResult(check.name, check.layer, check.severity, failing, failing == 0, check.description))
    errors = [r for r in results if r.severity == "error" and not r.passed]
    if errors and raise_on_error:
        names = ", ".join(f"{r.name} ({r.failing_rows} rows)" for r in errors)
        raise DataQualityError(f"Data quality checks failed: {names}")
    return results


def summarize(results: list[CheckResult]) -> dict:
    return {
        "passed": sum(r.passed for r in results),
        "failed": sum(not r.passed for r in results),
        "checks": [asdict(r) for r in results],
    }
