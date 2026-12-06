"""End-to-end orchestration used by the CLI, the API and the tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from churnguard import business, explain
from churnguard.config import Paths
from churnguard.generate import GeneratorConfig, generate, write_raw
from churnguard.model import ChurnModel, train
from churnguard.pipeline import FEATURE_COLUMNS, connect, run_pipeline
from churnguard.quality import run_checks, summarize


def build_data(paths: Paths, gen_config: GeneratorConfig | None = None) -> dict:
    """Generate synthetic raw data, build the warehouse and run data quality checks."""
    paths.ensure()
    counts = write_raw(generate(gen_config), paths.raw_dir)
    run_pipeline(paths.raw_dir, paths.warehouse)
    con = connect(paths.warehouse)
    try:
        results = run_checks(con, raise_on_error=False)
        layer_rows = {
            "raw_usage_rows": con.execute("SELECT count(*) FROM raw.usage_events").fetchone()[0],
            "staging_usage_rows": con.execute("SELECT count(*) FROM staging.usage_events").fetchone()[0],
            "feature_rows": con.execute("SELECT count(*) FROM features.customer_snapshots").fetchone()[0],
        }
    finally:
        con.close()
    report = {"raw_row_counts": counts, "layer_rows": layer_rows, **summarize(results)}
    paths.dq_report_file.write_text(json.dumps(report, indent=2, default=str))
    failed = [r for r in results if r.severity == "error" and not r.passed]
    if failed:
        from churnguard.quality import DataQualityError

        raise DataQualityError(", ".join(r.name for r in failed))
    return report


def load_feature_table(paths: Paths) -> pd.DataFrame:
    con = connect(paths.warehouse)
    try:
        df = con.execute(
            """SELECT f.*, c.company_name, c.company_size, c.industry, c.acquisition_channel, p.plan_name
               FROM features.customer_snapshots f
               JOIN staging.customers c USING (customer_id)
               JOIN staging.plans p ON p.plan_tier = f.plan_tier"""
        ).df()
    finally:
        con.close()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def score_frame(model: ChurnModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Score customers, attach top drivers and business enrichment."""
    out = frame.copy().reset_index(drop=True)
    out["churn_probability"] = model.predict_proba(out)
    drivers = explain.top_drivers(model, out, k=3)
    out["drivers_json"] = [json.dumps(explain.drivers_to_dicts(d)) for d in drivers]
    out["primary_driver_category"] = [explain.primary_category(d) for d in drivers]
    return business.enrich(out)


def train_and_score(paths: Paths, seed: int = 42) -> dict:
    paths.ensure()
    df = load_feature_table(paths)
    model, report = train(df, seed=seed)
    score_date = pd.Timestamp(report["split"]["scoring_snapshot"])
    current = df[df["snapshot_date"] == score_date].drop(columns=["churned_30d"])
    scored = score_frame(model, current)
    report["portfolio_at_scoring_snapshot"] = business.portfolio_kpis(scored)
    joblib.dump(model, paths.model_file)
    scored.to_parquet(paths.scores_file, index=False)
    paths.metrics_file.write_text(json.dumps(report, indent=2, default=str))
    return report


@dataclass
class Artifacts:
    model: ChurnModel
    scores: pd.DataFrame
    metrics: dict

    @classmethod
    def load(cls, paths: Paths) -> Artifacts:
        missing = [p for p in (paths.model_file, paths.scores_file, paths.metrics_file) if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts: {', '.join(map(str, missing))}. Run `make data train`.")
        return cls(
            model=joblib.load(paths.model_file),
            scores=pd.read_parquet(paths.scores_file),
            metrics=json.loads(paths.metrics_file.read_text()),
        )

    def customer(self, customer_id: str) -> dict | None:
        rows = self.scores[self.scores["customer_id"] == customer_id]
        if rows.empty:
            return None
        return row_to_customer(rows.iloc[0])


def row_to_customer(row: pd.Series) -> dict:
    """Shape a scored row into the dict the API and copilot use."""
    return {
        "customer_id": row["customer_id"],
        "company_name": row["company_name"],
        "plan_name": row["plan_name"],
        "company_size": row["company_size"],
        "mrr": float(row["mrr"]),
        "churn_probability": float(row["churn_probability"]),
        "revenue_at_risk_monthly": float(row["revenue_at_risk_monthly"]),
        "risk_band": row["risk_band"],
        "segment": row["segment"],
        "recommended_play": row["recommended_play"],
        "priority_rank": int(row["priority_rank"]),
        "drivers": json.loads(row["drivers_json"]),
        "features": {c: (None if pd.isna(row[c]) else float(row[c])) for c in FEATURE_COLUMNS},
    }
