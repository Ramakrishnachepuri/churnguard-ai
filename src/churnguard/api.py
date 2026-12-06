"""FastAPI service exposing scores, at-risk lists and retention playbooks."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from churnguard import business, explain
from churnguard.config import Paths
from churnguard.copilot import Playbook, RetentionCopilot
from churnguard.pipeline import FEATURE_COLUMNS
from churnguard.workflow import Artifacts, row_to_customer


class ScoreRequest(BaseModel):
    """Score a known customer by id, or an ad-hoc feature vector.

    Missing features are filled with training medians, so partial payloads work
    (useful for what-if analysis), and the response lists which were imputed.
    """

    customer_id: str | None = None
    features: dict[str, float | None] | None = None

    @model_validator(mode="after")
    def _one_of(self) -> ScoreRequest:
        if not self.customer_id and not self.features:
            raise ValueError("provide customer_id or features")
        return self


class Driver(BaseModel):
    feature: str
    category: str
    value: float | None
    contribution: float
    description: str


class ScoreResponse(BaseModel):
    customer_id: str | None
    churn_probability: float = Field(ge=0, le=1)
    mrr: float | None
    revenue_at_risk_monthly: float | None
    risk_band: str
    segment: str | None
    drivers: list[Driver]
    imputed_features: list[str] = []


class AtRiskCustomer(BaseModel):
    priority_rank: int
    customer_id: str
    company_name: str
    plan_name: str
    mrr: float
    churn_probability: float
    revenue_at_risk_monthly: float
    risk_band: str
    segment: str
    recommended_play: str
    top_driver: str | None


def create_app(paths: Paths | None = None, copilot: RetentionCopilot | None = None) -> FastAPI:
    paths = paths or Paths()
    app = FastAPI(
        title="ChurnGuard AI",
        version="0.1.0",
        description="Churn prediction and AI retention copilot for subscription businesses (synthetic demo data).",
    )
    state: dict[str, Any] = {"copilot": copilot}

    def artifacts() -> Artifacts:
        if "artifacts" not in state:
            try:
                state["artifacts"] = Artifacts.load(paths)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["artifacts"]

    def get_copilot() -> RetentionCopilot:
        if state["copilot"] is None:
            state["copilot"] = RetentionCopilot.from_env()
        return state["copilot"]

    @app.get("/health")
    def health() -> dict:
        try:
            a = artifacts()
        except HTTPException as exc:
            return {"status": "degraded", "model_loaded": False, "detail": exc.detail}
        return {
            "status": "ok",
            "model_loaded": True,
            "backend": a.model.backend,
            "scoring_snapshot": a.metrics["split"]["scoring_snapshot"],
            "customers_scored": int(len(a.scores)),
            "data": "synthetic",
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        a = artifacts()
        if req.customer_id:
            customer = a.customer(req.customer_id)
            if customer is None:
                raise HTTPException(status_code=404, detail=f"unknown customer_id {req.customer_id}")
            if not req.features:
                return ScoreResponse(**{k: customer[k] for k in ScoreResponse.model_fields if k in customer})
            base = dict(customer["features"])
        else:
            base = {}
        unknown = set(req.features or {}) - set(FEATURE_COLUMNS)
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown features: {sorted(unknown)}")
        merged = {**base, **(req.features or {})}
        imputed = [f for f in FEATURE_COLUMNS if merged.get(f) is None and f != "avg_csat_90d"]
        row = {f: merged.get(f, a.model.reference.get(f)) for f in FEATURE_COLUMNS}
        for f in imputed:
            row[f] = float(a.model.reference.get(f))
        frame = pd.DataFrame([row], dtype=float)
        prob = float(a.model.predict_proba(frame)[0])
        drivers = explain.drivers_to_dicts(explain.top_drivers(a.model, frame, k=3)[0])
        mrr = row.get("mrr")
        return ScoreResponse(
            customer_id=req.customer_id,
            churn_probability=prob,
            mrr=mrr,
            revenue_at_risk_monthly=business.revenue_at_risk(prob, mrr) if mrr is not None else None,
            risk_band=business.risk_band(prob),
            segment=business.segment(prob, mrr) if mrr is not None else None,
            drivers=drivers,
            imputed_features=imputed,
        )

    @app.get("/customers/at-risk", response_model=list[AtRiskCustomer])
    def at_risk(
        limit: int = Query(25, ge=1, le=500),
        min_probability: float = Query(0.0, ge=0, le=1),
        segment: str | None = Query(None, description="Save now | Automate | Watch | Healthy"),
    ) -> list[AtRiskCustomer]:
        df = artifacts().scores
        df = df[df["churn_probability"] >= min_probability]
        if segment:
            df = df[df["segment"].str.lower() == segment.lower()]
        out = []
        for _, row in df.head(limit).iterrows():
            c = row_to_customer(row)
            out.append(
                AtRiskCustomer(
                    **{k: c[k] for k in AtRiskCustomer.model_fields if k in c},
                    top_driver=c["drivers"][0]["description"] if c["drivers"] else None,
                )
            )
        return out

    @app.get("/customers/{customer_id}/playbook", response_model=Playbook)
    def playbook(customer_id: str) -> Playbook:
        customer = artifacts().customer(customer_id)
        if customer is None:
            raise HTTPException(status_code=404, detail=f"unknown customer_id {customer_id}")
        return get_copilot().playbook(customer)

    return app


app = create_app()
