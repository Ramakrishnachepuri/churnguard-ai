from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from churnguard.api import create_app
from churnguard.config import Paths
from churnguard.copilot import RetentionCopilot


@pytest.fixture(scope="module")
def client(small_paths) -> TestClient:
    return TestClient(create_app(small_paths, copilot=RetentionCopilot(provider=None)))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["data"] == "synthetic"


def test_health_degraded_without_artifacts(tmp_path):
    c = TestClient(create_app(Paths(data_dir=tmp_path, artifacts_dir=tmp_path)))
    assert c.get("/health").json()["status"] == "degraded"
    assert c.get("/customers/at-risk").status_code == 503


def test_at_risk_sorted_and_filtered(client):
    rows = client.get("/customers/at-risk", params={"limit": 10}).json()
    assert 0 < len(rows) <= 10
    rar = [r["revenue_at_risk_monthly"] for r in rows]
    assert rar == sorted(rar, reverse=True)
    assert [r["priority_rank"] for r in rows] == sorted(r["priority_rank"] for r in rows)
    high = client.get("/customers/at-risk", params={"min_probability": 0.99}).json()
    assert all(r["churn_probability"] >= 0.99 for r in high)


def test_playbook_and_score_by_id(client):
    cid = client.get("/customers/at-risk", params={"limit": 1}).json()[0]["customer_id"]
    pb = client.get(f"/customers/{cid}/playbook").json()
    assert pb["customer_id"] == cid and pb["generated_by"] == "template" and pb["email_body"]
    s = client.post("/score", json={"customer_id": cid}).json()
    assert s["customer_id"] == cid and 0 <= s["churn_probability"] <= 1
    assert s["revenue_at_risk_monthly"] == pytest.approx(s["churn_probability"] * s["mrr"])


def test_score_ad_hoc_features_and_what_if(client):
    healthy = client.post("/score", json={"features": {"mrr": 500, "payment_failures_30d": 0}}).json()
    assert "tenure_days" in healthy["imputed_features"]
    risky = client.post(
        "/score",
        json={
            "features": {
                "mrr": 500,
                "payment_failures_30d": 3,
                "payment_failures_90d": 3,
                "open_unpaid_invoices": 1,
                "days_since_last_payment_failure": 1,
            }
        },
    ).json()
    assert 0 <= healthy["churn_probability"] <= 1 and 0 <= risky["churn_probability"] <= 1


def test_errors(client):
    assert client.get("/customers/NOPE/playbook").status_code == 404
    assert client.post("/score", json={"customer_id": "NOPE"}).status_code == 404
    assert client.post("/score", json={}).status_code == 422
    assert client.post("/score", json={"features": {"not_a_feature": 1}}).status_code == 422
