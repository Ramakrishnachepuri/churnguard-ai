from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnguard.business import SegmentPolicy, enrich, portfolio_kpis, revenue_at_risk, segment


def test_revenue_at_risk_scalar_and_vector():
    assert revenue_at_risk(0.25, 400.0) == pytest.approx(100.0)
    np.testing.assert_allclose(revenue_at_risk([0.1, 0.5, 0.0], [1000, 200, 999]), [100.0, 100.0, 0.0])


@pytest.mark.parametrize("p,mrr", [(-0.1, 100), (1.2, 100), (0.5, -1)])
def test_revenue_at_risk_rejects_invalid(p, mrr):
    with pytest.raises(ValueError):
        revenue_at_risk(p, mrr)


def test_segments():
    policy = SegmentPolicy(high_risk=0.2, medium_risk=0.05, core_mrr=200)
    assert segment(0.3, 500, policy) == "Save now"
    assert segment(0.3, 50, policy) == "Automate"
    assert segment(0.1, 5000, policy) == "Watch"
    assert segment(0.01, 5000, policy) == "Healthy"


def test_enrich_ranks_by_expected_revenue_at_risk():
    df = pd.DataFrame(
        {
            "customer_id": ["a", "b", "c"],
            "churn_probability": [0.9, 0.1, 0.5],
            "mrr": [50.0, 2000.0, 300.0],
            "primary_driver_category": ["billing", "usage", None],
        }
    )
    out = enrich(df)
    assert out["customer_id"].tolist() == ["b", "c", "a"]  # 200, 150, 45
    assert out["priority_rank"].tolist() == [1, 2, 3]
    assert out["revenue_at_risk_annualized"].iloc[0] == pytest.approx(2400.0)
    assert out.loc[out.customer_id == "a", "recommended_play"].item() == "Payment recovery"
    kpis = portfolio_kpis(out)
    assert kpis["expected_mrr_at_risk"] == pytest.approx(395.0)
    assert kpis["total_mrr"] == pytest.approx(2350.0)
