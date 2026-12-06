from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnguard import explain
from churnguard.model import lift_at_top, time_split, train
from churnguard.pipeline import FEATURE_COLUMNS
from churnguard.workflow import Artifacts, load_feature_table


@pytest.fixture(scope="module")
def features(small_paths) -> pd.DataFrame:
    return load_feature_table(small_paths)


def test_time_split_is_chronological(features):
    split = time_split(features)
    assert max(split.train_dates) < min(split.calib_dates)
    assert max(split.calib_dates) < min(split.test_dates)
    assert max(split.test_dates) < split.score_date
    assert len(split.test_dates) == 4 and len(split.calib_dates) == 2


def test_time_split_needs_enough_snapshots(features):
    few = features[features["snapshot_date"].isin(sorted(features["snapshot_date"].unique())[:5])]
    with pytest.raises(ValueError):
        time_split(few)


@pytest.mark.parametrize("backend", ["lightgbm", "sklearn"])
def test_training_smoke(features, backend):
    pytest.importorskip("lightgbm") if backend == "lightgbm" else None
    model, report = train(features, seed=1, backend=backend)
    assert report["backend"] == backend
    m = report["test_metrics"]["model_calibrated"]
    for key in ("roc_auc", "pr_auc", "brier"):
        assert 0.0 <= m[key] <= 1.0
    probs = model.predict_proba(features.head(50))
    assert probs.shape == (50,) and np.all((probs >= 0) & (probs <= 1))
    drivers = explain.top_drivers(model, features.head(5), k=3)
    assert len(drivers) == 5
    for ds in drivers:
        assert len(ds) <= 3
        assert all(d.feature in FEATURE_COLUMNS and d.contribution > 0 for d in ds)
        assert [d.contribution for d in ds] == sorted((d.contribution for d in ds), reverse=True)


def test_lightgbm_contributions_sum_to_raw_score(features, small_paths):
    pytest.importorskip("lightgbm")
    model = Artifacts.load(small_paths).model
    X = features.head(20)
    contrib = explain.contributions(model, X)
    bias = model.booster.predict(X[model.features].astype(float), pred_contrib=True)[:, -1]
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy() + bias, model.raw_score(X), rtol=1e-6, atol=1e-6)


def test_lift_at_top_decile():
    y = np.array([1] * 5 + [0] * 95)
    perfect = np.linspace(1, 0, 100)
    out = lift_at_top(y, perfect, 0.1)
    assert out["top_rate"] == 0.5 and out["base_rate"] == 0.05
    assert out["lift"] == pytest.approx(10.0)
    assert out["share_of_churners_captured"] == 1.0
