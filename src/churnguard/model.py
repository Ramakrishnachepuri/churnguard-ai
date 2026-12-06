"""Churn model: time-based split, gradient boosting, Platt calibration, evaluation.

LightGBM is used when it is installed; otherwise scikit-learn's
HistGradientBoostingClassifier is used, so the project still runs everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churnguard.pipeline import FEATURE_COLUMNS, LABEL

try:  # optional dependency
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover - exercised only without lightgbm
    HAS_LIGHTGBM = False

from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class TimeSplit:
    train_dates: list[pd.Timestamp]
    calib_dates: list[pd.Timestamp]
    test_dates: list[pd.Timestamp]
    score_date: pd.Timestamp


def time_split(df: pd.DataFrame, n_test: int = 4, n_calib: int = 2) -> TimeSplit:
    """Split snapshots chronologically.

    The most recent snapshot is the scoring date (its 30-day outcome is treated as
    unknown). Before it: the last ``n_test`` snapshots are the hold-out test set,
    the ``n_calib`` before those calibrate probabilities, and everything earlier
    trains the model. No customer-month from the future is ever used to train.
    """
    dates = sorted(df["snapshot_date"].unique())
    if len(dates) < n_test + n_calib + 2:
        raise ValueError(f"Need at least {n_test + n_calib + 2} snapshots, got {len(dates)}")
    score_date = dates[-1]
    labelled = dates[:-1]
    test = labelled[-n_test:]
    calib = labelled[-(n_test + n_calib) : -n_test]
    train = labelled[: -(n_test + n_calib)]
    return TimeSplit(list(train), list(calib), list(test), score_date)


def _subset(df: pd.DataFrame, dates: list) -> pd.DataFrame:
    return df[df["snapshot_date"].isin(dates)]


@dataclass
class ChurnModel:
    """A fitted booster plus Platt scaling and the metadata needed to explain it."""

    booster: object
    calibrator: LogisticRegression
    features: list[str]
    backend: str
    reference: pd.Series  # per-feature medians from training data (used for fallback explanations)
    metadata: dict = field(default_factory=dict)

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features].astype(float)
        if self.backend == "lightgbm":
            return self.booster.predict(X, raw_score=True)
        return self.booster.decision_function(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(self.raw_score(X).reshape(-1, 1))[:, 1]


def _fit_booster(X: pd.DataFrame, y: pd.Series, seed: int, backend: str | None = None):
    backend = backend or ("lightgbm" if HAS_LIGHTGBM else "sklearn")
    if backend == "lightgbm":
        # Small, shallow trees. Chosen from a 4-config comparison on the calibration
        # window (never on the test window); see README "Design decisions".
        params = dict(
            objective="binary",
            learning_rate=0.02,
            num_leaves=7,
            min_data_in_leaf=200,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=1.0,
            seed=seed,
            verbose=-1,
            deterministic=True,
            num_threads=1,
        )
        booster = lgb.train(params, lgb.Dataset(X.astype(float), label=y), num_boost_round=300)
        return booster, backend
    model = HistGradientBoostingClassifier(
        learning_rate=0.02, max_leaf_nodes=7, min_samples_leaf=200, max_iter=300, random_state=seed
    )
    model.fit(X.astype(float), y)
    return model, backend


def lift_at_top(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.1) -> dict:
    """Churn rate among the top ``frac`` of scores relative to the overall rate."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(scores) * frac)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    base = y_true.mean()
    top_rate = y_true[top].mean()
    return {
        "top_fraction": frac,
        "n_flagged": int(k),
        "base_rate": float(base),
        "top_rate": float(top_rate),
        "lift": float(top_rate / base) if base > 0 else float("nan"),
        "share_of_churners_captured": float(y_true[top].sum() / max(y_true.sum(), 1)),
    }


def evaluate(y: np.ndarray, p: np.ndarray, mrr: np.ndarray | None = None) -> dict:
    out = {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
        "top_decile": lift_at_top(y, p, 0.1),
    }
    if mrr is not None:
        # Rank by expected revenue at risk and measure how much churned MRR the top decile holds.
        rar = p * mrr
        k = max(1, int(round(len(p) * 0.1)))
        top = np.argsort(-rar, kind="stable")[:k]
        churned_mrr = float(np.sum(mrr * y))
        out["top_decile_by_revenue_at_risk"] = {
            "share_of_churned_mrr_captured": float(np.sum((mrr * y)[top]) / churned_mrr) if churned_mrr else None
        }
    return out


def train(df: pd.DataFrame, seed: int = 42, backend: str | None = None) -> tuple[ChurnModel, dict]:
    """Train on the time-based split and return the model and an evaluation report."""
    split = time_split(df)
    tr, ca, te = _subset(df, split.train_dates), _subset(df, split.calib_dates), _subset(df, split.test_dates)
    X_tr, y_tr = tr[FEATURE_COLUMNS], tr[LABEL].astype(int)

    booster, used_backend = _fit_booster(X_tr, y_tr, seed, backend)
    tmp = ChurnModel(booster, LogisticRegression(), FEATURE_COLUMNS, used_backend, X_tr.median(numeric_only=True))

    calibrator = LogisticRegression(C=1e6)
    calibrator.fit(tmp.raw_score(ca).reshape(-1, 1), ca[LABEL].astype(int))
    model = ChurnModel(booster, calibrator, FEATURE_COLUMNS, used_backend, X_tr.median(numeric_only=True))

    y_te = te[LABEL].to_numpy().astype(int)
    p_uncal = 1 / (1 + np.exp(-model.raw_score(te)))
    p_te = model.predict_proba(te)

    # Simple, honest baseline: standardised logistic regression on the same features.
    baseline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(X_tr, y_tr)
    p_base = baseline.predict_proba(te[FEATURE_COLUMNS])[:, 1]

    report = {
        "data": "synthetic (generated by churnguard.generate; not real customer data)",
        "backend": used_backend,
        "label": "churn within 30 days of the snapshot date",
        "split": {
            "train": [str(d.date()) for d in (split.train_dates[0], split.train_dates[-1])],
            "calibration": [str(d.date()) for d in (split.calib_dates[0], split.calib_dates[-1])],
            "test": [str(d.date()) for d in (split.test_dates[0], split.test_dates[-1])],
            "scoring_snapshot": str(split.score_date.date()),
            "rows": {"train": len(tr), "calibration": len(ca), "test": len(te)},
        },
        "test_metrics": {
            "model_calibrated": evaluate(y_te, p_te, te["mrr"].to_numpy()),
            "model_uncalibrated_brier": float(brier_score_loss(y_te, p_uncal)),
            "baseline_logistic_regression": evaluate(y_te, p_base, te["mrr"].to_numpy()),
        },
        "calibration_table": calibration_table(y_te, p_te),
    }
    model.metadata = {"split": report["split"], "seed": seed}
    return model, report


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> list[dict]:
    """Mean predicted vs observed churn by predicted-probability quantile bin."""
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    agg = frame.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
    return [
        {
            "bin": int(b),
            "n": int(r.n),
            "mean_predicted": round(float(r.mean_predicted), 4),
            "observed": round(float(r.observed), 4),
        }
        for b, r in agg.iterrows()
    ]
