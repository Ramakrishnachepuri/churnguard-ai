"""Central configuration. Every path can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: Path) -> Path:
    value = os.getenv(env)
    return Path(value) if value else default


@dataclass(frozen=True)
class Paths:
    """Filesystem layout for raw data, the DuckDB warehouse and model artifacts."""

    data_dir: Path = field(default_factory=lambda: _path("CHURNGUARD_DATA_DIR", PROJECT_ROOT / "data"))
    artifacts_dir: Path = field(default_factory=lambda: _path("CHURNGUARD_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def warehouse(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def model_file(self) -> Path:
        return self.artifacts_dir / "model.joblib"

    @property
    def metrics_file(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    @property
    def scores_file(self) -> Path:
        return self.artifacts_dir / "scores.parquet"

    @property
    def dq_report_file(self) -> Path:
        return self.artifacts_dir / "dq_report.json"

    def ensure(self) -> Paths:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        return self


# Commercial policy the retention copilot must respect (used by both the template
# fallback and the LLM guardrails).
MAX_DISCOUNT_PCT = int(os.getenv("CHURNGUARD_MAX_DISCOUNT_PCT", "20"))
