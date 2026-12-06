from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_dashboard_renders(small_paths, monkeypatch):
    monkeypatch.setenv("CHURNGUARD_DATA_DIR", str(small_paths.data_dir))
    monkeypatch.setenv("CHURNGUARD_ARTIFACTS_DIR", str(small_paths.artifacts_dir))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "ChurnGuard AI"
    assert len(at.metric) == 4
