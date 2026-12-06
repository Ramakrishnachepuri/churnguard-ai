from __future__ import annotations

import pytest

from churnguard.config import Paths
from churnguard.generate import GeneratorConfig
from churnguard.workflow import build_data, train_and_score

SMALL = GeneratorConfig(seed=7, months=16, n_initial=350, monthly_signups=25)


@pytest.fixture(scope="session")
def small_paths(tmp_path_factory) -> Paths:
    """A small end-to-end build (data -> warehouse -> model -> scores) shared by tests."""
    root = tmp_path_factory.mktemp("churnguard")
    paths = Paths(data_dir=root / "data", artifacts_dir=root / "artifacts")
    build_data(paths, SMALL)
    train_and_score(paths, seed=7)
    return paths
