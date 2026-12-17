from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from affinejump import paper
from affinejump.calibrate import chain_from_vols


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def options() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "spx1993" / "options.csv")


@pytest.fixture(scope="session")
def chain(options):
    return chain_from_vols(options, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)
