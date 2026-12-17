from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from affinejump.moex import CODE, parity_forward, split_code


def test_series_codes():
    codes = pd.Series(["RI125000BN2D", "RI140000BG0_2010", "RI90000BR8", "RI145000BB2D"])
    parts = split_code(codes)
    assert parts.strike.tolist() == [125000, 140000, 90000, 145000]
    assert parts.series.tolist() == ["BN2D", "BG0_2010", "BR8", "BB2D"]


@pytest.mark.parametrize("code", ["RIH2", "SI75000BC2", "RTS125000BC2"])
def test_other_instruments_are_skipped(code):
    assert CODE.match(code) is None


def test_forward_from_parity():
    strikes = np.array([90.0, 100.0, 110.0, 120.0])
    call = np.array([16.0, 9.0, 4.0, 1.5])
    chain = pd.DataFrame({"strike": np.tile(strikes, 2), "type": ["C"] * 4 + ["P"] * 4, "settle": np.r_[call, call - 103.5 + strikes]})
    assert parity_forward(chain) == pytest.approx(103.5)


def test_forward_needs_both_sides():
    chain = pd.DataFrame({"strike": [90.0, 100.0], "type": ["C", "C"], "settle": [16.0, 9.0]})
    assert np.isnan(parity_forward(chain))


def test_prepared_panel_is_clean(root):
    table = pd.read_csv(root / "data" / "moex" / "options.csv")
    assert table.groupby("month").leg.nunique().eq(2).sum() == 201
    assert (table.days >= 7).all() and (table.trades > 0).all()
    assert table.iv_settle.between(1, 400).all()

    otm = np.where(table.type == "P", table.strike < table.forward, table.strike >= table.forward)
    assert otm.all()
    assert table.groupby(["date", "days"]).forward.nunique().eq(1).all()


def test_second_leg_follows_the_first(root):
    table = pd.read_csv(root / "data" / "moex" / "options.csv")
    days = table.groupby(["month", "leg"]).date.first().unstack().dropna()
    gap = (pd.to_datetime(days.b) - pd.to_datetime(days.a)).dt.days
    assert gap.between(1, 7).all()
