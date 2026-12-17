from __future__ import annotations

import re

import pandas as pd
import pytest

import make_tables


def read(root, *parts):
    return pd.read_csv(root.joinpath("results", *parts))


def test_table_1_agreement(root):
    table = read(root, "deviations", "table1_numbers.csv")
    assert len(table) == 26
    assert table.within_10_percent.sum() == 23
    assert set(table[~table.within_10_percent].parameter) == {"rho", "mu_v", "rho_j"}


def test_printed_columns_are_optima_up_to_rounding(root):
    rounding = read(root, "reproduction", "rounding.csv").set_index("model")
    best = read(root, "reproduction", "fit_summary.csv").query("clock == 252").set_index("model")
    assert ((rounding.mse_within_rounding / best.mse).between(1 - 1e-6, 1.01)).all()


def test_double_jump_column_under_the_other_discounting(root):
    table = read(root, "reproduction", "discounting.csv").query("model == 'SVJJ'").set_index("parameter")
    assert table.ours["rho_j"] == pytest.approx(-0.38, abs=0.005)
    assert (((table.ours - table.paper) / table.paper).abs() <= 0.1).all()


def test_optimum_is_found_from_many_starts(root):
    table = read(root, "reproduction", "fit_summary.csv")
    assert (table.starts_at_optimum >= 5).all()


@pytest.mark.parametrize("name", ["daily_settle.csv", "daily_vwap.csv"])
def test_panel_is_complete_and_nested(root, name):
    table = read(root, "panel", name)
    assert table.month.nunique() == 201
    assert not table[["mse", "mse_held", "mse_next", "mse_next_state"]].isna().any().any()

    wide = table.pivot(index="month", columns="model", values="mse")
    assert (wide["SVJ-Y"] <= wide["SV"] * 1.005).all()
    assert (wide["SVJJ"] <= wide["SVJ-Y"] * 1.005).all()


def test_updating_the_state_never_hurts(root):
    table = read(root, "panel", "daily_settle.csv")
    assert (table.mse_next_state <= table.mse_next * 1.001).all()


def test_hypotheses_table(root):
    table = read(root, "hypotheses", "hypotheses.csv")
    claims = table[table.kind == "difference"]
    assert table.p.between(0, 1).all() and (claims.p_holm >= claims.p).all()
    assert table[table.kind == "check"].p_holm.isna().all()
    assert table.claim.is_unique


def test_readme_carries_the_current_tables(root):
    text = (root / "README.md").read_text()
    for name, make in (("deviations", make_tables.deviations), ("hypotheses", make_tables.hypotheses)):
        block = re.search(rf"<!-- {name} -->\n(.*?)\n<!-- /{name} -->", text, re.DOTALL).group(1)
        assert block == make_tables.markdown(make())

