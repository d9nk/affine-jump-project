from __future__ import annotations

import numpy as np
import pytest

from affinejump import paper
from affinejump.calibrate import BOX, FREE, build, chain_from_vols, discount_on_quote_clock, errors, fit, mse, vector, vol_errors
from affinejump.evaluate import fit_all, nested_starts, split_errors, update_state
from affinejump.pricing import forward_calls


def test_the_sample_is_the_one_the_paper_describes(options):
    assert len(options) == paper.N_OPTIONS
    assert sorted(options.days.unique()) == [17, 45, 80, 136, 227, 318]
    moneyness = options.strike / options.forward
    assert round(moneyness.min(), 2) == 0.74 and round(moneyness.max(), 2) == 1.17
    assert (options.strike % 5 == 0).all()
    assert options.groupby("days").forward.first().is_monotonic_increasing


@pytest.mark.parametrize("name,starts,tolerance", [("SV", 4, 0.03), ("SVJ-Y", 8, 0.06)])
def test_table_1_is_recovered(chain, name, starts, tolerance):
    found = fit(name, chain, starts=starts)
    for parameter, value in paper.table_row(name, found.model, found.mse).items():
        assert value == pytest.approx(paper.TABLE_1[name][parameter], rel=tolerance)


def test_double_jump_mse_is_recovered(chain):
    found = fit("SVJJ", chain, starts=6)
    assert found.mse == pytest.approx(paper.TABLE_1["SVJJ"]["mse"], rel=0.05)
    assert found.model.sig_cy < 0.001
    assert found.model.rho_j < 0


def test_fit_recovers_known_parameters(chain):
    truth = paper.table_model("SV")
    prices = np.concatenate(forward_calls(truth, chain.taus, list(chain.moneyness), 200))
    found = fit("SV", chain.with_prices(prices), starts=4)
    assert np.allclose(vector("SV", found.model), vector("SV", truth), rtol=1e-3)


def test_fixed_parameters_stay_fixed(chain):
    found = fit("SVJ-Y", chain, starts=2, fixed={"sigma": 0.4})
    assert found.model.sigma == 0.4


def test_larger_models_never_fit_worse(chain):
    fits = fit_all(chain, ["SV", "SVJ-Y", "SVJJ"], {"SV": 3, "SVJ-Y": 4, "SVJJ": 4})
    assert fits["SVJJ"].mse <= fits["SVJ-Y"].mse <= fits["SV"].mse


def test_subset_and_prices_keep_the_order(chain):
    keep = chain.groups != 2
    part = chain.subset(keep)
    assert part.size == keep.sum() and len(part.taus) == 5
    assert np.array_equal(part.flat("prices"), chain.flat("prices")[keep])
    assert np.array_equal(chain.with_prices(chain.flat("prices")).flat("prices"), chain.flat("prices"))


def test_errors_are_model_minus_market_in_index_points(chain):
    model = paper.table_model("SV")
    gaps = errors(model, chain, 200)
    assert mse(model, chain) == pytest.approx(np.mean(gaps ** 2))
    assert np.sign(gaps[0]) == np.sign(vol_errors(model, chain)[0])


def test_split_errors_use_only_the_other_half(chain):
    train = np.arange(chain.size) % 2 == 0
    gaps = split_errors(["SV"], chain, train, {"SV": 3}, 0)["SV"]
    assert len(gaps) == (~train).sum() and np.mean(gaps ** 2) < 0.05


def test_discounting_on_the_quoting_clock(chain):
    moved = discount_on_quote_clock(chain, 0.0, paper.QUOTE_YEAR)
    assert np.allclose(moved.flat("prices"), chain.flat("prices"))

    moved = discount_on_quote_clock(chain, paper.RATE, paper.QUOTE_YEAR)
    k, factor = chain.flat("moneyness"), np.exp(-paper.RATE * (365 / 252 - 1) * chain.taus[chain.groups])
    assert np.allclose(moved.flat("prices")[k >= 1], (factor * chain.flat("prices"))[k >= 1])
    puts = k < 1
    assert np.allclose((moved.flat("prices") - 1 + k)[puts], (factor * (chain.flat("prices") - 1 + k))[puts])


def test_smaller_model_is_a_start_of_the_larger_one(chain):
    done = {"SVJ-Y": fit("SVJ-Y", chain, starts=4)}
    start = nested_starts("SVJJ", done, chain.level())[0]
    assert mse(build("SVJJ", start), chain) == pytest.approx(done["SVJ-Y"].mse, rel=1e-6)


def test_update_state_moves_only_the_variance(chain):
    model = paper.table_model("SVJ-Y")
    updated = update_state("SVJ-Y", model.with_(v0=0.02), chain).model
    assert updated.with_(v0=0.02) == model.with_(v0=0.02)
    assert updated.v0 == pytest.approx(0.0088, abs=0.001)


def test_names_bounds_and_builders_match():
    for name, free in FREE.items():
        middle = [0.5 * (BOX[p][2] + BOX[p][3]) for p in free]
        assert np.allclose(vector(name, build(name, middle)), middle)
        assert all(BOX[p][0] < BOX[p][1] for p in free)


def test_quote_year_changes_only_the_prices(options):
    short = chain_from_vols(options, 252.0)
    long = chain_from_vols(options, 365.0)
    assert np.array_equal(short.taus, long.taus)
    assert (short.flat("prices") > long.flat("prices")).all()
