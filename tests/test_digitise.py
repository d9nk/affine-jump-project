from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from affinejump.digitise import Axes, erase_polyline, find_axes, trace_polyline

SKEWED = Axes(np.array([[100.0, 90.0], [903.0, 95.0], [104.0, 690.0], [908.0, 692.0]]), (0.9, 1.1), (6.0, 20.0))


def test_pixel_round_trip():
    x, y = np.array([0.91, 1.0, 1.09]), np.array([7.0, 12.0, 19.0])
    assert np.allclose(SKEWED.to_data(*SKEWED.to_pixel(x, y)), [x, y], atol=1e-9)


def drawing() -> np.ndarray:
    page = np.zeros((800, 1000))
    page[98:102, 100:901] = page[698:702, 100:901] = 1.0
    page[98:702, 98:102] = page[98:702, 899:903] = 1.0
    return page


def test_axes_are_found():
    axes = find_axes(drawing(), (0.0, 1.0), (0.0, 10.0), rows=(0, 800))
    assert np.allclose(axes.corners, [[99.5, 99.5], [900.5, 99.5], [99.5, 699.5], [900.5, 699.5]], atol=1.0)


def test_curve_is_traced_and_erased():
    page = drawing()
    axes = find_axes(page, (0.0, 1.0), (0.0, 10.0), rows=(0, 800))
    x, y = np.array([0.2, 0.4, 0.6, 0.8]), np.array([7.0, 4.0, 3.5, 6.0])
    cols, rows = axes.to_pixel(x, y)
    for col in np.arange(int(cols[0]), int(cols[-1]) + 1):
        row = int(round(np.interp(col, cols, rows)))
        page[row - 2:row + 3, col] = 1.0

    found = trace_polyline(page, axes, x, y + np.array([0.15, -0.1, 0.12, -0.2]), 0.3)
    assert np.allclose(found, y, atol=0.04)

    erase_polyline(page, axes, x, found)
    assert page[150:650, 150:850].sum() == 0


def test_two_readings_of_the_same_points_agree(root):
    table = pd.read_csv(root / "data" / "spx1993" / "markers.csv")
    for days, figure in ((17, 2), (318, 3)):
        first = table[(table.days == days) & (table.figure == 1)].set_index("strike").iv
        second = table[(table.days == days) & (table.figure == figure)].set_index("strike").iv
        assert (first - second).abs().max() < 0.05


def test_markers_lie_on_the_strike_grid(root):
    table = pd.read_csv(root / "data" / "spx1993" / "markers.csv")
    assert (table.x_read - table.strike / table.forward).abs().max() < 0.001


def test_bad_axes_raise():
    with pytest.raises(IndexError):
        find_axes(np.zeros((800, 1000)), (0.0, 1.0), (0.0, 10.0), rows=(0, 800))
