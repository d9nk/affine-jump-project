from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump.digitise import correlation_map, erase_polyline, find_axes, ink_runs, load_page, locate_marker, trace_polyline

OUT = ROOT / "data" / "spx1993"
BLUR = 1.2
HALF = 27

PAGES = {1: (22, (0.6, 1.2), (6, 24)), 2: (24, (0.9, 1.04), (6, 20)), 3: (25, (0.6, 1.2), (7, 16)),
         4: (26, (0.9, 1.15), (7, 17)), 5: (27, (0.9, 1.15), (6, 18)), 6: (28, (0.9, 1.15), (6, 20))}

LEGEND = {17: (862.5, 2450.0), 45: (940.5, 2450.0), 80: (1018.0, 2449.0), 136: (1095.0, 2450.0),
          227: (1172.2, 2450.0), 318: (1249.2, 2449.5)}

LEGEND_FIGURE_2 = (855.5, 2559.0)
LEGEND_FIGURE_3 = (878.0, 2837.5)
LEGEND_BOX = {1: (775, 2390, 1335, 3095), 2: (760, 2480, 1180, 3160), 3: (780, 2780, 1200, 3450)}
PASSES = 4

STRIKES = {17: [*range(425, 490, 5)],
           45: [395, 400, *range(410, 495, 5)],
           80: [350, 400, 430, 440, 445, 450, 455, 460, 465, 470, 475, 480, 490],
           136: [350, 375, *range(390, 500, 5)],
           227: [350, 375, 400, 410, 425, 450, 475, 500, 525],
           318: [*range(350, 575, 25)]}

GRID = np.round(np.arange(0.90, 1.101, 0.01), 2)
CURVES = {
    (2, "SVJJ"): [18.20, 17.10, 15.95, 14.65, 13.25, 11.85, 10.45, 9.35, 8.50, 7.90, 7.42, 7.00, 6.60],
    (2, "SV"): [16.72, 15.90, 15.05, 14.10, 13.15, 12.10, 11.00, 9.75, 8.40, 7.15, 6.38, 6.43, 6.80],
    (2, "SVJ-Y"): [18.30, 16.70, 15.05, 13.50, 12.20, 11.00, 10.05, 9.30, 8.65, 8.05, 7.50, 7.05, 6.85],
    (3, "SVJJ"): [15.17, 14.10, 13.03, 12.00, 10.98, 10.00, 9.05, 8.20, 7.60],
    (3, "SV"): [14.58, 13.60, 12.62, 11.70, 10.78, 9.92, 9.15, 8.50, 8.10],
    (3, "SVJ-Y"): [14.88, 13.95, 13.00, 12.00, 10.97, 10.00, 9.05, 8.25, 7.70],
    (4, "0%"): [16.50, 16.00, 15.45, 14.90, 14.30, 13.70, 13.07, 12.40, 11.70, 11.02, 10.33, 9.65, 9.05,
                8.54, 8.24, 8.13, 8.15, 8.24, 8.38, 8.54, 8.69],
    (4, "15%"): [8.39, 8.03, 7.92, 8.05, 8.36, 8.80, 9.35, 9.91],
    (4, "30%"): [8.17, 7.68, 7.53, 7.75, 8.33, 9.04, 9.73, 10.44],
    (5, "0%"): [17.75, 16.80, 15.85, 14.98, 14.18, 13.45, 12.75, 12.10, 11.50, 10.92, 10.35, 9.80, 9.25,
                8.74, 8.33, 8.09, 8.14, 8.58, 9.25, 10.06, 10.80],
    (5, "15%"): [8.72, 8.25, 7.98, 8.11, 8.64, 9.42, 10.20, 10.94],
    (5, "30%"): [8.68, 8.15, 7.81, 8.00, 8.73, 9.55, 10.33, 11.08],
    (6, "1.0"): [6.87, 6.95, 7.46, 8.16, 8.85, 9.53],
    (6, "0.5"): [6.78, 6.76, 7.17, 7.80, 8.46, 9.12],
    (6, "0"): [6.70, 6.59, 6.90, 7.47, 8.08, 8.71],
    (6, "-0.5"): [6.64, 6.45, 6.65, 7.11, 7.70, 8.29],
    (6, "-1.0"): [6.61, 6.35, 6.42, 6.78, 7.30, 7.85]}
BUNDLE_RANGE = (6.2, 19.8)
BAND = {2: 0.12, 3: 0.06, 4: 0.10, 5: 0.05, 6: 0.06}
SOLID = {(2, "SVJJ"), (3, "SVJJ"), (4, "0%"), (5, "0%")}


def extract_pages(pdf: Path, folder: Path) -> dict[int, np.ndarray]:
    pages = {}
    for figure, (page, _, _) in PAGES.items():
        stem = folder / f"figure{figure}"
        subprocess.run(["pdfimages", "-png", "-f", str(page), "-l", str(page), str(pdf), str(stem)], check=True)
        pages[figure] = load_page(f"{stem}-000.png")

    return pages


def peaks(score: np.ndarray, axes, level: float) -> pd.DataFrame:
    top = (score == ndimage.maximum_filter(score, size=25)) & (score > level)
    rows, cols = np.nonzero(top)
    x, y = axes.to_data(cols, rows)

    table = pd.DataFrame({"x": x, "y": y, "score": score[rows, cols]})
    inside = table.x.between(axes.x_range[0] + 0.003, axes.x_range[1] - 0.003)
    inside &= table.y.between(axes.y_range[0] + 0.1, axes.y_range[1] - 0.1)
    return table[inside]


def template_at(page: np.ndarray, centre: tuple[float, float]) -> np.ndarray:
    row, col = round(centre[0]), round(centre[1])
    return page[row - HALF:row + HALF + 1, col - HALF:col + HALF + 1]


def fit_forward(found: pd.DataFrame, strikes: list[int]) -> float:
    x = found.x.to_numpy()

    def loss(forward: float) -> float:
        distance = np.abs(np.array(strikes)[:, None] / forward - x).min(axis=1)
        return float(np.minimum(distance, 0.002).sum())

    grid = np.arange(460.0, 480.0, 0.05)
    best = grid[np.argmin([loss(f) for f in grid])]
    return float(minimize_scalar(loss, bounds=(best - 0.2, best + 0.2), method="bounded").x)


def with_segments(template: np.ndarray, slopes: tuple[float, float]) -> np.ndarray:
    rows, cols = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1].astype(float)
    result = template.copy()

    for side, slope in zip((-1, 1), slopes):
        distance = np.abs(rows - slope * cols) / np.hypot(1.0, slope)
        stroke = np.exp(-0.5 * (np.maximum(distance - 1.5, 0.0) / BLUR) ** 2)
        stroke[side * cols < 0] = 0.0
        result = np.maximum(result, stroke)

    return result


def pixel_slopes(axes, x: np.ndarray, y: np.ndarray, i: int) -> tuple[float, float]:
    col, row = axes.to_pixel(x, y)
    left = (row[i] - row[i - 1]) / (col[i] - col[i - 1]) if i > 0 else None
    right = (row[i + 1] - row[i]) / (col[i + 1] - col[i]) if i + 1 < len(x) else None
    return left if left is not None else right, right if right is not None else left


def read_markers(page: np.ndarray, figure: int, centre, days: int, connected: bool) -> pd.DataFrame:
    axes = find_axes(page, *PAGES[figure][1:])
    smooth = ndimage.gaussian_filter(page, BLUR)
    marker = template_at(smooth, centre)
    off_row, off_col = centre[0] - round(centre[0]), centre[1] - round(centre[1])

    score = correlation_map(smooth, marker)
    top, left, bottom, right = LEGEND_BOX[figure]
    score[top:bottom, left:right] = 0.0
    strikes = np.array(STRIKES[days], float)

    found = peaks(score, axes, 0.6)
    forward = fit_forward(found, STRIKES[days])
    x = strikes / forward

    y = np.full(len(x), np.nan)
    for i in range(len(x)):
        near = found[(found.x - x[i]).abs() < 0.0012]
        if len(near):
            y[i] = float(near.sort_values("score").y.iloc[-1])
    secure = np.isfinite(y)
    y = PchipInterpolator(x[secure], y[secure])(x)

    quality, columns = np.zeros(len(x)), np.zeros(len(x))
    for _ in range(PASSES):
        update = y.copy()
        for i in range(len(x)):
            template = with_segments(marker, pixel_slopes(axes, x, y, i)) if connected else marker
            col, row = axes.to_pixel(x[i], y[i])
            c0, r0 = int(round(float(col))), int(round(float(row)))

            patch = smooth[r0 - 3 * HALF:r0 + 3 * HALF + 1, c0 - 3 * HALF:c0 + 3 * HALF + 1]
            local = correlation_map(patch, template)
            c, r, quality[i] = locate_marker(local, 3 * HALF, 3 * HALF, 3, 8)
            columns[i], value = axes.to_data(c + c0 - 3 * HALF + off_col, r + r0 - 3 * HALF + off_row)
            update[i] = float(value)
        y = update

    return pd.DataFrame({"days": days, "strike": strikes.astype(int), "forward": forward, "x_read": columns,
                         "iv": y, "score": quality, "figure": figure})


def read_curves(pages: dict[int, np.ndarray], options: pd.DataFrame) -> pd.DataFrame:
    moneyness = {figure: (options.strike / options.forward)[options.days == days].to_numpy()
                 for figure, days in ((2, 17), (3, 318))}
    axes = {figure: find_axes(pages[figure], *PAGES[figure][1:]) for figure in range(2, 7)}

    smooth = {figure: ndimage.gaussian_filter(pages[figure], BLUR) for figure in axes}

    rows = []
    for (figure, curve), guess in CURVES.items():
        x = moneyness.get(figure, GRID[-len(guess):])
        values = trace_polyline(smooth[figure], axes[figure], x, guess, BAND[figure])
        if (figure, curve) in SOLID:
            erase_polyline(smooth[figure], axes[figure], x, values)
        rows += [{"figure": figure, "curve": curve, "x": a, "iv": b} for a, b in zip(x, values)]

    for x in GRID[(GRID > 0.905) & (GRID < 1.035)]:
        runs = ink_runs(pages[6], axes[6], float(x), BUNDLE_RANGE)
        rows.append({"figure": 6, "curve": "bundle", "x": x, "iv": float(np.mean(runs))})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        pages = extract_pages(args.pdf, Path(folder))

    tables = [read_markers(pages[1], 1, centre, days, connected=True) for days, centre in LEGEND.items()]
    tables.append(read_markers(pages[2], 2, LEGEND_FIGURE_2, 17, connected=False))
    tables.append(read_markers(pages[3], 3, LEGEND_FIGURE_3, 318, connected=False))

    markers = pd.concat(tables, ignore_index=True)
    markers.to_csv(OUT / "markers.csv", index=False, float_format="%.5f")

    finer = markers[markers.figure > 1]
    rest = markers[(markers.figure == 1) & ~markers.days.isin(finer.days)]
    options = pd.concat([finer, rest]).sort_values(["days", "strike"])[["days", "strike", "forward", "iv", "figure"]]
    if len(options) != 87:
        raise RuntimeError(f"the paper uses 87 options, the figures gave {len(options)}")
    options.to_csv(OUT / "options.csv", index=False, float_format="%.4f")

    curves = read_curves(pages, options)
    curves.to_csv(OUT / "figure_curves.csv", index=False, float_format="%.4f")
