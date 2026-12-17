from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

INK_LEVEL = 128


def load_page(path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return (np.asarray(Image.open(path).convert("L")) < INK_LEVEL).astype(float)


def _longest_lines(profile: np.ndarray, level: float) -> list[float]:
    index = np.flatnonzero(profile > level)
    groups = np.split(index, np.flatnonzero(np.diff(index) > 3) + 1)

    return [float(np.average(g, weights=profile[g])) for g in groups if len(g)]


def _line_centres(page: np.ndarray, position: float, along: np.ndarray, axis: int, half_width: int = 12) -> np.ndarray:
    lo, hi = int(position) - half_width, int(position) + half_width + 1
    centres = []

    for s in along:
        window = page[lo:hi, s - 8:s + 9].sum(axis=1) if axis == 0 else page[s - 8:s + 9, lo:hi].sum(axis=0)
        ink = np.flatnonzero(window >= 12)
        centres.append(lo + ink.mean() if len(ink) and np.ptp(ink) <= 5 else np.nan)

    return np.array(centres)


@dataclass(frozen=True)
class Axes:
    corners: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]

    def _map(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        tl, tr, bl, br = self.corners
        weights = [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]

        col = sum(w * p[0] for w, p in zip(weights, (tl, tr, bl, br)))
        row = sum(w * p[1] for w, p in zip(weights, (tl, tr, bl, br)))
        return col, row

    def to_pixel(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        u = (x - self.x_range[0]) / (self.x_range[1] - self.x_range[0])
        v = (self.y_range[1] - y) / (self.y_range[1] - self.y_range[0])
        return self._map(u, v)

    def to_data(self, col, row) -> tuple[np.ndarray, np.ndarray]:
        col, row = np.asarray(col, float), np.asarray(row, float)
        width = self.corners[1][0] - self.corners[0][0]
        height = self.corners[2][1] - self.corners[0][1]
        u, v = (col - self.corners[0][0]) / width, (row - self.corners[0][1]) / height

        for _ in range(20):
            c, r = self._map(u, v)
            u, v = u + (col - c) / width, v + (row - r) / height

        x = self.x_range[0] + u * (self.x_range[1] - self.x_range[0])
        y = self.y_range[1] - v * (self.y_range[1] - self.y_range[0])
        return x, y


def find_axes(page: np.ndarray, x_range, y_range, rows=(400, 2950)) -> Axes:
    area = page[rows[0]:rows[1]]
    lines = _longest_lines(ndimage.uniform_filter1d(area.sum(axis=1), 5), 0.3 * page.shape[1])
    top, bottom = rows[0] + lines[0], rows[0] + lines[-1]

    inside = page[int(top):int(bottom)]
    cols = _longest_lines(ndimage.uniform_filter1d(inside.sum(axis=0), 9), 0.28 * (bottom - top))
    left, right = cols[0], cols[-1]

    xs = np.arange(int(left) + 60, int(right) - 60, 40)
    ys = np.arange(int(top) + 60, int(bottom) - 60, 40)
    fits = {}
    for name, position, along, axis in (("top", top, xs, 0), ("bottom", bottom, xs, 0),
                                        ("left", left, ys, 1), ("right", right, ys, 1)):
        centres = _line_centres(page, position, along, axis)
        keep = np.isfinite(centres)
        fits[name] = np.polyfit(along[keep], centres[keep], 1)

    def corner(horizontal, vertical):
        a, b = fits[horizontal]
        c, d = fits[vertical]
        row = (a * d + b) / (1 - a * c)
        return c * row + d, row

    corners = np.array([corner("top", "left"), corner("top", "right"), corner("bottom", "left"), corner("bottom", "right")])
    return Axes(corners, tuple(x_range), tuple(y_range))


def correlation_map(page: np.ndarray, template: np.ndarray) -> np.ndarray:
    ones = np.ones_like(template)
    centred = template - template.mean()

    total = fftconvolve(page, ones, mode="same")
    square = fftconvolve(page ** 2, ones, mode="same")
    spread = np.sqrt(np.maximum(square - total ** 2 / template.size, 1e-6)) * np.sqrt((centred ** 2).sum())

    return fftconvolve(page, centred[::-1, ::-1], mode="same") / spread


def _parabola_shift(left: float, centre: float, right: float) -> float:
    curvature = left - 2 * centre + right
    return 0.0 if curvature >= 0 else 0.5 * (left - right) / curvature


def locate_marker(score: np.ndarray, col: float, row: float, half_x: int, half_y: int) -> tuple[float, float, float]:
    c0, r0 = int(round(col)), int(round(row))
    window = score[r0 - half_y:r0 + half_y + 1, c0 - half_x:c0 + half_x + 1]
    i, j = np.unravel_index(np.argmax(window), window.shape)
    r, c = r0 - half_y + i, c0 - half_x + j

    dr = _parabola_shift(score[r - 1, c], score[r, c], score[r + 1, c])
    dc = _parabola_shift(score[r, c - 1], score[r, c], score[r, c + 1])
    return c + dc, r + dr, float(score[r, c])


def ink_runs(page: np.ndarray, axes: Axes, x: float, y_range, half_width: int = 2) -> list[float]:
    col, _ = axes.to_pixel(x, y_range[0])
    _, low = axes.to_pixel(x, y_range[0])
    _, high = axes.to_pixel(x, y_range[1])

    c, r0, r1 = int(round(float(col))), int(float(high)), int(float(low))
    strip = page[r0:r1, c - half_width:c + half_width + 1].mean(axis=1) > 0.5
    index = np.flatnonzero(strip)
    if not len(index):
        return []

    groups = np.split(index, np.flatnonzero(np.diff(index) > 1) + 1)
    return [float(axes.to_data(c, r0 + g.mean())[1]) for g in groups]


def trace_polyline(page: np.ndarray, axes: Axes, x: np.ndarray, guess: np.ndarray, band: float, steps: int = 81) -> np.ndarray:
    x, guess = np.asarray(x, float), np.asarray(guess, float)
    levels = guess[:, None] + np.linspace(-band, band, steps)
    cols, rows = axes.to_pixel(np.repeat(x[:, None], steps, axis=1), levels)

    total = np.zeros(steps)
    choices = []
    for i in range(len(x) - 1):
        t = np.linspace(0.0, 1.0, max(int(abs(cols[i + 1, 0] - cols[i, 0])), 2))
        col = cols[i][:, None, None] * (1 - t) + cols[i + 1][None, :, None] * t
        row = rows[i][:, None, None] * (1 - t) + rows[i + 1][None, :, None] * t
        ink = ndimage.map_coordinates(page, [row, col], order=1).mean(axis=2)

        value = total[:, None] + ink
        choices.append(np.argmax(value, axis=0))
        total = np.max(value, axis=0)

    path = [int(np.argmax(total))]
    for back in reversed(choices):
        path.append(int(back[path[-1]]))

    return levels[np.arange(len(x)), path[::-1]]


def erase_polyline(page: np.ndarray, axes: Axes, x: np.ndarray, y: np.ndarray, radius: int = 5) -> None:
    cols, rows = axes.to_pixel(x, y)
    line = np.arange(int(cols[0]) - radius, int(cols[-1]) + radius + 1)
    centres = np.interp(line, cols, rows)

    for col, centre in zip(line, centres):
        page[int(round(centre)) - radius:int(round(centre)) + radius + 1, col] = 0.0
