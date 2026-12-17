from __future__ import annotations

import numpy as np
from scipy import stats


def hac_mean_test(x, lags: int = 4) -> dict[str, float]:
    x = np.asarray(x, float)
    n, mean = len(x), float(np.mean(x))
    e = x - mean

    variance = float(e @ e) / n
    for lag in range(1, lags + 1):
        variance += 2.0 * (1.0 - lag / (lags + 1)) * float(e[lag:] @ e[:-lag]) / n

    error = np.sqrt(variance / n)
    t = mean / error
    return {"mean": mean, "std_error": float(error), "t": float(t), "p": float(2.0 * stats.t.sf(abs(t), n - 1))}


def sign_test(x) -> dict[str, float]:
    x = np.asarray(x, float)
    x = x[x != 0.0]
    share = float(np.mean(x > 0))
    return {"share": share, "n": len(x), "p": float(stats.binomtest(int(np.sum(x > 0)), len(x), 0.5).pvalue)}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))

    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return out


def sup_f(x: np.ndarray, trim: float = 0.15) -> tuple[float, int]:
    x = np.asarray(x, float)
    n = len(x)
    cuts = np.arange(int(np.ceil(trim * n)), int(np.floor((1 - trim) * n)) + 1)

    total = np.cumsum(x)
    left = total[cuts - 1] / cuts
    right = (total[-1] - total[cuts - 1]) / (n - cuts)
    between = cuts * (n - cuts) / n * (left - right) ** 2
    within = np.sum((x - x.mean()) ** 2) - between
    f = between / (within / (n - 2))
    best = int(np.argmax(f))
    return float(f[best]), int(cuts[best])


def break_test(x, reps: int = 9999, block: int = 3, seed: int = 0) -> dict[str, float]:
    x = np.asarray(x, float)
    stat, cut = sup_f(x)
    rng = np.random.default_rng(seed)

    blocks = [x[i:i + block] for i in range(0, len(x), block)]
    count = 0
    for _ in range(reps):
        order = rng.permutation(len(blocks))
        count += sup_f(np.concatenate([blocks[i] for i in order]))[0] >= stat

    return {"sup_f": stat, "cut": cut, "p": (1 + count) / (1 + reps)}
