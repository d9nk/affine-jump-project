from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump.moex import parity_forward, split_code
from affinejump.pricing import implied_vol

FOLDER = ROOT / "data" / "moex"
MIN_DAYS = 7
MIN_STRIKES = 5
MIN_OPTIONS = 15
MIN_PRICE = 30.0


def read_day(path: Path, series: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(path).rename(columns={"TRADEDATE": "date", "SETTLEPRICE": "settle", "WAPRICE": "vwap",
                                            "NUMTRADES": "trades", "OPENPOSITION": "open_interest"})
    table = pd.concat([raw, split_code(raw.SECID)], axis=1)
    known = series[(series.year == int(path.name[:4])) & series.margined][["series", "expiry", "type"]]
    table = table.merge(known, on="series", how="inner")
    table["days"] = (pd.to_datetime(table.expiry) - pd.to_datetime(table.date)).dt.days

    chosen = []
    for _, part in table[table.days >= MIN_DAYS].groupby("expiry"):
        forward = parity_forward(part)
        otm = np.where(part.strike < forward, part.type == "P", part.type == "C")
        keep = part[otm & (part.trades.fillna(0) > 0) & (part.settle >= MIN_PRICE)].copy()
        if not np.isfinite(forward) or len(keep) < MIN_STRIKES:
            continue

        keep["forward"] = forward
        for column in ("settle", "vwap"):
            shift = np.where(keep.type == "P", keep.forward - keep.strike, 0.0)
            keep[f"iv_{column}"] = 100.0 * implied_vol((keep[column] + shift) / forward, 1.0, keep.strike / forward, keep.days / 365.0)
        chosen.append(keep[keep.iv_settle.notna()])

    if not chosen:
        return pd.DataFrame()
    return pd.concat(chosen)


if __name__ == "__main__":
    series = pd.read_csv(FOLDER / "series.csv")
    columns = ["month", "leg", "date", "days", "strike", "forward", "type", "settle", "vwap", "trades", "open_interest",
               "iv_settle", "iv_vwap"]

    frames = []
    for path in sorted((FOLDER / "raw").glob("*.csv")):
        day = read_day(path, series)
        if len(day) < MIN_OPTIONS or day.days.nunique() < 2:
            continue
        month, leg = path.stem.split("_")
        frames.append(day.assign(month=month, leg=leg)[columns].sort_values(["days", "strike"]))

    table = pd.concat(frames, ignore_index=True)
    table.to_csv(FOLDER / "options.csv", index=False, float_format="%.6g")

    legs = table.groupby("month").leg.nunique()
    gap = (table.iv_vwap - table.iv_settle).abs()
    print(len(table), "options,", table.date.nunique(), "days,", int((legs == 2).sum()), "complete months,",
          f"median |vwap - settle| = {gap.median():.2f} vol points")
