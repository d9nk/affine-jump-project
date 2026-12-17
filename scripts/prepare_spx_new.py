from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump.pricing import implied_vol

OUT = ROOT / "data" / "spx_new"
TARGET_DAYS = [17, 45, 80, 136, 227, 318]
RANGE = (0.742, 1.167)
MAX_STRIKES = 25
PARITY_BAND = 0.04


def read_2023(folder: Path) -> pd.DataFrame:
    raw = pd.read_csv(folder / "SPX_option_chain.csv")
    return pd.DataFrame({"date": raw["Trade Date"], "expiry": raw["Expiry Date"], "type": raw["Call/Put"].str.upper(),
                         "strike": raw["Strike"], "bid": raw["Bid Price"], "ask": raw["Ask Price"]})


def read_2026(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("SPX_*_24112026_YF.xlsx")):
        raw = pd.read_excel(path)
        frames.append(pd.DataFrame({"date": raw.ObservationDate, "expiry": raw.ExpirationDate, "type": raw.OptionType.str[0],
                                    "strike": raw.strike, "bid": raw.Bid, "ask": raw.Ask}))
    return pd.concat(frames, ignore_index=True)


def parity(part: pd.DataFrame) -> tuple[float, float]:
    quoted = part[(part.bid > 0) & (part.ask > part.bid)]
    table = quoted.assign(mid=0.5 * (quoted.bid + quoted.ask)).pivot_table(index="strike", columns="type", values="mid").dropna()
    gap = table.C - table.P

    centre = float(gap.abs().idxmin())
    near = np.abs(table.index / centre - 1.0) < PARITY_BAND
    slope, intercept = np.polyfit(table.index[near], gap[near], 1)
    return intercept / -slope, -slope


def choose_expiries(table: pd.DataFrame) -> dict[int, pd.DataFrame]:
    days = (pd.to_datetime(table.expiry) - pd.to_datetime(table.date)).dt.days
    size = table.assign(days=days)[days >= 7].groupby("days").size()
    monthly = [d for d in size.index if (pd.to_datetime(table.date.iloc[0]) + pd.Timedelta(days=int(d))).day in range(15, 22)]

    chosen = sorted({min(monthly, key=lambda d: abs(d - target)) for target in TARGET_DAYS})
    return {int(d): table[days == d] for d in chosen}


def thin(part: pd.DataFrame) -> pd.DataFrame:
    grid = np.linspace(part.moneyness.min(), part.moneyness.max(), MAX_STRIKES)
    index = {int((part.moneyness - g).abs().to_numpy().argmin()) for g in grid}
    return part.iloc[sorted(index)]


def build(table: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for days, part in choose_expiries(table).items():
        forward, discount = parity(part)
        part = part[(part.bid > 0) & (part.ask > part.bid)].assign(days=days, forward=forward, discount=discount)
        part["moneyness"] = part.strike / forward
        otm = np.where(part.strike < forward, part.type == "P", part.type == "C")
        part = part[otm & part.moneyness.between(*RANGE)].sort_values("strike").drop_duplicates("strike")

        tau = days / 365.0
        shift = np.where(part.type == "P", discount * (forward - part.strike), 0.0)
        for side, price in (("iv", 0.5 * (part.bid + part.ask)), ("iv_bid", part.bid), ("iv_ask", part.ask)):
            part[side] = 100.0 * implied_vol((price + shift) / (discount * forward), 1.0, part.moneyness, tau)
        frames.append(thin(part[part.iv.notna() & part.iv_bid.notna() & part.iv_ask.notna()]))
    return pd.concat(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder_2023", type=Path)
    parser.add_argument("folder_2026", type=Path)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["date", "days", "strike", "forward", "discount", "type", "bid", "ask", "iv", "iv_bid", "iv_ask"]
    both = pd.concat([build(read_2023(args.folder_2023)), build(read_2026(args.folder_2026))])
    both["date"] = pd.to_datetime(both.date).dt.strftime("%Y-%m-%d")
    both[columns].to_csv(OUT / "options.csv", index=False, float_format="%.6g")
    print(both.groupby(["date", "days"]).agg(n=("iv", "size"), forward=("forward", "first"), discount=("discount", "first"),
                                             low=("iv", "min"), high=("iv", "max")))
