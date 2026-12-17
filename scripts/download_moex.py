from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump.moex import Iss, split_code, trusted_root

RAW = ROOT / "data" / "moex" / "raw"
LOOKAHEAD = 8

local = threading.local()


def client(certificate: Path) -> Iss:
    if not hasattr(local, "iss"):
        local.iss = Iss(certificate)
    return local.iss


def first_wednesdays(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="WOM-1WED"))


def fetch_pair(month: pd.Timestamp, certificate: Path) -> str:
    stored = sorted(RAW.glob(f"{month:%Y-%m}_*.csv"))
    if len(stored) == 2:
        return f"{month:%Y-%m} stored"

    iss, found = client(certificate), []
    for shift in range(LOOKAHEAD):
        day = month + pd.Timedelta(days=shift)
        if day.day_of_week > 4:
            continue
        table = iss.options(f"{day:%Y-%m-%d}")
        if len(table) and (table.NUMTRADES.fillna(0) > 0).any():
            found.append(table)
        if len(found) == 2:
            break

    if len(found) < 2:
        return f"{month:%Y-%m} has {len(found)} trading days"
    for order, table in zip(("a", "b"), found):
        table.to_csv(RAW / f"{month:%Y-%m}_{order}.csv", index=False)
    return f"{month:%Y-%m} {len(found[0])} {len(found[1])}"


def fetch_series(certificate: Path, workers: int) -> None:
    path = RAW.parent / "series.csv"
    known = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["year", "series", "secid", "expiry", "type", "margined"])

    frames = []
    for file in sorted(RAW.glob("*.csv")):
        table = pd.read_csv(file)
        table = table[(table.NUMTRADES.fillna(0) > 0) | (table.OPENPOSITION.fillna(0) > 0)]
        frames.append(split_code(table.SECID).assign(secid=table.SECID, year=int(file.name[:4])))

    wanted = pd.concat(frames).drop_duplicates(["year", "series"])
    wanted = wanted[~(wanted.year.astype(str) + wanted.series).isin(known.year.astype(str) + known.series)]

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(lambda code: client(certificate).expiry(code), wanted.secid))

    fresh = pd.concat([wanted[["year", "series", "secid"]].reset_index(drop=True), pd.DataFrame(answers)], axis=1)
    pd.concat([known, fresh], ignore_index=True).sort_values(["year", "series"]).to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-12-14")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    root_ca = trusted_root(RAW.parent)

    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(lambda month: fetch_pair(month, root_ca), first_wednesdays(args.start, args.end)):
            print(line, flush=True)

    fetch_series(root_ca, args.workers)
