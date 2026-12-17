from __future__ import annotations

import hashlib
import re
import ssl
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ISS = "https://iss.moex.com/iss"
HISTORY = f"{ISS}/history/engines/futures/markets/options/securities.json"
ROOT_CA_URL = "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt"
ROOT_CA_SHA256 = "d26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31"

PREFIX = "RI"
PAGE = 100
TIMEOUT = 60
ATTEMPTS = 6
COLUMNS = "TRADEDATE,SECID,SETTLEPRICE,WAPRICE,VOLUME,OPENPOSITION,NUMTRADES"
CODE = re.compile(r"^RI(?P<strike>\d+)(?P<series>[A-Z][A-X]\d[A-E]?(?:_\d{4})?)$")


def trusted_root(folder: Path) -> Path:
    path = folder / "russian_trusted_root_ca.pem"
    if not path.exists():
        response = requests.get(ROOT_CA_URL, timeout=TIMEOUT)
        response.raise_for_status()
        path.write_text(response.text)

    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(path.read_text().strip())).hexdigest()
    if digest != ROOT_CA_SHA256:
        path.unlink()
        raise RuntimeError("the certificate of the Russian Trusted Root CA has an unexpected fingerprint")

    return path


class Iss:
    def __init__(self, certificate: Path):
        self.session = requests.Session()
        self.session.verify = str(certificate)

    def get(self, url: str, **params) -> dict:
        for attempt in range(ATTEMPTS):
            try:
                response = self.session.get(url, params={"iss.meta": "off", **params}, timeout=TIMEOUT)
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as error:
                if attempt + 1 == ATTEMPTS:
                    raise RuntimeError(f"{url} failed after {ATTEMPTS} attempts") from error
                time.sleep(2 ** attempt)

    def page(self, date: str, start: int) -> tuple[list[list], int]:
        body = self.get(HISTORY, date=date, start=start, limit=PAGE, **{"history.columns": COLUMNS})
        cursor = body["history.cursor"]["data"]
        return body["history"]["data"], int(cursor[0][1]) if cursor else 0

    def options(self, date: str) -> pd.DataFrame:
        rows, total = self.page(date, 0)
        names = COLUMNS.split(",")
        if total == 0:
            return pd.DataFrame(columns=names)

        low, high = 0, (total - 1) // PAGE
        while low < high:
            middle = (low + high + 1) // 2
            block, _ = self.page(date, middle * PAGE)
            if block[0][1] < PREFIX:
                low = middle
            else:
                high = middle - 1

        found, start = [], low * PAGE
        while start < total:
            block, _ = self.page(date, start)
            found += [row for row in block if row[1].startswith(PREFIX)]
            if block[-1][1][:len(PREFIX)] > PREFIX:
                break
            start += len(block)

        table = pd.DataFrame(found, columns=names)
        return table[table.SECID.str.match(CODE)].reset_index(drop=True)

    def expiry(self, secid: str) -> dict[str, str]:
        body = self.get(f"{ISS}/securities/{secid}.json", **{"iss.only": "description"})
        fields = {row[0]: row[2] for row in body["description"]["data"]}
        name = fields.get("NAME", "").lower()
        kind = fields.get("OPTIONTYPE") or ("P" if "put" in name or "пут" in name else "C")

        return {"expiry": fields.get("LSTDELDATE") or fields.get("LSTTRADE"), "type": kind,
                "margined": "марж" in name or fields.get("MARGINSTYLE") == "Маржируемый"}


def split_code(secid: pd.Series) -> pd.DataFrame:
    parts = secid.str.extract(CODE)
    return pd.DataFrame({"strike": parts.strike.astype(float), "series": parts.series})


def parity_forward(chain: pd.DataFrame, pairs: int = 5) -> float:
    table = chain.pivot_table(index="strike", columns="type", values="settle", aggfunc="first")
    if not {"C", "P"} <= set(table.columns):
        return np.nan

    table = table.dropna()
    if table.empty:
        return np.nan

    forward = table.index + table.C - table.P
    near = (table.C - table.P).abs().to_numpy().argsort()[:pairs]
    return float(np.median(forward.to_numpy()[near]))
