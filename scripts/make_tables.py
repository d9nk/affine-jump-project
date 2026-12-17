from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
TARGET = ROOT / "reports" / "tables.md"
README = ROOT / "README.md"


def read(*parts: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS.joinpath(*parts))


def markdown(table: pd.DataFrame) -> str:
    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def pvalue(p: float) -> str:
    if pd.isna(p):
        return "check"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def deviations() -> pd.DataFrame:
    table = read("deviations", "deviations.csv")
    return table.rename(columns={"where": "Where", "reproduced": "Reproduced", "paper": "Paper", "ours": "Ours", "cause": "Cause",
                                 "evidence": "Evidence"})


def hypotheses() -> pd.DataFrame:
    table = read("hypotheses", "hypotheses.csv")
    return pd.DataFrame({"Data": table.topic, "Claim": table.claim, "Null hypothesis": table.null_hypothesis, "Test": table.test,
                         "Observed": table.observed, "p-value": table.p.map(pvalue), "p, Holm": table.p_holm.map(pvalue)})


def table_one() -> pd.DataFrame:
    table = read("deviations", "table1_numbers.csv")
    wide = {}
    for name, part in table.groupby("model", sort=False):
        wide[f"{name}, ours"] = part.set_index("parameter").ours
        wide[f"{name}, paper"] = part.set_index("parameter").paper
    frame = pd.DataFrame(wide).reindex(["rho", "vbar", "kappa", "sigma", "lam", "mubar", "sig_y", "mu_v", "rho_j", "sqrt_v0", "mse"])
    return frame.map(lambda v: "" if pd.isna(v) else f"{v:.4g}").reset_index(names="parameter")


def panel() -> pd.DataFrame:
    rows = []
    for price, label in (("settle", "settlement"), ("vwap", "trades")):
        table = read("panel", f"daily_{price}.csv")
        for top, bottom in (("SVJ-Y", "SV"), ("SVJJ", "SVJ-Y"), ("SVT", "SV"), ("SVT", "SVJ-Y")):
            if not {top, bottom} <= set(table.model):
                continue
            row = {"prices": label, "ratio of MSE": f"{top} / {bottom}"}
            for column, title in (("mse", "same day"), ("mse_held", "held-out strikes"), ("mse_next_state", "next day, vol updated"), ("mse_next", "next day")):
                wide = table.pivot(index="month", columns="model", values=column)
                ratio = wide[top] / wide[bottom]
                row[title] = f"{ratio.median():.3f} ({np.mean(ratio < 1):.0%})"
            rows.append(row)
    return pd.DataFrame(rows)


def held_out() -> pd.DataFrame:
    table = read("identification", "held_out.csv")
    wide = table.groupby(["scheme", "model"]).agg(train=("mse_train", "mean"), test=("mse_test", "mean"), median=("mse_test", "median"),
                                                  vol=("vol_rmse_test", "mean")).reset_index()
    return wide.round(4).rename(columns={"train": "MSE, fitted part", "test": "MSE, held-out, mean", "median": "MSE, held-out, median",
                                         "vol": "held-out vol RMSE, points"})


def spx_days() -> pd.DataFrame:
    table, folds = read("spx_new", "summary.csv"), read("spx_new", "left_out.csv")
    mean = folds.groupby(["date", "model"]).vol_rmse_test.mean().rename("left_out")
    table = table.merge(mean, on=["date", "model"])
    return pd.DataFrame({"date": table.date, "model": table.model, "options": table.options, "price RMSE, % of forward": table.rmse_pct_forward.round(4),
                         "vol RMSE, points": table.vol_rmse.round(3), "inside bid-ask": table.inside_spread.map(lambda v: "" if pd.isna(v) else f"{v:.0%}"),
                         "vol RMSE, maturity left out": table.left_out.round(3), "sigma_v": table.sigma.round(3)})


def rounding() -> pd.DataFrame:
    table = read("reproduction", "rounding.csv")
    best = read("reproduction", "fit_summary.csv").query("clock == 252").set_index("model").mse
    return pd.DataFrame({"model": table.model, "paper, printed MSE": table.paper_mse, "MSE at the printed digits": table.mse_printed_digits.round(5),
                         "best MSE within their rounding": table.mse_within_rounding.round(5), "our optimum": table.model.map(best).round(5)})


def discounting() -> pd.DataFrame:
    table, first = read("reproduction", "discounting.csv"), read("deviations", "table1_numbers.csv")
    return pd.DataFrame({"model": table.model, "parameter": table.parameter, "paper": table.paper, "premium discounted on days/365": first.ours.round(4),
                         "on days/252": table.ours.round(4)})


def losses() -> pd.DataFrame:
    return read("identification", "loss_functions.csv")[["loss", "model", "mse_price", "vol_rmse", "kappa", "vbar", "sigma", "rho"]].round(4)


def bootstrap() -> pd.DataFrame:
    table = read("identification", "bootstrap.csv").round(4)
    return table


SECTIONS = [("Every deviation from the paper", deviations), ("Our claims as null hypotheses", hypotheses), ("Table I", table_one),
            ("Table I and the rounding of its digits", rounding), ("Table I under two discounting conventions", discounting),
            ("RTS panel: median ratio of MSE, in brackets the share of months below one", panel), ("2 November 1993, held-out options", held_out),
            ("Two loss functions, 2 November 1993", losses), ("Bootstrap of the nested comparisons", bootstrap), ("S&P 500 options, three days", spx_days)]


def refresh_readme() -> None:
    if not README.exists():
        raise FileNotFoundError(README)
    text = README.read_text()
    for name, make in (("deviations", deviations), ("hypotheses", hypotheses)):
        pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.DOTALL)
        if not pattern.search(text):
            raise RuntimeError(f"README.md has no {name} section")
        text = pattern.sub(lambda m: m.group(1) + markdown(make()) + "\n" + m.group(2), text)
    README.write_text(text)


if __name__ == "__main__":
    parts = [f"## {number}. {title}\n\n{markdown(make())}" for number, (title, make) in enumerate(SECTIONS, 1)]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("# Tables\n\n" + "\n\n".join(parts) + "\n")
    refresh_readme()
