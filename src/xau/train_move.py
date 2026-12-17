"""Will a trend move happen? Predict whether price travels at least `mult` ATR
(in either direction) within the horizon, instead of which direction.

Volatility clusters and the documents' setups (compression, sweeps, events) are
about *when* a move starts, so this target is far more learnable than direction.
Compared against a model that only sees recent volatility (atr_ratio, range compression).
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .bars import load
from .labels import SETTINGS
from .paths import ARTIFACTS, PROCESSED
from .train import PARAMS_REG, add_event_flags, feature_cols

VOL_ONLY = ["atr_ratio", "range20_atr", "range50_atr", "bb_width", "rel_vol", "range_atr"]


def move_label(tf: str, index: pd.Index, atr: pd.Series, horizon: int, mult: float) -> pd.Series:
    b = load(tf).reindex(index)
    c, h, l = b["close"].values, b["high"].values, b["low"].values
    a = atr.values
    n = len(c)
    y = np.full(n, np.nan)
    for i in range(n - horizon):
        hi = np.nanmax(h[i + 1:i + horizon + 1]); lo = np.nanmin(l[i + 1:i + horizon + 1])
        y[i] = float(max(hi - c[i], c[i] - lo) >= mult * a[i])
    return pd.Series(y, index=index)


def run(tf: str, mult: float, first_test_year: int = 2018, rounds: int = 300, seeds: int = 3) -> dict:
    h = SETTINGS[tf]["horizon"]
    df = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet"))
    df["ym"] = move_label(tf, df.index, df["atr"], h, mult)
    df = df[df["ym"].notna() & (df.index.year >= 2013)]
    cols = [c for c in feature_cols(df, None, True) if c != "ym"]
    params = {**PARAMS_REG, "objective": "binary"}
    params.pop("num_class", None)
    out, rows = [], []
    for Y in sorted(y for y in df.index.year.unique() if y >= first_test_year):
        test = df[df.index.year == Y]
        train = df[df.index < test.index[0]].iloc[:-h]
        res = {}
        for name, cs in (("full", cols), ("vol_only", VOL_ONLY)):
            ps = [lgb.train({**params, "seed": 7 + s}, lgb.Dataset(train[cs], train["ym"]), rounds).predict(test[cs])
                  for s in range(seeds)]
            res[name] = np.mean(ps, axis=0)
        rows.append({"year": Y, "base_rate": float(test["ym"].mean()),
                     "auc_full": roc_auc_score(test["ym"], res["full"]),
                     "auc_vol_only": roc_auc_score(test["ym"], res["vol_only"])})
        out.append(pd.DataFrame({"p_move": res["full"], "p_move_vol": res["vol_only"], "ym": test["ym"]}, index=test.index))
        print(f"  {tf} {Y}: AUC full {rows[-1]['auc_full']:.3f} vs vol-only {rows[-1]['auc_vol_only']:.3f} "
              f"(base rate {rows[-1]['base_rate']:.2f})", flush=True)
    P = pd.concat(out)
    s = {"tf": tf, "mult": mult, "horizon": h,
         "auc_full": roc_auc_score(P["ym"], P["p_move"]), "auc_vol_only": roc_auc_score(P["ym"], P["p_move_vol"]),
         "base_rate": float(P["ym"].mean()),
         "move_rate_top20pct": float(P.loc[P["p_move"] >= P["p_move"].quantile(0.8), "ym"].mean()),
         "move_rate_bottom20pct": float(P.loc[P["p_move"] <= P["p_move"].quantile(0.2), "ym"].mean()),
         "folds": rows}
    d = ARTIFACTS / tf / f"move_{mult}"
    d.mkdir(parents=True, exist_ok=True)
    P.to_parquet(d / "oos_predictions.parquet")
    (d / "summary.json").write_text(json.dumps(s, indent=2))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["D1", "H4", "H2"])
    ap.add_argument("--mult", type=float, default=2.5)
    a = ap.parse_args()
    for tf in a.tf:
        s = run(tf, a.mult)
        print(json.dumps({k: v for k, v in s.items() if k != "folds"}, indent=1), flush=True)
