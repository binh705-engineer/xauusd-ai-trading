"""Meta-labeling: the documents choose the side, the model chooses which setups to take.

Every bar where a document setup (rules.SIGNALS) fires becomes a candidate 1:2 trade in that
setup's direction (structure stop, TP = 2 x SL, spread charged). The model sees the features,
the side and which setup fired, and predicts whether the trade reaches TP before SL.
Walk-forward by year. Trades are taken when p is above a causal percentile of past candidates.
Baselines: take every candidate; take every bar on the same side ("drift").
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .bars import load
from .paths import ARTIFACTS, PROCESSED
from .rules import SIGNALS
from .train import PARAMS_REG, add_event_flags, feature_cols
from .train_rr import HORIZON, risks, trade_r


def candidates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, (name, (fn, side)) in enumerate(SIGNALS.items()):
        try:
            m = fn(df).fillna(False).astype(bool)
        except KeyError:
            continue
        rows.append(pd.DataFrame({"side": side, "setup": k}, index=df.index[m]))
    c = pd.concat(rows)
    # one candidate per bar and side; keep the count of agreeing setups
    c = c.groupby([c.index, "side"]).agg(setup=("setup", "first"), n_setups=("setup", "size")).reset_index(level=1)
    return c


def run(tf: str, stop: str = "struct", target: str = "win", first_test_year: int = 2018, rounds: int = 300, seeds: int = 3) -> pd.DataFrame:
    h = HORIZON[tf]
    df = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet"))
    df = df[df.index.year >= 2013]
    b = load(tf)
    cols = feature_cols(df, None, True)
    R_side = {}
    for side in (1, -1):
        R_side[side], w = trade_r(b, df.index, risks(df, stop, side), side, h)
        R_side[side] = pd.DataFrame({"R": R_side[side], "win": w}, index=df.index)
    c = candidates(df)
    X = df.loc[c.index, cols].copy()
    X["side"] = c["side"].values; X["setup"] = c["setup"].values; X["n_setups"] = c["n_setups"].values
    # side-aware features: flip signed features so "with the trade" means the same thing for longs and shorts
    for col in ("mss_state", "msi_state", "ret_12", "ret_24", "ema50_dist", "d1_mss_state" if "d1_mss_state" in X else "ret_6"):
        if col in X:
            X[f"{col}_x_side"] = X[col] * X["side"]
    R = np.where(c["side"].values > 0, R_side[1].loc[c.index, "R"].values, R_side[-1].loc[c.index, "R"].values)
    W = np.where(c["side"].values > 0, R_side[1].loc[c.index, "win"].values, R_side[-1].loc[c.index, "win"].values)
    X["R"], X["win"] = R, W
    X = X[np.isfinite(X["R"])]
    feats = [col for col in X.columns if col not in ("R", "win", "y")]
    reg = target == "R"
    params = {**PARAMS_REG, "objective": "huber" if reg else "binary", "min_data_in_leaf": 100}
    X["y"] = X["R"].clip(-1.5, 2) if reg else X["win"]
    params.pop("num_class", None)
    out = []
    for Y in sorted(y for y in X.index.year.unique() if y >= first_test_year):
        test = X[X.index.year == Y]
        cut = df.index[max(df.index.get_indexer([test.index[0]])[0] - h, 0)]
        trn = X[X.index < cut]
        p = np.mean([lgb.train({**params, "seed": 7 + s}, lgb.Dataset(trn[feats], trn["y"], categorical_feature=["setup"]),
                               rounds).predict(test[feats]) for s in range(seeds)], axis=0)
        out.append(pd.DataFrame({"p": p, "R": test["R"], "win": test["win"], "side": test["side"], "setup": test["setup"]},
                                index=test.index))
    P = pd.concat(out)
    P["pct"] = P["p"].rolling(500, min_periods=200).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    rows = []
    for side_name, sm in (("both", P["side"] != 0), ("long", P["side"] > 0), ("short", P["side"] < 0)):
        drift = pd.concat([R_side[1]["R"], -0 + R_side[-1]["R"]]).loc[lambda s: s.index.year >= first_test_year]
        base = (R_side[1]["R"] if side_name == "long" else R_side[-1]["R"] if side_name == "short" else drift)
        base = base[base.index.year >= first_test_year].mean()
        for sname, m in (("all setups", sm), ("top 50%", sm & (P["pct"] >= .5)), ("top 30%", sm & (P["pct"] >= .7)),
                         ("top 10%", sm & (P["pct"] >= .9))):
            r = P.loc[m.fillna(False), "R"]
            r = r[~r.index.duplicated()]
            if len(r) < 30:
                continue
            yrs = r.groupby(r.index.year).mean()
            ipos = df.index.get_indexer(r.index); keep = []; last = -10**9
            for j, i in enumerate(ipos):
                if i - last >= h:
                    keep.append(j); last = i
            rn = r.iloc[keep]
            rows.append({"tf": tf, "side": side_name, "set": sname, "n": len(r), "per_year": round(len(r) / 9, 0),
                         "win%": round(100 * P.loc[r.index, "win"].mean(), 1), "avg_R": round(r.mean(), 3),
                         "t": round(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-9), 2),
                         "years_pos": f"{(yrs > 0).sum()}/{len(yrs)}", "every_bar_same_side_R": round(base, 3),
                         "n_nonoverlap": len(rn), "R_nonoverlap": round(rn.mean(), 3),
                         "t_nonoverlap": round(rn.mean() / (rn.std() / np.sqrt(len(rn)) + 1e-9), 2)})
    t = pd.DataFrame(rows)
    d = ARTIFACTS / tf / f"meta_{stop}_{target}"
    d.mkdir(parents=True, exist_ok=True)
    P.to_parquet(d / "oos_predictions.parquet"); t.to_csv(d / "backtest.csv", index=False)
    print(t.to_string(index=False), flush=True)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["H4", "H2", "H1", "M15"])
    ap.add_argument("--stop", default="struct")
    ap.add_argument("--target", default="R", choices=["R", "win"])
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    for tf in a.tf:
        run(tf, a.stop, a.target)
