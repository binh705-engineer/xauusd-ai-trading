"""Train on Bình's own trade shape: risk 1, reward 2 (TP = 2 x SL).

For every bar close and each side we simulate the trade and record the R it makes:
  * TP first  -> +2R, SL first -> -1R, neither within the horizon -> exit at the last close (fraction of R).
  * If SL and TP fall in the same bar, the loss is assumed. Spread is charged in R.
Two stop definitions:
  * atr    : SL = 1 ATR from entry.
  * struct : SL just beyond the latest internal swing low (long) / high (short) plus 0.1 ATR,
             clipped to 0.5..3 ATR (MSNR / ICT: stop behind the structure that invalidates the idea).
Model: LightGBM binary "does this trade reach TP before SL?", one per side, walk-forward by year.
Break-even win rate for 1:2 is 33% before spread.
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .bars import load
from .paths import ARTIFACTS, PROCESSED
from .train import PARAMS_REG, add_event_flags, feature_cols

SPREAD = 0.35
RR = 2.0
HORIZON = {"M15": 32, "H1": 24, "H2": 24, "H4": 24, "D1": 20}
WIN = {"M15": 4000, "H1": 1000, "H2": 600, "H4": 300, "D1": 120}


def trade_r(b: pd.DataFrame, idx: pd.Index, risk: np.ndarray, side: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    pos = b.index.get_indexer(idx)
    hi, lo, c = b["high"].values, b["low"].values, b["close"].values
    R = np.full(len(idx), np.nan); win = np.full(len(idx), np.nan)
    for j, i in enumerate(pos):
        r = risk[j]
        if i < 0 or i + h >= len(c) or not np.isfinite(r) or r <= 0:
            continue
        e = c[i]
        stop, take = e - side * r, e + side * RR * r
        out = None
        for t in range(i + 1, i + h + 1):
            s_hit = lo[t] <= stop if side > 0 else hi[t] >= stop
            t_hit = hi[t] >= take if side > 0 else lo[t] <= take
            if s_hit:
                out = -1.0; break
            if t_hit:
                out = RR; break
        win[j] = float(out == RR)
        if out is None:
            out = side * (c[i + h] - e) / r
        R[j] = out - SPREAD / r
    return R, win


def risks(df: pd.DataFrame, stop: str, side: int) -> np.ndarray:
    A = df["atr"].values
    if stop == "atr":
        return A.copy()
    d = df["msi_dist_sl" if side > 0 else "msi_dist_sh"].values + 0.1
    return np.clip(d, 0.5, 3.0) * A


def causal_pct(p: pd.Series, win: int) -> pd.Series:
    return p.rolling(win, min_periods=win // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def run(tf: str, stop: str, first_test_year: int = 2018, rounds: int = 300, seeds: int = 3) -> dict:
    h = HORIZON[tf]
    df = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet"))
    df = df[df.index.year >= 2013]
    b = load(tf)
    cols = feature_cols(df, None, True)
    params = {**PARAMS_REG, "objective": "binary"}
    params.pop("num_class", None)
    res = pd.DataFrame(index=df.index)
    for side, nm in ((1, "long"), (-1, "short")):
        res[f"R_{nm}"], res[f"win_{nm}"] = trade_r(b, df.index, risks(df, stop, side), side, h)
    out = []
    for Y in sorted(y for y in df.index.year.unique() if y >= first_test_year):
        test = df[df.index.year == Y]
        trn = df[df.index < test.index[0]].iloc[:-h]
        o = pd.DataFrame(index=test.index)
        for nm in ("long", "short"):
            yt = res.loc[trn.index, f"win_{nm}"]; m = yt.notna()
            ps = [lgb.train({**params, "seed": 7 + s}, lgb.Dataset(trn.loc[m, cols], yt[m]), rounds).predict(test[cols])
                  for s in range(seeds)]
            o[f"p_{nm}"] = np.mean(ps, axis=0)
        out.append(o)
        print(f"  {tf} {stop} {Y} done", flush=True)
    P = pd.concat(out).join(res)
    mv = ARTIFACTS / tf / "move_2.5" / "oos_predictions.parquet"
    if mv.exists():
        P = P.join(pd.read_parquet(mv)[["p_move"]])
        P["move_pct"] = causal_pct(P["p_move"], WIN[tf])
    rows = []
    for nm in ("long", "short"):
        g = P.dropna(subset=[f"R_{nm}"])
        pct = causal_pct(g[f"p_{nm}"], WIN[tf])
        sets = {"every bar": pd.Series(True, index=g.index),
                "model top 20%": pct >= 0.8,
                "model top 10%": pct >= 0.9,
                "model p>0.40": g[f"p_{nm}"] > 0.40}
        if "move_pct" in g:
            sets["hot only"] = g["move_pct"] >= 0.7
            sets["model top 20% + hot"] = (pct >= 0.8) & (g["move_pct"] >= 0.7)
        for sname, m in sets.items():
            r = g.loc[m.fillna(False), f"R_{nm}"]
            if len(r) < 30:
                continue
            yrs = r.groupby(r.index.year).mean()
            # non-overlapping version: keep a trade only if the previous kept one is >= h bars back
            k = np.flatnonzero(m.fillna(False).values); keep = []; last = -10**9
            for i in k:
                if i - last >= h:
                    keep.append(i); last = i
            rn = g[f"R_{nm}"].iloc[keep]
            rows.append({"tf": tf, "stop": stop, "side": nm, "set": sname, "n": len(r),
                         "win%": round(100 * g.loc[r.index, f"win_{nm}"].mean(), 1), "avg_R": round(r.mean(), 3),
                         "years_pos": f"{(yrs > 0).sum()}/{len(yrs)}",
                         "n_nonoverlap": len(rn), "avg_R_nonoverlap": round(rn.mean(), 3),
                         "t_nonoverlap": round(rn.mean() / (rn.std() / np.sqrt(len(rn)) + 1e-9), 2)})
    auc = {nm: roc_auc_score(P[f"win_{nm}"].dropna(), P.loc[P[f"win_{nm}"].notna(), f"p_{nm}"]) for nm in ("long", "short")}
    d = ARTIFACTS / tf / f"rr2_{stop}"
    d.mkdir(parents=True, exist_ok=True)
    P.to_parquet(d / "oos_predictions.parquet")
    t = pd.DataFrame(rows)
    t.to_csv(d / "backtest.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"auc": auc, "rows": rows}, indent=1))
    print(f"{tf} {stop} AUC long {auc['long']:.3f} short {auc['short']:.3f}")
    print(t.to_string(index=False), flush=True)
    return {"auc": auc, "table": t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["H1", "H2", "H4", "D1", "M15"])
    ap.add_argument("--stop", nargs="+", default=["atr", "struct"])
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    for tf in a.tf:
        for st in a.stop:
            run(tf, st)
