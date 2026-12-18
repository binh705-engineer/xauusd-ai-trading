"""Is the strong-move model's timing worth anything without a view on direction?

Direction-free test: at each bar close, place an OCO pair of stop orders
(buy stop at close + k*ATR, sell stop at close - k*ATR). The first one hit is the trade;
stop-loss sl ATR, take-profit tp ATR from entry, time exit at the horizon. Spread is charged.
If both orders or SL and TP fall inside one bar, the worse outcome is assumed.

Bars are bucketed by a *causal* percentile of p_move (rank within the previous WIN bars),
so the "hot" filter only uses information available at the time.
Also reports max favourable / adverse excursion (in ATR) per bucket: this is what
a trader who picks the direction themself gets from good timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bars import load
from .labels import SETTINGS
from .paths import ARTIFACTS, PROCESSED

SPREAD = 0.35
WIN = {"M15": 4000, "H1": 1000, "H2": 600, "H4": 300, "D1": 120}


def causal_pct(p: pd.Series, win: int) -> pd.Series:
    return p.rolling(win, min_periods=win // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def straddle(b: pd.DataFrame, atr: pd.Series, idx: pd.Index, h: int, k=0.5, sl=1.0, tp=2.0) -> pd.DataFrame:
    pos = b.index.get_indexer(idx)
    o, hi, lo, c = (b[x].values for x in ("open", "high", "low", "close"))
    a = atr.reindex(idx).values
    R, mfe, mae = np.full(len(idx), np.nan), np.full(len(idx), np.nan), np.full(len(idx), np.nan)
    for j, i in enumerate(pos):
        if i < 0 or i + h >= len(c) or not np.isfinite(a[j]):
            continue
        A = a[j]; c0 = c[i]
        w_hi, w_lo = hi[i + 1:i + h + 1], lo[i + 1:i + h + 1]
        mfe[j] = max(w_hi.max() - c0, c0 - w_lo.min()) / A
        mae[j] = min(w_hi.max() - c0, c0 - w_lo.min()) / A
        up, dn = c0 + k * A, c0 - k * A
        side = 0
        for t in range(i + 1, i + h + 1):
            u, d = hi[t] >= up, lo[t] <= dn
            if u and d:
                R[j] = -1.0; side = 9; break     # both triggered in one bar: assume a loss
            if u or d:
                side = 1 if u else -1; e = up if u else dn; start = t; break
        if side in (0, 9):
            if side == 0:
                R[j] = 0.0
            continue
        stop, take = e - side * sl * A, e + side * tp * A
        out = None
        for t in range(start, i + h + 1):
            hit_sl = (lo[t] <= stop) if side > 0 else (hi[t] >= stop)
            hit_tp = (hi[t] >= take) if side > 0 else (lo[t] <= take)
            if t == start:      # same bar as entry: only count the stop (conservative)
                hit_tp = False
            if hit_sl:
                out = -sl; break
            if hit_tp:
                out = tp; break
        if out is None:
            out = side * (c[i + h] - e) / A / sl
        R[j] = out - SPREAD / (sl * A)
    return pd.DataFrame({"R": R, "mfe": mfe, "mae": mae}, index=idx)


def evaluate(tf: str) -> pd.DataFrame:
    P = pd.read_parquet(ARTIFACTS / tf / "move_2.5" / "oos_predictions.parquet")
    d = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet", columns=["atr"])
    b = load(tf)
    if tf == "M15":
        b = pd.read_parquet(PROCESSED / "XAUUSD_M15.parquet")
    P["pct"] = causal_pct(P["p_move"], WIN[tf])
    P = P.dropna(subset=["pct"])
    r = straddle(b, d["atr"], P.index, SETTINGS[tf]["horizon"])
    P = P.join(r).dropna(subset=["R"])
    P["bucket"] = pd.cut(P["pct"], [-0.01, 0.2, 0.5, 0.7, 0.9, 1.0], labels=["0-20%", "20-50%", "50-70%", "70-90%", "90-100%"])
    rows = []
    for name, g in list(P.groupby("bucket", observed=True)) + [("all", P)]:
        yrs = g["R"].groupby(g.index.year).mean()
        rows.append({"tf": tf, "bucket": name, "n": len(g), "move_rate": round(g["ym"].mean(), 3),
                     "mfe_atr": round(g["mfe"].median(), 2), "mae_atr": round(g["mae"].median(), 2),
                     "straddle_avg_R": round(g["R"].mean(), 3),
                     "t": round(g["R"].mean() / (g["R"].std() / np.sqrt(len(g)) + 1e-9), 2),
                     "years_pos": f"{(yrs > 0).sum()}/{len(yrs)}"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    out = []
    for tf in ("M15", "H1", "H2", "H4", "D1"):
        t = evaluate(tf); print(t.to_string(index=False), "\n", flush=True); out.append(t)
    pd.concat(out).to_csv("reports/timing_backtest.csv", index=False)
