"""Trend-following 1:2 systems built from the documents, chosen honestly.

Direction: higher-timeframe trend (Dow / MSNR "trade with the trend").
Entry trigger: a pullback or a document setup in the trend direction.
Risk: SL = k ATR, TP = 2 x SL, spread charged, one trade at a time (no overlapping positions).
Configurations are ranked on 2013-2017 only; 2018-2026 is the untouched test.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .bars import load
from .paths import ARTIFACTS, PROCESSED
from .rules import SIGNALS
from .train import add_event_flags

SPREAD, RR = 0.35, 2.0
HOLD = {"H1": 48, "H2": 36, "H4": 30, "D1": 20}
WIN = {"H1": 1000, "H2": 600, "H4": 300, "D1": 120}


def htf(tf: str) -> str:
    return "w1" if tf == "D1" else "d1"


def trends(d: pd.DataFrame, tf: str) -> dict[str, pd.Series]:
    H = htf(tf)
    s = lambda x: np.sign(x).fillna(0)
    return {
        f"{H} structure": s(d[f"{H}_mss_state"]),
        f"{H} above/below EMA50": s(d[f"{H}_ema50_dist"]),
        f"{H} structure + EMA50 agree": s(d[f"{H}_mss_state"]).where(s(d[f"{H}_mss_state"]) == s(d[f"{H}_ema50_dist"]), 0),
        f"{H} + own structure agree": s(d[f"{H}_mss_state"]).where(s(d[f"{H}_mss_state"]) == s(d["mss_state"]), 0),
        "own EMA stack": s(d["ema_stack"]).where(d["ema_stack"].abs() == 2, 0),
    }


def triggers(d: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """name -> (long trigger, short trigger)"""
    bull = pd.Series(False, index=d.index); bear = bull.copy()
    for fn, side in SIGNALS.values():
        try:
            m = fn(d).fillna(False).astype(bool)
        except KeyError:
            continue
        if side > 0:
            bull |= m
        else:
            bear |= m
    ib = (d["msi_since_break"] == 0)
    return {
        "any bar": (pd.Series(True, index=d.index),) * 2,
        "pullback to discount/premium": (d["mss_range_pos"] < 0.5, d["mss_range_pos"] > 0.5),
        "deep pullback (<30% / >70%)": (d["mss_range_pos"] < 0.3, d["mss_range_pos"] > 0.7),
        "document setup": (bull, bear),
        "internal BOS/CHoCH": (ib & (d["msi_last_break"] > 0), ib & (d["msi_last_break"] < 0)),
        "setup in discount/premium": (bull & (d["mss_range_pos"] < 0.5), bear & (d["mss_range_pos"] > 0.5)),
    }


def simulate(b: pd.DataFrame, idx: pd.Index, side: np.ndarray, atr: np.ndarray, k: float, hold: int) -> pd.DataFrame:
    """Sequential: enter at the bar close when flat and side != 0; returns one row per trade."""
    pos = b.index.get_indexer(idx)
    hi, lo, c = b["high"].values, b["low"].values, b["close"].values
    out, free_at = [], -1
    for j, i in enumerate(pos):
        s = side[j]
        if s == 0 or i <= free_at or i < 0 or i + 1 >= len(c) or not np.isfinite(atr[j]):
            continue
        r = k * atr[j]; e = c[i]; stop, take = e - s * r, e + s * RR * r
        res, t_end = None, min(i + hold, len(c) - 1)
        for t in range(i + 1, t_end + 1):
            if (lo[t] <= stop) if s > 0 else (hi[t] >= stop):
                res = -1.0; t_end = t; break
            if (hi[t] >= take) if s > 0 else (lo[t] <= take):
                res = RR; t_end = t; break
        if res is None:
            res = s * (c[t_end] - e) / r
        out.append((idx[j], s, res - SPREAD / r, res == RR))
        free_at = t_end
    return pd.DataFrame(out, columns=["time", "side", "R", "win"]).set_index("time")


def stats(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return {"n": 0}
    yrs = t["R"].groupby(t.index.year).mean()
    eq = t["R"].cumsum(); dd = (eq.cummax() - eq).max()
    return {"n": len(t), "per_year": round(len(t) / max(t.index.year.nunique(), 1), 1),
            "win%": round(100 * t["win"].mean(), 1), "avg_R": round(t["R"].mean(), 3),
            "t": round(t["R"].mean() / (t["R"].std() / np.sqrt(len(t)) + 1e-9), 2),
            "sum_R": round(t["R"].sum(), 1), "max_dd_R": round(dd, 1),
            "years_pos": f"{(yrs > 0).sum()}/{len(yrs)}",
            "long_R": round(t.loc[t.side > 0, "R"].mean(), 3) if (t.side > 0).any() else np.nan,
            "short_R": round(t.loc[t.side < 0, "R"].mean(), 3) if (t.side < 0).any() else np.nan,
            "short_n": int((t.side < 0).sum())}


def run(tf: str) -> pd.DataFrame:
    d = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet"))
    d = d[d.index.year >= 2013]
    b = load(tf)
    mv = ARTIFACTS / tf / "move_2.5" / "oos_predictions.parquet"
    hot = None
    if mv.exists():
        p = pd.read_parquet(mv)["p_move"]
        pct = p.rolling(WIN[tf], min_periods=WIN[tf] // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
        hot = (pct.reindex(d.index) >= 0.5)
    rows = []
    TR, TG = trends(d, tf), triggers(d)
    for (tn, tr), (gn, (gl, gs)), k in itertools.product(TR.items(), TG.items(), (1.5, 2.0, 3.0)):
        side = np.where((tr > 0) & gl, 1, np.where((tr < 0) & gs, -1, 0))
        t = simulate(b, d.index, side, d["atr"].values, k, HOLD[tf])
        ins, oos = t[t.index.year <= 2017], t[t.index.year >= 2018]
        row = {"tf": tf, "trend": tn, "trigger": gn, "SL_ATR": k}
        row.update({f"is_{a}": v for a, v in stats(ins).items() if a in ("n", "avg_R", "t")})
        row.update({f"oos_{a}": v for a, v in stats(oos).items()})
        if hot is not None:
            side_h = np.where(hot.fillna(False).values, side, 0)
            th = simulate(b, d.index, side_h, d["atr"].values, k, HOLD[tf])
            th = th[th.index.year >= 2018]
            row.update({f"hot_{a}": v for a, v in stats(th).items() if a in ("n", "avg_R", "t", "years_pos")})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    allr = []
    for tf in ("D1", "H4", "H2", "H1"):
        r = run(tf); allr.append(r)
        top = r[r.is_n >= 30].sort_values("is_avg_R", ascending=False).head(5)
        print(f"\n== {tf}: top 5 chosen on 2013-2017, shown with 2018-2026 test")
        print(top.drop(columns=["tf"]).to_string(index=False), flush=True)
        print(f"   all {len(r)} configs, median OOS avg_R {r.oos_avg_R.median():.3f}; share OOS > 0: {(r.oos_avg_R > 0).mean():.0%}")
    pd.concat(allr).to_csv("reports/trend_rules_grid.csv", index=False)
