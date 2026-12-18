"""Robustness of the H4 trend system: hot filter, costs, parameter perturbation (all on 2018-2026)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import trend_rules as T
from .bars import load
from .paths import ARTIFACTS, PROCESSED
from .system_h4 import TF, signals
from .train import add_event_flags


def sim(b, d, side, k, hold, rr, spread):
    T.RR, T.SPREAD = rr, spread
    t = T.simulate(b, d.index, side, d["atr"].values, k, hold)
    T.RR, T.SPREAD = 2.0, 0.35
    return t[t.index.year >= 2018]


def main():
    d = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{TF}.parquet")); d = d[d.index.year >= 2013]
    b = load(TF); s = signals(d)
    p = pd.read_parquet(ARTIFACTS / TF / "move_2.5" / "oos_predictions.parquet")["p_move"]
    pct = p.rolling(300, min_periods=150).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).reindex(d.index)
    rows = []
    def add(name, t):
        st = T.stats(t); st["variant"] = name; rows.append(st)
    base = dict(k=3.0, hold=30, rr=2.0, spread=0.35)
    add("gốc (SL 3 ATR, TP 2R, giữ 30 nến, spread 0.35)", sim(b, d, s, **base))
    for thr in (0.3, 0.5, 0.7):
        add(f"chỉ khi nóng, xếp hạng ≥ {thr:.0%}", sim(b, d, np.where(pct.fillna(0).values >= thr, s, 0), **base))
    add("bỏ khi lặng (< 20%)", sim(b, d, np.where(pct.fillna(1).values >= 0.2, s, 0), **base))
    for sp in (0.6, 1.0, 1.5):
        add(f"spread + trượt giá {sp} USD", sim(b, d, s, **{**base, "spread": sp}))
    for k in (2.0, 2.5, 3.5, 4.0):
        add(f"SL {k} ATR", sim(b, d, s, **{**base, "k": k}))
    for rr in (1.5, 2.5, 3.0):
        add(f"TP {rr}R", sim(b, d, s, **{**base, "rr": rr}))
    for h in (12, 20, 45, 60):
        add(f"giữ tối đa {h} nến", sim(b, d, s, **{**base, "hold": h}))
    # entry one bar later (worse fill / slow reaction)
    add("vào trễ 1 nến", sim(b, d, np.r_[0, s[:-1]], **base))
    t = pd.DataFrame(rows).set_index("variant")[["n", "per_year", "win%", "avg_R", "t", "sum_R", "max_dd_R", "years_pos", "long_R", "short_R"]]
    t.to_csv("reports/system_h4_robustness.csv")
    pd.set_option("display.width", 200)
    print(t.to_string())


if __name__ == "__main__":
    main()
