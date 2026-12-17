"""Trend labels by the triple-barrier method.

From the close of bar i, look ahead `horizon` bars. If price reaches
close + mult*ATR first the label is +1 (up trend), if it reaches
close - mult*ATR first it is -1 (down trend), otherwise 0 (no clear trend).
When both barriers fall inside the same bar the order is unknown and the
label is 0, the conservative choice.
Also returns the realised R multiple of a long trade with those barriers,
used to measure trading value rather than only accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETTINGS = {  # horizon in bars, barrier in ATR
    "M15": dict(horizon=16, mult=1.5),  # about four hours
    "H1": dict(horizon=12, mult=1.5),   # about half a day
    "H2": dict(horizon=12, mult=1.5),   # about one trading day
    "H4": dict(horizon=12, mult=1.5),   # about two trading days
    "D1": dict(horizon=10, mult=1.5),   # about two weeks
}


def triple_barrier(df: pd.DataFrame, atr: pd.Series, horizon: int, mult: float) -> pd.DataFrame:
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    a = atr.values
    n = len(df)
    y = np.full(n, np.nan)
    r_long = np.full(n, np.nan)
    t_hit = np.full(n, np.nan)
    for i in range(n - horizon):
        up, dn = c[i] + mult * a[i], c[i] - mult * a[i]
        lab, rr, th = 0, (c[i + horizon] - c[i]) / (mult * a[i]), horizon
        for j in range(i + 1, i + horizon + 1):
            hu, hd = h[j] >= up, l[j] <= dn
            if hu and hd:
                lab, rr, th = 0, 0.0, j - i
                break
            if hu:
                lab, rr, th = 1, 1.0, j - i
                break
            if hd:
                lab, rr, th = -1, -1.0, j - i
                break
        y[i], r_long[i], t_hit[i] = lab, rr, th
    return pd.DataFrame({"y": y, "r_long": r_long, "t_hit": t_hit}, index=df.index)
