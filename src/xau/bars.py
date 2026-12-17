"""Resample 1-minute candles into H1/H2/H4/D1/W1 bars.

Bars follow the usual FX/MT5 convention: the trading day starts at 17:00
New York time (so D1 has 5 candles a week, and H4 bars start at 17,21,1,5,9,13 NY).
We do this by shifting timestamps to "NY + 7h" before resampling.
Each bar is indexed by its OPEN time in UTC and carries `close_time` (UTC),
the moment the bar is complete and its features may be used.
"""
from __future__ import annotations

import pandas as pd

from .paths import PROCESSED

RULES = {"M15": "15min", "H1": "1h", "H2": "2h", "H4": "4h", "D1": "1D", "W1": "W"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    shifted = m1.copy()
    shifted.index = m1.index.tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)
    rule = RULES[tf]
    if tf == "W1":
        d = shifted.index.normalize()
        g = shifted.groupby(d - pd.to_timedelta(d.dayofweek, unit="D"))  # Monday 00:00 shifted = Sunday 17:00 NY
    else:
        g = shifted.resample(rule, label="left", closed="left")
    bars = g.agg(AGG)
    bars["n_min"] = g["minutes"].sum() if "minutes" in m1 else g["close"].count()
    bars = bars.dropna(subset=["open"])
    # drop stub bars (e.g. a few minutes of data on a holiday)
    min_minutes = {"M15": 5, "H1": 20, "H2": 40, "H4": 60, "D1": 240, "W1": 1000}[tf]
    bars = bars[bars["n_min"] >= min_minutes]
    open_local = bars.index
    span = pd.Timedelta(days=5) if tf == "W1" else pd.Timedelta(rule)
    def to_utc(ts):
        return (ts - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
    bars.index = to_utc(open_local)
    bars["close_time"] = to_utc(open_local + span)
    bars = bars[bars.index.notna()]
    bars.index.name = "time"
    return bars


def build_all(m1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for tf in [t for t in RULES if t != "M15"]:
        b = resample(m1, tf)
        b.to_parquet(PROCESSED / f"XAUUSD_{tf}.parquet")
        out[tf] = b
        print(tf, len(b), b.index.min(), b.index.max(), flush=True)
    return out


def load(tf: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"XAUUSD_{tf}.parquet")


if __name__ == "__main__":
    from .dukascopy import load_h1

    base = load_h1()
    base.to_parquet(PROCESSED / "XAUUSD_base.parquet")
    print("base H1", len(base))
    build_all(base)
