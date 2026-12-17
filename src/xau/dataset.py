"""Build the model table for one timeframe: TA features (own TF + higher TFs),
macro/news/event features and triple-barrier trend labels."""
from __future__ import annotations

import argparse

import pandas as pd

from . import features as F
from . import labels as L
from .bars import build_all, load
from .macro import macro_features
from .paths import PROCESSED

HTF_OF = {"M15": ["H1", "H4", "D1"], "H1": ["H4", "D1", "W1"], "H2": ["H4", "D1", "W1"], "H4": ["D1", "W1"],
          "D1": ["W1"]}
INTRADAY = ("M15", "H1", "H2", "H4")


def build(tf: str, m1: pd.DataFrame | None = None, use_macro: bool = True) -> pd.DataFrame:
    if tf == "M15" and not (PROCESSED / "XAUUSD_M15.parquet").exists():
        from .bars import resample
        from .dukascopy import load_m1
        resample(load_m1(), "M15").to_parquet(PROCESSED / "XAUUSD_M15.parquet")
    bars = {t: load(t) for t in sorted({tf, *HTF_OF[tf], "D1", "W1"})}
    levels = {t.lower(): bars[t] for t in ("D1", "W1") if t != tf}
    feats = {}
    for t in [tf] + HTF_OF[tf]:
        intraday = t in INTRADAY
        lv = {k: v for k, v in levels.items() if k != t.lower() and (intraday or k == "w1")}
        if t == "W1":
            lv = {}
        feats[t] = F.build(bars[t], m1 if intraday else None, lv)
        print(f"  features {t}: {feats[t].shape}", flush=True)
    X = feats[tf]
    for t in HTF_OF[tf]:
        X = F.attach_htf(X, feats[t], t.lower())
    m15p = PROCESSED / "m15_features.parquet"
    if m15p.exists() and tf != "M15":
        from .ltf import attach
        X = attach(X, pd.read_parquet(m15p))
    if use_macro:
        X = pd.concat([X, macro_features(X["close_time"])], axis=1)
    y = L.triple_barrier(bars[tf], X["atr"], **L.SETTINGS[tf])
    out = pd.concat([X, y], axis=1)
    out.to_parquet(PROCESSED / f"dataset_{tf}.parquet")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["H2", "H4", "D1"])
    ap.add_argument("--rebuild-bars", action="store_true")
    a = ap.parse_args()
    m1 = None
    if a.rebuild_bars or not (PROCESSED / "XAUUSD_H2.parquet").exists():
        from .dukascopy import load_h1
        m1 = load_h1()  # hourly base data (Dukascopy rate-limits minute files)
        m1.to_parquet(PROCESSED / "XAUUSD_base.parquet")
        build_all(m1)
    if m1 is None:
        m1 = pd.read_parquet(PROCESSED / "XAUUSD_base.parquet")
    for tf in a.tf:
        d = build(tf, m1)
        print(tf, d.shape, d.index.min(), d.index.max(), flush=True)
