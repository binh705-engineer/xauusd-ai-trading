"""Lower-timeframe (M15) confirmation features, attached to H2/H4/D1 bars.

The documents enter on a lower timeframe after the higher-timeframe POI is hit:
"go two timeframes lower for a breakout" (SNR Malaysia), "LTF CHoCH + OB/FVG"
(LIT, Lotus MMXM, CRT entry models). So for each higher-timeframe bar we describe
what M15 structure did by that bar's close.
"""
from __future__ import annotations

import pandas as pd

from . import features as F
from .bars import resample
from .paths import PROCESSED

COLS = ["msi_state", "msi_last_break", "msi_since_break", "mss_state", "mss_last_break", "mss_since_break",
        "lit_bull_recent", "lit_bear_recent", "csd_bull_recent", "csd_bear_recent", "mmxm_bull", "mmxm_bear",
        "sweep_hi_20_recent", "sweep_lo_20_recent", "setup_score", "ret_12", "ret_24", "rsi14", "ema50_dist"]


def m15_features() -> pd.DataFrame:
    path = PROCESSED / "m15_features.parquet"
    from .dukascopy import load_m1
    m1 = load_m1()
    m15 = resample(m1, "M15")
    A = F.atr(m15, 14)
    msi, mss = F.structure(m15, A, 2, "i"), F.structure(m15, A, 5, "s")
    fv, liq = F.fvg(m15, A), F.liquidity(m15, A)
    f = pd.concat([F.basic(m15, A), msi, mss, fv, liq, F.smc_setups(m15, A, msi, liq, fv)], axis=1)
    f = f[COLS].copy()
    # how many bullish vs bearish CHoCH on M15 in the last 4 hours / 1 day
    ch = (f["msi_last_break"].where(f["msi_since_break"] == 0, 0)).clip(-2, 2)
    f["choch_net_16"] = ((ch == 2).astype(int) - (ch == -2).astype(int)).rolling(16).sum()
    f["choch_net_96"] = ((ch == 2).astype(int) - (ch == -2).astype(int)).rolling(96).sum()
    f["close_time"] = m15["close_time"]
    f.to_parquet(path)
    return f


def attach(X: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    h = f.rename(columns={c: f"m15_{c}" for c in f.columns if c != "close_time"}).sort_values("close_time")
    b = X.reset_index().sort_values("close_time")
    j = pd.merge_asof(b, h.rename(columns={"close_time": "m15_ct"}), left_on="close_time", right_on="m15_ct",
                      direction="backward", tolerance=pd.Timedelta("1h"))
    return j.set_index("time").drop(columns=["m15_ct"])
