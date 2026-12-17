"""Test the documents' setups as plain trading rules, without machine learning.

For each signal: go long on bullish signals / short on bearish ones at the bar
close, exit at +-1.5 ATR or after the horizon (same as the labels), minus spread.
Compare with the average R of a long (or short) taken on every bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import ARTIFACTS, PROCESSED
from .train import SPREAD_USD
from .labels import SETTINGS

SIGNALS = {  # name: (expression returning a boolean Series, side)
    "SNR support wick-rejection (SNR Malaysia)": (lambda d: d["snr_rej_sup_now"] > 0, 1),
    "SNR resistance wick-rejection (SNR Malaysia)": (lambda d: d["snr_rej_res_now"] > 0, -1),
    "Fresh SNR support touch+reject": (lambda d: (d["snr_rej_sup_now"] > 0) & (d["snr_sup_touch"] <= 1), 1),
    "Fresh SNR resistance touch+reject": (lambda d: (d["snr_rej_res_now"] > 0) & (d["snr_res_touch"] <= 1), -1),
    "OCL support reject (MSNR)": (lambda d: d["ocl_rej_sup_now"] > 0, 1),
    "OCL resistance reject (MSNR)": (lambda d: d["ocl_rej_res_now"] > 0, -1),
    "QM support reject (MSNR QML)": (lambda d: d["qm_rej_sup_now"] > 0, 1),
    "QM resistance reject (MSNR QML)": (lambda d: d["qm_rej_res_now"] > 0, -1),
    "CRT bullish (CRT & TS)": (lambda d: d["crt_bull"] > 0, 1),
    "CRT bearish (CRT & TS)": (lambda d: d["crt_bear"] > 0, -1),
    "Turtle soup low 20 (ICT)": (lambda d: d["sweep_lo_20"] > 0, 1),
    "Turtle soup high 20 (ICT)": (lambda d: d["sweep_hi_20"] > 0, -1),
    "CSD bullish (CRT & TS)": (lambda d: d["csd_bull"] > 0, 1),
    "CSD bearish (CRT & TS)": (lambda d: d["csd_bear"] > 0, -1),
    "LIT sweep+CHoCH bull": (lambda d: d["lit_bull"] > 0, 1),
    "LIT sweep+CHoCH bear": (lambda d: d["lit_bear"] > 0, -1),
    "MMXM bull": (lambda d: (d["mmxm_bull"] > 0) & (d["mmxm_bull"].shift() == 0), 1),
    "MMXM bear": (lambda d: (d["mmxm_bear"] > 0) & (d["mmxm_bear"].shift() == 0), -1),
    "BOS up (Dow/MS)": (lambda d: (d["mss_last_break"] == 1) & (d["mss_since_break"] == 0), 1),
    "BOS down (Dow/MS)": (lambda d: (d["mss_last_break"] == -1) & (d["mss_since_break"] == 0), -1),
    "CHoCH up (MS)": (lambda d: (d["mss_last_break"] == 2) & (d["mss_since_break"] == 0), 1),
    "CHoCH down (MS)": (lambda d: (d["mss_last_break"] == -2) & (d["mss_since_break"] == 0), -1),
    "Spring (Wyckoff)": (lambda d: d["spring"] > 0, 1),
    "Upthrust (Wyckoff)": (lambda d: d["upthrust"] > 0, -1),
    "Bull engulfing at fresh support": (lambda d: (d["engulf_bull"] > 0) & (d["snr_sup_dist"] < 0.5), 1),
    "Bear engulfing at fresh resistance": (lambda d: (d["engulf_bear"] > 0) & (d["snr_res_dist"] < 0.5), -1),
    "Discount + bullish structure (ICT PD)": (lambda d: (d["mss_range_pos"] < 0.3) & (d["mss_state"] == 1) & (d["crt_bull"] > 0), 1),
    "Premium + bearish structure (ICT PD)": (lambda d: (d["mss_range_pos"] > 0.7) & (d["mss_state"] == -1) & (d["crt_bear"] > 0), -1),
    "Flipper minor reversal zone, sell (FAM -2/-2.5)": (lambda d: (d["fam_minor_zone_up"] > 0) & (d["upper_wick"] > 0.4), -1),
    "Flipper minor reversal zone, buy (FAM -2/-2.5)": (lambda d: (d["fam_minor_zone_dn"] > 0) & (d["lower_wick"] > 0.4), 1),
    "Flipper major reversal zone, sell (FAM -4/-4.5)": (lambda d: d["fam_major_zone_up"] > 0, -1),
    "Flipper major reversal zone, buy (FAM -4/-4.5)": (lambda d: d["fam_major_zone_dn"] > 0, 1),
    "Inducement swept in uptrend (APD)": (lambda d: d["idm_swept_bull"] > 0, 1),
    "Inducement swept in downtrend (APD)": (lambda d: d["idm_swept_bear"] > 0, -1),
}


def evaluate(tf: str) -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet")
    d = d[d["y"].notna() & (d.index.year >= 2013)]
    cost = SPREAD_USD / (SETTINGS[tf]["mult"] * d["atr"])
    base_long = (d["r_long"] - cost).mean()
    base_short = (-d["r_long"] - cost).mean()
    rows = []
    for name, (fn, side) in SIGNALS.items():
        try:
            m = fn(d).fillna(False).astype(bool)
        except KeyError:
            continue
        r = side * d.loc[m, "r_long"] - cost[m]
        if len(r) < 20:
            continue
        yrs = r.groupby(r.index.year).mean()
        rows.append({"tf": tf, "signal": name, "n": len(r), "per_year": round(len(r) / d.index.year.nunique(), 1),
                     "win%": round(100 * (r > 0).mean(), 1), "avg_R": round(r.mean(), 3),
                     "edge_vs_same_side_every_bar": round(r.mean() - (base_long if side > 0 else base_short), 3),
                     "t_stat": round(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-9), 2),
                     "years_positive": f"{(yrs > 0).sum()}/{len(yrs)}"})
    return pd.DataFrame(rows).sort_values("edge_vs_same_side_every_bar", ascending=False)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    out = []
    for tf in ("H2", "H4", "D1"):
        t = evaluate(tf)
        print(t.to_string(index=False), "\n", flush=True)
        out.append(t)
    pd.concat(out).to_csv(ARTIFACTS / "rule_backtest.csv", index=False)
