"""The chosen system: H4 entries in the direction of the D1 trend, 1:2 R:R.

  Direction : D1 swing structure (MSNR/Dow) and D1 close vs EMA50 agree (both bullish -> longs only, both bearish -> shorts only).
  Entry     : at the close of an H4 bar that makes an internal BOS/CHoCH in that direction (LIT / ICT "LTF confirmation").
  Stop      : 3 x ATR(14, H4) from entry.   Target: 2 x stop (6 ATR).   Max hold 30 H4 bars (~5 days), then exit at close.
  One trade at a time. Spread 0.35 USD charged.
Selected among 90 variants using 2013-2017 only (it was in the top 5 there); 2018-2026 is the test.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import trend_rules as T
from .bars import load
from .paths import PROCESSED
from .train import add_event_flags

TF, K = "H4", 3.0


def signals(d: pd.DataFrame) -> np.ndarray:
    tr = T.trends(d, TF)["d1 structure + EMA50 agree"]
    gl, gs = T.triggers(d)["internal BOS/CHoCH"]
    return np.where((tr > 0) & gl, 1, np.where((tr < 0) & gs, -1, 0))


def backtest() -> pd.DataFrame:
    d = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{TF}.parquet"))
    d = d[d.index.year >= 2013]
    b = load(TF)
    t = T.simulate(b, d.index, signals(d), d["atr"].values, K, T.HOLD[TF])
    base = T.simulate(b, d.index, np.where(T.triggers(d)["internal BOS/CHoCH"][0], 1, 0), d["atr"].values, K, T.HOLD[TF])
    yr = pd.DataFrame({"lệnh": t.groupby(t.index.year).size(), "thắng %": (100 * t.groupby(t.index.year)["win"].mean()).round(0),
                       "tổng R": t.groupby(t.index.year)["R"].sum().round(1),
                       "lệnh mua R": t[t.side > 0].groupby(t[t.side > 0].index.year)["R"].sum().round(1),
                       "lệnh bán R": t[t.side < 0].groupby(t[t.side < 0].index.year)["R"].sum().round(1),
                       "luôn mua (cùng điểm vào) R": base.groupby(base.index.year)["R"].sum().round(1)}).fillna(0)
    fig, ax = plt.subplots(figsize=(12, 5))
    for s, lab, col in ((t, "Hệ thống H4 theo xu hướng D1", "#1565c0"), (base, "Luôn mua ở cùng điểm vào (mốc so sánh)", "#9e9e9e")):
        ax.plot(s.index, s["R"].cumsum(), label=lab, color=col, lw=1.6)
    ax.axvspan(pd.Timestamp("2013-01-01", tz="UTC"), pd.Timestamp("2018-01-01", tz="UTC"), color="#fff3e0", alpha=0.7)
    ax.text(pd.Timestamp("2013-03-01", tz="UTC"), ax.get_ylim()[1] * 0.92, "2013–2017: dùng để chọn cấu hình", fontsize=9)
    ax.text(pd.Timestamp("2018-03-01", tz="UTC"), ax.get_ylim()[1] * 0.92, "2018–2026: kiểm tra thật", fontsize=9)
    ax.set_ylabel("Lợi nhuận cộng dồn (R, đã trừ spread)"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    ax.set_title("Lệnh 1:2, SL 3 ATR H4, TP 6 ATR; mỗi lúc 1 lệnh")
    plt.tight_layout(); plt.savefig("reports/charts/system_h4_equity.png", dpi=110)
    t.to_csv("reports/system_h4_trades.csv")
    return yr


def current() -> dict:
    d = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{TF}.parquet"))
    end = pd.read_parquet(PROCESSED / "XAUUSD_base.parquet").index.max() + pd.Timedelta(hours=1)
    d = d[d["close_time"] <= end]
    tr = T.trends(d, TF)["d1 structure + EMA50 agree"]
    s = signals(d)
    last_sig = np.flatnonzero(s != 0)
    j = last_sig[-1] if len(last_sig) else None
    b = load(TF)
    info = {"d1_trend": {1: "TĂNG", -1: "GIẢM", 0: "không rõ (cấu trúc và EMA50 không đồng thuận)"}[int(tr.iloc[-1])],
            "last_bar": str(d["close_time"].iloc[-1])}
    if j is not None:
        t0 = d.index[j]; side = int(s[j]); e = float(b.loc[t0, "close"]); A = float(d["atr"].iloc[j])
        info.update({"last_signal_time": str(d["close_time"].iloc[j]), "side": "MUA" if side > 0 else "BÁN",
                     "entry": round(e, 2), "SL": round(e - side * K * A, 2), "TP": round(e + side * 2 * K * A, 2),
                     "bars_ago": int(len(d) - 1 - j)})
    return info


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(backtest().to_string())
    print(current())
