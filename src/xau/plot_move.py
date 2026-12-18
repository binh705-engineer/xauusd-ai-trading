"""Chart: recent candles + strong-move model state (only bars after the final model's training cutoff)."""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bars import load
from .labels import SETTINGS
from .live import WIN, _data, predict
from .paths import ARTIFACTS, PROCESSED
from .train_move import move_label


def chart(tf: str, out: str) -> None:
    meta = json.loads((ARTIFACTS / tf / "move_final" / "meta.json").read_text())
    cut = pd.Timestamp(meta["trained_until"])
    data_end = pd.read_parquet(PROCESSED / "XAUUSD_base.parquet").index.max() + pd.Timedelta(hours=1)
    df = _data(tf)
    df = df[df["close_time"] <= data_end]
    p = predict(tf, df.iloc[-(WIN[tf] + 400):])
    pct = p.rolling(WIN[tf], min_periods=WIN[tf] // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    b = load(tf).reindex(df.index)
    h = SETTINGS[tf]["horizon"]
    ym = move_label(tf, df.index, df["atr"], h, 2.5)
    show = df.index[df.index > cut]
    b, pct, ym, A = b.loc[show], pct.loc[show], ym.loc[show], df["atr"].loc[show]
    x = np.arange(len(b))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for i, (o, hi, lo, c) in enumerate(b[["open", "high", "low", "close"]].values):
        col = "#26a69a" if c >= o else "#ef5350"
        ax.vlines(i, lo, hi, color=col, lw=0.8)
        ax.add_patch(plt.Rectangle((i - 0.35, min(o, c)), 0.7, max(abs(c - o), 0.01), color=col))
    for i, v in enumerate(pct.values):
        if v >= 0.7:
            ax.axvspan(i - 0.5, i + 0.5, color="#ff9800", alpha=0.18, lw=0)
        elif v < 0.2:
            ax.axvspan(i - 0.5, i + 0.5, color="#90a4ae", alpha=0.18, lw=0)
    c_last, a_last = b["close"].iloc[-1], A.iloc[-1]
    for lvl, ls in ((c_last + 2.5 * a_last, "--"), (c_last - 2.5 * a_last, "--")):
        ax.axhline(lvl, color="#5c6bc0", ls=ls, lw=1)
    ax.text(len(b) - 1, c_last + 2.5 * a_last, f"  +2.5 ATR {c_last + 2.5 * a_last:.0f}", va="bottom", ha="right", color="#3949ab", fontsize=9)
    ax.text(len(b) - 1, c_last - 2.5 * a_last, f"  -2.5 ATR {c_last - 2.5 * a_last:.0f}", va="top", ha="right", color="#3949ab", fontsize=9)
    ax.set_title(f"XAUUSD {tf}: nền cam = model báo NÓNG (dễ chạy mạnh ≥2.5 ATR trong {h} nến tới), nền xám = lặng.\n"
                 f"Chỉ vẽ các nến sau ngày model được train xong ({cut:%d/%m}), tức là dự đoán thật, chưa nhìn thấy trước.", fontsize=11)
    ax.set_ylabel("Giá (USD)")
    ax2.plot(x, pct.values * 100, color="#e65100", lw=1.3, label="xếp hạng xác suất nhịp mạnh (%)")
    ax2.axhline(70, color="#e65100", ls=":", lw=1); ax2.axhline(20, color="#607d8b", ls=":", lw=1)
    hit = ym.values == 1
    ax2.scatter(x[hit], np.full(hit.sum(), 103), s=10, color="#2e7d32", label="thực tế có nhịp mạnh sau nến này")
    miss = ym.values == 0
    ax2.scatter(x[miss], np.full(miss.sum(), 103), s=10, color="#bdbdbd", label="thực tế không có")
    ax2.set_ylim(0, 110); ax2.set_ylabel("%"); ax2.legend(loc="lower left", fontsize=8, ncol=3)
    step = max(len(b) // 12, 1)
    ax2.set_xticks(x[::step]); ax2.set_xticklabels([t.tz_convert("Asia/Ho_Chi_Minh").strftime("%d/%m %Hh") for t in b.index[::step]], rotation=30, fontsize=8)
    ax2.set_xlabel("Giờ Việt Nam")
    known = ym.notna()
    hot = (pct >= 0.7) & known; cold = (pct < 0.2) & known
    txt = (f"Trong giai đoạn này: khi NÓNG, {ym[hot].mean():.0%} lần có nhịp mạnh ({hot.sum()} nến); "
           f"khi lặng {ym[cold].mean():.0%} ({cold.sum()} nến); trung bình {ym[known].mean():.0%}.") if hot.sum() and cold.sum() else ""
    fig.text(0.01, 0.005, txt, fontsize=9)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.savefig(out, dpi=110)
    print(out, txt)


if __name__ == "__main__":
    for tf in sys.argv[1:] or ["H1", "H4"]:
        chart(tf, f"reports/charts/move_{tf}.png")
