"""Strong-move timing, live.

    python -m xau.live fit            # train final models on all labelled data (one TF at a time)
    python -m xau.live update         # fetch latest Dukascopy data, rebuild bars, features, datasets
    python -m xau.live score          # score the latest closed bar of every timeframe -> reports/move_now.md

The model says WHEN a move of >= 2.5 ATR is likely within the horizon, not which way.
Direction is left to the trader's own analysis (MSNR, ICT, Wyckoff ...).
"""
from __future__ import annotations

import datetime as dt
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from .labels import SETTINGS
from .paths import ARTIFACTS, PROCESSED
from .train import PARAMS_REG, add_event_flags, feature_cols
from .train_move import move_label

TFS = ("M15", "H1", "H2", "H4", "D1")
MULT, SEEDS, ROUNDS = 2.5, 5, 300
WIN = {"M15": 4000, "H1": 1000, "H2": 600, "H4": 300, "D1": 120}
HORIZON_TXT = {"M15": "16 nến (~4 giờ)", "H1": "12 nến (~12 giờ)", "H2": "12 nến (~1 ngày)",
               "H4": "12 nến (~2 ngày)", "D1": "10 nến (~2 tuần)"}


def _data(tf: str) -> pd.DataFrame:
    return add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet"))


def fit(tf: str) -> None:
    h = SETTINGS[tf]["horizon"]
    df = _data(tf)
    df["ym"] = move_label(tf, df.index, df["atr"], h, MULT)
    tr = df[df["ym"].notna() & (df.index.year >= 2013)]
    cols = [c for c in feature_cols(tr, None, True) if c != "ym"]
    params = {**PARAMS_REG, "objective": "binary"}
    params.pop("num_class", None)
    d = ARTIFACTS / tf / "move_final"
    d.mkdir(parents=True, exist_ok=True)
    for s in range(SEEDS):
        lgb.train({**params, "seed": 7 + s}, lgb.Dataset(tr[cols], tr["ym"]), ROUNDS).save_model(str(d / f"model_s{s}.txt"))
    (d / "meta.json").write_text(json.dumps({"cols": cols, "trained_until": str(tr.index.max()), "rows": len(tr),
                                             "base_rate": float(tr["ym"].mean())}, indent=1))
    print(f"fit {tf}: {len(tr)} rows until {tr.index.max()}", flush=True)


def model_dir(tf: str):
    """Locally trained models win; otherwise use the ones shipped in the repo (models/<tf>)."""
    from .paths import REPO
    d = ARTIFACTS / tf / "move_final"
    return d if (d / "meta.json").exists() else REPO / "models" / tf


def predict(tf: str, df: pd.DataFrame) -> pd.Series:
    d = model_dir(tf)
    cols = json.loads((d / "meta.json").read_text())["cols"]
    X = df.reindex(columns=cols)
    p = np.mean([lgb.Booster(model_file=str(d / f"model_s{s}.txt")).predict(X) for s in range(SEEDS)], axis=0)
    return pd.Series(p, index=df.index)


def update() -> None:
    from . import bars, dukascopy as D, ltf, macro
    from .dataset import build
    import shutil
    from .paths import MACRO, REPO
    today = dt.date.today()
    # fresh clone: start from the small seed copy shipped in the repo (hourly candles 2012->, macro, news tone),
    # then only download what is new
    seed = REPO / "seed"
    for f in (seed / "XAUUSD_H1").glob("*.parquet"):
        dst = D.RAW / "XAUUSD_H1" / f.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
    for f in (seed / "macro").glob("*.parquet"):
        if not (MACRO / f.name).exists():
            shutil.copy(f, MACRO / f.name)
    D.download_h1("XAUUSD", dt.date(2012, 1, 1), today)
    D.download("XAUUSD", today - dt.timedelta(days=60), today - dt.timedelta(days=1), 1, 3)
    try:
        macro.fetch_fred()
    except Exception as e:  # macro is lagged anyway; keep the cached copy
        print("FRED update failed:", e)
    h1 = D.load_h1()
    m1 = D.load_m1()
    try:  # today's completed hours (the daily minute file appears only after the day ends)
        rec = D.recent_m1("XAUUSD", m1.index.max() + pd.Timedelta(minutes=1))
        if len(rec):
            m1 = pd.concat([m1, rec[rec.index > m1.index.max()]])
    except Exception as e:
        print("tick update failed:", e)
    tail = m1[m1.index >= h1.index.max() + pd.Timedelta(hours=1)]
    if len(tail):  # hours not yet in a monthly file: build them from minute candles
        t = tail.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        t["minutes"] = tail["close"].resample("1h").count()
        h1 = pd.concat([h1, t[t["minutes"] > 0]])
    h1 = h1[~h1.index.duplicated()].sort_index()
    h1.to_parquet(PROCESSED / "XAUUSD_base.parquet")
    bars.build_all(h1)
    bars.resample(m1, "M15").to_parquet(PROCESSED / "XAUUSD_M15.parquet")
    ltf.m15_features()
    for tf in TFS:
        build(tf, h1)
        print("dataset", tf, flush=True)


def _md_table(t: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def score() -> pd.DataFrame:
    timing = pd.read_csv("reports/timing_backtest.csv")
    rows = []
    data_end = pd.read_parquet(PROCESSED / "XAUUSD_base.parquet").index.max() + pd.Timedelta(hours=1)
    for tf in TFS:
        df = _data(tf)
        df = df[df["close_time"] <= data_end]   # only fully closed bars
        last = df.iloc[-WIN[tf] - 1:]
        p = predict(tf, last)
        pct = float((p.iloc[:-1] < p.iloc[-1]).mean())
        bucket = next(b for lo, hi, b in ((0, .2, "0-20%"), (.2, .5, "20-50%"), (.5, .7, "50-70%"),
                                          (.7, .9, "70-90%"), (.9, 1.01, "90-100%")) if lo <= pct < hi)
        t = timing[(timing.tf == tf) & (timing.bucket == bucket)].iloc[0]
        r = df.iloc[-1]
        bar_close = pd.Timestamp(r["close_time"])
        from .bars import load
        a, c = float(r["atr"]), float(load(tf)["close"].reindex(df.index).iloc[-1])
        rows.append({"khung": tf, "nến đóng lúc (UTC)": bar_close.strftime("%Y-%m-%d %H:%M"),
                     "xác suất nhịp mạnh": round(float(p.iloc[-1]), 2), "xếp hạng so với gần đây": f"{pct:.0%}",
                     "trạng thái": "NÓNG" if pct >= 0.7 else ("lặng" if pct < 0.2 else "bình thường"),
                     "tỉ lệ có nhịp mạnh (lịch sử nhóm này)": f"{t.move_rate:.0%}",
                     "biên độ thuận điển hình (ATR)": t.mfe_atr, "giá đóng": round(c, 2), "ATR (USD)": round(a, 2),
                     "nhịp mạnh = đi ≥ (USD)": round(MULT * a, 1), "tầm nhìn": HORIZON_TXT[tf]})
    out = pd.DataFrame(rows)
    md = ["# Model nhịp mạnh: trạng thái hiện tại", "",
          f"Tạo lúc {dt.datetime.utcnow():%Y-%m-%d %H:%M} UTC, dữ liệu đến {data_end:%Y-%m-%d %H:%M} UTC (Dukascopy có dữ liệu đến hết hôm qua). Model chỉ báo **có sắp chạy mạnh hay không**, không báo hướng.", "",
          _md_table(out), "",
          "- **NÓNG** (xếp hạng ≥ 70%): thị trường dễ chạy mạnh. Nếu bạn đã có hướng theo phân tích của mình, đây là lúc đáng vào lệnh "
          "và có thể đặt mục tiêu xa hơn. Cũng là lúc giá quét ngược mạnh hơn, nên stop cần đủ rộng.",
          "- **lặng** (< 20%): ít khả năng chạy mạnh; lệnh breakout dễ thất bại, mục tiêu nên gần.",
          "- Biên độ thuận điển hình = trung vị quãng đường xa nhất giá đi được trong tầm nhìn (đo ngoài mẫu 2018–2026)."]
    (pd.io.common.Path("reports") / "move_now.md").write_text("\n".join(md))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    if cmd == "fit":
        for tf in sys.argv[2:] or TFS:
            fit(tf)
    elif cmd == "update":
        update()
    else:
        pd.set_option("display.width", 250)
        print(score().to_string(index=False))
