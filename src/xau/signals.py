"""Trade signals for the trend system on H1 / H2 / H4 / D1 (run after `python -m xau.live update`).

Rule (same on every timeframe; D1 uses the W1 trend instead of D1):
  direction = D1 structure and D1 EMA50 agree; entry = internal BOS/CHoCH in that direction at the bar close;
  SL = 3 ATR(14) of the entry timeframe, TP = 2 x SL, close after HOLD bars; one trade at a time;
  skipped when the strong-move model says the market is quiet (rank < 20%).
Writes reports/signals.md and appends new signals to reports/signals_log.csv.
"""
from __future__ import annotations

import datetime as dt
import subprocess

import numpy as np
import pandas as pd

from . import trend_rules as T
from .bars import load
from .live import _data, predict
from .paths import PROCESSED
from .train import add_event_flags

TFS = ("H1", "H2", "H4", "D1")
K = 3.0
NOTE = {"H1": "lệnh trong ngày, ~105 lệnh/năm", "H2": "~60 lệnh/năm", "H4": "~30 lệnh/năm, ổn định nhất",
        "D1": "swing, ~6 lệnh/năm"}


def tf_signal(tf: str, data_end: pd.Timestamp) -> dict:
    d = add_event_flags(_data(tf))
    d = d[(d["close_time"] <= data_end) & (d.index.year >= 2013)]
    H = T.htf(tf)
    tr = T.trends(d, tf)[f"{H} structure + EMA50 agree"]
    gl, gs = T.triggers(d)["internal BOS/CHoCH"]
    side = np.where((tr > 0) & gl, 1, np.where((tr < 0) & gs, -1, 0))
    tail = d.iloc[-(T.WIN[tf] + 300):]
    p = predict(tf, tail)
    pct = p.rolling(T.WIN[tf], min_periods=T.WIN[tf] // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    pct = pct.reindex(d.index)
    side = np.where(pct.fillna(1).values >= 0.2, side, 0)
    b = load(tf)
    # replay the recent past one trade at a time to know whether a position is open now
    start = max(len(d) - 400, 0)
    pos = b.index.get_indexer(d.index)
    hi, lo, c = b["high"].values, b["low"].values, b["close"].values
    A = d["atr"].values
    open_trade, last_closed, free_at = None, None, -1
    for j in range(start, len(d)):
        i = pos[j]
        if side[j] == 0 or i <= free_at:
            continue
        s = int(side[j]); r = K * A[j]; e = c[i]
        stop, take = e - s * r, e + s * 2 * r
        end = i + T.HOLD[tf]; status = "đang mở"
        for t in range(i + 1, min(end, len(c) - 1) + 1):
            if (lo[t] <= stop) if s > 0 else (hi[t] >= stop):
                status, end = "chạm SL", t; break
            if (hi[t] >= take) if s > 0 else (lo[t] <= take):
                status, end = "chạm TP", t; break
        else:
            if end <= len(c) - 1:
                status = "hết thời gian"
        tr_ = {"tf": tf, "time": d["close_time"].iloc[j], "side": "MUA" if s > 0 else "BÁN", "entry": round(e, 2),
               "SL": round(stop, 2), "TP": round(take, 2), "status": status,
               "close_by": (b.index[i + T.HOLD[tf]] if i + T.HOLD[tf] < len(b) else
                            d["close_time"].iloc[j] + T.HOLD[tf] * (b.index[i] - b.index[i - 1])) if status == "đang mở" else None}
        free_at = end if status != "đang mở" else 10**12
        if status == "đang mở":
            open_trade = tr_
        else:
            last_closed = tr_
    return {"tf": tf, "trend": {1: "TĂNG", -1: "GIẢM", 0: "không rõ"}[int(tr.iloc[-1])],
            "move_rank": float(pct.iloc[-1]), "price": float(c[pos[-1]]), "bar": d["close_time"].iloc[-1],
            "open": open_trade, "last_closed": last_closed}


def vn(ts) -> str:
    return pd.Timestamp(ts).tz_convert("Asia/Ho_Chi_Minh").strftime("%d/%m %H:%M")


def main() -> None:
    data_end = pd.read_parquet(PROCESSED / "XAUUSD_base.parquet").index.max() + pd.Timedelta(hours=1)
    res = [tf_signal(tf, data_end) for tf in TFS]
    md = ["# Tín hiệu hệ thống theo xu hướng (lệnh 1:2)", "",
          f"Cập nhật {pd.Timestamp.now(tz='Asia/Ho_Chi_Minh'):%d/%m/%Y %H:%M} giờ VN, dữ liệu đến {vn(data_end)}.", "",
          "| Khung | Xu hướng khung lớn | Trạng thái thị trường | Lệnh đang mở | Giá vào | SL | TP | Đóng muộn nhất | Ghi chú |",
          "|---|---|---|---|---|---|---|---|---|"]
    new_rows = []
    log = PROCESSED.parent.parent / "reports" / "signals_log.csv"
    from pathlib import Path
    log = Path("reports/signals_log.csv")
    seen = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["tf", "time"])
    for r in res:
        st = "NÓNG" if r["move_rank"] >= 0.7 else ("lặng" if r["move_rank"] < 0.2 else "bình thường")
        o = r["open"]
        if o:
            md.append(f"| {r['tf']} | {r['trend']} | {st} ({r['move_rank']:.0%}) | **{o['side']}** từ {vn(o['time'])} | {o['entry']} | {o['SL']} | {o['TP']} | {vn(o['close_by'])} | {NOTE[r['tf']]} |")
            if not ((seen["tf"] == r["tf"]) & (seen["time"].astype(str) == str(o["time"]))).any():
                new_rows.append({k: o[k] for k in ("tf", "time", "side", "entry", "SL", "TP")})
        else:
            md.append(f"| {r['tf']} | {r['trend']} | {st} ({r['move_rank']:.0%}) | không | | | | | {NOTE[r['tf']]} |")
    md += ["", "Lệnh đã đóng gần nhất:", ""]
    for r in res:
        lc = r["last_closed"]
        if lc:
            md.append(f"- {r['tf']}: {lc['side']} {vn(lc['time'])} giá {lc['entry']} → {lc['status']}")
    md += ["", "Quy tắc: hướng theo cấu trúc + EMA50 khung D1 (khung D1 dùng W1); vào khi có BOS/CHoCH nhỏ cùng hướng; "
           "SL 3 ATR, TP 2 lần SL; đóng khi hết thời gian; bỏ qua khi thị trường lặng. Kết quả kiểm tra quá khứ, không phải lời khuyên đầu tư."]
    Path("reports/signals.md").write_text("\n".join(md))
    if new_rows:
        (pd.concat([seen, pd.DataFrame(new_rows)]) if len(seen) else pd.DataFrame(new_rows)).to_csv(log, index=False)
        msg = "; ".join(f"{x['tf']} {x['side']} {x['entry']} SL {x['SL']} TP {x['TP']}" for x in new_rows)
        print("NEW:", msg)
        try:
            subprocess.run(["notify-send", "XAUUSD tín hiệu mới", msg], timeout=5)
        except Exception:
            pass
    print("\n".join(md))


if __name__ == "__main__":
    main()
