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
from pathlib import Path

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
    open_trade, last_closed, free_at, trades = None, None, -1, []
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
        tr_["exit_time"] = b.index[min(end, len(b) - 1)]
        trades.append(tr_)
        free_at = end if status != "đang mở" else 10**12
        if status == "đang mở":
            open_trade = tr_
        else:
            last_closed = tr_
    return {"tf": tf, "trend": {1: "TĂNG", -1: "GIẢM", 0: "không rõ"}[int(tr.iloc[-1])],
            "move_rank": float(pct.iloc[-1]), "price": float(c[pos[-1]]), "bar": d["close_time"].iloc[-1],
            "open": open_trade, "last_closed": last_closed, "trades": trades, "trend_series": tr}


def chart(r: dict, n: int = 140) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tf = r["tf"]
    b = load(tf)
    b = b[b["close_time"] <= r["bar"]].iloc[-n:]
    x = {t: i for i, t in enumerate(b.index)}
    fig, ax = plt.subplots(figsize=(15, 7))
    trd = r["trend_series"].reindex(b.index).fillna(0).values
    for i, v in enumerate(trd):
        if v:
            ax.axvspan(i - 0.5, i + 0.5, color="#c8e6c9" if v > 0 else "#ffcdd2", alpha=0.35, lw=0)
    for i, (o, hi, lo, c) in enumerate(b[["open", "high", "low", "close"]].values):
        col = "#26a69a" if c >= o else "#ef5350"
        ax.vlines(i, lo, hi, color=col, lw=0.8)
        ax.add_patch(plt.Rectangle((i - 0.35, min(o, c)), 0.7, max(abs(c - o), 0.01), color=col))
    for t in r["trades"]:
        e_t = b.index[b.index.get_indexer([t["time"]], method="nearest")[0]] if False else None
        # entry bar = the bar whose close_time equals the signal time
        m = b.index[b["close_time"] == t["time"]]
        if not len(m):
            continue
        i0 = x[m[0]]
        i1 = x.get(t["exit_time"], len(b) - 1) if t["status"] != "đang mở" else len(b) + 8
        up = t["side"] == "MUA"
        ax.annotate("MUA" if up else "BÁN", (i0, t["entry"]), xytext=(i0, t["entry"] + (-1 if up else 1) * (b["high"] - b["low"]).mean() * 3),
                    arrowprops=dict(arrowstyle="->", color="#1565c0" if up else "#c62828"), color="#1565c0" if up else "#c62828",
                    ha="center", fontsize=9, fontweight="bold")
        ax.hlines(t["entry"], i0, i1, color="#424242", lw=1.2)
        ax.hlines(t["SL"], i0, i1, color="#d32f2f", lw=1.2, ls="--")
        ax.hlines(t["TP"], i0, i1, color="#2e7d32", lw=1.2, ls="--")
        if t["status"] == "đang mở":
            for lv, lab, col in ((t["entry"], f"Vào {t['entry']}", "#424242"), (t["SL"], f"SL {t['SL']}", "#d32f2f"),
                                 (t["TP"], f"TP {t['TP']}", "#2e7d32")):
                ax.text(i1 + 0.5, lv, lab, color=col, va="center", fontsize=10, fontweight="bold")
        else:
            ax.text(i1, t["entry"], f" {t['status']}", fontsize=8, color="#616161", va="bottom")
    ax.set_xlim(-1, len(b) + 22)
    step = max(len(b) // 12, 1)
    ax.set_xticks(range(0, len(b), step))
    ax.set_xticklabels([pd.Timestamp(t).tz_convert("Asia/Ho_Chi_Minh").strftime("%d/%m %Hh") for t in b.index[::step]], rotation=30, fontsize=8)
    st = "NÓNG" if r["move_rank"] >= 0.7 else ("lặng" if r["move_rank"] < 0.2 else "bình thường")
    ax.set_title(f"XAUUSD {tf} (giờ VN). Nền xanh = xu hướng {'W1' if tf == 'D1' else 'D1'} tăng (chỉ mua), nền đỏ = giảm (chỉ bán). "
                 f"Thị trường: {st} ({r['move_rank']:.0%}).\nNét liền = giá vào, đỏ đứt = SL, xanh đứt = TP. Nến cuối đóng lúc {vn(r['bar'])}.", fontsize=11)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    out = f"reports/charts/signal_{tf}.png"
    plt.savefig(out, dpi=105); plt.close(fig)
    return out


HORIZON_TXT = {"H1": "12 giờ tới", "H2": "1 ngày tới", "H4": "2 ngày tới", "D1": "2 tuần tới"}


def hot_alerts(res: list[dict], charts: dict) -> None:
    """Telegram message when a timeframe switches to HOT (strong move likely), once per switch."""
    import json
    from . import telegram
    from .labels import SETTINGS
    state = Path("logs/hot_state.json")
    prev = json.loads(state.read_text()) if state.exists() else {}
    cfg = telegram._cfg()
    tfs = [t.strip() for t in cfg.get("HOT_TFS", "H1,H2,H4,D1").split(",") if t.strip()]
    timing = pd.read_csv("reports/timing_backtest.csv")
    now = {}
    for r in res:
        hot = r["move_rank"] >= 0.7
        now[r["tf"]] = hot
        if hot and not prev.get(r["tf"], True) and r["tf"] in tfs:
            d = _data(r["tf"])
            A = float(d["atr"].iloc[-1]); c = r["price"]
            b = "90-100%" if r["move_rank"] >= 0.9 else "70-90%"
            t = timing[(timing.tf == r["tf"]) & (timing.bucket == b)].iloc[0]
            msg = (f"🔥 XAUUSD {r['tf']} chuyển sang NÓNG ({r['move_rank']:.0%}) lúc {vn(r['bar'])} giờ VN.\n"
                   f"Khả năng giá chạy ≥ {2.5 * A:.0f} USD (2.5 ATR) theo một hướng trong {HORIZON_TXT[r['tf']]}: "
                   f"khoảng {t.move_rate:.0%} (trung bình {timing[(timing.tf == r['tf']) & (timing.bucket == 'all')].iloc[0].move_rate:.0%}).\n"
                   f"Mốc: lên {c + 2.5 * A:.1f} / xuống {c - 2.5 * A:.1f} (giá hiện tại {c:.1f}).\n"
                   f"Model không báo hướng. Xu hướng {'W1' if r['tf'] == 'D1' else 'D1'}: {r['trend']}.")
            telegram.send(msg)
    state.write_text(json.dumps(now))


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
    charts = {r["tf"]: chart(r) for r in res}
    from . import telegram
    if telegram.enabled():
        by_tf = {r["tf"]: r for r in res}
        for x in new_rows:
            r = by_tf[x["tf"]]
            st = "NÓNG" if r["move_rank"] >= 0.7 else "bình thường"
            msg = (f"XAUUSD {x['tf']}: {'🟢 MUA' if x['side'] == 'MUA' else '🔴 BÁN'} {x['entry']}\n"
                   f"SL {x['SL']}  |  TP {x['TP']}\n"
                   f"Vào lúc nến đóng {vn(x['time'])} (giờ VN). Đóng muộn nhất {vn(r['open']['close_by'])}.\n"
                   f"Xu hướng {'W1' if x['tf'] == 'D1' else 'D1'}: {r['trend']}. Thị trường: {st} ({r['move_rank']:.0%}).\n"
                   f"{NOTE[x['tf']]}. Kết quả kiểm tra quá khứ, không phải lời khuyên đầu tư.")
            telegram.send(msg, charts.get(x["tf"]))
        # trades that were open last run and are closed now
        import json
        state = Path("logs/open_trades.json")
        prev = json.loads(state.read_text()) if state.exists() else {}
        for r in res:
            lc, p = r["last_closed"], prev.get(r["tf"])
            if p and lc and str(lc["time"]) == p and not r["open"]:
                telegram.send(f"XAUUSD {r['tf']}: đóng lệnh {lc['side']} {lc['entry']} → {lc['status']}.", charts.get(r["tf"]))
        state.write_text(json.dumps({r["tf"]: str(r["open"]["time"]) for r in res if r["open"]}))
        hot_alerts(res, charts)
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
