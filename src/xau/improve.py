"""Can the H4 trend system be improved? Exit management, extra filters, multi-timeframe portfolio.
Variants are judged on 2013-2017 (selection) and 2018-2026 (test). Conservative intrabar order: stop before target.
`python -m xau.improve` -> reports/improve_h4.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import trend_rules as T
from .bars import load
from .paths import ARTIFACTS, PROCESSED
from .train import add_event_flags

SPREAD = 0.35


def sim(b, idx, side, atr, k=3.0, rr=2.0, hold=30, be=None, trail=None, part=None, flip=None):
    """be: move stop to entry after +be R.  trail: after +1R trail the stop `trail` ATR behind the best close.
    part: (x, frac) take frac off at +x R.  flip: array of trend values; exit at close when trend != side."""
    pos = b.index.get_indexer(idx)
    hi, lo, c = b["high"].values, b["low"].values, b["close"].values
    out, free_at = [], -1
    for j, i in enumerate(pos):
        s = side[j]
        if s == 0 or i <= free_at or i < 0 or i + 1 >= len(c) or not np.isfinite(atr[j]):
            continue
        r = k * atr[j]; e = c[i]; stop = e - s * r; take = e + s * rr * r
        booked, left, best = 0.0, 1.0, e
        res, t_end = None, min(i + hold, len(c) - 1)
        for t in range(i + 1, t_end + 1):
            if (lo[t] <= stop) if s > 0 else (hi[t] >= stop):
                res = booked + left * s * (stop - e) / r; t_end = t; break
            if part and left == 1.0 and ((hi[t] >= e + s * part[0] * r) if s > 0 else (lo[t] <= e + s * part[0] * r)):
                booked += part[1] * part[0]; left -= part[1]; stop = e  # rest at break-even
            if (hi[t] >= take) if s > 0 else (lo[t] <= take):
                res = booked + left * rr; t_end = t; break
            best = max(best, c[t]) if s > 0 else min(best, c[t])
            gain = s * (c[t] - e) / r
            if be is not None and gain >= be:
                stop = max(stop, e) if s > 0 else min(stop, e)
            if trail is not None and s * (best - e) / r >= 1:
                ts = best - s * trail * atr[j]
                stop = max(stop, ts) if s > 0 else min(stop, ts)
            if flip is not None:
                ft = flip[t] if t < len(flip) else s
                if ft != s:
                    res = booked + left * s * (c[t] - e) / r; t_end = t; break
        if res is None:
            res = booked + left * s * (c[t_end] - e) / r
        out.append((idx[j], s, res - SPREAD / r, res >= rr - 1e-9))
        free_at = t_end
    return pd.DataFrame(out, columns=["time", "side", "R", "win"]).set_index("time")


def load_tf(tf):
    d = add_event_flags(pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet")); d = d[d.index.year >= 2013]
    b = load(tf)
    tr = T.trends(d, tf)[f"{T.htf(tf)} structure + EMA50 agree"]
    gl, gs = T.triggers(d)["internal BOS/CHoCH"]
    s = np.where((tr > 0) & gl, 1, np.where((tr < 0) & gs, -1, 0))
    p = pd.read_parquet(ARTIFACTS / tf / "move_2.5" / "oos_predictions.parquet")["p_move"]
    w = T.WIN[tf]
    pct = p.rolling(w, min_periods=w // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).reindex(d.index)
    return d, b, tr, s, pct


def row(name, t):
    i, o = T.stats(t[t.index.year <= 2017]), T.stats(t[t.index.year >= 2018])
    return {"variant": name, "IS_n": i.get("n"), "IS_avgR": i.get("avg_R"), "IS_dd": i.get("max_dd_R"),
            "OOS_n": o.get("n"), "OOS_win%": o.get("win%"), "OOS_avgR": o.get("avg_R"), "OOS_t": o.get("t"),
            "OOS_sumR": o.get("sum_R"), "OOS_dd": o.get("max_dd_R"), "OOS_years+": o.get("years_pos")}


def main():
    d, b, tr, s, pct = load_tf("H4")
    q = np.where(pct.fillna(1).values >= 0.2, s, 0)  # current live rule (skip quiet)
    A = d["atr"].values
    flip = pd.Series(tr.values, index=b.index.get_indexer(d.index)).reindex(range(len(b))).ffill().fillna(0).values
    rows = [row("HIỆN TẠI: SL 3 ATR, TP 2R, giữ 30, bỏ khi lặng", sim(b, d.index, q, A))]
    for x in (0.5, 1.0, 1.5):
        rows.append(row(f"dời SL về hoà vốn khi lời {x}R", sim(b, d.index, q, A, be=x)))
    for tl in (2.0, 3.0, 4.0):
        rows.append(row(f"trailing {tl} ATR sau khi lời 1R", sim(b, d.index, q, A, trail=tl)))
        rows.append(row(f"trailing {tl} ATR, bỏ TP, giữ 60", sim(b, d.index, q, A, trail=tl, rr=99, hold=60)))
    for x, f in ((1.0, 0.5), (1.0, 0.33)):
        rows.append(row(f"chốt {f:.0%} ở {x}R, phần còn lại SL hoà vốn", sim(b, d.index, q, A, part=(x, f))))
    rows.append(row("đóng khi xu hướng D1 đổi", sim(b, d.index, q, A, flip=flip)))
    rows.append(row("đóng khi xu hướng D1 đổi, giữ 60", sim(b, d.index, q, A, flip=flip, hold=60)))
    # entry filters
    adx = d["adx"].values if "adx" in d else None
    for thr in (0.5, 0.7):
        rows.append(row(f"chỉ vào khi xếp hạng chạy mạnh ≥ {thr:.0%}", sim(b, d.index, np.where(pct.fillna(0).values >= thr, s, 0), A)))
    ny = d["ny_hour"].values
    rows.append(row("chỉ vào nến đóng trong phiên London/NY (3-16h NY)", sim(b, d.index, np.where((ny >= 3) & (ny <= 16), q, 0), A)))
    for c in ("ema50_slope", "d1_ema50_dist", "atr_ratio"):
        if c in d:
            v = d[c].values
            med = np.nanmedian(np.abs(v[d.index.year <= 2017]))
            rows.append(row(f"chỉ khi |{c}| > trung vị 2013-17", sim(b, d.index, np.where(np.abs(v) > med, q, 0), A)))
    out = pd.DataFrame(rows).set_index("variant")
    out.to_csv("reports/improve_h4.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(out.to_string())


if __name__ == "__main__":
    main()
