"""Setup gives the direction, the strong-move model gives the timing.

For every document setup (rules.SIGNALS) compare, on the out-of-sample years 2018+:
  * all signals, versus
  * only signals where the move model's probability is in its top 30%,
    using a causal threshold (70th percentile of the previous `win` predictions).
Exit rule as everywhere: +-1.5 ATR or the horizon, minus spread.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import SETTINGS
from .paths import ARTIFACTS, PROCESSED
from .rules import SIGNALS
from .train import SPREAD_USD

WIN = {"H1": 1000, "H2": 600, "H4": 300, "D1": 120}


def run(tf: str) -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet")
    mv = pd.read_parquet(ARTIFACTS / tf / "move_2.5" / "oos_predictions.parquet")
    d = d.join(mv[["p_move"]], how="inner")
    d = d[d["y"].notna()]
    thr = d["p_move"].rolling(WIN[tf], min_periods=WIN[tf] // 3).quantile(0.7).shift(1)
    hot = d["p_move"] >= thr
    cost = SPREAD_USD / (SETTINGS[tf]["mult"] * d["atr"])
    rows = []
    for name, (fn, side) in SIGNALS.items():
        try:
            m = fn(d).fillna(False).astype(bool)
        except KeyError:
            continue
        for label, mask in (("all", m), ("move filter", m & hot)):
            r = side * d.loc[mask, "r_long"] - cost[mask]
            if len(r) < 15:
                continue
            yrs = r.groupby(r.index.year).mean()
            rows.append({"tf": tf, "signal": name, "set": label, "n": len(r), "win%": round(100 * (r > 0).mean(), 1),
                         "avg_R": round(r.mean(), 3), "t": round(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-9), 2),
                         "years_pos": f"{(yrs > 0).sum()}/{len(yrs)}",
                         "by_year": " ".join(f"{y % 100:02d}:{v:+.2f}" for y, v in yrs.items())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    out = pd.concat([run(tf) for tf in ("H1", "H2", "H4", "D1")])
    out.to_csv(ARTIFACTS / "combo_backtest.csv", index=False)
    piv = out.pivot_table(index=["tf", "signal"], columns="set", values=["n", "avg_R", "t"]).round(3)
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv["gain_R"] = piv["avg_R_move filter"] - piv["avg_R_all"]
    print(piv.sort_values("t_move filter", ascending=False).to_string())
