"""A simple version of the strong-move model that TradingView can run.

Logistic regression on: NY hour of the bar close (one coefficient per hour, intraday only),
log(ATR14/ATR100), log(20-bar range / ATR), log(Bollinger width / ATR), log(bar range / ATR).
Walk-forward AUC vs the full model (2018-2026): H1 0.714 vs 0.731, H2 0.584 vs 0.618, H4 0.558 vs 0.596, D1 0.606 vs 0.630.
`python -m xau.move_proxy` fits on 2013 -> now and prints the Pine coefficients.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .labels import SETTINGS
from .paths import PROCESSED
from .train_move import move_label

FEATS = ["atr_ratio", "range20_atr", "bb_width", "range_atr"]


def design(d: pd.DataFrame, tf: str) -> pd.DataFrame:
    X = pd.get_dummies(d["ny_hour"].astype(int), prefix="h").astype(float) if tf != "D1" else pd.DataFrame(index=d.index)
    for c in FEATS:
        X[c] = np.log(d[c].clip(1e-3))
    return X.fillna(0)


def fit(tf: str) -> dict:
    d = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet", columns=["ny_hour", "atr"] + FEATS)
    y = move_label(tf, d.index, d["atr"], SETTINGS[tf]["horizon"], 2.5)
    X = design(d, tf)
    m = y.notna() & (X.index.year >= 2013)
    lr = LogisticRegression(max_iter=3000).fit(X[m], y[m])
    co = dict(zip(X.columns, lr.coef_[0]))
    return {"intercept": float(lr.intercept_[0]), "hours": {int(k[2:]): float(v) for k, v in co.items() if k.startswith("h_")},
            **{c: float(co[c]) for c in FEATS}}


def pine_block(models: dict) -> str:
    out = []
    for tf, cond in (("H1", "sec <= 3600"), ("H2", "sec <= 7200"), ("H4", "sec <= 14400"), ("D1", "true")):
        m = models[tf]
        hrs = " ".join(f"{h} => {v:.4f}" for h, v in sorted(m["hours"].items()))
        out.append((cond, m, hrs))
    lines = ["f_moveZ(int nyH, float lAr, float lR20, float lBb, float lR) =>", "    float z = 0.0"]
    first = True
    for cond, m, hrs in out:
        kw = "if" if first else "else if"
        first = False
        lines.append(f"    {kw} {cond}")
        hour_expr = "0.0"
        if m["hours"]:
            cases = "\n".join(f"            {h} => {v:.4f}" for h, v in sorted(m["hours"].items()))
            lines.append(f"        float hc = switch nyH\n{cases}\n            => 0.0")
            hour_expr = "hc"
        lines.append(f"        z := {m['intercept']:.4f} + {hour_expr} + {m['atr_ratio']:.4f} * lAr + {m['range20_atr']:.4f} * lR20 + "
                     f"{m['bb_width']:.4f} * lBb + {m['range_atr']:.4f} * lR")
    lines.append("    1.0 / (1.0 + math.exp(-z))")
    return "\n".join(lines)


if __name__ == "__main__":
    models = {tf: fit(tf) for tf in ("H1", "H2", "H4", "D1")}
    (PROCESSED.parent / "artifacts" / "move_proxy.json").write_text(json.dumps(models, indent=1))
    print(pine_block(models))
