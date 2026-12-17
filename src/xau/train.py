"""Walk-forward training and evaluation of the trend model for one timeframe.

For each test year Y the model is trained on everything before Y minus an
embargo of `horizon` bars (so no training label peeks into the test year),
early-stopped on the last 15% of that training window, then scored on Y.
Results are compared with simple baselines and turned into a trading
read-out in R multiples (1R = the 1.5 ATR barrier), after spread.
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from .labels import SETTINGS
from .paths import ARTIFACTS, PROCESSED

DROP = {"y", "r_long", "t_hit", "close_time", "atr"}
SPREAD_USD = 0.35  # typical XAUUSD retail spread + slippage, in USD per ounce
CLASSES = np.array([-1, 0, 1])

PARAMS = dict(
    objective="multiclass", num_class=3, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
    feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_depth=-1,
    verbose=-1, num_threads=8, seed=7,
)


def feature_cols(df: pd.DataFrame, exclude: list[str] | None = None) -> list[str]:
    ex = set(exclude or [])
    cols = [c for c in df.columns if c not in DROP and not any(c.startswith(p) for p in ex)]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def trade_readout(p: np.ndarray, d: pd.DataFrame, thr: float) -> dict:
    """Go long when P(up)-P(down) > thr, short when < -thr; exit at a barrier or the horizon."""
    edge = p[:, 2] - p[:, 0]
    side = np.where(edge > thr, 1, np.where(edge < -thr, -1, 0))
    m = side != 0
    if m.sum() == 0:
        return {"thr": thr, "n": 0}
    mult = SETTINGS_TF["mult"]
    cost_r = SPREAD_USD / (mult * d["atr"].values)
    r = side * d["r_long"].values - cost_r
    r = r[m]
    return {"thr": thr, "n": int(m.sum()), "trades_per_year": float(m.sum() / max(1, d.index.year.nunique())),
            "win_rate": float((r > 0).mean()), "avg_R": float(r.mean()), "sum_R": float(r.sum()),
            "long_share": float((side[m] == 1).mean())}


def run(tf: str, first_test_year: int = 2018, exclude: list[str] | None = None, tag: str = "base") -> dict:
    global SETTINGS_TF
    SETTINGS_TF = SETTINGS[tf]
    h = SETTINGS_TF["horizon"]
    df = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet")
    df = df[df["y"].notna()]
    df = df[df.index.year >= 2012]
    cols = feature_cols(df, exclude)
    years = sorted(y for y in df.index.year.unique() if y >= first_test_year)
    preds, folds, imps = [], [], []
    t0 = time.time()
    for Y in years:
        test = df[df.index.year == Y]
        train = df[df.index < test.index[0]].iloc[:-h]  # embargo
        cut = int(len(train) * 0.85)
        tr, va = train.iloc[: cut - h], train.iloc[cut:]
        ytr, yva = (tr["y"].values + 1).astype(int), (va["y"].values + 1).astype(int)
        m = lgb.train(PARAMS, lgb.Dataset(tr[cols], ytr), num_boost_round=3000,
                      valid_sets=[lgb.Dataset(va[cols], yva)],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        p = m.predict(test[cols], num_iteration=m.best_iteration)
        yt = (test["y"].values + 1).astype(int)
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        folds.append({
            "year": Y, "n": len(test), "iters": m.best_iteration,
            "acc": accuracy_score(yt, p.argmax(1)), "bal_acc": balanced_accuracy_score(yt, p.argmax(1)),
            "f1_macro": f1_score(yt, p.argmax(1), average="macro"),
            "logloss": log_loss(yt, p, labels=[0, 1, 2]),
            "logloss_prior": log_loss(yt, np.tile(prior, (len(yt), 1)), labels=[0, 1, 2]),
            "acc_majority": float((yt == prior.argmax()).mean()),
        })
        preds.append(pd.DataFrame(p, index=test.index, columns=["p_down", "p_flat", "p_up"]))
        imps.append(pd.Series(m.feature_importance("gain"), index=cols, name=Y))
        print(f"  {tf} {Y}: acc={folds[-1]['acc']:.3f} bal={folds[-1]['bal_acc']:.3f} "
              f"ll={folds[-1]['logloss']:.4f} vs prior {folds[-1]['logloss_prior']:.4f} it={m.best_iteration}", flush=True)
    P = pd.concat(preds)
    D = df.loc[P.index]
    yt = (D["y"].values + 1).astype(int)
    p = P.values
    # baseline: follow the current swing-structure state (pure "trend continues")
    st = D["mss_state"].values
    persist_acc = float(((st == 1) & (yt == 2) | (st == -1) & (yt == 0)).sum() / max(1, (st != 0).sum()))
    summary = {
        "tf": tf, "tag": tag, "n_features": len(cols), "test_years": f"{years[0]}-{years[-1]}", "n_test": len(D),
        "label_dist": {str(k): float(v) for k, v in pd.Series(D["y"]).value_counts(normalize=True).sort_index().items()},
        "acc": accuracy_score(yt, p.argmax(1)), "bal_acc": balanced_accuracy_score(yt, p.argmax(1)),
        "f1_macro": f1_score(yt, p.argmax(1), average="macro"),
        "logloss": log_loss(yt, p, labels=[0, 1, 2]),
        "logloss_prior": float(np.mean([f["logloss_prior"] for f in folds])),
        "acc_majority": float(np.mean([f["acc_majority"] for f in folds])),
        "acc_structure_persistence": persist_acc,
        "directional_acc_when_confident": {},
        "trading": [trade_readout(p, D, t) for t in (0.1, 0.2, 0.3, 0.4)],
        "folds": folds, "minutes": round((time.time() - t0) / 60, 1),
    }
    edge = p[:, 2] - p[:, 0]
    for t in (0.1, 0.2, 0.3):
        msk = (np.abs(edge) > t) & (yt != 1)
        if msk.sum():
            summary["directional_acc_when_confident"][str(t)] = {
                "n": int(msk.sum()), "acc": float(((edge[msk] > 0) == (yt[msk] == 2)).mean())}
    out = ARTIFACTS / tf / tag
    out.mkdir(parents=True, exist_ok=True)
    P.join(D[["y", "r_long", "atr"]]).to_parquet(out / "oos_predictions.parquet")
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(out / "feature_importance.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    # final model on all data, for live use
    ally = (df["y"].values + 1).astype(int)
    n_it = int(np.median([f["iters"] for f in folds])) or 200
    final = lgb.train(PARAMS, lgb.Dataset(df[cols], ally), num_boost_round=max(50, n_it))
    final.save_model(str(out / "model.txt"))
    summary["top_features"] = imp.head(25).round(1).to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["H2", "H4", "D1"])
    ap.add_argument("--first-test-year", type=int, default=2018)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    for tf in a.tf:  # one model at a time
        s = run(tf, a.first_test_year, a.exclude, a.tag)
        print(json.dumps({k: s[k] for k in ("tf", "acc", "bal_acc", "logloss", "logloss_prior", "acc_majority",
                                            "acc_structure_persistence", "trading")}, indent=1, default=float), flush=True)
