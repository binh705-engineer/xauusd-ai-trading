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
PARAMS_REG = dict(  # stronger regularisation for a weak signal
    objective="multiclass", num_class=3, learning_rate=0.02, num_leaves=15, min_data_in_leaf=400,
    feature_fraction=0.4, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, max_depth=5,
    extra_trees=True, min_gain_to_split=0.0, verbose=-1, num_threads=8, seed=7,
)


REGIME = ("atr_pct", "month", "e_hours_", "n_count")  # let the model memorise eras rather than setups


def _is_regime(c: str) -> bool:
    if c.startswith("m_") and not any(c.endswith(x) for x in ("_d5", "_d20", "_z250")):
        return True  # raw macro levels (yields, VIX ...) drift over years
    return any(c.startswith(p) or c.endswith(p) for p in REGIME)


def feature_cols(df: pd.DataFrame, exclude: list[str] | None = None, drop_regime: bool = False) -> list[str]:
    ex = set(exclude or [])
    cols = [c for c in df.columns if c not in DROP and not any(c.startswith(p) for p in ex)]
    if drop_regime:
        cols = [c for c in cols if not _is_regime(c)]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def add_event_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Turn 'hours to/since event' into bounded flags that do not encode the calendar."""
    for ev in ("fomc", "nfp"):
        if f"e_hours_to_{ev}" in df:
            df[f"ev_{ev}_next24h"] = (df[f"e_hours_to_{ev}"] <= 24).astype(int)
            df[f"ev_{ev}_last24h"] = (df[f"e_hours_since_{ev}"] <= 24).astype(int)
            df[f"ev_{ev}_week"] = ((df[f"e_hours_to_{ev}"] <= 120) | (df[f"e_hours_since_{ev}"] <= 24)).astype(int)
    return df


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
    r_al = (d["r_long"].values - cost_r)[m]  # always long on the same bars
    r = r[m]
    return {"thr": thr, "n": int(m.sum()), "trades_per_year": float(m.sum() / max(1, d.index.year.nunique())),
            "win_rate": float((r > 0).mean()), "avg_R": float(r.mean()), "sum_R": float(r.sum()),
            "long_share": float((side[m] == 1).mean()), "avg_R_always_long_same_bars": float(r_al.mean())}


def add_poi(df: pd.DataFrame, near: float = 0.15) -> pd.DataFrame:
    """At a higher-timeframe point of interest (Alchemist/MSNR: trade only at HTF key levels):
    within `near` ATR (of this timeframe) of a D1/W1 SNR, OCL or QM level, or inside a D1/W1 FVG,
    or the D1/W1 candle is turtle-souping the previous one."""
    conds = []
    for tf in ("d1", "w1"):
        for kind in ("snr", "ocl", "qm"):
            for side in ("res", "sup"):
                c = f"{tf}_{kind}_{side}_dist"
                if c in df:
                    conds.append(df[c].abs() < near)  # distance is in ATR of that higher timeframe
        for c in (f"{tf}_crt_bull_live", f"{tf}_crt_bear_live"):
            if c in df:
                conds.append(df[c] > 0)
    if not conds:
        df["poi"] = 1
    else:
        df["poi"] = pd.concat(conds, axis=1).fillna(False).any(axis=1).astype(int)
    return df


def nextbar_label(tf: str, index: pd.Index, horizon: int) -> pd.Series:
    from .bars import load
    c = load(tf)["close"].reindex(index)
    return np.sign(c.shift(-horizon) - c).where(c.shift(-horizon).notna())


def trend_label(tf: str, index: pd.Index, atr: pd.Series, horizon: int, dead: float = 0.5) -> pd.DataFrame:
    """Alternative 'chart trend' label: where is the AVERAGE price of the next `horizon`
    bars relative to the current close? +1 above by > dead*ATR, -1 below, else 0.
    Less sensitive to a single spike than the barrier label. r_long stays the barrier P&L."""
    from .bars import load
    c = load(tf)["close"].reindex(index)
    fut = c[::-1].rolling(horizon).mean()[::-1].shift(-1)
    x = (fut - c) / atr
    y = np.where(x > dead, 1, np.where(x < -dead, -1, 0)).astype(float)
    y[x.isna().values] = np.nan
    return pd.DataFrame({"y": y}, index=index)


def run(tf: str, first_test_year: int = 2018, exclude: list[str] | None = None, tag: str = "base",
        drop_regime: bool = False, reg: bool = False, binary: bool = False, events_only: str | None = None,
        fixed_rounds: int = 0, seeds: int = 1, label: str = "barrier") -> dict:
    """binary: learn only P(up | a barrier was hit), i.e. trend direction, ignoring flat outcomes.
    events_only: train and test only on bars where a setup column is non-zero (meta-labelling)."""
    global SETTINGS_TF
    SETTINGS_TF = SETTINGS[tf]
    h = SETTINGS_TF["horizon"]
    df = pd.read_parquet(PROCESSED / f"dataset_{tf}.parquet")
    df = add_event_flags(df)
    if label == "trend":
        df["y"] = trend_label(tf, df.index, df["atr"], h)["y"]
    elif label.startswith("next"):
        hh = int(label[4:] or 1)
        df["y"] = nextbar_label(tf, df.index, hh)
        h = max(h, hh)
    df = add_poi(df)
    df = df[df["y"].notna()]
    df = df[df.index.year >= 2013]  # first year only warms up rolling features
    cols = feature_cols(df, exclude, drop_regime)
    params = dict(PARAMS_REG if reg else PARAMS)
    if binary:
        params.update(objective="binary", metric="binary_logloss")
        params.pop("num_class", None)
    if events_only:
        ev = df[events_only.split("+")].abs().sum(axis=1) > 0
        df = df[ev]
    years = sorted(y for y in df.index.year.unique() if y >= first_test_year)
    preds, folds, imps = [], [], []
    t0 = time.time()
    for Y in years:
        test = df[df.index.year == Y]
        train = df[df.index < test.index[0]].iloc[:-h]  # embargo
        cut = int(len(train) * 0.85)
        tr, va = train.iloc[: cut - h], train.iloc[cut:]
        if binary:
            tr, va = tr[tr["y"] != 0], va[va["y"] != 0]
            ytr, yva = (tr["y"].values > 0).astype(int) * 2, (va["y"].values > 0).astype(int) * 2
        else:
            ytr, yva = (tr["y"].values + 1).astype(int), (va["y"].values + 1).astype(int)
        lab = (lambda y: (y > 0).astype(int)) if binary else (lambda y: y)
        if fixed_rounds:
            # no early stopping: the validation slice is too small/noisy to pick a round count
            trall = train[train["y"] != 0] if binary else train
            yall = (trall["y"].values > 0).astype(int) if binary else (trall["y"].values + 1).astype(int)
            ps = []
            for sd in range(seeds):
                m = lgb.train({**params, "seed": 7 + sd}, lgb.Dataset(trall[cols], yall), num_boost_round=fixed_rounds)
                ps.append(m.predict(test[cols]))
            p = np.mean(ps, axis=0)
            m.best_iteration = fixed_rounds
        else:
            m = lgb.train(params, lgb.Dataset(tr[cols], lab(ytr)), num_boost_round=3000,
                          valid_sets=[lgb.Dataset(va[cols], lab(yva))],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
            p = m.predict(test[cols], num_iteration=m.best_iteration)
        if binary:  # express as [down, flat, up] so the read-outs stay the same
            p = np.column_stack([1 - p, np.zeros_like(p), p])
        yt = (test["y"].values + 1).astype(int)
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        prior = np.clip(prior, 1e-6, 1)
        nf = yt != 1
        dir_hit = float(((p[nf, 2] > p[nf, 0]) == (yt[nf] == 2)).mean())
        dir_base = float(max((yt[nf] == 2).mean(), (yt[nf] == 0).mean()))
        pe = np.clip(p, 1e-6, 1 - 1e-6)
        folds.append({
            "dir_acc": dir_hit, "dir_acc_majority": dir_base,
            "dir_logloss": float(-np.mean(np.where(yt[nf] == 2, np.log(pe[nf, 2] / (pe[nf, 2] + pe[nf, 0])),
                                                   np.log(pe[nf, 0] / (pe[nf, 2] + pe[nf, 0]))))),
            "dir_logloss_prior": float(-np.mean(np.where(yt[nf] == 2, np.log(prior[2] / (prior[2] + prior[0])),
                                                         np.log(prior[0] / (prior[2] + prior[0]))))),
            "year": Y, "n": len(test), "iters": m.best_iteration,
            "acc": accuracy_score(yt, p.argmax(1)), "bal_acc": balanced_accuracy_score(yt, p.argmax(1)),
            "f1_macro": f1_score(yt, p.argmax(1), average="macro"),
            "logloss": log_loss(yt, pe / pe.sum(1, keepdims=True), labels=[0, 1, 2]),
            "logloss_prior": log_loss(yt, np.tile(prior, (len(yt), 1)), labels=[0, 1, 2]),
            "acc_majority": float((yt == prior.argmax()).mean()),
        })
        preds.append(pd.DataFrame(p, index=test.index, columns=["p_down", "p_flat", "p_up"]))
        imps.append(pd.Series(m.feature_importance("gain"), index=cols, name=Y))
        fo = folds[-1]
        print(f"  {tf} {Y}: dir_acc={fo['dir_acc']:.3f} (majority {fo['dir_acc_majority']:.3f}) "
              f"dir_ll={fo['dir_logloss']:.4f} vs prior {fo['dir_logloss_prior']:.4f} it={m.best_iteration}", flush=True)
    P = pd.concat(preds)
    D = df.loc[P.index]
    yt = (D["y"].values + 1).astype(int)
    p = P.values
    # baseline: follow the current swing-structure state (pure "trend continues")
    st = D["mss_state"].values
    persist_acc = float(((st == 1) & (yt == 2) | (st == -1) & (yt == 0)).sum() / max(1, (st != 0).sum()))
    nf = yt != 1
    dir_acc = float(((p[nf, 2] > p[nf, 0]) == (yt[nf] == 2)).mean())
    pu = p[nf, 2] > p[nf, 0]
    up_true = yt[nf] == 2
    dir_bal = float((pu[up_true].mean() + (~pu[~up_true]).mean()) / 2)  # 0.5 = no skill, drift-free
    up_share_train = float((df["y"] > 0).sum() / max(1, (df["y"] != 0).sum()))
    summary = {
        "dir_logloss": float(np.mean([f["dir_logloss"] for f in folds])),
        "dir_logloss_prior": float(np.mean([f["dir_logloss_prior"] for f in folds])),
        "tf": tf, "tag": tag, "binary": binary, "reg": reg, "drop_regime": drop_regime, "events_only": events_only,
        "directional_acc_all": dir_acc,
        "directional_bal_acc": dir_bal,
        "directional_acc_always_up": float((yt[nf] == 2).mean()),
        "up_share_all_data": up_share_train, "n_features": len(cols), "test_years": f"{years[0]}-{years[-1]}", "n_test": len(D),
        "label_dist": {str(k): float(v) for k, v in pd.Series(D["y"]).value_counts(normalize=True).sort_index().items()},
        "acc": accuracy_score(yt, p.argmax(1)), "bal_acc": balanced_accuracy_score(yt, p.argmax(1)),
        "f1_macro": f1_score(yt, p.argmax(1), average="macro"),
        "logloss": log_loss(yt, np.clip(p, 1e-6, 1) / np.clip(p, 1e-6, 1).sum(1, keepdims=True), labels=[0, 1, 2]),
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
    if binary:
        keep = df["y"] != 0
        final = lgb.train(params, lgb.Dataset(df.loc[keep, cols], (df.loc[keep, "y"] > 0).astype(int)),
                          num_boost_round=max(50, n_it))
    else:
        final = lgb.train(params, lgb.Dataset(df[cols], ally), num_boost_round=max(50, n_it))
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
    ap.add_argument("--drop-regime", action="store_true")
    ap.add_argument("--reg", action="store_true")
    ap.add_argument("--binary", action="store_true")
    ap.add_argument("--events-only", default=None)
    ap.add_argument("--fixed-rounds", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--label", default="barrier", help="barrier | trend | next<N> (sign of close N bars ahead)")
    a = ap.parse_args()
    for tf in a.tf:  # one model at a time
        s = run(tf, a.first_test_year, a.exclude, a.tag, a.drop_regime, a.reg, a.binary, a.events_only,
                a.fixed_rounds, a.seeds, a.label)
        print(json.dumps({k: s[k] for k in ("tf", "tag", "n_test", "directional_bal_acc", "directional_acc_all", "directional_acc_always_up",
                                            "dir_logloss", "dir_logloss_prior",
                                            "acc", "logloss", "logloss_prior", "acc_structure_persistence",
                                            "directional_acc_when_confident", "trading")}, indent=1, default=float), flush=True)
