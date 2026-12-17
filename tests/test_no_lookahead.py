"""Features at bar i must not change when bars after i are removed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xau import features as F  # noqa: E402
from xau.bars import resample  # noqa: E402


def _synthetic(n_hours=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-05 22:00", periods=n_hours, freq="1h", tz="UTC")
    idx = idx[idx.tz_convert("America/New_York").dayofweek < 5]
    p = 1500 + np.cumsum(rng.normal(0, 2, len(idx)))
    o = p + rng.normal(0, 0.5, len(idx))
    h = np.maximum(o, p) + rng.exponential(1, len(idx))
    l = np.minimum(o, p) - rng.exponential(1, len(idx))
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": p, "volume": rng.exponential(1, len(idx))}, index=idx)
    df["minutes"] = 60
    return df


def test_features_are_causal():
    base = _synthetic()
    full_bars = resample(base, "H2")
    d1 = resample(base, "D1")
    full = F.build(full_bars, base, {"d1": d1})
    cut_time = full_bars["close_time"].iloc[800]
    base_cut = base[base.index < cut_time]
    cut_bars = resample(base_cut, "H2")
    part = F.build(cut_bars, base_cut, {"d1": resample(base_cut, "D1")})
    cols = [c for c in part.columns if c != "close_time"]
    a = full.loc[part.index[-300:], cols].astype(float)
    b = part.loc[part.index[-300:], cols].astype(float)
    diff = (a - b).abs().max()
    bad = diff[diff > 1e-6]
    assert bad.empty, f"look-ahead in: {bad.to_dict()}"


if __name__ == "__main__":
    test_features_are_causal()
    print("ok")
