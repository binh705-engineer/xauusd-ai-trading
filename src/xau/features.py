"""Technical-analysis features, computed only from information known at a bar's close.

Each block maps one family of methods from the reference documents
(see docs/METHODOLOGY.md) to numbers a model can learn from. Distances are
expressed in ATR units so they are comparable across years and price levels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


# ---------------------------------------------------------------- basics
def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + EPS))


def adx(df: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series]:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus, df.index).ewm(alpha=1 / n, adjust=False).mean() / (a + EPS)
    mdi = 100 * pd.Series(minus, df.index).ewm(alpha=1 / n, adjust=False).mean() / (a + EPS)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi + EPS)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), (pdi - mdi)


def basic(df: pd.DataFrame, A: pd.Series) -> pd.DataFrame:
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    f = pd.DataFrame(index=df.index)
    lc = np.log(c)
    for k in (1, 3, 6, 12, 24):
        f[f"ret_{k}"] = (lc - lc.shift(k)) / (A / c)  # return in ATR units
    f["atr_pct"] = A / c
    f["atr_ratio"] = A / (atr(df, 100) + EPS)
    f["rsi14"] = rsi(c, 14)
    f["rsi_slope"] = f["rsi14"].diff(3)
    for n in (20, 50, 200):
        e = c.ewm(span=n, adjust=False).mean()
        f[f"ema{n}_dist"] = (c - e) / A
        f[f"ema{n}_slope"] = (e - e.shift(5)) / A
    f["ema_stack"] = np.sign(c.ewm(span=20).mean() - c.ewm(span=50).mean()) + np.sign(
        c.ewm(span=50).mean() - c.ewm(span=200).mean())
    f["adx14"], f["di_diff"] = adx(df)
    m, s = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_width"] = 4 * s / A
    f["bb_pos"] = (c - m) / (2 * s + EPS)
    rng = (h - l).replace(0, np.nan)
    f["body_ratio"] = (c - o) / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["range_atr"] = (h - l) / A
    f["body_atr"] = (c - o).abs() / A
    po, pc = o.shift(), c.shift()
    f["engulf_bull"] = ((c > o) & (pc < po) & (c >= po) & (o <= pc)).astype(int)
    f["engulf_bear"] = ((c < o) & (pc > po) & (c <= po) & (o >= pc)).astype(int)
    f["displacement"] = ((c - o).abs() > 1.5 * A).astype(int) * np.sign(c - o)
    f["up_streak"] = _streak(c > o)
    f["dn_streak"] = _streak(c < o)
    return f


def _streak(cond: pd.Series) -> pd.Series:
    g = (~cond).cumsum()
    return cond.astype(int).groupby(g).cumsum()


# ---------------------------------------------------------------- market structure (Dow / MS / MSNR / Elliott proxy)
def structure(df: pd.DataFrame, A: pd.Series, k: int, tag: str) -> pd.DataFrame:
    """Fractal swings with k bars on each side. A swing at bar j is only known at bar j+k.

    State machine: a close above the last unbroken swing high is a bullish break;
    it is a BOS if the state was already bullish, a CHoCH if it flips the state.
    """
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    a = A.values
    out = {name: np.full(n, np.nan) for name in (
        "state", "since_break", "last_break", "dist_sh", "dist_sl", "range_pos", "hh_hl", "swings_in_trend",
        "leg_atr", "since_sh", "since_sl")}
    sh = [np.nan, np.nan]  # previous, last confirmed swing high
    sl = [np.nan, np.nan]
    sh_i = sl_i = -1
    sh_broken = sl_broken = True
    state, since, last_break, swings = 0, 0, 0, 0
    for i in range(n):
        j = i - k  # candidate pivot that becomes confirmed now
        if j - k >= 0:
            win_h = h[j - k:j + k + 1]
            if h[j] == win_h.max() and (win_h == h[j]).sum() == 1:
                sh = [sh[1], h[j]]
                sh_i, sh_broken = j, False
                swings += 1
            win_l = l[j - k:j + k + 1]
            if l[j] == win_l.min() and (win_l == l[j]).sum() == 1:
                sl = [sl[1], l[j]]
                sl_i, sl_broken = j, False
                swings += 1
        since += 1
        if not sh_broken and not np.isnan(sh[1]) and c[i] > sh[1]:
            last_break = 1 if state == 1 else 2  # 1 = BOS up, 2 = CHoCH up
            if state != 1:
                swings = 0
            state, since, sh_broken = 1, 0, True
        elif not sl_broken and not np.isnan(sl[1]) and c[i] < sl[1]:
            last_break = -1 if state == -1 else -2
            if state != -1:
                swings = 0
            state, since, sl_broken = -1, 0, True
        out["state"][i] = state
        out["since_break"][i] = since
        out["last_break"][i] = last_break
        out["dist_sh"][i] = (sh[1] - c[i]) / a[i]
        out["dist_sl"][i] = (c[i] - sl[1]) / a[i]
        rng = sh[1] - sl[1]
        out["range_pos"][i] = (c[i] - sl[1]) / rng if rng > 0 else np.nan  # premium (>0.5) / discount
        out["hh_hl"][i] = np.sign(sh[1] - sh[0]) + np.sign(sl[1] - sl[0])
        out["swings_in_trend"][i] = swings
        out["leg_atr"][i] = rng / a[i]
        out["since_sh"][i] = i - sh_i if sh_i >= 0 else np.nan
        out["since_sl"][i] = i - sl_i if sl_i >= 0 else np.nan
    return pd.DataFrame({f"ms{tag}_{k_}": v for k_, v in out.items()}, index=df.index)


# ---------------------------------------------------------------- SNR (Malaysian SNR / MSNR key levels)
def _level_book(df: pd.DataFrame, A: pd.Series, births: list[tuple[int, float, int]], tag: str,
                max_age: int = 300, max_touch: int = 3) -> pd.DataFrame:
    """Track horizontal levels the MSNR / SNR-Malaysia way.

    births: (bar index known, price, side) with side +1 = support, -1 = resistance.
    * fresh: no wick has touched it since it formed (unmitigated)
    * miss:  the candle after the level formed did not touch it (SNR Malaysia "MISS" confirms the level)
    * wick rejections: a wick pierced the level but the body closed back on the right side
    * a body close through the level flips it (resistance -> support = RBS, support -> resistance = SBR)
    """
    o, c, h, l = (df[x].values for x in ("open", "close", "high", "low"))
    a = A.values
    n = len(df)
    by_bar: dict[int, list] = {}
    for i, p, side in births:
        by_bar.setdefault(i, []).append((p, side))
    levels: list[dict] = []
    names = ("res_dist", "res_fresh", "res_miss", "res_rej", "res_touch", "sup_dist", "sup_fresh", "sup_miss",
             "sup_rej", "sup_touch", "n_near", "flip_res_dist", "flip_sup_dist", "rej_res_now", "rej_sup_now")
    cols = {x: np.full(n, np.nan) for x in names}
    for i in range(n):
        rej_res = rej_sup = 0
        keep = []
        for lv in levels:
            if i - lv["born"] > max_age or lv["touch"] > max_touch:
                continue  # MSNR: a level is only valid for a few touches, then it is used up
            p = lv["p"]
            if i == lv["born"] + 1:
                lv["miss"] = not (l[i] <= p <= h[i])
            if lv["side"] < 0:  # resistance
                if c[i] > p:
                    lv.update(side=1, born=i, fresh=True, touch=0, rej=0, flipped=True, miss=None)
                elif h[i] >= p:
                    lv["fresh"] = False; lv["touch"] += 1
                    if c[i] < p:
                        lv["rej"] += 1; rej_res = 1
            else:
                if c[i] < p:
                    lv.update(side=-1, born=i, fresh=True, touch=0, rej=0, flipped=True, miss=None)
                elif l[i] <= p:
                    lv["fresh"] = False; lv["touch"] += 1
                    if c[i] > p:
                        lv["rej"] += 1; rej_sup = 1
            keep.append(lv)
        levels = keep
        for p, side in by_bar.get(i, []):
            levels.append(dict(p=p, side=side, born=i, fresh=True, touch=0, rej=0, flipped=False, miss=None))
        cols["rej_res_now"][i] = rej_res
        cols["rej_sup_now"][i] = rej_sup
        res = [lv for lv in levels if lv["side"] < 0 and lv["p"] >= c[i]]
        sup = [lv for lv in levels if lv["side"] > 0 and lv["p"] <= c[i]]
        if res:
            r = min(res, key=lambda v: v["p"])
            cols["res_dist"][i] = (r["p"] - c[i]) / a[i]; cols["res_fresh"][i] = r["fresh"]
            cols["res_miss"][i] = np.nan if r["miss"] is None else r["miss"]
            cols["res_rej"][i] = r["rej"]; cols["res_touch"][i] = r["touch"]
            fl = [v["p"] for v in res if v["flipped"]]
            cols["flip_res_dist"][i] = (min(fl) - c[i]) / a[i] if fl else np.nan
        if sup:
            s_ = max(sup, key=lambda v: v["p"])
            cols["sup_dist"][i] = (c[i] - s_["p"]) / a[i]; cols["sup_fresh"][i] = s_["fresh"]
            cols["sup_miss"][i] = np.nan if s_["miss"] is None else s_["miss"]
            cols["sup_rej"][i] = s_["rej"]; cols["sup_touch"][i] = s_["touch"]
            fl = [v["p"] for v in sup if v["flipped"]]
            cols["flip_sup_dist"][i] = (c[i] - max(fl)) / a[i] if fl else np.nan
        cols["n_near"][i] = sum(1 for v in levels if abs(v["p"] - c[i]) <= a[i])
    return pd.DataFrame({f"{tag}_{k}": v for k, v in cols.items()}, index=df.index)


def snr_levels(df: pd.DataFrame, A: pd.Series) -> pd.DataFrame:
    """Classic SNR (SNR Malaysia, MSNR key levels, Alchemist SnR):
    A-level (resistance) = close of a bullish candle followed by a bearish candle,
    V-level (support) = close of a bearish candle followed by a bullish candle."""
    o, c = df["open"].values, df["close"].values
    bull = c > o
    births = []
    k = 3  # keep only visible peaks/troughs of the close line, confirmed k bars later
    for i in range(k + 1, len(df)):
        j = i - k
        win = c[j - k:j + k + 1] if j - k >= 0 else None
        if win is None:
            continue
        if bull[j] and not bull[j + 1] and c[j] == win.max():
            births.append((i, c[j], -1))
        elif not bull[j] and bull[j + 1] and c[j] == win.min():
            births.append((i, c[j], 1))
    return _level_book(df, A, births, "snr")


def ocl_levels(df: pd.DataFrame, A: pd.Series) -> pd.DataFrame:
    """OCL / GAP SNR (MSNR key levels, SNR Malaysia): two candles of the same colour;
    the level is the junction close(1st) / open(2nd). Two bearish candles give a
    resistance (sell) level, two bullish candles a support (buy) level."""
    o, c = df["open"].values, df["close"].values
    a = A.values
    births = []
    for i in range(1, len(df)):
        strong = abs(c[i - 1] - o[i - 1]) > 0.5 * a[i] and abs(c[i] - o[i]) > 0.5 * a[i]  # two full-bodied candles
        if not strong:
            continue
        if c[i - 1] < o[i - 1] and c[i] < o[i]:
            births.append((i, (c[i - 1] + o[i]) / 2, -1))
        elif c[i - 1] > o[i - 1] and c[i] > o[i]:
            births.append((i, (c[i - 1] + o[i]) / 2, 1))
    return _level_book(df, A, births, "ocl")


def qm_levels(df: pd.DataFrame, A: pd.Series, k: int = 3) -> pd.DataFrame:
    """Quasimodo (QML) from the swing sequence (MSNR, SNR Malaysia, Alchemist):
    bearish QM: high H, low L, higher high HH, then a lower low LL that breaks L;
    the QM level is H (left shoulder) and acts as resistance.
    Bullish QM mirrors it: L, H, LL, then HH that breaks H; level = L."""
    h, l = df["high"].values, df["low"].values
    n = len(df)
    pivots: list[tuple[int, int, float]] = []  # (bar, +1 high / -1 low, price)
    births = []
    for i in range(n):
        j = i - k
        if j - k < 0:
            continue
        wh, wl = h[j - k:j + k + 1], l[j - k:j + k + 1]
        if h[j] == wh.max():
            pivots.append((j, 1, h[j]))
        if l[j] == wl.min():
            pivots.append((j, -1, l[j]))
        # alternate highs/lows: keep the most extreme of consecutive same-type pivots
        alt: list[tuple[int, int, float]] = []
        for pv in pivots[-12:]:
            if alt and alt[-1][1] == pv[1]:
                if (pv[1] == 1 and pv[2] >= alt[-1][2]) or (pv[1] == -1 and pv[2] <= alt[-1][2]):
                    alt[-1] = pv
            else:
                alt.append(pv)
        if len(alt) >= 4 and alt[-1][0] == j:
            a1, a2, a3, a4 = alt[-4:]
            if a1[1] == 1 and a3[1] == 1 and a3[2] > a1[2] and a4[2] < a2[2]:
                births.append((i, a1[2], -1))
            if a1[1] == -1 and a3[1] == -1 and a3[2] < a1[2] and a4[2] > a2[2]:
                births.append((i, a1[2], 1))
    out = _level_book(df, A, births, "qm", max_age=200)
    return out[[c for c in out.columns if c in ("qm_res_dist", "qm_sup_dist", "qm_res_fresh", "qm_sup_fresh",
                                                "qm_rej_res_now", "qm_rej_sup_now")]]


# ---------------------------------------------------------------- ICT: FVG, liquidity sweeps, CRT, turtle soup
def fvg(df: pd.DataFrame, A: pd.Series, max_age: int = 200) -> pd.DataFrame:
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    a = A.values
    n = len(df)
    bulls: list[list] = []  # [bottom, top, born]
    bears: list[list] = []
    cols = {x: np.full(n, np.nan) for x in ("bull_n", "bear_n", "bull_dist", "bear_dist", "in_bull", "in_bear",
                                            "new_bull", "new_bear", "new_size")}
    for i in range(n):
        nb = ne = 0.0
        size = 0.0
        if i >= 2 and l[i] > h[i - 2]:
            bulls.append([h[i - 2], l[i], i]); nb = 1; size = (l[i] - h[i - 2]) / a[i]
        if i >= 2 and h[i] < l[i - 2]:
            bears.append([h[i], l[i - 2], i]); ne = 1; size = (l[i - 2] - h[i]) / a[i]
        # a gap is consumed once price trades fully through it; partial fills shrink it
        nb_list = []
        for g in bulls:
            if g[2] != i:
                if l[i] <= g[0]:
                    continue
                g[1] = min(g[1], l[i])
            if i - g[2] <= max_age:
                nb_list.append(g)
        bulls = nb_list
        ne_list = []
        for g in bears:
            if g[2] != i:
                if h[i] >= g[1]:
                    continue
                g[0] = max(g[0], h[i])
            if i - g[2] <= max_age:
                ne_list.append(g)
        bears = ne_list
        cols["bull_n"][i] = len(bulls); cols["bear_n"][i] = len(bears)
        below = [g for g in bulls if g[1] <= c[i]]
        above = [g for g in bears if g[0] >= c[i]]
        cols["bull_dist"][i] = (c[i] - max(g[1] for g in below)) / a[i] if below else np.nan
        cols["bear_dist"][i] = (min(g[0] for g in above) - c[i]) / a[i] if above else np.nan
        cols["in_bull"][i] = any(g[0] <= c[i] <= g[1] for g in bulls)
        cols["in_bear"][i] = any(g[0] <= c[i] <= g[1] for g in bears)
        cols["new_bull"][i] = nb; cols["new_bear"][i] = ne; cols["new_size"][i] = size
    return pd.DataFrame({f"fvg_{k}": v for k, v in cols.items()}, index=df.index)


def liquidity(df: pd.DataFrame, A: pd.Series) -> pd.DataFrame:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    f = pd.DataFrame(index=df.index)
    for n in (5, 20, 50):
        ph, pl = h.shift().rolling(n).max(), l.shift().rolling(n).min()
        # turtle soup: trade beyond an n-bar extreme, close back inside (stop hunt)
        f[f"sweep_hi_{n}"] = ((h > ph) & (c < ph)).astype(int)
        f[f"sweep_lo_{n}"] = ((l < pl) & (c > pl)).astype(int)
        f[f"brk_hi_{n}"] = (c > ph).astype(int)
        f[f"brk_lo_{n}"] = (c < pl).astype(int)
        f[f"dist_hi_{n}"] = (ph - c) / A
        f[f"dist_lo_{n}"] = (c - pl) / A
    # sweeps in the recent past matter more than on this exact bar
    for n in (20,):
        f[f"sweep_hi_{n}_recent"] = f[f"sweep_hi_{n}"].rolling(5).max()
        f[f"sweep_lo_{n}_recent"] = f[f"sweep_lo_{n}"].rolling(5).max()
    # CRT: candle takes the previous candle's high/low and closes back inside its range
    ph1, pl1 = h.shift(), l.shift()
    f["crt_bear"] = ((h > ph1) & (c < ph1) & (c > pl1)).astype(int)
    f["crt_bull"] = ((l < pl1) & (c > pl1) & (c < ph1)).astype(int)
    f["inside_bar"] = ((h <= ph1) & (l >= pl1)).astype(int)
    # equal highs / lows = resting liquidity
    tol = 0.1 * A
    f["eq_highs"] = ((h - h.shift().rolling(10).max()).abs() < tol).astype(int)
    f["eq_lows"] = ((l - l.shift().rolling(10).min()).abs() < tol).astype(int)
    return f


def smc_setups(df: pd.DataFrame, A: pd.Series, ms: pd.DataFrame, liq: pd.DataFrame, fv: pd.DataFrame) -> pd.DataFrame:
    """Setups that combine several confirmations, as the documents teach them.

    * CSD (CRT & TS guide): after a run of >= 2 bearish candles, a close above the
      open of that run's first candle (= closing above the last order block); mirror for bearish.
    * LIT / Power of Liquidity: liquidity sweep, then CHoCH in the other direction within 10 bars.
    * Lotus MMXM / ICT: sweep -> displacement -> FVG in the new direction.
    """
    o, c = df["open"].values, df["close"].values
    n = len(df)
    csd_bull = np.zeros(n); csd_bear = np.zeros(n)
    ob_bull = np.full(n, np.nan); ob_bear = np.full(n, np.nan)  # last order block level
    run_start, run_dir = None, 0
    last_ob_bull = last_ob_bear = np.nan
    for i in range(n):
        d = 1 if c[i] > o[i] else (-1 if c[i] < o[i] else 0)
        if run_dir == -1 and run_start is not None and i - run_start >= 2 and c[i] > o[run_start]:
            csd_bull[i] = 1; last_ob_bull = o[run_start]
        if run_dir == 1 and run_start is not None and i - run_start >= 2 and c[i] < o[run_start]:
            csd_bear[i] = 1; last_ob_bear = o[run_start]
        if d != run_dir:
            run_dir, run_start = d, i
        ob_bull[i], ob_bear[i] = last_ob_bull, last_ob_bear
    f = pd.DataFrame(index=df.index)
    f["csd_bull"], f["csd_bear"] = csd_bull, csd_bear
    f["csd_bull_recent"] = f["csd_bull"].rolling(6).max()
    f["csd_bear_recent"] = f["csd_bear"].rolling(6).max()
    f["ob_bull_dist"] = (df["close"] - ob_bull) / A
    f["ob_bear_dist"] = (ob_bear - df["close"]) / A
    choch_up = (ms["msi_last_break"] == 2) & (ms["msi_since_break"] == 0)
    choch_dn = (ms["msi_last_break"] == -2) & (ms["msi_since_break"] == 0)
    sw_lo = liq["sweep_lo_20"].rolling(10).max().fillna(0) > 0
    sw_hi = liq["sweep_hi_20"].rolling(10).max().fillna(0) > 0
    f["lit_bull"] = (choch_up & sw_lo).astype(int)
    f["lit_bear"] = (choch_dn & sw_hi).astype(int)
    f["lit_bull_recent"] = f["lit_bull"].rolling(6).max()
    f["lit_bear_recent"] = f["lit_bear"].rolling(6).max()
    disp = df["close"] - df["open"]
    f["mmxm_bull"] = (sw_lo & (fv["fvg_new_bull"] > 0) & (disp > A)).astype(int).rolling(6).max()
    f["mmxm_bear"] = (sw_hi & (fv["fvg_new_bear"] > 0) & (-disp > A)).astype(int).rolling(6).max()
    # net "story" score: bullish signals minus bearish ones over the last few bars
    bull = f[["csd_bull_recent", "lit_bull_recent", "mmxm_bull"]].sum(axis=1) + liq["sweep_lo_20_recent"] + liq["crt_bull"]
    bear = f[["csd_bear_recent", "lit_bear_recent", "mmxm_bear"]].sum(axis=1) + liq["sweep_hi_20_recent"] + liq["crt_bear"]
    f["setup_score"] = bull - bear
    return f


def flipper(df: pd.DataFrame, A: pd.Series, msi: pd.DataFrame, mss: pd.DataFrame) -> pd.DataFrame:
    """Flipper's Algorithmic Model (FAM).

    * Flipper reversal zones: a Fib drawn on the last small leg (1 = leg start, 0 = leg end);
      -2/-2.5 is the minor and -4/-4.5 the major reversal zone. Here the leg is the latest
      internal swing range, and the extension is how many leg-lengths price is beyond it.
    * Inducement (APD): in a bullish swing structure the latest internal low is the inducement;
      once it is swept while the major low holds, price tends to tap the POI and continue.
    """
    c, l, h = df["close"], df["low"], df["high"]
    sh = c + msi["msi_dist_sh"] * A   # latest internal swing high price
    sl = c - msi["msi_dist_sl"] * A   # latest internal swing low price
    leg = (sh - sl).where(sh > sl)
    f = pd.DataFrame(index=df.index)
    f["fam_ext_up"] = ((c - sh) / leg).where(c > sh, 0).clip(upper=10)
    f["fam_ext_dn"] = ((sl - c) / leg).where(c < sl, 0).clip(upper=10)
    hi_ext = ((h - sh) / leg).clip(lower=0)
    lo_ext = ((sl - l) / leg).clip(lower=0)
    f["fam_minor_zone_up"] = ((hi_ext >= 2) & (hi_ext <= 2.5)).astype(int)
    f["fam_major_zone_up"] = ((hi_ext >= 4) & (hi_ext <= 4.5)).astype(int)
    f["fam_minor_zone_dn"] = ((lo_ext >= 2) & (lo_ext <= 2.5)).astype(int)
    f["fam_major_zone_dn"] = ((lo_ext >= 4) & (lo_ext <= 4.5)).astype(int)
    major_sl = c - mss["mss_dist_sl"] * A
    major_sh = c + mss["mss_dist_sh"] * A
    prev_sl, prev_sh = sl.shift(), sh.shift()
    f["idm_swept_bull"] = ((mss["mss_state"] == 1) & (l < prev_sl) & (c > prev_sl) & (l > major_sl)).astype(int)
    f["idm_swept_bear"] = ((mss["mss_state"] == -1) & (h > prev_sh) & (c < prev_sh) & (h < major_sh)).astype(int)
    f["idm_bull_recent"] = f["idm_swept_bull"].rolling(6).max()
    f["idm_bear_recent"] = f["idm_swept_bear"].rolling(6).max()
    return f


# ---------------------------------------------------------------- Wyckoff / volume
def wyckoff(df: pd.DataFrame, A: pd.Series) -> pd.DataFrame:
    """Tick volume from Dukascopy is a proxy for activity, not exchange volume."""
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)
    rv = v / (v.rolling(20).mean() + EPS)
    f["rel_vol"] = rv
    f["rel_vol_50"] = v / (v.rolling(50).mean() + EPS)
    # effort vs result: big volume with a small range = absorption
    f["effort_result"] = ((h - l) / A) / (rv + EPS)
    f["vol_trend"] = v.rolling(5).mean() / (v.rolling(30).mean() + EPS)
    tp = (h + l + c) / 3
    for n in (20, 50):
        vw = (tp * v).rolling(n).sum() / (v.rolling(n).sum() + EPS)
        f[f"vwap{n}_dist"] = (c - vw) / A
    # trading range compression (accumulation / distribution phases)
    for n in (20, 50):
        rng = h.rolling(n).max() - l.rolling(n).min()
        f[f"range{n}_atr"] = rng / A
        f[f"range{n}_pos"] = (c - l.rolling(n).min()) / (rng + EPS)
    # spring / upthrust: sweep the low/high of a compressed range, close back in
    tight = f["range50_atr"] < f["range50_atr"].rolling(500, min_periods=100).quantile(0.3)
    pl, ph = l.shift().rolling(50).min(), h.shift().rolling(50).max()
    f["spring"] = (tight & (l < pl) & (c > pl)).astype(int)
    f["upthrust"] = (tight & (h > ph) & (c < ph)).astype(int)
    f["poc_dist"] = _rolling_poc(df, 100) / A
    # up-volume vs down-volume (demand vs supply)
    up = v.where(c > c.shift(), 0).rolling(20).sum()
    dn = v.where(c < c.shift(), 0).rolling(20).sum()
    f["updown_vol"] = (up - dn) / (up + dn + EPS)
    return f


def _rolling_poc(df: pd.DataFrame, n: int, bins: int = 30) -> pd.Series:
    """Close minus the point of control of a volume profile over the last n bars."""
    tp = ((df["high"] + df["low"] + df["close"]) / 3).values
    v = df["volume"].values
    c = df["close"].values
    out = np.full(len(df), np.nan)
    for i in range(n, len(df)):
        p, w = tp[i - n + 1:i + 1], v[i - n + 1:i + 1]
        lo, hi = p.min(), p.max()
        if hi <= lo:
            continue
        hist, edges = np.histogram(p, bins=bins, range=(lo, hi), weights=w)
        k = hist.argmax()
        out[i] = c[i] - (edges[k] + edges[k + 1]) / 2
    return pd.Series(out, index=df.index)


# ---------------------------------------------------------------- time, sessions (ICT killzones, Silver Bullet, Quarterly Theory)
def sessions(df: pd.DataFrame, m1: pd.DataFrame | None, A: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    ct = df["close_time"].dt.tz_convert("America/New_York")
    f["ny_hour"] = ct.dt.hour
    f["dow"] = ct.dt.dayofweek
    f["month"] = ct.dt.month
    # ICT killzones / Silver Bullet windows (bar overlaps 3-4, 10-11 or 14-15 NY)
    ot = df.index.tz_convert("America/New_York")
    span_h = ((df["close_time"] - df.index.to_series()).dt.total_seconds() / 3600).values
    hrs = ot.hour.values
    def _covers(hh):
        return ((hh - hrs) % 24 < np.maximum(span_h, 1)).astype(int)
    f["kz_silver_bullet"] = np.maximum.reduce([_covers(3), _covers(10), _covers(14)]) if (span_h <= 12).all() else 0
    f["kz_london"] = _covers(2) if (span_h <= 12).all() else 0
    f["kz_ny"] = _covers(8) if (span_h <= 12).all() else 0
    # Quarterly theory: 6h quarters of the trading day starting 18:00 NY
    f["day_quarter"] = ((ct.dt.hour - 18) % 24) // 6
    if m1 is not None:
        # Asian session range (19:00-00:00 NY) of the current trading day, known once Asia closes
        loc = m1.index.tz_convert("America/New_York")
        shifted_day = (loc.tz_localize(None) + pd.Timedelta(hours=7)).normalize()
        asia = m1[(loc.hour >= 19) & (loc.hour < 24)]
        aday = shifted_day[(loc.hour >= 19) & (loc.hour < 24)]
        ar = asia.groupby(aday).agg(ahi=("high", "max"), alo=("low", "min"))
        bday = (ct.dt.tz_localize(None) - pd.Timedelta(seconds=1) + pd.Timedelta(hours=7)).dt.normalize()
        j = ar.reindex(bday.values)
        known = (ct.dt.hour >= 0) & (ct.dt.hour < 17)  # Asia of this trading day is over
        ahi = pd.Series(j["ahi"].values, index=df.index).where(known.values)
        alo = pd.Series(j["alo"].values, index=df.index).where(known.values)
        f["asia_range_atr"] = (ahi - alo) / A
        f["asia_pos"] = (df["close"] - alo) / (ahi - alo + EPS)
        f["asia_broke_hi"] = (df["high"] > ahi).astype(float).where(known.values)
        f["asia_broke_lo"] = (df["low"] < alo).astype(float).where(known.values)
    return f


# ---------------------------------------------------------------- previous day / week levels and true opens
def period_levels(df: pd.DataFrame, htf: pd.DataFrame, A: pd.Series, tag: str) -> pd.DataFrame:
    """Previous HTF bar's high/low/close and the current HTF bar's open (true open),
    aligned so only completed information is used."""
    h = htf[["open", "high", "low", "close", "close_time"]].copy()
    prev = pd.DataFrame({
        "p_hi": h["high"].shift().values, "p_lo": h["low"].shift().values, "p_cl": h["close"].shift().values,
        "cur_open": h["open"].values}, index=h.index)  # index = open time of the current HTF bar
    j = pd.merge_asof(df[["close"]].assign(t=df["close_time"] - pd.Timedelta(seconds=1)).reset_index(),
                      prev.reset_index().rename(columns={"time": "t_htf"}), left_on="t", right_on="t_htf")
    j.index = df.index
    c = df["close"]
    f = pd.DataFrame(index=df.index)
    f[f"{tag}_phi_dist"] = (j["p_hi"] - c) / A
    f[f"{tag}_plo_dist"] = (c - j["p_lo"]) / A
    f[f"{tag}_pcl_dist"] = (c - j["p_cl"]) / A
    f[f"{tag}_open_dist"] = (c - j["cur_open"]) / A  # above/below the true open
    # running high/low of the current HTF bar so far: was the previous high/low swept?
    grp = j["t_htf"]
    run_hi = df["high"].groupby(grp.values).cummax()
    run_lo = df["low"].groupby(grp.values).cummin()
    f[f"{tag}_swept_phi"] = (run_hi > j["p_hi"]).astype(int)
    f[f"{tag}_swept_plo"] = (run_lo < j["p_lo"]).astype(int)
    f[f"{tag}_sofar_range"] = (run_hi - run_lo) / A
    # CRT on the higher-timeframe candle in progress (CRT & TS guide: "to determine the HTF
    # bias, look whether the HTF candle has been turtle-souped"): swept the previous
    # candle's low (high) and price is back inside its range
    inside = (c > j["p_lo"]) & (c < j["p_hi"])
    f[f"{tag}_crt_bull_live"] = ((run_lo < j["p_lo"]) & inside).astype(int)
    f[f"{tag}_crt_bear_live"] = ((run_hi > j["p_hi"]) & inside).astype(int)
    f[f"{tag}_prev_range_pos"] = (c - j["p_lo"]) / (j["p_hi"] - j["p_lo"] + EPS)
    return f


# ---------------------------------------------------------------- assembly
def build(df: pd.DataFrame, m1: pd.DataFrame | None = None, htfs: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    A = atr(df, 14)
    msi = structure(df, A, 2, "i")   # internal structure
    mss = structure(df, A, 5, "s")   # swing structure
    fv = fvg(df, A)
    liq = liquidity(df, A)
    parts = [
        basic(df, A), msi, mss,
        snr_levels(df, A),
        ocl_levels(df, A),
        qm_levels(df, A),
        fv, liq,
        smc_setups(df, A, msi, liq, fv),
        flipper(df, A, msi, mss),
        wyckoff(df, A),
        sessions(df, m1, A),
    ]
    for tag, htf in (htfs or {}).items():
        parts.append(period_levels(df, htf, A, tag))
    out = pd.concat(parts, axis=1)
    out["atr"] = A
    out["close_time"] = df["close_time"]
    return out


MTF_COLS = ["msi_state", "mss_state", "mss_range_pos", "mss_last_break", "msi_hh_hl", "rsi14", "ema20_dist",
            "ema50_dist", "ema200_dist", "adx14", "di_diff", "snr_res_dist", "snr_sup_dist", "snr_res_fresh",
            "snr_sup_fresh", "snr_rej_res_now", "snr_rej_sup_now", "ocl_res_dist", "ocl_sup_dist", "qm_res_dist",
            "qm_sup_dist", "fvg_bull_dist", "fvg_bear_dist", "range20_pos", "ret_1", "ret_3", "ret_12",
            "crt_bull", "crt_bear", "sweep_hi_20", "sweep_lo_20", "engulf_bull", "engulf_bear", "setup_score",
            "csd_bull_recent", "csd_bear_recent", "lit_bull_recent", "lit_bear_recent", "body_ratio",
            "upper_wick", "lower_wick", "fam_ext_up", "fam_ext_dn", "idm_bull_recent", "idm_bear_recent"]


def attach_htf(base: pd.DataFrame, htf_feats: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Add a higher timeframe's features using only HTF bars already closed."""
    h = htf_feats[MTF_COLS + ["close_time"]].rename(columns={c: f"{tag}_{c}" for c in MTF_COLS})
    h = h.sort_values("close_time")
    b = base.reset_index().sort_values("close_time")
    j = pd.merge_asof(b, h.rename(columns={"close_time": f"{tag}_ct"}), left_on="close_time",
                      right_on=f"{tag}_ct", direction="backward")
    j = j.set_index("time").drop(columns=[f"{tag}_ct"])
    return j
