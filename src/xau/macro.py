"""Macro data, economic-event calendar and news sentiment.

* FRED daily series (no API key needed): real yields, nominal yields, dollar
  index, inflation expectations, VIX, oil, Fed funds.
* FOMC decision days from federalreserve.gov (schedules are public in advance,
  so "hours to next FOMC" is not look-ahead).
* NFP release days from the BLS rule (third Friday after the reference week);
  approximate around holidays and the 2013/2025 government shutdowns.
* GDELT daily news tone and volume for gold-related coverage (from 2017).

Every daily value is made available only from the next day 13:00 UTC, so
features never use data that was not yet published.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import time

import numpy as np
import pandas as pd
import requests

from .paths import MACRO

FRED = {
    "DFII10": "real10y",     # 10y TIPS real yield: the classic gold driver
    "DGS10": "ust10y",
    "DGS2": "ust2y",
    "T10YIE": "breakeven10y",
    "DTWEXBGS": "usd_broad",
    "VIXCLS": "vix",
    "DCOILWTICO": "wti",
    "DFF": "fedfunds",
}
LAG = pd.Timedelta(hours=37)  # observation date 00:00 -> next day 13:00 UTC


def _get(url: str, tries: int = 8, pause: float = 5.0) -> str:
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and not r.text.startswith("Please limit"):
                return r.text
        except requests.RequestException:
            pass
        time.sleep(pause * (k + 1))
    raise RuntimeError(f"failed {url}")


def fetch_fred() -> pd.DataFrame:
    frames = []
    for sid, name in FRED.items():
        txt = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        s = pd.read_csv(io.StringIO(txt), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].rename(name)
        frames.append(s)
    df = pd.concat(frames, axis=1).sort_index()
    df = df[df.index >= "2010-01-01"].ffill()
    df.to_parquet(MACRO / "fred.parquet")
    return df


def fetch_fomc(years=range(2011, 2028)) -> pd.Series:
    days: list[dt.date] = []
    cal = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    for y in years:
        if y >= 2021:
            i = cal.find(f"{y} FOMC Meetings")
            if i < 0:
                continue
            j = cal.find("FOMC Meetings", i + 20)
            seg = cal[i: j if j > 0 else len(cal)]
            months = re.findall(r'fomc-meeting__month[^>]*>(?:<strong>)?([^<]*)<', seg)
            dates = re.findall(r'fomc-meeting__date[^>]*>([^<]*)<', seg)
            pairs = list(zip(months, dates))
        else:
            page = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm")
            heads = re.findall(r'<h5[^>]*>\s*([A-Za-z/]+)\s+([0-9\-]+)[^<]*Meeting', page)
            pairs = heads
            time.sleep(1)
        for mon, d in pairs:
            if "notation" in d.lower() or "notation" in mon.lower():
                continue
            mon = mon.split("/")[-1].strip()[:3]
            last = re.findall(r"\d+", d)
            if not last or not mon:
                continue
            try:
                days.append(dt.datetime.strptime(f"{y} {mon} {last[-1]}", "%Y %b %d").date())
            except ValueError:
                continue
    s = pd.Series(sorted(set(days)), name="fomc")
    # statement at 14:00 New York
    t = pd.to_datetime(s).dt.tz_localize("America/New_York") + pd.Timedelta(hours=14)
    out = pd.Series(t.dt.tz_convert("UTC"), name="fomc")
    out.to_frame().to_parquet(MACRO / "fomc.parquet")
    return out


def nfp_dates(start=2011, end=2027) -> pd.Series:
    out = []
    for y in range(start, end + 1):
        for m in range(1, 13):
            d12 = dt.date(y, m, 12)
            sat = d12 + dt.timedelta(days=(5 - d12.weekday()) % 7)  # Saturday ending the week with the 12th
            out.append(sat + dt.timedelta(days=20))  # third Friday after that week
    t = pd.to_datetime(pd.Series(out)).dt.tz_localize("America/New_York") + pd.Timedelta(hours=8, minutes=30)
    return pd.Series(t.dt.tz_convert("UTC"), name="nfp")


def fetch_gdelt(query: str = '("gold price" OR "gold prices" OR "price of gold")', start: int = 2017) -> pd.DataFrame:
    rows = []
    cache = MACRO / "gdelt_chunks"
    cache.mkdir(exist_ok=True)
    today = dt.date.today()
    for y in range(start, today.year + 1):
        for half in (0, 1):
            a = dt.date(y, 1 + 6 * half, 1)
            b = dt.date(y + half, 7 if half == 0 else 1, 1)
            if a > today:
                continue
            for mode in ("timelinetone", "timelinevolraw"):
                url = ("https://api.gdeltproject.org/api/v2/doc/doc?query=" + requests.utils.quote(query) +
                       f"&mode={mode}&format=csv&startdatetime={a:%Y%m%d}000000&enddatetime={b:%Y%m%d}000000")
                cf = cache / f"{mode}_{a:%Y%m}.csv"
                if cf.exists() and b <= today:
                    txt = cf.read_text()
                else:
                    txt = _get(url, tries=12, pause=20.0)
                    cf.write_text(txt)
                    time.sleep(12)
                df = pd.read_csv(io.StringIO(txt.lstrip("﻿")))
                df["mode"] = mode
                rows.append(df)
    df = pd.concat(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    tone = df[(df["mode"] == "timelinetone")].groupby("Date")["Value"].mean().rename("news_tone")
    vol = df[(df["mode"] == "timelinevolraw") & (df["Series"].str.contains("Article Count", case=False))] \
        .groupby("Date")["Value"].sum().rename("news_count")
    out = pd.concat([tone, vol], axis=1).sort_index()
    out.to_parquet(MACRO / "gdelt.parquet")
    return out


# ---------------------------------------------------------------- features
def _daily_to_bars(daily: pd.DataFrame, close_time: pd.Series) -> pd.DataFrame:
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index).tz_localize("UTC") + LAG
    d = d.sort_index()
    ct = close_time.sort_values()
    j = pd.merge_asof(ct.rename("ct").reset_index(), d.reset_index().rename(columns={d.index.name or "index": "avail"}),
                      left_on="ct", right_on="avail")
    return j.set_index("time").drop(columns=["ct", "avail"]).reindex(close_time.index)


def macro_features(close_time: pd.Series) -> pd.DataFrame:
    parts = []
    fp = MACRO / "fred.parquet"
    if fp.exists():
        fred = pd.read_parquet(fp)
        fred.index.name = "date"
        f = pd.DataFrame(index=fred.index)
        for col in fred.columns:
            s = fred[col]
            f[f"m_{col}"] = s
            f[f"m_{col}_d5"] = s - s.shift(5)
            f[f"m_{col}_d20"] = s - s.shift(20)
            f[f"m_{col}_z250"] = (s - s.rolling(250).mean()) / (s.rolling(250).std() + 1e-9)
        f["m_curve_2s10s"] = fred["ust10y"] - fred["ust2y"]
        f = f.drop(columns=[c for c in f.columns if c in ("m_wti", "m_usd_broad", "m_fedfunds")])  # keep changes, not levels with drift
        parts.append(_daily_to_bars(f, close_time))
    gp = MACRO / "gdelt.parquet"
    if gp.exists():
        g = pd.read_parquet(gp)
        g.index.name = "date"
        f = pd.DataFrame(index=g.index)
        f["n_tone"] = g["news_tone"]
        f["n_tone_ma5"] = g["news_tone"].rolling(5).mean()
        f["n_tone_chg"] = g["news_tone"] - g["news_tone"].rolling(20).mean()
        f["n_count_rel"] = g["news_count"] / (g["news_count"].rolling(20).mean() + 1e-9)
        parts.append(_daily_to_bars(f, close_time))
    ev = pd.DataFrame(index=close_time.index)
    fo = MACRO / "fomc.parquet"
    events = {"nfp": nfp_dates()}
    if fo.exists():
        events["fomc"] = pd.read_parquet(fo)["fomc"]
    ct = close_time.values.astype("datetime64[ns]").astype(np.int64)
    for name, ts in events.items():
        e = np.sort(pd.to_datetime(ts).dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64))
        k = np.searchsorted(e, ct, side="right")
        nxt = np.where(k < len(e), e[np.minimum(k, len(e) - 1)], np.nan)
        prv = np.where(k > 0, e[np.maximum(k - 1, 0)], np.nan)
        ev[f"e_hours_to_{name}"] = (nxt - ct) / 3.6e12
        ev[f"e_hours_since_{name}"] = (ct - prv) / 3.6e12
    parts.append(ev)
    return pd.concat(parts, axis=1)


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["fred", "fomc", "gdelt"]
    if "fred" in what:
        print("fred", fetch_fred().shape, flush=True)
    if "fomc" in what:
        print("fomc", len(fetch_fomc()), flush=True)
    if "gdelt" in what:
        print("gdelt", fetch_gdelt().shape, flush=True)
