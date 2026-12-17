"""Download XAUUSD 1-minute BID candles from Dukascopy's public datafeed.

Each day is one LZMA file of 24-byte records:
(seconds from 00:00 UTC, open, close, low, high, volume) with prices * 1000.
Days are cached under data/raw/dukascopy/XAUUSD/YYYY/MM-DD.parquet.
"""
from __future__ import annotations

import argparse
import datetime as dt
import lzma
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m0:02d}/{d:02d}/{side}_candles_min_1.bi5"
POINT = {"XAUUSD": 1000.0}
from .paths import RAW as _RAW

RAW = _RAW / "dukascopy"


def _day_path(sym: str, day: dt.date) -> Path:
    return RAW / sym / f"{day.year:04d}" / f"{day.month:02d}-{day.day:02d}.parquet"


def fetch_day(sym: str, day: dt.date, side: str = "BID", session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests
    url = URL.format(sym=sym, y=day.year, m0=day.month - 1, d=day.day, side=side)
    for attempt in range(8):
        try:
            r = s.get(url, timeout=30)
            if r.status_code == 404:
                return pd.DataFrame()
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(min(60, 2 ** attempt))
    else:
        raise RuntimeError(f"failed {url}")
    if not r.content:
        return pd.DataFrame()
    raw = lzma.decompress(r.content)
    n = len(raw) // 24
    arr = np.array(struct.unpack(">" + "5if" * n, raw[: n * 24]), dtype=np.float64).reshape(n, 6)
    p = POINT[sym]
    base = pd.Timestamp(day, tz="UTC")
    df = pd.DataFrame(
        {
            "open": arr[:, 1] / p,
            "high": arr[:, 4] / p,
            "low": arr[:, 3] / p,
            "close": arr[:, 2] / p,
            "volume": arr[:, 5],
        },
        index=base + pd.to_timedelta(arr[:, 0], unit="s"),
    )
    df.index.name = "time"
    # Dukascopy pads closed hours with flat zero-volume candles
    return df[df["volume"] > 0]


def download(sym: str, start: dt.date, end: dt.date, workers: int = 4, pause: float = 0.3) -> None:
    days = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
    todo = [d for d in days if d.weekday() != 5 and not _day_path(sym, d).exists()]
    print(f"{sym}: {len(todo)} days to fetch ({start} -> {end})", flush=True)
    sess = requests.Session()

    failed: list[dt.date] = []

    def job(d: dt.date) -> int:
        try:
            df = fetch_day(sym, d, session=sess)
        except RuntimeError as e:  # leave uncached; a rerun retries it
            print(f"  skip {d}: {e}", flush=True)
            failed.append(d)
            return 0
        time.sleep(pause)  # be polite: Dukascopy blocks fast clients
        path = _day_path(sym, d)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)  # empty frames are cached too, so holidays are not refetched
        return len(df)

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(job, todo):
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
    print(f"done; {len(failed)} days failed (rerun to retry)", flush=True)


URL_H1 = "https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m0:02d}/{side}_candles_hour_1.bi5"


def _month_path(sym: str, y: int, m: int) -> Path:
    return RAW / f"{sym}_H1" / f"{y:04d}-{m:02d}.parquet"


def fetch_month_h1(sym: str, y: int, m: int, side: str = "BID", session: requests.Session | None = None) -> pd.DataFrame:
    """One request per month of hourly candles: ~50x fewer requests than M1,
    which keeps us under Dukascopy's rate limit."""
    s = session or requests
    url = URL_H1.format(sym=sym, y=y, m0=m - 1, side=side)
    for attempt in range(10):
        try:
            r = s.get(url, timeout=60)
            if r.status_code == 404:
                return pd.DataFrame()
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(min(300, 15 * 2 ** attempt))
    else:
        raise RuntimeError(f"failed {url}")
    if not r.content:
        return pd.DataFrame()
    raw = lzma.decompress(r.content)
    n = len(raw) // 24
    arr = np.array(struct.unpack(">" + "5if" * n, raw[: n * 24]), dtype=np.float64).reshape(n, 6)
    p = POINT[sym]
    base = pd.Timestamp(year=y, month=m, day=1, tz="UTC")
    df = pd.DataFrame({"open": arr[:, 1] / p, "high": arr[:, 4] / p, "low": arr[:, 3] / p,
                       "close": arr[:, 2] / p, "volume": arr[:, 5]},
                      index=base + pd.to_timedelta(arr[:, 0], unit="s"))
    df.index.name = "time"
    return df[df["volume"] > 0]


def download_h1(sym: str, start: dt.date, end: dt.date) -> int:
    """Returns the number of months still missing (0 = complete)."""
    months = pd.period_range(start, end, freq="M")
    today = pd.Timestamp(end).to_period("M")
    missing = 0
    sess = requests.Session()
    for per in months:
        path = _month_path(sym, per.year, per.month)
        if path.exists() and per != today:
            continue
        try:
            df = fetch_month_h1(sym, per.year, per.month, session=sess)
        except RuntimeError as e:
            print(f"  skip {per}: {e}", flush=True)
            missing += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        print(f"  {per}: {len(df)} bars", flush=True)
        time.sleep(2)
    return missing


def load_h1(sym: str = "XAUUSD") -> pd.DataFrame:
    files = sorted((RAW / f"{sym}_H1").glob("*.parquet"))
    df = pd.concat([f for f in (pd.read_parquet(p) for p in files) if len(f)]).sort_index()
    df = df[~df.index.duplicated()]
    df["minutes"] = 60
    return df


def load_m1(sym: str = "XAUUSD") -> pd.DataFrame:
    files = sorted((RAW / sym).rglob("*.parquet"))
    frames = [f for f in (pd.read_parquet(p) for p in files) if len(f)]
    return pd.concat(frames).sort_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=str(dt.date.today() - dt.timedelta(days=1)))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tf", choices=["M1", "H1"], default="H1")
    ap.add_argument("--pause", type=float, default=0.3)
    a = ap.parse_args()
    if a.tf == "H1":
        left = download_h1(a.symbol, dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
        print(f"done; {left} months failed (rerun to retry)", flush=True)
    else:
        download(a.symbol, dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end), a.workers, a.pause)
