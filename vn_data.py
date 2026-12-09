"""
VN market OHLCV data from the public VNDirect chart API.

Replaces the `vnstock` package, which was pulled from PyPI (its older
generations stopped working on 2026-11-10). No API key needed.

Prices are in thousand VND for stocks (same unit vnstock returned) and in
index points for VNINDEX / VN30 / HNXINDEX.
"""

import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

API_URL = "https://dchart-api.vndirect.com.vn/dchart/history"
VN_TZ = timezone(timedelta(hours=7))
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"

# interval names used by the old vnstock calls -> VNDirect resolution
_RESOLUTION = {"1D": "D", "D": "D", "1H": "60", "60": "60", "1W": "W", "W": "W"}
# VNDirect has no weekly endpoint: weekly candles are built from daily ones.


def _to_epoch(day: str, end_of_day: bool = False) -> int:
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=VN_TZ)
    if end_of_day:
        d += timedelta(days=1)
    return int(d.timestamp())


def fetch_history(symbol: str, start: str, end: str, interval: str = "1D",
                  retries: int = 3) -> pd.DataFrame:
    """Return a DataFrame with columns time, open, high, low, close, volume.

    `start` / `end` are 'YYYY-MM-DD' (inclusive). `time` is Vietnam local time
    without tz info (a date at midnight for daily/weekly candles).
    Raises RuntimeError when no data can be fetched.
    """
    resolution = _RESOLUTION.get(interval.upper())
    if resolution is None:
        raise ValueError(f"Unsupported interval: {interval}")
    if resolution == "W":
        daily = fetch_history(symbol, start, end, "1D", retries)
        weekly = (daily.set_index("time")
                  .resample("W-FRI")
                  .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                  .dropna(subset=["close"]))
        return weekly.reset_index()

    params = {
        "resolution": resolution,
        "symbol": symbol.upper(),
        "from": _to_epoch(start),
        "to": _to_epoch(end, end_of_day=True),
    }
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(API_URL, params=params, headers={"User-Agent": UA}, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            if data.get("s") != "ok" or not data.get("t"):
                raise RuntimeError(f"no data (status={data.get('s')})")
            df = pd.DataFrame({
                "time": pd.to_datetime(data["t"], unit="s", utc=True).tz_convert("Asia/Ho_Chi_Minh").tz_localize(None),
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            })
            if resolution in ("D", "W"):
                df["time"] = df["time"].dt.normalize()
            return df.sort_values("time").reset_index(drop=True)
        except Exception as e:  # network error, HTTP error, bad payload
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"VNDirect fetch failed for {symbol}: {last_err}")
