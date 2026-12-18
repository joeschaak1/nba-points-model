"""Collect Kalshi NBA player-points markets (series KXNBAPTS) and their hourly price history.

Public market-data endpoints, no API key. Markets settled before Kalshi's historical cutoff live
under /historical/...; newer ones under the live endpoints. Resumable: one candle file per event.

    python kalshi_collect.py                 # markets list + candles for every settled market
    python kalshi_collect.py --markets-only

Writes
  data/v2/kalshi/markets.parquet          one row per strike: ticker, event, player, strike, result, times, volume
  data/v2/kalshi/candles/<event>.parquet  hourly yes_bid/yes_ask/trade-price OHLC, volume, open interest

Contract: "<player>: k+" pays $1 if points >= k (floor_strike = k - 0.5, strike_type 'greater').
If the player never takes the court the market settles at a fair price (result 'scalar'), so DNPs are
not losses; drop those rows when scoring.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

B = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXNBAPTS"
OUT = Path("data/v2/kalshi")
KEEP = ["ticker", "event_ticker", "title", "yes_sub_title", "floor_strike", "strike_type", "result",
        "settlement_value_dollars", "open_time", "close_time", "occurrence_datetime", "volume_fp",
        "open_interest_fp", "last_price_dollars", "status"]

s = requests.Session()


def get(path, params=None):
    for attempt in range(6):
        try:
            r = s.get(B + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            time.sleep(0.25)
            return r.json()
        except requests.RequestException as e:
            print(f"retry {path}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {path} {params}")


def pages(path, key, params):
    out, cur = [], None
    while True:
        p = dict(params, limit=1000)
        if cur:
            p["cursor"] = cur
        r = get(path, p)
        out += r.get(key, [])
        cur = r.get("cursor")
        if not cur or not r.get(key):
            return out


def markets():
    hist = pages("/historical/markets", "markets", {"series_ticker": SERIES})
    live = pages("/markets", "markets", {"series_ticker": SERIES, "status": "settled"})
    rows = [dict({k: m.get(k) for k in KEEP}, source="historical") for m in hist]
    rows += [dict({k: m.get(k) for k in KEEP}, source="live") for m in live]
    df = pd.DataFrame(rows).drop_duplicates("ticker", keep="first")
    df["player"] = df["yes_sub_title"].str.rsplit(":", n=1).str[0].str.strip()
    df["strike"] = df["floor_strike"].astype(float) + 0.5          # "k+" means points >= k
    for c in ["volume_fp", "open_interest_fp", "settlement_value_dollars", "last_price_dollars"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["open_time", "close_time", "occurrence_datetime"]:
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "markets.parquet", index=False)
    print(f"{len(df):,} markets ({(df.source == 'historical').sum():,} historical), "
          f"{df.event_ticker.nunique():,} events, {df.close_time.min()} to {df.close_time.max()}", flush=True)
    return df


def candles(df):
    cd = OUT / "candles"
    cd.mkdir(parents=True, exist_ok=True)
    evs = sorted(df.event_ticker.unique())
    for i, ev in enumerate(evs):
        path = cd / f"{ev}.parquet"
        if path.exists():
            continue
        rows = []

        def add(ticker, cs):
            for c in cs:
                # live endpoint (2026-27 on) reports dollar strings: close_dollars, volume_fp, open_interest_fp
                row = {"ticker": ticker, "ts": c["end_period_ts"], "volume": c.get("volume", c.get("volume_fp")),
                       "open_interest": c.get("open_interest", c.get("open_interest_fp"))}
                for side in ["yes_bid", "yes_ask", "price"]:
                    s = c.get(side) or {}
                    for f in ["open", "high", "low", "close"]:
                        row[f"{side}_{f}"] = s.get(f, s.get(f"{f}_dollars"))
                rows.append(row)

        e = df[df.event_ticker == ev]
        hist, live = e[e.source == "historical"], e[e.source == "live"]
        for m in hist.itertuples():                     # historical: one request per strike
            st, en = int(m.open_time.timestamp()), int(m.close_time.timestamp()) + 3600
            add(m.ticker, get(f"/historical/markets/{m.ticker}/candlesticks",
                              {"start_ts": st, "end_ts": en, "period_interval": 60}).get("candlesticks", []))
        for j in range(0, len(live), 100):              # live: batch endpoint, up to 100 strikes
            ch = live.iloc[j:j + 100]
            st, en = int(ch.open_time.min().timestamp()), int(ch.close_time.max().timestamp()) + 3600
            r = get("/markets/candlesticks", {"market_tickers": ",".join(ch.ticker), "start_ts": st,
                                              "end_ts": en, "period_interval": 60})
            got = {x.get("market_ticker") or x.get("ticker"): x.get("candlesticks", []) for x in r.get("markets", [])}
            assert set(got) <= set(ch.ticker), list(got)[:3]
            for t, cs in got.items():
                add(t, cs)
        out = pd.DataFrame(rows)
        if len(out):
            for c in out.columns.drop(["ticker", "ts"]):
                out[c] = pd.to_numeric(out[c], errors="coerce")
        out.to_parquet(path, index=False)
        if i % 100 == 0:
            print(f"candles {i}/{len(evs)} {ev}: {len(out)} rows", flush=True)
    print("candles done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets-only", action="store_true")
    a = ap.parse_args()
    df = markets()
    if not a.markets_only:
        candles(df)
