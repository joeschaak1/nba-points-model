"""Download official NBA injury-report PDFs (ak-static.cms.nba.com) for every regular-season game date.

Two snapshots per date: the ~1:30 PM ET and ~5:30 PM ET reports. Both exist in every season since
late December 2018; later seasons have hourly (2021-22 onward) or half-hourly (2025-26) reports.
The file label is the hour (e.g. 05PM); the report header shows the actual time (e.g. 05:30 PM).

    python injury_reports_collect.py            # resumable; skips files already on disk

Writes data/v2/injury_pdf/<date>_<slot>.pdf and data/v2/injury_pdf/_missing.csv (dates/slots with no file).
"""
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path("data/v2/injury_pdf")
BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{f}.pdf"
SLOTS = {"01PM": ["01PM", "01_30PM", "01_00PM"], "05PM": ["05PM", "05_30PM", "05_00PM"]}
FIRST = pd.Timestamp("2018-12-15")
PAUSE = 0.6


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet("data/player_games_all.parquet", columns=["game_date", "season_type"])
    dates = sorted(pd.to_datetime(g.loc[g["season_type"] == 2, "game_date"]).dt.normalize().unique())
    dates = [d for d in dates if d >= FIRST]
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    missing, n_new = [], 0
    for i, d in enumerate(dates):
        ds = pd.Timestamp(d).strftime("%Y-%m-%d")
        for slot, names in SLOTS.items():
            path = OUT / f"{ds}_{slot}.pdf"
            if path.exists():
                continue
            got = False
            for f in names:
                for attempt in range(3):
                    try:
                        r = s.get(BASE.format(d=ds, f=f), timeout=30)
                        break
                    except requests.RequestException:
                        time.sleep(5)
                else:
                    continue
                time.sleep(PAUSE)
                if r.status_code == 200 and r.content[:5] == b"%PDF-":
                    path.write_bytes(r.content)
                    got, n_new = True, n_new + 1
                    break
            if not got:
                missing.append((ds, slot))
        if i % 50 == 0:
            print(f"{i}/{len(dates)} {ds}: {n_new} new files, {len(missing)} missing", flush=True)
    pd.DataFrame(missing, columns=["date", "slot"]).to_csv(OUT / "_missing.csv", index=False)
    print(f"done: {len(dates)} dates, {n_new} new files, {len(missing)} date-slots missing")


if __name__ == "__main__":
    main()
