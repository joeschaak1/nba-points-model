"""Download EVERY official NBA injury report between 11 AM and 9 PM ET for each regular-season game date
(complements injury_reports_collect.py, which fetched only the ~1:30 PM and ~5:30 PM snapshots), so features can
use the latest report before the decision hour as a live system would.

Report names by era (file label = hour; the header shows the actual time):
  seasons 2019-2021 (label): 01PM, 05PM, 08PM only
  seasons 2022-2025: hourly, e.g. 11AM, 12PM, 01PM ... 09PM
  season 2026 on:    half-hourly, e.g. 11_00AM, 11_30AM ... 09_00PM

    python injury_reports_collect_all.py      # resumable; skips names already tried (see _tried_all.csv)

Writes data/v2/injury_pdf/<date>_<exact name>.pdf (files from the first collector keep their <date>_<slot>.pdf
names; injury_reports_parse.py de-duplicates reports by their header time).
"""
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path("data/v2/injury_pdf")
BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{f}.pdf"
FIRST = pd.Timestamp("2018-12-15")
PAUSE = 0.4
HOURS = [(11, "AM"), (12, "PM")] + [(h, "PM") for h in range(1, 10)]


def names(season):
    if season <= 2021:
        return ["08PM"]
    if season <= 2025:
        return [f"{h:02d}{ap}" for h, ap in HOURS]
    return [f"{h:02d}_{m}{ap}" for h, ap in HOURS for m in ("00", "30") if not (h == 9 and m == "30")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet("data/player_games_all.parquet", columns=["game_date", "season", "season_type"])
    g = g[g["season_type"] == 2]
    g["game_date"] = pd.to_datetime(g["game_date"]).dt.normalize()
    dates = g.drop_duplicates("game_date").sort_values("game_date")
    dates = dates[dates["game_date"] >= FIRST]
    tried_path = OUT / "_tried_all.csv"
    tried = set(pd.read_csv(tried_path)["key"]) if tried_path.exists() else set()
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    new_tried, n_new = [], 0
    for i, (d, season) in enumerate(zip(dates["game_date"], dates["season"])):
        ds = d.strftime("%Y-%m-%d")
        for f in names(int(season)):
            key = f"{ds}_{f}"
            # the first collector saved 01PM/05PM-style slots; their exact-name twins need no second download
            if key in tried or (OUT / f"{key}.pdf").exists():
                continue
            if f in ("01PM", "05PM") and (OUT / f"{ds}_{f}.pdf").exists():
                continue
            r = None
            for attempt in range(3):
                try:
                    r = s.get(BASE.format(d=ds, f=f), timeout=30)
                    break
                except requests.RequestException:
                    time.sleep(5)
            time.sleep(PAUSE)
            if r is None:
                continue                                  # network failure: retry on the next run
            if r.status_code == 200 and r.content[:5] == b"%PDF-":
                (OUT / f"{key}.pdf").write_bytes(r.content)
                n_new += 1
            new_tried.append(key)
        if i % 25 == 0:
            pd.DataFrame({"key": sorted(tried | set(new_tried))}).to_csv(tried_path, index=False)
            print(f"{i}/{len(dates)} {ds}: {n_new} new files", flush=True)
    pd.DataFrame({"key": sorted(tried | set(new_tried))}).to_csv(tried_path, index=False)
    print(f"done: {len(dates)} dates, {n_new} new files")


if __name__ == "__main__":
    main()
