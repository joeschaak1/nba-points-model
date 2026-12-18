"""
Collect historical OPENING NBA player-points lines from balldontlie.io.

Setup:
    export BALLDONTLIE_API_KEY="your-key"          # never hard-code the key in the file
    pip install requests pandas

Run (keeps the Mac awake; safe to Ctrl-C and re-run, it resumes where it stopped):
    caffeinate -i python balldontlie_collect.py --seasons 2025

Quick smoke test first (3 games, ~1 minute) to confirm the response format:
    python balldontlie_collect.py --seasons 2025 --limit 3

Rate limit: the free trial allows 5 requests/minute, so this script spaces requests 12.5 s apart
and backs off on HTTP 429. Request budget:
    games list ......... about 13 requests per season (100 games per page)
    opening props ...... 1 request per game (all players, one prop type) ~ 1,230 per season
    player names ....... about 6 requests per season
So one full season is roughly 4.3 hours. The script prints an estimate before it starts.

Endpoints used (from the balldontlie NBA docs; check them if anything 404s):
    GET /nba/v1/games                         (seasons[], per_page, cursor)
    GET /nba/v2/odds/player_props/opening     (game_id, prop_type, [player_id, vendors[]])
    GET /nba/v1/players                       (player_ids[], per_page)

Outputs in data/bdl/:
    games.csv                  game list (id, date, teams, status)
    opening_<prop>.jsonl       raw responses, one line per game (the resume checkpoint)
    opening_<prop>.csv         flattened lines, one row per vendor per player per line
    players.csv                player id -> name, for joining to your box-score data

IMPORTANT: these are OPENING lines, not closing lines. See the notes printed at the end.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.balldontlie.io"
OUT = Path("data/bdl")
MIN_INTERVAL = 12.5          # seconds between requests (5/min = 12 s, plus a margin)
EMPTY_ABORT = 5              # stop if the first N fetched games all return zero rows


# ------------------------------------------------------------------- client
class Client:
    def __init__(self, key: str):
        self.session = requests.Session()
        self.session.headers["Authorization"] = key
        self.last = 0.0
        self.n_requests = 0

    def get(self, path: str, params: dict | None = None, retries: int = 6):
        for attempt in range(1, retries + 1):
            wait = MIN_INTERVAL - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.n_requests += 1
            try:
                r = self.session.get(BASE + path, params=params, timeout=60)
            except requests.RequestException as e:
                print(f"  network error ({e}); retry {attempt}/{retries}")
                time.sleep(5 * attempt)
                continue

            if r.status_code == 200:
                return r.json()
            if r.status_code == 401:
                sys.exit("HTTP 401: the key is missing/invalid, or this endpoint isn't in your tier "
                         "(odds endpoints need the all-access / GOAT tier).")
            if r.status_code == 429:
                pause = float(r.headers.get("Retry-After", 60)) + 1
                print(f"  rate limited (429); sleeping {pause:.0f}s")
                time.sleep(pause)
                continue
            if r.status_code >= 500:
                print(f"  server error {r.status_code}; retry {attempt}/{retries}")
                time.sleep(10 * attempt)
                continue
            raise RuntimeError(f"HTTP {r.status_code} for {path} {params}: {r.text[:300]}")
        raise RuntimeError(f"Gave up on {path} {params}")


# -------------------------------------------------------------------- games
def fetch_games(client: Client, seasons: list[int], refresh: bool) -> pd.DataFrame:
    path = OUT / "games.csv"
    if path.exists() and not refresh:
        cached = pd.read_csv(path)
        if set(seasons) <= set(cached["season"].dropna().astype(int)):
            return cached

    rows = []
    for season in seasons:
        cursor = None
        while True:
            params = {"seasons[]": [season], "per_page": 100}
            if cursor:
                params["cursor"] = cursor
            js = client.get("/nba/v1/games", params)
            for g in js.get("data", []):
                rows.append({
                    "game_id": g["id"],
                    "date": str(g.get("date", ""))[:10],
                    "season": g.get("season"),
                    "status": g.get("status"),
                    "postseason": bool(g.get("postseason", False)),
                    "home_abbr": (g.get("home_team") or {}).get("abbreviation"),
                    "visitor_abbr": (g.get("visitor_team") or {}).get("abbreviation"),
                    "home_score": g.get("home_team_score"),
                    "visitor_score": g.get("visitor_team_score"),
                })
            cursor = (js.get("meta") or {}).get("next_cursor")
            print(f"  games: season {season}, {len(rows)} so far")
            if not cursor:
                break
    df = pd.DataFrame(rows).drop_duplicates("game_id")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ------------------------------------------------------------ opening props
def fetch_opening(client: Client, game_id: int, prop_type: str) -> list[dict]:
    out, cursor = [], None
    while True:
        params = {"game_id": game_id, "prop_type": prop_type}
        if cursor:
            params["cursor"] = cursor
        js = client.get("/nba/v2/odds/player_props/opening", params)
        out.extend(js.get("data", []))
        cursor = (js.get("meta") or {}).get("next_cursor")
        if not cursor:
            return out


def done_game_ids(progress: Path) -> set[int]:
    if not progress.exists():
        return set()
    ids = set()
    with open(progress) as f:
        for line in f:
            try:
                ids.add(json.loads(line)["game_id"])
            except (json.JSONDecodeError, KeyError):
                pass                      # a half-written last line after Ctrl-C
    return ids


def flatten(progress: Path, csv_path: Path) -> pd.DataFrame:
    rows = []
    with open(progress) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for p in rec["data"]:
                m = p.get("market") or {}
                rows.append({
                    "game_id": p.get("game_id", rec["game_id"]),
                    "player_id": p.get("player_id"),
                    "vendor": p.get("vendor"),
                    "prop_type": p.get("prop_type"),
                    "line_value": pd.to_numeric(p.get("line_value"), errors="coerce"),
                    "market_type": m.get("type"),
                    "over_odds": m.get("over_odds"),
                    "under_odds": m.get("under_odds"),
                    "milestone_odds": m.get("odds"),
                    "updated_at": p.get("updated_at"),
                })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


# ------------------------------------------------------------------ players
def fetch_players(client: Client, ids: list[int]) -> pd.DataFrame:
    path = OUT / "players.csv"
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["player_id"])
    need = sorted(set(ids) - set(have["player_id"].astype(int)))
    rows = []
    for i in range(0, len(need), 100):
        chunk = need[i:i + 100]
        js = client.get("/nba/v1/players", {"player_ids[]": chunk, "per_page": 100})
        for p in js.get("data", []):
            rows.append({"player_id": p["id"], "first_name": p.get("first_name"),
                         "last_name": p.get("last_name"), "position": p.get("position"),
                         "team_abbr": (p.get("team") or {}).get("abbreviation")})
        print(f"  players: {min(i + 100, len(need))}/{len(need)}")
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("player_id")
    out.to_csv(path, index=False)
    return out


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2025],
                    help="balldontlie season = start year (2025 = 2025-26)")
    ap.add_argument("--prop-type", default="points")
    ap.add_argument("--limit", type=int, default=None, help="max games to fetch this run")
    ap.add_argument("--newest-first", action="store_true")
    ap.add_argument("--refresh-games", action="store_true",
                    help="re-download the game list (use when a season is still in progress)")
    ap.add_argument("--skip-players", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("BALLDONTLIE_API_KEY")
    if not key:
        sys.exit("Set BALLDONTLIE_API_KEY first:  export BALLDONTLIE_API_KEY='your-key'")

    OUT.mkdir(parents=True, exist_ok=True)
    client = Client(key)

    games = fetch_games(client, args.seasons, args.refresh_games)
    games = games[games["season"].isin(args.seasons)]
    finished = games[games["status"].astype(str).str.lower().str.startswith("final")
                     & ~games["postseason"].astype(bool)]
    finished = finished.sort_values(["date", "game_id"], ascending=not args.newest_first)

    progress = OUT / f"opening_{args.prop_type}.jsonl"
    done = done_game_ids(progress)
    todo = [int(g) for g in finished["game_id"] if int(g) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Finished regular-season games: {len(finished):,}; already fetched: {len(done):,}; "
          f"to fetch now: {len(todo):,}")
    print(f"Estimated time: {len(todo) * MIN_INTERVAL / 60:.0f} minutes at 5 requests/minute.")

    n_empty_start, n_fetched = 0, 0
    try:
        with open(progress, "a") as f:
            for i, gid in enumerate(todo, 1):
                data = fetch_opening(client, gid, args.prop_type)
                f.write(json.dumps({"game_id": gid, "n": len(data),
                                    "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                    "data": data}) + "\n")
                f.flush()
                n_fetched += 1
                if n_fetched <= 2 and data:
                    print("  sample row:", json.dumps(data[0])[:400])
                if n_fetched <= EMPTY_ABORT:
                    n_empty_start += (len(data) == 0)
                    if n_fetched == EMPTY_ABORT and n_empty_start == EMPTY_ABORT:
                        print("First games all returned 0 rows. Stopping to protect your trial: "
                              "check that these games are within the covered seasons and that "
                              "the endpoint/params match the current docs.")
                        break
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} games ({client.n_requests} requests this run)")
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved. Re-run the same command to resume.")

    if not progress.exists():
        return
    df = flatten(progress, OUT / f"opening_{args.prop_type}.csv")
    print(f"\nFlattened {len(df):,} rows from {df['game_id'].nunique():,} games "
          f"-> {OUT / f'opening_{args.prop_type}.csv'}")
    if df.empty:
        return
    print("Rows by vendor:\n", df["vendor"].value_counts().to_string())
    print("Rows by market type:\n", df["market_type"].value_counts(dropna=False).to_string())

    if not args.skip_players:
        fetch_players(client, df["player_id"].dropna().astype(int).unique().tolist())

    print("\nNotes: these are OPENING lines. They are less sharp than closing lines, and the opening "
          "snapshot time varies by book and game, so beating them is a weaker test than beating "
          "the close. Keep only market_type == 'over_under' rows for over/under evaluation.")


if __name__ == "__main__":
    main()