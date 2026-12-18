"""
Build an NBA player-game dataset from SportsDataverse (ESPN-sourced) box scores.

Run:  python pull_nba_player_games_v2.py

Outputs (in ./data):
  raw/player_box_<season>.parquet   cached per-season pulls (re-runs skip these)
  player_games_all.parquet          every played player-game + prior-minutes features
  player_games_min15.parquet        rows where PRE-GAME expected minutes >= 15

Note: SportsDataverse "season" is the year the season ENDS (2024 = 2023-24).
"""

import time
from pathlib import Path

import pandas as pd
from sportsdataverse.nba import load_nba_player_boxscore

# ---- config -----------------------------------------------------------
SEASONS = list(range(2016, 2027))   # 2016 = 2015-16 ... 2026 = 2025-26 (in progress)
REGULAR_SEASON_ONLY = True          # ESPN season_type: 2 = regular season (check printout)
MIN_THRESHOLD = 15.0                # minutes per game
EWM_HALFLIFE = 10                   # games
SLEEP_SECONDS = 1.0
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"

KEEP_COLS = [
    "game_id", "season", "season_type", "game_date", "game_date_time",
    "athlete_id", "athlete_display_name", "athlete_position_abbreviation",
    "team_id", "team_abbreviation", "opponent_team_id", "opponent_team_abbreviation",
    "home_away", "team_winner", "team_score", "opponent_team_score",
    "minutes", "points", "field_goals_made", "field_goals_attempted",
    "three_point_field_goals_made", "three_point_field_goals_attempted",
    "free_throws_made", "free_throws_attempted", "offensive_rebounds",
    "defensive_rebounds", "rebounds", "assists", "steals", "blocks",
    "turnovers", "fouls", "plus_minus", "starter", "did_not_play", "reason", "active",
]
# -----------------------------------------------------------------------


def fetch_season(season: int) -> pd.DataFrame:
    cache = RAW_DIR / f"player_box_{season}.parquet"
    if cache.exists() and season != SEASONS[-1]:   # always refresh the in-progress season
        return pd.read_parquet(cache)

    df = load_nba_player_boxscore(seasons=[season], return_as_pandas=True)
    cols = [c for c in KEEP_COLS if c in df.columns]
    df = df[cols].copy()
    df.to_parquet(cache, index=False)
    time.sleep(SLEEP_SECONDS)
    return df


def build_dataset() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in SEASONS:
        print(f"Fetching {season} ...")
        frames.append(fetch_season(season))
    df = pd.concat(frames, ignore_index=True)

    print("\nseason_type counts (verify which value is the regular season):")
    print(df["season_type"].value_counts(dropna=False))

    if REGULAR_SEASON_ONLY:
        df = df[df["season_type"] == 2]

    # Types
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    df["points"] = pd.to_numeric(df["points"], errors="coerce")
    df["game_date_time"] = pd.to_datetime(df["game_date_time"], utc=True, errors="coerce")
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")

    # Keep only games where the player actually played.
    dnp = df["did_not_play"].fillna(False).astype(bool)
    df = df[~dnp & (df["minutes"].fillna(0) > 0) & df["points"].notna()].copy()

    # Guard against duplicate rows.
    df = df.drop_duplicates(subset=["game_id", "athlete_id"])

    df["is_home"] = (df["home_away"] == "home").astype(int)

    df = df.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = df.groupby("athlete_id")

    # Trailing minutes from PRIOR games only (shift(1) excludes the current game).
    df["min_ewm_prior"] = g["minutes"].transform(
        lambda s: s.shift(1).ewm(halflife=EWM_HALFLIFE, min_periods=3).mean()
    )
    df["min_avg_prior"] = g["minutes"].transform(
        lambda s: s.shift(1).expanding(min_periods=3).mean()
    )
    df["games_prior"] = g.cumcount()
    return df


def main():
    df = build_dataset()
    DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(DATA_DIR / "player_games_all.parquet", index=False)

    keep = df["min_ewm_prior"] >= MIN_THRESHOLD
    filtered = df[keep].copy()
    filtered.to_parquet(DATA_DIR / "player_games_min15.parquet", index=False)

    print(f"\nAll player-games:        {len(df):,}")
    print(f"After >= {MIN_THRESHOLD:.0f} min filter:   {len(filtered):,}")
    print(f"Distinct players kept:   {filtered['athlete_id'].nunique():,}")
    print(f"Date range:              {df['game_date'].min().date()} -> {df['game_date'].max().date()}")
    print("\nSanity check, mean points by prior-minutes bucket:")
    print(filtered.groupby(pd.cut(filtered["min_ewm_prior"], [15, 20, 25, 30, 35, 50]),
                           observed=True)["points"].agg(["count", "mean"]))


if __name__ == "__main__":
    main()