"""
Turn the raw balldontlie opening-lines CSV into evaluation-ready Parquet tables.

Run (after balldontlie_collect.py):  python build_lines_table.py

Reads (data/bdl/):   opening_points.csv, games.csv, players.csv
Writes (data/bdl/):
    lines_points_by_vendor.parquet   one row per (game, player, sportsbook): that book's main line
    lines_points.parquet             one row per (game, player): consensus line across books

Only over/under POINTS markets are kept (milestone markets are dropped).

Probabilities
  p_*_raw : implied probability straight from the American odds (over + under sums to > 1: the vig)
  p_*_fair: vig removed by proportional scaling, p_over_fair = p_over_raw / (p_over_raw + p_under_raw)
Use the FAIR probabilities to ask "does my model disagree with the market?", and the actual
odds (over_odds / under_odds) to compute what a bet would have paid.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BDL = Path("data/bdl")
MAX_OVERROUND = 1.25          # drop obviously bad quotes (a normal two-way market is ~1.03-1.10)
MIN_OVERROUND = 1.00
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def american_to_prob(odds) -> np.ndarray:
    o = pd.to_numeric(pd.Series(odds), errors="coerce").to_numpy("float64")
    o = np.where(np.abs(o) >= 100, o, np.nan)               # valid American odds only
    pos, neg = np.where(o > 0, o, np.nan), np.where(o < 0, -o, np.nan)
    return np.where(o > 0, 100.0 / (pos + 100.0), neg / (neg + 100.0))


def normalize_name(first, last) -> str:
    """Lowercase, accent-free, no punctuation or Jr./III suffix: a join key for matching sources."""
    s = f"{first or ''} {last or ''}"
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]", "", s.lower().replace("-", " "))
    return " ".join(t for t in s.split() if t not in SUFFIXES)


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(BDL / "opening_points.csv")
    n0 = len(df)
    df = df[(df["market_type"] == "over_under") & (df["prop_type"] == "points")].copy()
    print(f"Raw rows: {n0:,}; over/under points rows: {len(df):,}")

    df["p_over_raw"] = american_to_prob(df["over_odds"])
    df["p_under_raw"] = american_to_prob(df["under_odds"])
    df["overround"] = df["p_over_raw"] + df["p_under_raw"]
    n1 = len(df)
    df = df.dropna(subset=["line_value", "p_over_raw", "p_under_raw"])
    n2 = len(df)
    df = df[df["overround"].between(MIN_OVERROUND, MAX_OVERROUND)].copy()
    print(f"Dropped for missing/invalid odds: {n1 - n2:,}; for implausible overround: {n2 - len(df):,}")
    df["p_over_fair"] = df["p_over_raw"] / df["overround"]
    df["p_under_fair"] = df["p_under_raw"] / df["overround"]
    df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True, errors="coerce")

    # A book can list several lines for one player; keep its "main" line = closest to a 50/50 price.
    df["_dist"] = (df["p_over_fair"] - 0.5).abs()
    df = df.sort_values(["game_id", "player_id", "vendor", "_dist", "line_value"])
    before = len(df)
    df = df.drop_duplicates(["game_id", "player_id", "vendor"], keep="first").drop(columns="_dist")
    print(f"Alternate lines dropped (kept each book's main line): {before - len(df):,}")
    return df.rename(columns={"line_value": "line"})


def attach_names(df: pd.DataFrame) -> pd.DataFrame:
    games = pd.read_csv(BDL / "games.csv")[["game_id", "date", "season", "home_abbr", "visitor_abbr"]]
    players = pd.read_csv(BDL / "players.csv")[["player_id", "first_name", "last_name"]]
    players["player_name"] = (players["first_name"].fillna("") + " " + players["last_name"].fillna("")).str.strip()
    players["name_norm"] = [normalize_name(f, l) for f, l in zip(players["first_name"], players["last_name"])]
    df = (df.merge(games, on="game_id", how="left")
            .merge(players[["player_id", "player_name", "name_norm"]], on="player_id", how="left"))
    df["game_date"] = pd.to_datetime(df["date"]).dt.date
    missing = df["player_name"].isna().mean()
    print(f"Rows with no player name (run balldontlie_collect.py without --skip-players): {missing:.1%}")
    return df.drop(columns="date")


def consensus(by_vendor: pd.DataFrame) -> pd.DataFrame:
    """Per (game, player): the most common line across books, with probabilities averaged at that line."""
    rows = []
    for (gid, pid), g in by_vendor.groupby(["game_id", "player_id"], sort=False):
        lines = g["line"].to_numpy("float64")
        vals, counts = np.unique(lines, return_counts=True)
        cands = vals[counts == counts.max()]
        line = cands[np.argmin(np.abs(cands - np.median(lines)))]   # tie -> closest to the median
        at = g[g["line"] == line]
        rows.append({
            "game_id": gid, "player_id": pid, "line": line,
            "n_books": g["vendor"].nunique(), "n_books_at_line": at["vendor"].nunique(),
            "line_min": lines.min(), "line_max": lines.max(),
            "p_over_fair": at["p_over_fair"].mean(), "p_under_fair": at["p_under_fair"].mean(),
            "p_over_raw": at["p_over_raw"].mean(), "p_under_raw": at["p_under_raw"].mean(),
            "over_odds_best": at["over_odds"].max(), "under_odds_best": at["under_odds"].max(),
            "overround_mean": at["overround"].mean(),
            "books": ",".join(sorted(at["vendor"])),
            "first_update": at["updated_at"].min(),
        })
    out = pd.DataFrame(rows)
    meta = (by_vendor[["game_id", "player_id", "player_name", "name_norm", "game_date", "season",
                       "home_abbr", "visitor_abbr"]]
            .drop_duplicates(["game_id", "player_id"]))
    return out.merge(meta, on=["game_id", "player_id"], how="left")


def main():
    by_vendor = attach_names(load_clean())
    cols = ["game_id", "game_date", "season", "home_abbr", "visitor_abbr", "player_id", "player_name",
            "name_norm", "vendor", "line", "over_odds", "under_odds", "p_over_raw", "p_under_raw",
            "overround", "p_over_fair", "p_under_fair", "updated_at"]
    by_vendor = by_vendor[cols].sort_values(["game_date", "game_id", "player_name", "vendor"])
    by_vendor.to_parquet(BDL / "lines_points_by_vendor.parquet", index=False, compression="zstd")

    cons = consensus(by_vendor)
    lead = ["game_id", "game_date", "season", "home_abbr", "visitor_abbr", "player_id", "player_name",
            "name_norm", "line", "p_over_fair", "p_under_fair", "p_over_raw", "p_under_raw",
            "over_odds_best", "under_odds_best", "n_books", "n_books_at_line", "line_min", "line_max",
            "overround_mean", "books", "first_update"]
    cons = cons[lead].sort_values(["game_date", "game_id", "player_name"])
    cons.to_parquet(BDL / "lines_points.parquet", index=False, compression="zstd")

    print(f"\nBy-vendor rows: {len(by_vendor):,}  ->  lines_points_by_vendor.parquet")
    print(f"Player-games:   {len(cons):,}  ({cons['game_id'].nunique():,} games, "
          f"{cons['player_id'].nunique():,} players)  ->  lines_points.parquet")
    print(f"Date range: {cons['game_date'].min()} to {cons['game_date'].max()}")
    print("\nPlayer-games by number of books posting a line:")
    print(cons["n_books"].value_counts().sort_index().to_string())
    print(f"\nShare where books disagree on the line: {(cons['line_min'] != cons['line_max']).mean():.1%}")
    print(f"Mean overround: {by_vendor['overround'].mean():.3f}   "
          f"mean fair P(over): {cons['p_over_fair'].mean():.3f} (should be near 0.5)")
    print("\nLine distribution:")
    print(cons["line"].describe().round(2).to_string())
    print("\nBooks:")
    print(by_vendor["vendor"].value_counts().to_string())


if __name__ == "__main__":
    main()