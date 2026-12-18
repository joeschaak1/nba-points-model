"""
Step 6a: shot-volume, efficiency, volatility, pace and opponent-strength features.

Run (after teammate_availability.py):  python extra_features.py

Reads:   data/raw/player_box_<season>.parquet, data/features_v2.parquet
Writes:  data/team_games_rolling.parquet, data/features_v3.parquet

Everything is built from PRIOR games only (shift(1) before any rolling/EWM).

Player features
  fga_ewm10, fta_ewm10, fg3a_ewm10, tov_ewm10   recent per-game shot / turnover volume
  fga_pm20, fta_pm20, fg3a_pm20, tov_pm20       per-minute versions (slow, halflife 20)
  usage_pm20                                    (FGA + 0.44 FTA + TOV) per minute
  ts_ewm20                                      true-shooting efficiency, smoothed
  pts_sd20, min_sd10                            volatility of points / minutes (sets quantile width)

Team / game features (team stats are rolling, as of before this game)
  team_pace10, opp_team_pace10                  possessions per 48, own and opponent
  exp_pace_rel                                  expected game pace minus league average
  team_off_rel, team_def_rel, opp_off_rel, opp_def_rel   ratings per 100 poss minus league average
  net_rtg_diff                                  (own net rating) - (opponent net rating):
                                                a spread proxy, which drives blowout risk
Possessions are estimated as FGA + 0.44*FTA + TOV - OREB from the box scores.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from teammate_availability import load_raw

DATA = Path("data")
LG_GAMES = 1230          # about one league season of games, for the league-average baseline

PLAYER_NEW = ["fga_ewm10", "fta_ewm10", "fg3a_ewm10", "tov_ewm10",
              "fga_pm20", "fta_pm20", "fg3a_pm20", "tov_pm20", "usage_pm20",
              "ts_ewm20", "pts_sd20", "min_sd10"]
GAME_NEW = ["team_pace10", "opp_team_pace10", "exp_pace_rel",
            "team_off_rel", "team_def_rel", "opp_off_rel", "opp_def_rel", "net_rtg_diff"]


# ----------------------------------------------------------- team-game table
def build_team_games(raw: pd.DataFrame):
    p = raw[raw["played"]].copy()
    num = ["field_goals_attempted", "free_throws_attempted", "turnovers",
           "offensive_rebounds", "team_score", "opponent_team_score"]
    for c in num:
        p[c] = pd.to_numeric(p[c], errors="coerce").astype("float64")

    tg = (p.groupby(["game_id", "team_id"], sort=False)
           .agg(fga=("field_goals_attempted", "sum"), fta=("free_throws_attempted", "sum"),
                tov=("turnovers", "sum"), oreb=("offensive_rebounds", "sum"),
                mins=("minutes", "sum"), pts=("team_score", "first"),
                opp_pts=("opponent_team_score", "first"),
                opp_team_id=("opponent_team_id", "first"),
                t=("game_date_time", "first"))
           .reset_index())
    tg["poss"] = tg["fga"] + 0.44 * tg["fta"] + tg["tov"] - tg["oreb"]
    tg["game_min"] = tg["mins"] / 5.0
    tg = tg[(tg["poss"] > 0) & (tg["game_min"] > 0)]

    opp = tg[["game_id", "team_id", "poss"]].rename(columns={"team_id": "opp_team_id", "poss": "opp_poss"})
    tg = tg.merge(opp, on=["game_id", "opp_team_id"], how="inner")

    tg["pace"] = 0.5 * (tg["poss"] + tg["opp_poss"]) * 48.0 / tg["game_min"]
    tg["off"] = 100.0 * tg["pts"] / tg["poss"]
    tg["deff"] = 100.0 * tg["opp_pts"] / tg["opp_poss"]

    # Rolling team state, prior games only.
    tg = tg.sort_values(["t", "game_id"]).reset_index(drop=True)
    g = tg.groupby("team_id", sort=False)

    def ewm_prior(col, hl):
        return g[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=5).mean())

    tg["team_pace10"] = ewm_prior("pace", 10)
    tg["team_off20"] = ewm_prior("off", 20)
    tg["team_def20"] = ewm_prior("deff", 20)

    # League averages from prior GAMES (game-level so a game never sees itself).
    gm = (tg.groupby("game_id", sort=False)
            .agg(t=("t", "first"), pace=("pace", "mean"), off=("off", "mean"))
            .sort_values("t").reset_index())
    gm["lg_pace"] = gm["pace"].shift(1).rolling(LG_GAMES, min_periods=150).mean()
    gm["lg_rtg"] = gm["off"].shift(1).rolling(LG_GAMES, min_periods=150).mean()
    return tg, gm[["game_id", "lg_pace", "lg_rtg"]]


def attach_team(feat: pd.DataFrame, tg: pd.DataFrame, gm: pd.DataFrame) -> pd.DataFrame:
    for c in ["game_id", "team_id", "opponent_team_id"]:
        feat[c] = pd.to_numeric(feat[c]).astype("int64")
    own = tg[["game_id", "team_id", "team_pace10", "team_off20", "team_def20"]]
    opp = own.rename(columns={"team_id": "opponent_team_id", "team_pace10": "opp_team_pace10",
                              "team_off20": "opp_off20", "team_def20": "opp_def20"})
    feat = (feat.merge(own, on=["game_id", "team_id"], how="left")
                .merge(opp, on=["game_id", "opponent_team_id"], how="left")
                .merge(gm, on="game_id", how="left"))
    feat["exp_pace_rel"] = 0.5 * (feat["team_pace10"] + feat["opp_team_pace10"]) - feat["lg_pace"]
    feat["team_off_rel"] = feat["team_off20"] - feat["lg_rtg"]
    feat["team_def_rel"] = feat["team_def20"] - feat["lg_rtg"]
    feat["opp_off_rel"] = feat["opp_off20"] - feat["lg_rtg"]
    feat["opp_def_rel"] = feat["opp_def20"] - feat["lg_rtg"]
    feat["net_rtg_diff"] = (feat["team_off20"] - feat["team_def20"]) - (feat["opp_off20"] - feat["opp_def20"])
    return feat


# ------------------------------------------------------------ player features
def add_player_features(feat: pd.DataFrame) -> pd.DataFrame:
    feat = feat.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    raw_cols = ["field_goals_attempted", "free_throws_attempted", "three_point_field_goals_attempted",
                "turnovers", "points", "minutes"]
    for c in raw_cols:
        feat[c] = pd.to_numeric(feat[c], errors="coerce").astype("float64")
    feat["fg3a"] = feat["three_point_field_goals_attempted"]
    feat["tsa"] = feat["field_goals_attempted"] + 0.44 * feat["free_throws_attempted"]
    feat["usg"] = feat["tsa"] + feat["turnovers"]

    base = ["field_goals_attempted", "free_throws_attempted", "fg3a", "turnovers",
            "tsa", "usg", "points", "minutes"]
    for c in base:                                    # prior-game series
        feat[f"_p_{c}"] = feat.groupby("athlete_id", sort=False)[c].shift(1)

    def ewm(c, hl, mp=3):
        return feat.groupby("athlete_id", sort=False)[f"_p_{c}"].transform(
            lambda s: s.ewm(halflife=hl, min_periods=mp).mean())

    feat["fga_ewm10"] = ewm("field_goals_attempted", 10)
    feat["fta_ewm10"] = ewm("free_throws_attempted", 10)
    feat["fg3a_ewm10"] = ewm("fg3a", 10)
    feat["tov_ewm10"] = ewm("turnovers", 10)

    min20 = ewm("minutes", 20).replace(0, np.nan)
    feat["fga_pm20"] = ewm("field_goals_attempted", 20) / min20
    feat["fta_pm20"] = ewm("free_throws_attempted", 20) / min20
    feat["fg3a_pm20"] = ewm("fg3a", 20) / min20
    feat["tov_pm20"] = ewm("turnovers", 20) / min20
    feat["usage_pm20"] = ewm("usg", 20) / min20
    feat["ts_ewm20"] = (ewm("points", 20) / (2.0 * ewm("tsa", 20).replace(0, np.nan))).clip(0, 1.5)

    gp = feat.groupby("athlete_id", sort=False)
    feat["pts_sd20"] = gp["_p_points"].transform(lambda s: s.rolling(20, min_periods=8).std())
    feat["min_sd10"] = gp["_p_minutes"].transform(lambda s: s.rolling(10, min_periods=5).std())

    return feat.drop(columns=[c for c in feat.columns if c.startswith("_p_")]
                     + ["fg3a", "tsa", "usg"])


# ------------------------------------------------------------------- main
def main():
    raw = load_raw()
    tg, gm = build_team_games(raw)
    tg.to_parquet(DATA / "team_games_rolling.parquet", index=False)
    print(f"Team-games with ratings: {len(tg):,}")
    print(tg[["pace", "off", "deff"]].describe().round(1).to_string())

    feat = pd.read_parquet(DATA / "features_v2.parquet")
    n0 = len(feat)
    feat = attach_team(feat, tg, gm)
    feat = add_player_features(feat)
    assert len(feat) == n0, "row count changed during merge"
    feat.to_parquet(DATA / "features_v3.parquet", index=False)

    new = PLAYER_NEW + GAME_NEW
    print("\nNew features: share missing, then summary")
    print(feat[new].isna().mean().round(3).to_string())
    print(feat[new].describe().round(2).T[["mean", "std", "min", "max"]].to_string())

    # Sanity checks on the population the model uses.
    ev = feat[pd.to_numeric(feat["min_ewm_prior"]).astype("float64") >= 15].copy()
    ev["d_pts"] = ev["points"].astype("float64") - ev["pts_ewm10"].astype("float64")
    ev["d_min"] = ev["minutes"].astype("float64") - ev["min_ewm_prior"].astype("float64")
    ev["abs_net_rtg_diff"] = ev["net_rtg_diff"].abs()
    for col in ["opp_def_rel", "exp_pace_rel", "net_rtg_diff", "abs_net_rtg_diff"]:
        q = pd.qcut(ev[col], 4, duplicates="drop")
        print(f"\nActual minus expected, by quartile of {col}:")
        print(ev.groupby(q, observed=True)[["d_pts", "d_min"]].mean().round(2).to_string())
    print("\nIf the features work: weak opponent defense / fast pace should lift points; a large "
          "|net_rtg_diff| (blowout risk) should pull minutes down.")


if __name__ == "__main__":
    main()