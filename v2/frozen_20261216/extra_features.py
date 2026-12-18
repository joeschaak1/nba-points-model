"""
v2 step 2b: extra pre-game features for the overnight improvement round (2026-12-12).

Run (after minutes_features.py and shot_features.py):
    python extra_features.py            # writes data/v2/extra_features.parquet, then leakage checks

Keyed by (game_id, athlete_id) for played player-games. minutes_model.py and shot_model.py merge it
when present. Every value uses only games BEFORE the current one.

WOWY_COLS (player-specific with/without teammates). For each player p and teammate t on the same
team, running averages of p's minutes and per-minute shots in past games where t played vs where t
was a missing rotation player (EWM >= 18 min, played for the team within 21 days, not in the box
score). For the current game, the teammates assumed out are the rotation players who missed the
team's PREVIOUS game (the pre-game proxy already used by mates_missing_rot). Each pair's
without-minus-with difference is shrunk by n_without / (n_without + K) and summed over those
teammates:
  wowy_min        expected change in p's minutes
  wowy_fga_pm, wowy_fg3a_pm, wowy_fta_pm   expected change in p's shots per minute
  wowy_n          total without-games behind the estimate (how much evidence)
ROT_COLS (coach rotation habits, from the team's previous games):
  team_rot_n15    EWM count of players with >= 15 minutes
  team_top5_share EWM share of team minutes played by its top 5
OPPPOS_COLS (opponent defence by position group G/F/C, EWM over the opponent's previous games,
relative to the league level for that group from earlier games):
  opp_pos_pts_rel, opp_pos_fga_rel, opp_pos_fg3a_rel, opp_pos_fta_rel   per minute allowed
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from minutes_features import ALPHA, MAX_DAYS, ROTATION_MIN, load_raw, prev_date_mean

OUT = "data/v2/extra_features.parquet"
K_SHRINK = 8.0
WOWY_COLS = ["wowy_min", "wowy_fga_pm", "wowy_fg3a_pm", "wowy_fta_pm", "wowy_n"]
ROT_COLS = ["team_rot_n15", "team_top5_share"]
OPPPOS_COLS = ["opp_pos_pts_rel", "opp_pos_fga_rel", "opp_pos_fg3a_rel", "opp_pos_fta_rel"]
# second batch: by role (starter in the player's PREVIOUS game vs not), and position with a long halflife
OPPROLE_COLS = ["opp_role_pts_rel", "opp_role_fga_rel", "opp_role_fg3a_rel", "opp_role_fta_rel"]
OPPPOSL_COLS = ["opp_posL_pts_rel", "opp_posL_fga_rel", "opp_posL_fg3a_rel", "opp_posL_fta_rel"]
ALL_COLS = WOWY_COLS + ROT_COLS + OPPPOS_COLS + OPPROLE_COLS + OPPPOSL_COLS
LG_ROWS = 2 * 1230


def prep(df):
    for src, dst in {"field_goals_attempted": "fga", "three_point_field_goals_attempted": "fg3a",
                     "free_throws_attempted": "fta"}.items():
        df[dst] = pd.to_numeric(df[src], errors="coerce").astype("float64").fillna(0.0)
    pos = df["athlete_position_abbreviation"].astype(str)
    df["pgrp"] = np.where(pos.isin(["G", "PG", "SG"]), "G", np.where(pos.isin(["C"]), "C", "F"))
    # role group for allowed-stats aggregation (that game's starter flag, used only for PAST games)
    df["rgrp_game"] = np.where(df["starter_f"] > 0, "S", "B")
    # the current player's pre-game role: starter in his previous played game
    pl = df[df["played"]].sort_values(["game_date_time", "game_id"])
    prev = pl.groupby("athlete_id")["starter_f"].shift(1)
    df["rgrp_pre"] = "B"
    df.loc[prev.index, "rgrp_pre"] = np.where(prev.fillna(0) > 0, "S", "B")
    # scheduled games (live/replay): the starter flag is unknown, so group by the expected role
    sch = df["scheduled"].astype(bool)
    df.loc[sch, "rgrp_game"] = df.loc[sch, "rgrp_pre"]
    return df


def wowy(df: pd.DataFrame) -> pd.DataFrame:
    ewm, last_team, last_date = {}, {}, {}
    roster = defaultdict(set)
    prev_played = {}
    # pair stats: (p, t, team) -> [n_with, min_with, fga_w, fg3a_w, fta_w, mins_w(for pm),  same for without]
    pair = defaultdict(lambda: np.zeros(10))
    recs = []
    for gid, g in df.groupby("game_id", sort=False):
        date = g["game_date"].iloc[0]
        teams = g["team_id"].unique()
        # rotation teammates present on the roster before this game (for the update below)
        rot_now = {tm: [j for j in roster[tm] if ewm[j] >= ROTATION_MIN and (date - last_date[j]).days <= MAX_DAYS]
                   for tm in teams}
        for tm in teams:
            sp = prev_played.get(tm, set())
            miss_prev = [j for j in rot_now[tm] if j not in sp]
            for aid in g.loc[(g["team_id"] == tm) & g["played"], "athlete_id"]:
                dm = dfa = df3 = dft = n_wo = 0.0
                for t in miss_prev:
                    if t == aid:
                        continue
                    s = pair.get((aid, t, tm))
                    if s is None or s[0] < 3 or s[5] < 1:
                        continue
                    n_w, n_o = s[0], s[5]
                    shrink = n_o / (n_o + K_SHRINK)
                    dm += shrink * (s[6] / n_o - s[1] / n_w)
                    mw, mo = max(s[1], 1e-9), max(s[6], 1e-9)       # minute totals for per-minute rates
                    dfa += shrink * (s[7] / mo - s[2] / mw)
                    df3 += shrink * (s[8] / mo - s[3] / mw)
                    dft += shrink * (s[9] / mo - s[4] / mw)
                    n_wo += n_o
                recs.append((gid, aid, dm, dfa, df3, dft, n_wo))
        # update pair stats and state after recording
        for tm in teams:
            pl = g[(g["team_id"] == tm) & g["played"]]
            played = set(pl["athlete_id"])
            rot = rot_now[tm]
            for aid, mins, fga, fg3a, fta in zip(pl["athlete_id"], pl["minutes"], pl["fga"], pl["fg3a"], pl["fta"]):
                for t in rot:
                    if t == aid:
                        continue
                    s = pair[(aid, t, tm)]
                    o = 0 if t in played else 5
                    s[o] += 1; s[o + 1] += mins; s[o + 2] += fga; s[o + 3] += fg3a; s[o + 4] += fta
            prev_played[tm] = played
            for aid, mins in zip(pl["athlete_id"], pl["minutes"]):
                old = last_team.get(aid)
                if old is not None and old != tm:
                    roster[old].discard(aid)
                ewm[aid] = mins if aid not in ewm else ALPHA * mins + (1 - ALPHA) * ewm[aid]
                last_team[aid], last_date[aid] = tm, date
                roster[tm].add(aid)
    return pd.DataFrame(recs, columns=["game_id", "athlete_id"] + WOWY_COLS)


def rotation(df: pd.DataFrame) -> pd.DataFrame:
    p = df[df["played"]]
    def top5(m):
        m = np.sort(m.to_numpy())[::-1]
        return m[:5].sum() / max(m.sum(), 1e-9)
    tg = (p.groupby(["game_id", "team_id"], sort=False)
            .agg(t=("game_date_time", "first"), n15=("minutes", lambda m: float((m >= 15).sum())),
                 top5=("minutes", top5)).reset_index().sort_values(["t", "game_id"]))
    g = tg.groupby("team_id", sort=False)
    tg["team_rot_n15"] = g["n15"].transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=3).mean())
    tg["team_top5_share"] = g["top5"].transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=3).mean())
    return tg[["game_id", "team_id"] + ROT_COLS]


def opp_position(df: pd.DataFrame, grp="pgrp", hl=15, prefix="opp_pos") -> pd.DataFrame:
    p = df[df["played"]].rename(columns={grp: "g_"})
    # what each defending team allowed to each group of its opponent
    a = (p.groupby(["game_id", "opponent_team_id", "g_"], sort=False)
           .agg(t=("game_date_time", "first"), pts=("points", "sum"), fga=("fga", "sum"),
                fg3a=("fg3a", "sum"), fta=("fta", "sum"), mins=("minutes", "sum"), sch=("scheduled", "max"))
           .reset_index().rename(columns={"opponent_team_id": "def_team"}))
    sch = a["sch"].astype(bool)                  # scheduled games (live/replay): kept with blank stats
    a.loc[sch, ["pts", "fga", "fg3a", "fta", "mins"]] = np.nan
    a = a[(a["mins"] > 0) | sch].drop(columns="sch").sort_values(["t", "game_id"]).reset_index(drop=True)
    stats = ["pts", "fga", "fg3a", "fta"]
    for c in stats:
        a[f"{c}_pm"] = a[c] / a["mins"]
    parts = []
    cols = [f"{prefix}_{c}_rel" for c in stats]
    for _, d in a.groupby("g_", sort=False):
        d = d.copy()
        gd = d.groupby("def_team", sort=False)
        for c in stats:
            d[f"{c}_ewm"] = gd[f"{c}_pm"].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=5).mean())
            d[f"{c}_lg"] = prev_date_mean(d[f"{c}_pm"], d["t"].dt.tz_convert("America/New_York").dt.normalize(),
                                          LG_ROWS, 300)
            d[f"{prefix}_{c}_rel"] = d[f"{c}_ewm"] / d[f"{c}_lg"]
        parts.append(d[["game_id", "def_team", "g_"] + cols])
    return pd.concat(parts, ignore_index=True).rename(columns={"def_team": "opponent_team_id"})


def build(df: pd.DataFrame) -> pd.DataFrame:
    w = wowy(df)
    base = df.loc[df["played"], ["game_id", "athlete_id", "team_id", "opponent_team_id", "pgrp", "rgrp_pre",
                                 "game_date"]]
    out = base.merge(w, on=["game_id", "athlete_id"], how="left", validate="one_to_one")
    out = out.merge(rotation(df), on=["game_id", "team_id"], how="left", validate="many_to_one")
    out = out.merge(opp_position(df).rename(columns={"g_": "pgrp"}), on=["game_id", "opponent_team_id", "pgrp"],
                    how="left", validate="many_to_one")
    out = out.merge(opp_position(df, "rgrp_game", 15, "opp_role").rename(columns={"g_": "rgrp_pre"}),
                    on=["game_id", "opponent_team_id", "rgrp_pre"], how="left", validate="many_to_one")
    out = out.merge(opp_position(df, "pgrp", 40, "opp_posL").rename(columns={"g_": "pgrp"}),
                    on=["game_id", "opponent_team_id", "pgrp"], how="left", validate="many_to_one")
    return out


def main():
    df = prep(load_raw())
    out = build(df)
    print(f"{len(out):,} played player-games")
    print(out[ALL_COLS].describe().T.round(3).to_string())

    # Leakage check: features for games before a cutoff must not change when later games are removed.
    for cut in ["2021-02-01", "2023-12-15"]:
        cut = pd.Timestamp(cut)
        sub = build(df[df["game_date"] < cut].copy())
        a = out[out["game_date"] < cut].set_index(["game_id", "athlete_id"]).sort_index()
        b = sub.set_index(["game_id", "athlete_id"]).sort_index()
        cols = ALL_COLS
        assert a.index.equals(b.index)
        diff = np.nanmax(np.abs(a[cols].to_numpy("float64") - b[cols].to_numpy("float64")))
        same_nan = (a[cols].isna().to_numpy() == b[cols].isna().to_numpy()).all()
        print(f"leakage check (truncate at {cut.date()}): max abs difference {diff:.2e}, NaN pattern same: {same_nan}")
        assert diff < 1e-9 and same_nan, "features depend on later games"

    # Sanity: does wowy_min line up with the actual change in minutes vs the player's EWM?
    mf = pd.read_parquet("data/v2/minutes_features.parquet", columns=["game_id", "athlete_id", "minutes", "min_ewm5"])
    s = out.merge(mf, on=["game_id", "athlete_id"])
    s["d_min"] = s["minutes"] - s["min_ewm5"]
    print("\nActual minutes minus min_ewm5, by wowy_min band:")
    print(s.groupby(pd.cut(s["wowy_min"], [-50, -3, -1, -0.25, 0.25, 1, 3, 50]), observed=True)["d_min"]
            .agg(["size", "mean"]).round(2).to_string())

    out = out.drop(columns=["team_id", "opponent_team_id", "pgrp", "rgrp_pre", "game_date"])
    for c in ALL_COLS:
        out[c] = out[c].astype("float64")
    out.attrs = {}
    out.to_parquet(OUT, index=False)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
