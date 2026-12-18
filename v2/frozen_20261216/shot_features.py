"""
v2 step 4: pre-game features for the shot-volume and shooting stages.

Run (after minutes_features.py):  python shot_features.py

Reads:   data/raw/player_box_<season>.parquet (via minutes_features.load_raw), data/v2/minutes_features.parquet
Writes:  data/v2/shot_features.parquet   minutes_features columns + shot columns + targets

Targets (outcomes of THIS game, never features):
  fg2a, fg3a, fta, fg2m, fg3m, ftm     points = 2*fg2m + 3*fg3m + ftm exactly

Everything below is pre-game (shift(1) / earlier dates / previous team game):
  Player volume per minute    {fg2a,fg3a,fta}_pm5, _pm20 (EWM over games), _pm_season (current season
                              only), _pm_last (last season); usage_pm20 = (FGA + 0.44 FTA)/min
  Player shooting             {fg2,fg3,ft}_pct_eb: decayed makes/attempts shrunk toward the previous
                              season's league average (k = 100 / 200 / 50 attempts); {..}_att_eff:
                              the decayed attempt count behind it
  Opponent defence (EWM 15 games, relative to the league's previous 1230 games)
                              opp_allow_{fg2a,fg3a,fta}_rel per possession, opp_allow_{fg2,fg3}_pct_rel
  Pace                        team_pace10, opp_pace10 (possessions per 48)
  Usage redistribution        mates_missing_usg: usage EWM of rotation teammates who missed the team's
                              previous game; mates_supply_usg: usage EWM of teammates who played in it
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from minutes_features import ALPHA, MAX_DAYS, ROTATION_MIN, load_raw, prev_date_mean

DATA = Path("data")
OUT = DATA / "v2"
LG_GAMES = 1230
SHRINK_K = {"fg2": 100.0, "fg3": 200.0, "ft": 50.0}
PCT_HALFLIFE = {"fg2": 40, "fg3": 40, "ft": 80}          # games

TARGETS = ["fg2a", "fg3a", "fta", "fg2m", "fg3m", "ftm"]
VOLUME_COLS = [f"{c}_{s}" for c in ["fg2a", "fg3a", "fta"] for s in ["pm5", "pm20", "pm_season", "pm_last"]] \
    + ["usage_pm20"]
PCT_COLS = [f"{c}_{s}" for c in ["fg2", "fg3", "ft"] for s in ["pct_eb", "att_eff"]]
OPP_COLS = ["opp_allow_fg2a_rel", "opp_allow_fg3a_rel", "opp_allow_fta_rel", "opp_allow_fg2_pct_rel",
            "opp_allow_fg3_pct_rel", "team_pace10", "opp_pace10"]
USG_COLS = ["mates_missing_usg", "mates_supply_usg"]
SHOT_FEATURES = VOLUME_COLS + PCT_COLS + OPP_COLS + USG_COLS


def counts(df: pd.DataFrame) -> pd.DataFrame:
    num = {"field_goals_made": "fgm", "field_goals_attempted": "fga",
           "three_point_field_goals_made": "fg3m", "three_point_field_goals_attempted": "fg3a",
           "free_throws_made": "ftm", "free_throws_attempted": "fta",
           "turnovers": "tov", "offensive_rebounds": "oreb"}
    for src, dst in num.items():
        df[dst] = pd.to_numeric(df[src], errors="coerce").astype("float64")
    df["fg2a"] = df["fga"] - df["fg3a"]
    df["fg2m"] = df["fgm"] - df["fg3m"]
    df["usg"] = df["fga"] + 0.44 * df["fta"]
    return df


def player_shot_history(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = p.groupby("athlete_id", sort=False)
    base = ["minutes", "fg2a", "fg3a", "fta", "fg2m", "fg3m", "ftm", "usg"]
    for c in base:
        p[f"_p_{c}"] = g[c].shift(1)
    g = p.groupby("athlete_id", sort=False)

    def ewm_mean(c, hl, mp=3):
        return g[f"_p_{c}"].transform(lambda s: s.ewm(halflife=hl, min_periods=mp).mean())

    def ewm_sum(c, hl):
        return g[f"_p_{c}"].transform(lambda s: s.ewm(halflife=hl, min_periods=1).sum())

    for hl, tag in [(5, "pm5"), (20, "pm20")]:
        m = ewm_mean("minutes", hl).replace(0, np.nan)
        for c in ["fg2a", "fg3a", "fta"]:
            p[f"{c}_{tag}"] = ewm_mean(c, hl) / m
    p["usage_pm20"] = ewm_mean("usg", 20) / ewm_mean("minutes", 20).replace(0, np.nan)

    # Current-season-only rates (shifted within the season).
    gs = p.groupby(["athlete_id", "season"], sort=False)
    smin = gs["minutes"].transform(lambda s: s.shift(1).cumsum()).replace(0, np.nan)
    for c in ["fg2a", "fg3a", "fta"]:
        p[f"{c}_pm_season"] = gs[c].transform(lambda s: s.shift(1).cumsum()) / smin

    # Last season's rates.
    agg = p.groupby(["athlete_id", "season"])[["minutes", "fg2a", "fg3a", "fta"]].sum().reset_index()
    last = pd.DataFrame({"athlete_id": agg["athlete_id"], "season": agg["season"] + 1})
    for c in ["fg2a", "fg3a", "fta"]:
        last[f"{c}_pm_last"] = agg[c] / agg["minutes"].replace(0, np.nan)
    p = p.merge(last, on=["athlete_id", "season"], how="left")
    p = p.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = p.groupby("athlete_id", sort=False)

    # Shrunk shooting percentages. League prior = previous season's league percentage
    # (2016 has no previous season in the data and uses its own; 2016 is training-only).
    lg = p.groupby("season")[["fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta"]].sum()
    prior = pd.DataFrame({"fg2": lg["fg2m"] / lg["fg2a"], "fg3": lg["fg3m"] / lg["fg3a"],
                          "ft": lg["ftm"] / lg["fta"]})
    prev = prior.shift(1)
    prev.iloc[0] = prior.iloc[0]
    for t, (mk, at) in {"fg2": ("fg2m", "fg2a"), "fg3": ("fg3m", "fg3a"), "ft": ("ftm", "fta")}.items():
        hl, k = PCT_HALFLIFE[t], SHRINK_K[t]
        sm = ewm_sum(mk, hl).fillna(0)
        sa = ewm_sum(at, hl).fillna(0)
        pr = p["season"].map(prev[t])
        p[f"{t}_pct_eb"] = (sm + k * pr) / (sa + k)
        p[f"{t}_att_eff"] = sa
    return p.drop(columns=[c for c in p.columns if c.startswith("_p_")])


def team_context(df: pd.DataFrame) -> pd.DataFrame:
    """Opponent defence allowed per possession and pace, from games BEFORE this one."""
    p = df[df["played"]]
    tg = (p.groupby(["game_id", "team_id"], sort=False)
            .agg(opp=("opponent_team_id", "first"), t=("game_date_time", "first"),
                 fg2a=("fg2a", "sum"), fg3a=("fg3a", "sum"), fta=("fta", "sum"), fg2m=("fg2m", "sum"),
                 fg3m=("fg3m", "sum"), fga=("fga", "sum"), tov=("tov", "sum"), oreb=("oreb", "sum"),
                 mins=("minutes", "sum"), sch=("scheduled", "max"))
            .reset_index())
    tg["poss"] = tg["fga"] + 0.44 * tg["fta"] + tg["tov"] - tg["oreb"]
    # scheduled games (live/replay) stay, with blank stats, so they get pre-game values from earlier games
    sch = tg["sch"].astype(bool)
    tg.loc[sch, ["fg2a", "fg3a", "fta", "fg2m", "fg3m", "fga", "tov", "oreb", "mins", "poss"]] = np.nan
    tg = tg[((tg["poss"] > 0) & (tg["mins"] > 0)) | sch].drop(columns="sch")
    # What each team ALLOWED = its opponent's offence in that game.
    allow = tg[["game_id", "team_id", "fg2a", "fg3a", "fta", "fg2m", "fg3m", "poss"]].rename(
        columns={"team_id": "opp"})
    d = tg[["game_id", "team_id", "t", "mins", "poss"]].merge(
        allow.rename(columns={c: f"a_{c}" for c in ["fg2a", "fg3a", "fta", "fg2m", "fg3m", "poss"]}),
        left_on=["game_id", "team_id"], right_on=["game_id", "opp"], how="inner")
    d = d.drop(columns="opp")
    d["pace"] = 0.5 * (d["poss"] + d["a_poss"]) * 48.0 / (d["mins"] / 5.0)
    d["a_fg2a_pp"] = d["a_fg2a"] / d["a_poss"]
    d["a_fg3a_pp"] = d["a_fg3a"] / d["a_poss"]
    d["a_fta_pp"] = d["a_fta"] / d["a_poss"]
    d["a_fg2_pct"] = d["a_fg2m"] / d["a_fg2a"]
    d["a_fg3_pct"] = d["a_fg3m"] / d["a_fg3a"]
    d = d.sort_values(["t", "game_id"]).reset_index(drop=True)
    g = d.groupby("team_id", sort=False)
    stats = ["a_fg2a_pp", "a_fg3a_pp", "a_fta_pp", "a_fg2_pct", "a_fg3_pct"]
    for c in stats:
        d[f"{c}_ewm"] = g[c].transform(lambda s: s.shift(1).ewm(halflife=15, min_periods=5).mean())
        # League level from earlier games only (each game counted twice, once per team).
        d[f"{c}_lg"] = prev_date_mean(d[c], d["t"].dt.tz_convert("America/New_York").dt.normalize(),
                                      2 * LG_GAMES, 300)
    d["team_pace10"] = g["pace"].transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=5).mean())
    out = d[["game_id", "team_id", "team_pace10"]].copy()
    for c, name in zip(stats, ["fg2a", "fg3a", "fta", "fg2_pct", "fg3_pct"]):
        out[f"opp_allow_{name}_rel"] = d[f"{c}_ewm"] / d[f"{c}_lg"]
    return out


def usage_supply(df: pd.DataFrame) -> pd.DataFrame:
    """Like minutes_features.teammate_supply, for usage (FGA + 0.44 FTA): usage EWM of rotation
    teammates who missed the team's PREVIOUS game, and of teammates who played in it."""
    ewm_min, ewm_usg = {}, {}
    last_team, last_date = {}, {}
    roster = defaultdict(set)
    prev_played = {}
    recs = []
    for gid, g in df.groupby("game_id", sort=False):
        date = g["game_date"].iloc[0]
        teams = g["team_id"].unique()
        snap = {}
        for tm in teams:
            sp = prev_played.get(tm, set())
            miss = [j for j in roster[tm] if j not in sp and ewm_min[j] >= ROTATION_MIN
                    and (date - last_date[j]).days <= MAX_DAYS]
            snap[tm] = (sp, miss)
        for tm in teams:
            sp, miss = snap[tm]
            for aid in g.loc[(g["team_id"] == tm) & g["played"], "athlete_id"]:
                recs.append((gid, aid, sum(ewm_usg[j] for j in miss if j != aid),
                             sum(ewm_usg[j] for j in sp if j != aid)))
        for tm in teams:
            pl = g[(g["team_id"] == tm) & g["played"]]
            prev_played[tm] = set(pl["athlete_id"])
            for aid, mins, u in zip(pl["athlete_id"], pl["minutes"], pl["usg"]):
                old = last_team.get(aid)
                if old is not None and old != tm:
                    roster[old].discard(aid)
                if aid in ewm_min:
                    ewm_min[aid] = ALPHA * mins + (1 - ALPHA) * ewm_min[aid]
                    ewm_usg[aid] = ALPHA * u + (1 - ALPHA) * ewm_usg[aid]
                else:
                    ewm_min[aid], ewm_usg[aid] = mins, u
                last_team[aid], last_date[aid] = tm, date
                roster[tm].add(aid)
    return pd.DataFrame(recs, columns=["game_id", "athlete_id"] + USG_COLS)


def main():
    df = counts(load_raw())
    p = df[df["played"]].copy()
    p = player_shot_history(p)
    tc = team_context(df)
    p = p.merge(tc, on=["game_id", "team_id"], how="left")
    opp = tc.rename(columns={"team_id": "opponent_team_id", "team_pace10": "opp_pace10"})
    opp = opp[["game_id", "opponent_team_id", "opp_pace10"] + [c for c in tc.columns if c.startswith("opp_allow")]]
    p = p.drop(columns=[c for c in p.columns if c.startswith("opp_allow")])
    p = p.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    p = p.merge(usage_supply(df), on=["game_id", "athlete_id"], how="left")

    keep = ["game_id", "athlete_id"] + TARGETS + SHOT_FEATURES
    shot = p[keep].copy()
    for c in TARGETS + SHOT_FEATURES:
        shot[c] = shot[c].astype("float64")

    mf = pd.read_parquet(OUT / "minutes_features.parquet")
    n0 = len(mf)
    out = mf.merge(shot, on=["game_id", "athlete_id"], how="left", validate="one_to_one")
    assert len(out) == n0
    chk = 2 * out["fg2m"] + 3 * out["fg3m"] + out["ftm"]
    done = out["points"].notna()                 # scheduled (live/replay) rows have no outcome yet
    assert (chk[done] == out.loc[done, "points"].astype("float64")).all(), "points identity failed"
    out.attrs = {}
    out.to_parquet(OUT / "shot_features.parquet", index=False)
    print(f"Wrote {OUT / 'shot_features.parquet'}: {len(out):,} rows, {len(SHOT_FEATURES)} shot features")

    ev = out[(out["min_ewm_prior"] >= 15) & (out["games_prior"] >= 10)]
    print("\nShare missing (evaluation universe):")
    print(ev[SHOT_FEATURES].isna().mean().round(3)[lambda s: s > 0].to_string())
    print("\nSummary:")
    print(ev[SHOT_FEATURES].describe().T[["mean", "min", "max"]].round(3).to_string())

    # Sanity: do the pre-game per-minute rates predict this game's per-minute attempts?
    for c in ["fg2a", "fg3a", "fta"]:
        r = ev[c] / ev["minutes"]
        print(f"corr({c}/min, {c}_pm20) = {np.corrcoef(r, ev[f'{c}_pm20'].fillna(r.mean()))[0, 1]:.3f}")
    ev = ev.assign(fg3_rate=ev["fg3m"] / ev["fg3a"].replace(0, np.nan))
    print("\n3P% this game by quintile of pre-game fg3_pct_eb (should rise):")
    print(ev.groupby(pd.qcut(ev["fg3_pct_eb"], 5), observed=True)
            .apply(lambda d: d["fg3m"].sum() / d["fg3a"].sum(), include_groups=False).round(3).to_string())


if __name__ == "__main__":
    main()
