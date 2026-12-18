"""
v2 step 2: pre-game features for the minutes model.

Run (after team_strength.py):  python minutes_features.py

Reads:   data/raw/player_box_<season>.parquet  (regular season, INCLUDING did-not-play rows)
         data/v2/team_strength.parquet
Writes:  data/v2/minutes_features.parquet       one row per PLAYED player-game

Everything is known before tip-off. Player history uses shift(1); team context is taken from
the team's PREVIOUS game (who played in it), never from the current game's box score.

Player history (played games only)
  min_last1, min_avg3, min_ewm3, min_ewm5, min_ewm_prior (hl 10, as v1), min_ewm20, min_sd10,
  min_season_prior, games_prior, games_season_prior, start_ewm5, started_last,
  foul_pm20, pts_ewm10, fga_pm20, min_max10 (largest of the last 10 games)
Availability (from the team's game sequence and DNP rows)
  missed_before        team games missed right before this one (0 = played the last one)
  last_absence_len     length of the most recent absence of >= 1 game
  games_since_return   played games since that absence ended (0 = first game back)
  prev_status          status in the team's previous game: 0 played, 1 DNP coach's decision,
                       2 DNP other reason (injury, illness, ...), 3 not in the box score
  games_with_team      prior played games for this team (trades reset it)
  rest_days_player     days since the player's last game
Teammates (as of the team's previous game, excluding the player himself)
  mates_supply         sum of EWM minutes of teammates who played in the previous team game
  mates_missing_rot    EWM minutes of rotation teammates (>= 18) who missed it
  mates_missing_n      how many such teammates
  opp_missing_rot      same for the opponent
Game context (from team_strength.py)
  is_home, rest_capped, b2b, opp_b2b, team_game_num, exp_margin, abs_exp_margin, exp_total,
  p_blowout20
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = DATA / "v2"
ROTATION_MIN = 18.0
MAX_DAYS = 21
ALPHA = 1 - 0.5 ** (1 / 10)          # online EWM of minutes, halflife 10 games

BLOWOUT_COLS = ["exp_margin", "abs_exp_margin", "exp_total", "p_blowout20"]
PLAYER_COLS = ["min_last1", "min_avg3", "min_ewm3", "min_ewm5", "min_ewm_prior", "min_ewm20",
               "min_sd10", "min_max10", "min_season_prior", "games_prior", "games_season_prior",
               "start_ewm5", "started_last", "foul_pm20", "pts_ewm10", "fga_pm20"]
AVAIL_COLS = ["missed_before", "last_absence_len", "games_since_return", "prev_status",
              "games_with_team", "rest_days_player"]
MATES_COLS = ["mates_supply", "mates_missing_rot", "mates_missing_n", "opp_missing_rot"]
CONTEXT_COLS = ["is_home", "rest_capped", "b2b", "opp_b2b", "team_game_num"]
FEATURES = PLAYER_COLS + AVAIL_COLS + MATES_COLS + CONTEXT_COLS + BLOWOUT_COLS + ["pos"]
# Season-boundary and aging features (experiment 2). Kept separate so FEATURES stays the baseline.
SEASON_COLS = ["min_ewm5_season", "min_avg_last_season", "games_last_season", "min_late_last_season",
               "min_yoy_change", "is_new_season_team"]
AGE_COLS = ["age", "years_since_draft", "draft_pick"]
FEATURES_PLUS = FEATURES + SEASON_COLS + AGE_COLS
# End-of-season / standings features (experiment 3), from games on EARLIER dates of the same season.
EOS_COLS = ["win_pct", "games_remaining", "conf_rank", "gap6", "gap10", "gap6_per_rem",
            "gap10_per_rem", "opp_win_pct", "opp_gap10"]
FEATURES_EOS = FEATURES_PLUS + EOS_COLS

# The 30 franchises (ESPN team_id 1-30). ESPN also labels All-Star / Rising Stars exhibitions as
# regular season (team_ids 31, 32, 111353, ...); those rows are dropped.
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NY", "ORL", "PHI",
        "TOR", "WSH"}
WEST = {"DAL", "DEN", "GS", "HOU", "LAC", "LAL", "MEM", "MIN", "NO", "OKC", "PHX", "POR", "SAC",
        "SA", "UTAH"}
SCHEDULED_GAMES = {2021: 72}        # games per team scheduled before the season; default 82


def load_raw() -> pd.DataFrame:
    files = sorted((DATA / "raw").glob("player_box_*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = df[df["season_type"] == 2].copy()
    df = df.dropna(subset=["athlete_id", "team_id", "opponent_team_id", "game_id", "game_date_time"])
    for c in ["athlete_id", "team_id", "opponent_team_id", "game_id", "season"]:
        df[c] = pd.to_numeric(df[c]).astype("int64")
    for c in ["minutes", "points", "field_goals_attempted", "fouls"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["game_date_time"] = pd.to_datetime(df["game_date_time"], utc=True)
    df["game_date"] = df["game_date_time"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    dnp = df["did_not_play"].fillna(False).astype(bool)
    df["played"] = (~dnp) & (df["minutes"].fillna(0) > 0) & df["points"].notna()
    # Live/replay: a scheduled row (game not played yet, outcomes blank) is treated as an expected appearance,
    # so it gets a feature row. Its blank outcomes only reach later games, which do not exist yet.
    df["scheduled"] = df["scheduled"].fillna(False).astype(bool) if "scheduled" in df else False
    df["played"] = df["played"] | df["scheduled"]
    df["starter_f"] = df["starter"].fillna(False).astype(bool).astype("float64")
    df["reason"] = df["reason"].astype(str).str.upper()
    real = df["team_id"].between(1, 30) & df["opponent_team_id"].between(1, 30)
    df = df[real]
    df = df.drop_duplicates(["game_id", "athlete_id"])
    return df.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)


def prev_date_mean(values: pd.Series, dates: pd.Series, window: int, min_periods: int) -> pd.Series:
    """League-level rolling mean over the last `window` rows (rows sorted by time), as of the END of the PREVIOUS
    date: same-day games, even earlier tip-offs, are excluded because a live system does not have them at its
    decision hour. Rows with NaN values (scheduled games) are skipped by the mean."""
    r = values.rolling(window, min_periods=min_periods).mean()
    last = r.groupby(dates.to_numpy()).tail(1)
    by_date = pd.Series(last.to_numpy(), index=dates.loc[last.index].to_numpy()).shift(1)
    return pd.Series(dates.map(by_date).to_numpy(), index=values.index, dtype="float64")


def team_game_index(df: pd.DataFrame) -> pd.DataFrame:
    tg = (df.drop_duplicates(["game_id", "team_id"])[["game_id", "team_id", "game_date_time"]]
            .sort_values(["game_date_time", "game_id"]))
    tg["tg_idx"] = tg.groupby("team_id").cumcount()
    return tg[["game_id", "team_id", "tg_idx"]]


def standings(df: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, team_id): standings as of the START of the game's date, i.e. using only games
    on earlier dates of the same season. gap6 / gap10 are games of cushion above the 7th / 11th
    place team (positive = inside the line) or games behind 6th / 10th (negative = outside)."""
    tg = (df.drop_duplicates(["game_id", "team_id"])
            [["season", "game_id", "game_date", "team_id", "opponent_team_id", "team_abbreviation",
              "team_score", "opponent_team_score"]].copy())
    tg["team_abbreviation"] = tg["team_abbreviation"].astype(str)
    conf = {}
    for t, a in tg.drop_duplicates("team_id")[["team_id", "team_abbreviation"]].itertuples(index=False):
        conf[t] = "E" if a in EAST else ("W" if a in WEST else None)
    assert all(v is not None for v in conf.values()), f"unmapped team: {conf}"
    tg["win"] = (pd.to_numeric(tg["team_score"], errors="coerce").astype("float64")
                 > pd.to_numeric(tg["opponent_team_score"], errors="coerce").astype("float64")).astype(int)
    tg = tg.sort_values(["game_date", "game_id"])

    recs = []
    for season, gs in tg.groupby("season", sort=True):
        sched = SCHEDULED_GAMES.get(int(season), 82)
        w = {t: 0 for t in conf}
        l = {t: 0 for t in conf}
        for date, gd in gs.groupby("game_date", sort=True):
            # Snapshot BEFORE this date's games are added.
            snap = {}
            for c in ("E", "W"):
                teams = [t for t in conf if conf[t] == c]
                pct = {t: (w[t] / (w[t] + l[t]) if w[t] + l[t] else 0.5) for t in teams}
                order = sorted(teams, key=lambda t: (-pct[t], -(w[t] - l[t])))
                for rank, t in enumerate(order, 1):
                    def gb(a, b):                 # games team a is ahead of team b
                        return ((w[a] - w[b]) + (l[b] - l[a])) / 2.0
                    gap6 = gb(t, order[6]) if rank <= 6 else -gb(order[5], t)
                    gap10 = gb(t, order[10]) if rank <= 10 else -gb(order[9], t)
                    rem = max(sched - w[t] - l[t], 1)
                    snap[t] = (pct[t], float(sched - w[t] - l[t]), float(rank), gap6, gap10,
                               gap6 / rem, gap10 / rem, w[t] + l[t])
            for r in gd.itertuples(index=False):
                recs.append((r.game_id, r.team_id) + snap[r.team_id])
            for r in gd.itertuples(index=False):           # update after recording
                if r.win:
                    w[r.team_id] += 1
                else:
                    l[r.team_id] += 1
    st = pd.DataFrame(recs, columns=["game_id", "team_id", "win_pct", "games_remaining", "conf_rank",
                                     "gap6", "gap10", "gap6_per_rem", "gap10_per_rem", "gp_chk"])

    # Leakage check: recompute games played for a random sample by brute force (earlier dates only).
    chk = st.merge(tg[["game_id", "team_id", "season", "game_date"]], on=["game_id", "team_id"])
    for r in chk.sample(300, random_state=0).itertuples(index=False):
        n = int(((tg["team_id"] == r.team_id) & (tg["season"] == r.season)
                 & (tg["game_date"] < r.game_date)).sum())
        assert n == r.gp_chk, f"standings leak/mismatch at game {r.game_id}: {n} vs {r.gp_chk}"
    st = st.drop(columns="gp_chk")
    opp = st[["game_id", "team_id", "win_pct", "gap10"]].rename(
        columns={"team_id": "opponent_team_id", "win_pct": "opp_win_pct", "gap10": "opp_gap10"})
    st = st.merge(tg[["game_id", "team_id", "opponent_team_id"]], on=["game_id", "team_id"])
    return st.merge(opp, on=["game_id", "opponent_team_id"], how="left").drop(columns="opponent_team_id")


def player_history(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = p.groupby("athlete_id", sort=False)
    for c in ["minutes", "starter_f", "fouls", "points", "field_goals_attempted"]:
        p[f"_p_{c}"] = g[c].shift(1)
    g = p.groupby("athlete_id", sort=False)

    def ewm(c, hl, mp=3):
        return g[f"_p_{c}"].transform(lambda s: s.ewm(halflife=hl, min_periods=mp).mean())

    p["min_last1"] = p["_p_minutes"]
    p["min_avg3"] = g["_p_minutes"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    p["min_ewm3"] = ewm("minutes", 3)
    p["min_ewm5"] = ewm("minutes", 5)
    p["min_ewm_prior"] = ewm("minutes", 10)          # same definition as v1's eligibility filter
    p["min_ewm20"] = ewm("minutes", 20)
    p["min_sd10"] = g["_p_minutes"].transform(lambda s: s.rolling(10, min_periods=5).std())
    p["min_max10"] = g["_p_minutes"].transform(lambda s: s.rolling(10, min_periods=3).max())
    p["games_prior"] = g.cumcount()
    gs = p.groupby(["athlete_id", "season"], sort=False)
    p["games_season_prior"] = gs.cumcount()
    p["min_season_prior"] = gs["minutes"].transform(lambda s: s.shift(1).expanding().mean())
    p["start_ewm5"] = ewm("starter_f", 5, mp=1)
    p["started_last"] = p["_p_starter_f"]
    m20 = ewm("minutes", 20).replace(0, np.nan)
    p["foul_pm20"] = ewm("fouls", 20) / m20
    p["fga_pm20"] = ewm("field_goals_attempted", 20) / m20
    p["pts_ewm10"] = ewm("points", 10)
    p["rest_days_player"] = (p["game_date"] - g["game_date"].shift(1)).dt.days
    p["games_with_team"] = p.groupby(["athlete_id", "team_id"], sort=False).cumcount()
    return p.drop(columns=[c for c in p.columns if c.startswith("_p_")])


def season_split(p: pd.DataFrame) -> pd.DataFrame:
    """Separate current-season history from a summary of the player's previous seasons, so the
    model can decide how much last season still counts. All inputs are from completed seasons or
    from earlier games this season."""
    p = p.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    gs = p.groupby(["athlete_id", "season"], sort=False)
    p["min_ewm5_season"] = gs["minutes"].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())

    ps = (p.groupby(["athlete_id", "season"])
            .agg(min_avg=("minutes", "mean"), games=("minutes", "size"),
                 min_late=("minutes", lambda s: s.tail(20).mean()),
                 last_team=("team_id", "last"))
            .reset_index().sort_values(["athlete_id", "season"]))
    g = ps.groupby("athlete_id")
    prev = pd.DataFrame({
        "athlete_id": ps["athlete_id"], "season": ps["season"] + 1,      # attach to the NEXT season
        "min_avg_last_season": ps["min_avg"], "games_last_season": ps["games"],
        "min_late_last_season": ps["min_late"],
        "min_yoy_change": ps["min_avg"] - g["min_avg"].shift(1).where(g["season"].shift(1) == ps["season"] - 1),
        "_last_team": ps["last_team"]})
    p = p.merge(prev, on=["athlete_id", "season"], how="left")
    p["games_last_season"] = p["games_last_season"].fillna(0)
    # Playing for a different team than at the end of last season (off-season move).
    p["is_new_season_team"] = np.where(p["_last_team"].isna(), np.nan,
                                       (p["_last_team"] != p["team_id"]).astype(float))
    return p.drop(columns="_last_team")


def bio(p: pd.DataFrame) -> pd.DataFrame:
    """Age on game day from date of birth (fixed, so no leakage), draft pick, years since draft.
    ESPN's own age / experience columns are snapshot values as of today, so they are NOT used."""
    path = OUT / "player_core_raw.parquet"
    if not path.exists():
        from sportsdataverse.nba import load_nba_player_core
        raw = load_nba_player_core(seasons=list(range(2016, 2027)), return_as_pandas=True)
        raw.to_parquet(path, index=False)
    raw = pd.read_parquet(path, columns=["athlete_id", "season", "date_of_birth", "draft_year",
                                         "draft_selection"])
    raw = raw.sort_values("season").drop_duplicates("athlete_id", keep="last")
    raw["athlete_id"] = raw["athlete_id"].astype("int64")
    raw["dob"] = pd.to_datetime(raw["date_of_birth"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    p = p.merge(raw[["athlete_id", "dob", "draft_year", "draft_selection"]], on="athlete_id", how="left")
    p["age"] = (p["game_date"] - p["dob"]).dt.days / 365.25
    p["draft_pick"] = pd.to_numeric(p["draft_selection"]).astype("float64").fillna(61.0)   # 61 = undrafted
    p.loc[p["dob"].isna(), "draft_pick"] = np.nan                                           # no bio at all
    p["years_since_draft"] = (p["season"] - 1) - pd.to_numeric(p["draft_year"]).astype("float64")
    p.loc[p["years_since_draft"] < 0, "years_since_draft"] = np.nan    # bad ESPN record (1 player)
    return p.drop(columns=["dob", "draft_year", "draft_selection"])


def availability(p: pd.DataFrame, df: pd.DataFrame, tgi: pd.DataFrame) -> pd.DataFrame:
    """Games missed before this one, the absence history, and status in the previous team game."""
    p = p.merge(tgi, on=["game_id", "team_id"], how="left")
    p = p.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = p.groupby("athlete_id", sort=False)
    prev_team = g["team_id"].shift(1)
    prev_idx = g["tg_idx"].shift(1)
    same = prev_team == p["team_id"]
    p["missed_before"] = (p["tg_idx"] - prev_idx - 1).where(same)
    # First game for a new team: unknown gap; treat as an absence event of unknown length.
    event = (p["missed_before"].fillna(1) >= 1) & prev_team.notna()
    p["_absence"] = p["missed_before"].where(event)
    p["last_absence_len"] = g["_absence"].transform(lambda s: s.ffill()).fillna(0)
    grp = event.astype(int).groupby(p["athlete_id"]).cumsum()
    p["games_since_return"] = p.groupby([p["athlete_id"], grp]).cumcount()
    p.loc[grp == 0, "games_since_return"] = p.loc[grp == 0, "games_prior"]    # never absent yet

    # Status in the previous team game.
    rows = df[["game_id", "team_id", "athlete_id", "played", "reason"]].merge(
        tgi, on=["game_id", "team_id"], how="left")
    rows["status"] = np.where(rows["played"], 0,
                              np.where(rows["reason"].str.contains("COACH"), 1, 2))
    rows["tg_idx"] = rows["tg_idx"] + 1                  # becomes "previous game" for the next one
    p = p.merge(rows[["team_id", "athlete_id", "tg_idx", "status"]], on=["team_id", "athlete_id", "tg_idx"],
                how="left")
    p["prev_status"] = p["status"].fillna(3).astype("float64")
    p.loc[p["tg_idx"] == 0, "prev_status"] = np.nan        # team's first game in the data
    return p.drop(columns=["status", "_absence"])


def teammate_supply(df: pd.DataFrame) -> pd.DataFrame:
    """Per played player-game: teammates' minutes supply and missing rotation minutes, as of the
    team's PREVIOUS game. State is updated only after a game's values are recorded."""
    ewm = {}                         # athlete -> online EWM minutes through his latest game
    last_team, last_date = {}, {}
    roster = defaultdict(set)        # team -> athletes whose latest game was for that team
    prev_played = {}                 # team -> set of athletes who played in its previous game
    team_missing = {}                # (game_id, team_id) -> missing rotation minutes
    recs = []
    for gid, g in df.groupby("game_id", sort=False):
        date = g["game_date"].iloc[0]
        teams = g["team_id"].unique()
        snapshot = {}
        for tm in teams:
            sp = prev_played.get(tm, set())
            supply = sum(ewm[j] for j in sp)
            miss = [j for j in roster[tm] if j not in sp and ewm[j] >= ROTATION_MIN
                    and (date - last_date[j]).days <= MAX_DAYS]
            snapshot[tm] = (sp, supply, miss)
            team_missing[(gid, tm)] = sum(ewm[j] for j in miss)
        for tm in teams:
            sp, supply, miss = snapshot[tm]
            opp = [t for t in teams if t != tm]
            opp_miss = team_missing[(gid, opp[0])] if opp else np.nan
            for aid in g.loc[(g["team_id"] == tm) & g["played"], "athlete_id"]:
                own = ewm.get(aid, 0.0)
                recs.append((gid, aid,
                             supply - (own if aid in sp else 0.0),
                             sum(ewm[j] for j in miss if j != aid),
                             float(sum(1 for j in miss if j != aid)),
                             opp_miss))
        # Update state after recording.
        for tm in teams:
            pl = g[(g["team_id"] == tm) & g["played"]]
            prev_played[tm] = set(pl["athlete_id"])
            for aid, mins in zip(pl["athlete_id"], pl["minutes"]):
                old_team = last_team.get(aid)
                if old_team is not None and old_team != tm:
                    roster[old_team].discard(aid)
                ewm[aid] = mins if aid not in ewm else ALPHA * mins + (1 - ALPHA) * ewm[aid]
                last_team[aid], last_date[aid] = tm, date
                roster[tm].add(aid)
    return pd.DataFrame(recs, columns=["game_id", "athlete_id", "mates_supply", "mates_missing_rot",
                                       "mates_missing_n", "opp_missing_rot"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    print(f"Raw regular-season rows: {len(df):,} ({int(df['played'].sum()):,} played)")
    tgi = team_game_index(df)

    p = df[df["played"]].copy()
    p = player_history(p)
    p = season_split(p)
    p = bio(p)
    p = availability(p, df, tgi)
    mates = teammate_supply(df)
    p = p.merge(mates, on=["game_id", "athlete_id"], how="left")

    ts = pd.read_parquet(OUT / "team_strength.parquet")
    ctx = ts[["game_id", "team_id", "is_home", "rest_capped", "b2b", "opp_b2b", "team_game_num"]
             + BLOWOUT_COLS]
    p = p.merge(ctx, on=["game_id", "team_id"], how="left")
    p = p.merge(standings(df), on=["game_id", "team_id"], how="left")
    print("Standings leakage check passed (300 random team-games recomputed from earlier dates).")
    p["pos"] = p["athlete_position_abbreviation"].astype(str)

    keep = (["season", "game_id", "game_date", "game_date_time", "athlete_id", "athlete_display_name",
             "team_id", "opponent_team_id", "minutes", "points", "starter_f"]
            + [c for c in FEATURES_EOS])
    out = p[keep].copy()
    out["pos"] = out["pos"].astype("category")
    for c in FEATURES_EOS:
        if c != "pos":
            out[c] = out[c].astype("float64")
    out["minutes"] = out["minutes"].astype("float64")
    out.attrs = {}
    out.to_parquet(OUT / "minutes_features.parquet", index=False)
    print(f"Wrote {OUT / 'minutes_features.parquet'}: {len(out):,} rows, {len(FEATURES)} features")

    ev = out[(out["min_ewm_prior"] >= 15) & (out["games_prior"] >= 10)]
    print(f"Rows in the v1 evaluation universe: {len(ev):,}")
    print("\nShare missing (evaluation universe):")
    print(ev[FEATURES_EOS].isna().mean().round(3)[lambda s: s > 0].to_string())
    ev = ev.assign(d_min=ev["minutes"] - ev["min_ewm_prior"])
    print("\nSanity: actual minus EWM minutes by games_since_return (first games back should be low):")
    print(ev.groupby(ev["games_since_return"].clip(upper=5))["d_min"].agg(["count", "mean"]).round(2).to_string())
    print("\nby prev_status (0 played, 1 coach DNP, 2 other DNP, 3 not listed):")
    print(ev.groupby("prev_status")["d_min"].agg(["count", "mean"]).round(2).to_string())
    print("\nby missing rotation minutes among teammates:")
    print(ev.groupby(pd.cut(ev["mates_missing_rot"], [-1, 0, 20, 40, 80, 300]), observed=True)["d_min"]
            .agg(["count", "mean"]).round(2).to_string())
    early = ev[ev["games_season_prior"] < 10]
    print("\nFirst 10 games of a season: actual minus EWM minutes by age band:")
    print(early.groupby(pd.cut(early["age"], [18, 22, 25, 28, 31, 34, 45]), observed=True)["d_min"]
            .agg(["count", "mean"]).round(2).to_string())
    late = ev[ev["games_remaining"] <= 15]
    print("\nLast 15 games of the season, starters (start_ewm5 >= 0.8): actual minus EWM minutes by gap10")
    print("(negative gap10 = out of the play-in race, large positive = safely in):")
    ls = late[late["start_ewm5"] >= 0.8]
    print(ls.groupby(pd.cut(ls["gap10"], [-60, -8, -3, 0, 3, 8, 60]), observed=True)["d_min"]
            .agg(["count", "mean"]).round(2).to_string())
    print("\nby |expected margin| (starters only, start_ewm5 >= 0.8):")
    st = ev[ev["start_ewm5"] >= 0.8]
    print(st.groupby(pd.cut(st["abs_exp_margin"], [0, 3, 6, 9, 12, 40]), observed=True)["d_min"]
            .agg(["count", "mean"]).round(2).to_string())


if __name__ == "__main__":
    main()
