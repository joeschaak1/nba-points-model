"""Pre-game availability features from the official NBA injury reports (real-time version of oracle_abs).

For each game, the snapshot is the latest collected report on the game date whose header time plus PUBLISH_LAG
is no later than the decision hour D = (tip-off - LEAD minutes) rounded down to the hour: the same decision
time as the Kalshi maker simulation and the live system. With every report collected
(injury_reports_collect_all.py) this is the newest public report at D. Games with no such report (early
tip-offs, missing files, dates before the archive starts in Dec 2018) get NaN features.

Rotation definition as in v1 teammate_availability.py: a player's latest game was for this team, his
EWM minutes (halflife 10 games) >= 18, last game within 21 days. State updates only after a game is
recorded, so nothing leaks; the report itself is pre-game by construction.

Columns (team = player's team, opp_ = opponent):
  inj_avail          1 if a report snapshot exists for the game (else every feature is NaN)
  inj_self           the player's own listed status: 0 not listed/available, 1 probable, 2 questionable,
                     3 doubtful, 4 out
  inj_out_n/min/pts/fga/max_min   rotation teammates listed out or doubtful
  inj_newout_n/min   ... of whom played the team's previous game (news since last game)
  inj_q_n/min/pts    rotation teammates listed questionable
  inj_ret_n/min      rotation teammates who missed the team's previous game but are not listed out or
                     doubtful (likely returning)
  opp_inj_out_min, opp_inj_out_pts, opp_inj_q_min, opp_inj_ret_min

    python injury_features.py      # needs data/v2/injury_reports.parquet; writes data/v2/injury_features.parquet
"""
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA, OUT = Path("data"), Path("data/v2")
LEAD = 60                                    # decision hour D = floor_hour(tip - LEAD minutes)
PUBLISH_LAG = 15                             # minutes between a report's header time and its PDF being online
ROTATION_MIN, MAX_DAYS = 18.0, 21
ALPHA = 1 - 0.5 ** (1 / 10)
SEASONS = range(2019, 2027)
NBA2ESPN = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH"}
CODE = {"Available": 0, "Probable": 1, "Questionable": 2, "Doubtful": 3, "Out": 4}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
TEAM_COLS = ["inj_out_n", "inj_out_min", "inj_out_pts", "inj_out_fga", "inj_out_max_min", "inj_newout_n",
             "inj_newout_min", "inj_q_n", "inj_q_min", "inj_q_pts", "inj_ret_n", "inj_ret_min"]
OPP_COLS = ["opp_inj_out_min", "opp_inj_out_pts", "opp_inj_q_min", "opp_inj_ret_min"]
INJ_COLS = ["inj_avail", "inj_self"] + TEAM_COLS + OPP_COLS


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    toks = re.sub(r"[^a-z ]", " ", s.replace("-", " ").replace(".", "")).split()
    return "".join(t for t in toks if t not in SUFFIXES)


def report_name(s):
    last, _, first = s.partition(",")
    return norm(f"{first} {last}"), norm(last), norm(first)[:1]


def snapshots(games, cutoff=None):
    """games: one row per game (game_id, date, tip_et). Returns game_id -> report file (or absent)."""
    rep = pd.read_parquet(OUT / "injury_reports.parquet", columns=["file", "report_ts"]).drop_duplicates("file")
    rep = rep.dropna(subset=["report_ts"])
    if cutoff is not None:
        rep = rep[rep["report_ts"] < cutoff]
    rep["date"] = rep["report_ts"].dt.normalize()
    out = {}
    by_date = {d: g.sort_values("report_ts") for d, g in rep.groupby("date")}
    for gid, d, tip in zip(games["game_id"], games["date"], games["tip_et"]):
        g = by_date.get(d)
        if g is None:
            continue
        D = (tip - pd.Timedelta(minutes=LEAD)).floor("h")
        ok = g[g["report_ts"] + pd.Timedelta(minutes=PUBLISH_LAG) <= D]
        if len(ok):
            out[gid] = ok["file"].iloc[-1]
    return out


def build(cutoff=None):
    """All features; with cutoff, pretend no game, box score or report exists on or after it."""
    pg = pd.read_parquet(DATA / "player_games_all.parquet",
                         columns=["game_id", "season", "game_date", "game_date_time", "athlete_id",
                                  "athlete_display_name", "team_id", "team_abbreviation", "opponent_team_id",
                                  "minutes", "points", "field_goals_attempted"])
    pg = pg[pg["season"].isin(SEASONS) & pg["team_id"].between(1, 30)].copy()
    if cutoff is not None:
        pg = pg[pg["game_date"] < cutoff].copy()
    for c in ["minutes", "points", "field_goals_attempted"]:
        pg[c] = pd.to_numeric(pg[c]).astype("float64").fillna(0.0)
    pg["tip_et"] = pg["game_date_time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    pg = pg.sort_values(["game_date_time", "game_id", "team_id"]).reset_index(drop=True)

    # Rosters for name matching: everyone in the raw box scores (incl. did-not-play rows), by team-season.
    raw = pd.concat([pd.read_parquet(DATA / "raw" / f"player_box_{s}.parquet",
                                     columns=["season", "season_type", "game_date", "team_id", "athlete_id", "athlete_display_name"])
                     for s in SEASONS])
    if cutoff is not None:
        raw = raw[pd.to_datetime(raw["game_date"]) < cutoff]
    raw = raw[raw["season_type"] == 2].copy()
    raw["game_date"] = pd.to_datetime(raw["game_date"])
    # first box-score appearance (incl. did-not-play rows) per team-season: a report name may only match a
    # player who had already appeared for that team by the game date, so later roster moves cannot change it
    raw = raw.sort_values("game_date").drop_duplicates(["season", "team_id", "athlete_id"])
    roster = defaultdict(list)                   # (season, team_id) -> [(full, last, initial, athlete_id, first_date)]
    for s, t, a, n, d0 in zip(raw["season"], raw["team_id"], raw["athlete_id"], raw["athlete_display_name"],
                              raw["game_date"]):
        parts = str(n).split()
        roster[(s, t)].append((norm(n), norm(" ".join(parts[1:])), norm(parts[0])[:1], a, d0))

    games = pg.drop_duplicates("game_id")[["game_id", "season", "game_date", "tip_et"]].copy()
    games["date"] = games["tip_et"].dt.normalize()
    snap = snapshots(games, cutoff)
    print(f"games {len(games):,}, with a usable report snapshot {len(snap):,} ({len(snap) / len(games):.1%})")

    # Report rows -> (game_id, athlete_id) -> status code, for the chosen snapshot only.
    rep = pd.read_parquet(OUT / "injury_reports.parquet")
    if cutoff is not None:
        rep = rep[rep["report_ts"] < cutoff]
    rep = rep[rep["file"].isin(set(snap.values()))]
    teams = pg.drop_duplicates(["game_id", "team_id"])[["game_id", "season", "game_date", "team_id", "team_abbreviation"]]
    gkey = {}                                     # (file, date, espn abbr) -> (game_id, season, team_id)
    for gid, s, d, t, ab in zip(teams["game_id"], teams["season"], teams["game_date"], teams["team_id"],
                                teams["team_abbreviation"]):
        if gid in snap:
            gkey[(snap[gid], d, ab)] = (gid, s, t)
    status, n_rows, n_unmatched_game, unmatched = {}, 0, 0, []
    for f, d, mu, pl, st in zip(rep["file"], rep["game_date"], rep["matchup"], rep["player_text"], rep["status"]):
        if not isinstance(mu, str) or "@" not in mu:
            continue
        n_rows += 1
        cands = [gkey.get((f, d, NBA2ESPN.get(a, a))) for a in mu.split("@")]
        cands = [c for c in cands if c]
        if not cands:
            n_unmatched_game += 1
            continue
        full, last, ini = report_name(pl)
        hits = {(c[0], r[3]) for c in cands for r in roster[(c[1], c[2])] if r[0] == full and r[4] <= d}
        if not hits:
            hits = {(c[0], r[3]) for c in cands for r in roster[(c[1], c[2])]
                    if r[1] == last and r[2] == ini and r[4] <= d}
        if len({h[1] for h in hits}) == 1:
            k = next(iter(hits))
            status[k] = max(status.get(k, 0), CODE[st])
        else:
            unmatched.append((f, mu, pl, len(hits)))
    print(f"report rows {n_rows:,}: game not found {n_unmatched_game:,}, name unmatched/ambiguous {len(unmatched):,}, "
          f"matched {len(status):,}")
    if unmatched:
        print("examples:", unmatched[:12])

    # Online loop over team-games.
    state, rost, tcount, recs = {}, defaultdict(set), defaultdict(int), []
    for gid, g in pg.groupby("game_id", sort=False):
        t0, has = g["tip_et"].iloc[0], gid in snap
        pending, team_feats = [], {}
        for tm, gt in g.groupby("team_id"):
            v = dict.fromkeys(TEAM_COLS, 0.0)
            for pid in rost[tm]:
                s = state[pid]
                if s["min"] < ROTATION_MIN or (t0 - s["t"]).days > MAX_DAYS:
                    continue
                code = status.get((gid, pid), 0)
                played_prev = s["gidx"] == tcount[tm] - 1
                if code >= 3:
                    v["inj_out_n"] += 1; v["inj_out_min"] += s["min"]; v["inj_out_pts"] += s["pts"]
                    v["inj_out_fga"] += s["fga"]; v["inj_out_max_min"] = max(v["inj_out_max_min"], s["min"])
                    if played_prev:
                        v["inj_newout_n"] += 1; v["inj_newout_min"] += s["min"]
                elif not played_prev:
                    v["inj_ret_n"] += 1; v["inj_ret_min"] += s["min"]
                if code == 2:
                    v["inj_q_n"] += 1; v["inj_q_min"] += s["min"]; v["inj_q_pts"] += s["pts"]
            team_feats[tm] = v
            pending.append((tm, gt))
        for tm, gt in pending:
            v = team_feats[tm]
            o = next((team_feats[x] for x in team_feats if x != tm), dict.fromkeys(TEAM_COLS, 0.0))
            for pid in gt["athlete_id"]:
                r = {"game_id": gid, "athlete_id": pid, "inj_avail": float(has)}
                if has:
                    r["inj_self"] = float(status.get((gid, pid), 0))
                    r.update(v)
                    r.update({"opp_inj_out_min": o["inj_out_min"], "opp_inj_out_pts": o["inj_out_pts"],
                              "opp_inj_q_min": o["inj_q_min"], "opp_inj_ret_min": o["inj_ret_min"]})
                recs.append(r)
        for tm, gt in pending:                   # state update after the game is recorded
            gidx = tcount[tm]
            for pid, mins, pts, fga in zip(gt["athlete_id"], gt["minutes"], gt["points"], gt["field_goals_attempted"]):
                s = state.get(pid)
                if s is None:
                    s = state[pid] = {"min": mins, "pts": pts, "fga": fga}
                else:
                    s["min"] += ALPHA * (mins - s["min"]); s["pts"] += ALPHA * (pts - s["pts"])
                    s["fga"] += ALPHA * (fga - s["fga"])
                    if s["team"] != tm:
                        rost[s["team"]].discard(pid)
                s["team"], s["t"], s["gidx"] = tm, t0, gidx
                rost[tm].add(pid)
            tcount[tm] += 1

    df = pd.DataFrame.from_records(recs)
    for c in INJ_COLS:
        if c not in df:
            df[c] = np.nan
        df[c] = df[c].astype("float64")
    df.loc[df["inj_avail"] == 0, INJ_COLS[1:]] = np.nan
    df[["game_id", "athlete_id"]] = df[["game_id", "athlete_id"]].astype("int64")
    df = df[["game_id", "athlete_id"] + INJ_COLS]
    assert not df.duplicated(["game_id", "athlete_id"]).any()
    df.attrs = {}
    return df


def leak_check(full):
    """Rebuild with everything on or after a cutoff removed; earlier rows must be identical."""
    keys = pd.read_parquet(DATA / "player_games_all.parquet", columns=["game_id", "athlete_id", "game_date"])
    keys[["game_id", "athlete_id"]] = keys[["game_id", "athlete_id"]].astype("int64")
    for cut in ["2021-02-01", "2023-12-15"]:
        cut = pd.Timestamp(cut)
        trunc = build(cut)
        a = full.merge(keys, on=["game_id", "athlete_id"])
        a = a[a["game_date"] < cut].drop(columns="game_date")
        m = a.merge(trunc, on=["game_id", "athlete_id"], suffixes=("", "_t"), validate="one_to_one")
        assert len(m) == len(a) == len(trunc), (len(m), len(a), len(trunc))
        x, y = m[INJ_COLS].to_numpy(), m[[f"{c}_t" for c in INJ_COLS]].to_numpy()
        same_nan = bool((np.isnan(x) == np.isnan(y)).all())
        diff = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        print(f"leakage check (truncate at {cut.date()}): {len(m):,} rows, max abs difference {diff:.2e}, "
              f"NaN pattern same: {same_nan}")
        assert diff == 0 and same_nan


def main():
    df = build()
    df.to_parquet(OUT / "injury_features.parquet", index=False)
    a = df[df["inj_avail"] == 1]
    print(f"wrote {len(df):,} player-games, {len(a):,} with a report; own status of players who played: "
          f"{a['inj_self'].value_counts().sort_index().to_dict()}")
    print(a[TEAM_COLS + OPP_COLS].describe().T[["mean", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
    leak_check(pd.read_parquet(OUT / "injury_features.parquet"))
