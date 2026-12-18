"""
Step 4: teammate / opponent availability features, then re-run the minutes diagnostic.

Run (after features_and_baselines.py):  python teammate_availability.py

Reads:   data/raw/player_box_<season>.parquet   (raw pulls, INCLUDING did-not-play rows)
         data/features.parquet
Writes:  data/team_availability.parquet          one row per team-game
         data/features_v2.parquet                features.parquet + availability columns

Definition. Before each team-game, a player counts as ABSENT if
  - his most recent game was for this team (so traded-away players drop out),
  - his EWM minutes as of that game were >= ROTATION_MIN (a real rotation player),
  - his last game was within MAX_DAYS (a short window, so waived / long-term-out /
    departed players stop counting after a few weeks),
  - and he did not play in this game (DNP or not in the box score).
All state is updated only AFTER a game's features are recorded, so nothing leaks.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from features_and_baselines import (
    MIN_GAMES_PRIOR, MIN_THRESHOLD, QS, TEST_SEASONS, pinball, quantile_forecast,
)
from oracle_minutes_diagnostic import fit_predict_minutes

DATA = Path("data")
ROTATION_MIN = 18.0
MAX_DAYS = 21
AUDIT_N = 8                      # random team-games printed for a manual check
ALPHA = 1 - 0.5 ** (1 / 10)      # online EWM, halflife 10 games (adjust=False style)

AVAIL_COLS = ["absent_n", "absent_min", "absent_pts", "absent_fga", "absent_max_min",
              "new_absent_n", "new_absent_min", "new_absent_pts"]


# ------------------------------------------------------------ build features
def load_raw() -> pd.DataFrame:
    files = sorted((DATA / "raw").glob("player_box_*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = df[df["season_type"] == 2].copy()
    df = df.dropna(subset=["athlete_id", "team_id", "opponent_team_id", "game_id", "game_date_time"])
    for c in ["athlete_id", "team_id", "opponent_team_id", "game_id"]:
        df[c] = pd.to_numeric(df[c]).astype("int64")
    df["athlete_display_name"] = df["athlete_display_name"].astype(str)
    df["team_abbreviation"] = df["team_abbreviation"].astype(str)
    for c in ["minutes", "points", "field_goals_attempted"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["game_date_time"] = pd.to_datetime(df["game_date_time"], utc=True)
    dnp = df["did_not_play"].fillna(False).astype(bool)
    df["played"] = (~dnp) & (df["minutes"].fillna(0) > 0) & df["points"].notna()
    df = df.sort_values(["game_date_time", "game_id"]).reset_index(drop=True)
    return df


def build_team_availability(df: pd.DataFrame) -> pd.DataFrame:
    state = {}                        # athlete_id -> last known state
    roster = defaultdict(set)         # team_id -> athletes whose latest game was for that team
    tcount = defaultdict(int)         # team_id -> games processed so far
    records = []

    for gid, g in df.groupby("game_id", sort=False):
        t0 = g["game_date_time"].iloc[0]
        pending = []
        for tm in g["team_id"].unique():
            gt = g[g["team_id"] == tm]
            played = gt[gt["played"]]
            played_ids = set(played["athlete_id"])

            n = m = p = f = mx = 0.0
            nn = nm = npts = 0.0
            who = []
            for pid in roster[tm]:
                if pid in played_ids:
                    continue
                s = state[pid]
                if s["min"] < ROTATION_MIN or (t0 - s["t"]).days > MAX_DAYS:
                    continue
                n += 1; m += s["min"]; p += s["pts"]; f += s["fga"]; mx = max(mx, s["min"])
                who.append((s["min"], f'{s["name"]} ({s["min"]:.0f}m, last {s["t"].date()})'))
                if s["gidx"] == tcount[tm] - 1:         # played this team's previous game
                    nn += 1; nm += s["min"]; npts += s["pts"]

            records.append({
                "game_id": gid, "team_id": tm,
                "date": t0.date(), "team": gt["team_abbreviation"].iloc[0],
                "absent_names": "; ".join(w for _, w in sorted(who, reverse=True)),
                "absent_n": n, "absent_min": m, "absent_pts": p, "absent_fga": f,
                "absent_max_min": mx,
                "new_absent_n": nn, "new_absent_min": nm, "new_absent_pts": npts,
            })
            pending.append((tm, played))

        # Update state only after every team's features for this game are recorded.
        for tm, played in pending:
            gidx = tcount[tm]
            for pid, nm_, mins, pts, fga in zip(played["athlete_id"], played["athlete_display_name"],
                                                played["minutes"], played["points"],
                                                played["field_goals_attempted"]):
                fga = 0.0 if np.isnan(fga) else fga
                s = state.get(pid)
                if s is None:
                    s = {"min": mins, "pts": pts, "fga": fga}
                    state[pid] = s
                else:
                    s["min"] += ALPHA * (mins - s["min"])
                    s["pts"] += ALPHA * (pts - s["pts"])
                    s["fga"] += ALPHA * (fga - s["fga"])
                    if s["team"] != tm:
                        roster[s["team"]].discard(pid)
                s["team"], s["t"], s["gidx"], s["name"] = tm, t0, gidx, nm_
                roster[tm].add(pid)
            tcount[tm] += 1

    return pd.DataFrame.from_records(records)


def attach(feat: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    for c in ["game_id", "team_id", "opponent_team_id"]:
        feat[c] = pd.to_numeric(feat[c]).astype("int64")
    tg = tg[["game_id", "team_id"] + AVAIL_COLS]
    feat = feat.merge(tg, on=["game_id", "team_id"], how="left")
    opp = tg.rename(columns={"team_id": "opponent_team_id",
                             **{c: f"opp_{c}" for c in AVAIL_COLS}})
    feat = feat.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    fill = AVAIL_COLS + [f"opp_{c}" for c in AVAIL_COLS]
    feat[fill] = feat[fill].fillna(0.0)
    return feat


# ------------------------------------------------------------------ evaluate
def evaluate(df: pd.DataFrame):
    for c in ["points", "minutes", "min_ewm_prior", "min_ewm5", "ppm_ewm20", "b3_min_x_rate",
              "rest_days", "is_home", "is_b2b", "season", "games_prior", "pts_ewm10"]:
        df[c] = df[c].astype("float64")
    df["starter_f"] = df["starter"].fillna(False).astype(bool).astype("float64")
    df["rest_capped"] = df["rest_days"].clip(upper=7).fillna(7)
    df["is_b2b"] = df["is_b2b"].fillna(0)
    df["absent_min_x_exp"] = df["absent_min"] * df["min_ewm_prior"] / 30.0

    ok = ((df["min_ewm_prior"] >= MIN_THRESHOLD) & (df["games_prior"] >= MIN_GAMES_PRIOR)
          & df[["min_ewm5", "ppm_ewm20", "b3_min_x_rate"]].notna().all(axis=1))
    ev = df[ok].reset_index(drop=True)

    # Sanity check: do minutes and points actually shift when teammates are out?
    chk = ev.assign(
        absent_bucket=pd.cut(ev["absent_min"], [-0.1, 0.5, 25, 50, 75, 400],
                             labels=["none", "0-25", "25-50", "50-75", "75+"]),
        d_min=ev["minutes"] - ev["min_ewm_prior"],
        d_pts=ev["points"] - ev["pts_ewm10"],
    )
    print("\nActual minus expected, by rotation minutes missing from the player's team:")
    print(chk.groupby("absent_bucket", observed=True)[["d_min", "d_pts"]]
          .agg(["count", "mean"]).round(2).to_string())
    chk["star_out"] = np.where(chk["absent_max_min"] >= 30, "star out (30+ min)", "no star out")
    print("\nSame check, split by whether a 30+ minute player is out:")
    print(chk.groupby("star_out")[["d_min", "d_pts"]].agg(["count", "mean"]).round(2).to_string())

    basic = ["min_ewm5", "min_ewm_prior", "is_b2b", "rest_capped", "is_home"]
    team = ["absent_n", "absent_min", "absent_pts", "absent_max_min", "new_absent_min",
            "absent_min_x_exp", "opp_absent_min", "opp_absent_pts", "opp_absent_max_min"]
    specs = {
        "ols_basic": basic,
        "ols_starter": basic + ["starter_f"],
        "ols_teammates": basic + team,
        "ols_team_starter": basic + team + ["starter_f"],
    }
    names = ["projected"] + list(specs) + ["oracle"]
    qf = {n: [] for n in names}
    mp = {n: [] for n in names}
    ys, seasons, act = [], [], []

    for ts in TEST_SEASONS:
        tr, te = ev[ev["season"] < ts], ev[ev["season"] == ts]
        if len(tr) < 5000 or te.empty:
            continue
        rate_tr, rate_te, y_tr = tr["ppm_ewm20"].to_numpy(), te["ppm_ewm20"].to_numpy(), tr["points"].to_numpy()
        m = {"projected": (tr["min_ewm5"].to_numpy(), te["min_ewm5"].to_numpy()),
             "oracle": (tr["minutes"].to_numpy(), te["minutes"].to_numpy())}
        for n, cols in specs.items():
            m[n] = fit_predict_minutes(tr, te, cols)
        for n in names:
            mtr, mte = m[n]
            qf[n].append(quantile_forecast(mtr * rate_tr, y_tr, mte * rate_te))
            mp[n].append(mte)
        ys.append(te["points"].to_numpy()); seasons.append(te["season"].to_numpy())
        act.append(te["minutes"].to_numpy())

    y, season, act = np.concatenate(ys), np.concatenate(seasons), np.concatenate(act)
    qf = {n: np.vstack(v) for n, v in qf.items()}
    mp = {n: np.concatenate(v) for n, v in mp.items()}

    rows = []
    for n in names:
        rows.append({"model": n,
                     "mean_pinball": np.mean([pinball(y, qf[n][:, i], q) for i, q in enumerate(QS)]),
                     "MAE_points": np.mean(np.abs(y - qf[n][:, 2])),
                     "MAE_minutes": np.mean(np.abs(act - mp[n]))})
    out = pd.DataFrame(rows).set_index("model")
    print("\nOverall:")
    print(out.round(3).to_string())

    base, orc = out.loc["projected", "mean_pinball"], out.loc["oracle", "mean_pinball"]
    print("\nShare of the projected -> oracle pinball gap closed:")
    for n in specs:
        print(f"  {n:18s} {100 * (base - out.loc[n, 'mean_pinball']) / (base - orc):5.1f}%")

    per = pd.DataFrame({n: [np.mean([pinball(y[season == s], qf[n][season == s, i], q)
                                     for i, q in enumerate(QS)]) for s in sorted(set(season))]
                        for n in ["projected", "ols_starter", "ols_teammates", "ols_team_starter", "oracle"]},
                       index=[int(s) for s in sorted(set(season))])
    print("\nMean pinball by test season:")
    print(per.round(3).to_string())


def main():
    raw = load_raw()
    print(f"Raw regular-season player rows (incl. DNP): {len(raw):,}")
    tg = build_team_availability(raw)
    tg.to_parquet(DATA / "team_availability.parquet", index=False)
    print(f"Team-games: {len(tg):,}")
    print(tg[AVAIL_COLS].describe().round(2).to_string())
    print(f"\nShare of team-games with zero absent rotation players: {(tg['absent_n'] == 0).mean():.1%}")
    print(f"Share with 3+ absent: {(tg['absent_n'] >= 3).mean():.1%}")

    recent = tg[tg["date"] >= pd.Timestamp("2025-10-01").date()]
    print(f"\nAudit: {AUDIT_N} random 2025-26 team-games (check these against what you remember):")
    for _, r in recent.sample(min(AUDIT_N, len(recent)), random_state=0).iterrows():
        print(f"  {r['date']} {r['team']}: absent_n={int(r['absent_n'])} -> {r['absent_names'] or '(none)'}")

    feat = attach(pd.read_parquet(DATA / "features.parquet"), tg)
    feat.to_parquet(DATA / "features_v2.parquet", index=False)
    evaluate(feat)


if __name__ == "__main__":
    main()