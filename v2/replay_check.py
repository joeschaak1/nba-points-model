"""Live-vs-backtest parity check ("replay").

For a past date T, build a sandbox that looks like the morning of T to a live system:
  - every raw box-score row dated before T (ET), unchanged;
  - the games on T as SCHEDULED rows: identity columns kept (game, teams, tip time, player, position),
    every outcome blanked (minutes, points, box stats, scores, starter, DNP flag, reason), scheduled = True.
    The players are the ones who actually played on T, so the rows match the backtest's rows;
  - injury reports dated T or earlier (injury_features picks the snapshot at T's decision hours).
Then run the unchanged feature scripts in the sandbox (cwd = sandbox, imports from the project) and compare
every feature column of the T rows with the project's full-history outputs. A difference means a feature
uses same-day information (a leak in the backtest) or the live path builds it differently.

    python replay_check.py 2025-01-15 [--keep]

Sandbox: a new temporary directory each run (or --dir, which must not exist yet).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent          # v2/ (the scripts)
ROOT = CODE.parent                               # project root (data/)
OUTCOME = ["minutes", "points", "field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
           "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted", "offensive_rebounds",
           "defensive_rebounds", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls", "plus_minus",
           "team_score", "opponent_team_score", "team_winner", "starter", "did_not_play", "reason", "active"]
# outcome columns carried in the feature files (labels for training/scoring, never features): not compared
OUTCOME_COLS = {"minutes", "points", "starter_f", "fg2a", "fg3a", "fta", "fg2m", "fg3m", "ftm", "margin", "total"}
SCRIPTS = ["team_strength.py", "minutes_features.py", "shot_features.py", "extra_features.py", "injury_features.py"]
COMPARE = {"minutes_features.parquet": None, "shot_features.parquet": None, "extra_features.parquet": None,
           "injury_features.parquet": None, "team_strength.parquet": ["game_id", "team_id"]}


def et_date(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def build_sandbox(T, box: Path):
    assert not box.exists() or not any(box.iterdir()), f"{box} is not empty"
    (box / "data" / "raw").mkdir(parents=True)
    (box / "data" / "v2").mkdir(parents=True)
    played_T = None
    for f in sorted((ROOT / "data" / "raw").glob("player_box_*.parquet")):
        r = pd.read_parquet(f)
        d = et_date(r["game_date_time"])
        keep = r[d < T].copy()
        keep["scheduled"] = False
        today = r[(d == T)].copy()
        if len(today):
            # rows for players who played on T (the backtest's rows), outcomes blanked
            dnp = today["did_not_play"].fillna(False).astype(bool)
            mins = pd.to_numeric(today["minutes"], errors="coerce").fillna(0)
            today = today[~dnp & (mins > 0)].copy()
            played_T = today[["game_id", "athlete_id"]].copy()
            for c in OUTCOME:
                if c in today:
                    today[c] = None
            today["did_not_play"] = False
            today["scheduled"] = True
            keep = pd.concat([keep, today], ignore_index=True)
        keep.attrs = {}
        keep.to_parquet(box / "data" / "raw" / f.name, index=False)
    pg = pd.read_parquet(ROOT / "data" / "player_games_all.parquet")
    pgd = et_date(pg["game_date_time"])
    pg_keep = pg[pgd < T].copy()
    pg_today = pg[pgd == T].copy()
    for c in OUTCOME:
        if c in pg_today:
            pg_today[c] = None
    pg_today["scheduled"] = True
    pg_keep["scheduled"] = False
    pd.concat([pg_keep, pg_today], ignore_index=True).to_parquet(box / "data" / "player_games_all.parquet", index=False)
    for name in ["player_core_raw.parquet"]:
        shutil.copy(ROOT / "data" / "v2" / name, box / "data" / "v2" / name)
    rep = pd.read_parquet(ROOT / "data" / "v2" / "injury_reports.parquet")
    rep[rep["report_ts"].dt.normalize() <= T].to_parquet(box / "data" / "v2" / "injury_reports.parquet", index=False)
    return played_T


def run_scripts(box: Path):
    env = dict(os.environ, PYTHONPATH=str(CODE), REPLAY="1")
    for s in SCRIPTS:
        print(f"  running {s} ...", flush=True)
        p = subprocess.run([sys.executable, str(CODE / s)], cwd=box, env=env, capture_output=True, text=True)
        (box / f"{s}.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            print(f"  {s} FAILED; last lines:\n" + "\n".join((p.stdout + p.stderr).splitlines()[-15:]))
            return False
    return True


def compare(T, box: Path, played_T):
    ok = True
    for name, keys in COMPARE.items():
        keys = keys or ["game_id", "athlete_id"]
        a_path, b_path = box / "data" / "v2" / name, ROOT / "data" / "v2" / name
        if not a_path.exists():
            print(f"  {name}: not produced in the sandbox")
            ok = False
            continue
        a, b = pd.read_parquet(a_path), pd.read_parquet(b_path)
        gT = set(played_T["game_id"])
        a, b = a[a["game_id"].isin(gT)], b[b["game_id"].isin(gT)]
        m = b.merge(a, on=keys, how="left", suffixes=("", "__live"), indicator=True)
        missing = (m["_merge"] == "left_only").sum()
        bad = []
        for c in [c for c in b.columns if c not in keys and c not in OUTCOME_COLS and c + "__live" in m]:
            x, y = m[c], m[c + "__live"]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                xv, yv = x.to_numpy("float64", na_value=np.nan), y.to_numpy("float64", na_value=np.nan)
                diff = ~((np.abs(xv - yv) <= 1e-9 * np.maximum(1, np.abs(xv))) | (np.isnan(xv) & np.isnan(yv)))
            else:
                diff = ~((x.astype(str) == y.astype(str)))
            if diff.any():
                bad.append((c, int(diff.sum())))
        print(f"  {name}: {len(b):,} backtest rows on T, missing live {missing:,}, "
              f"columns differing: {len(bad)}" + (f" -> {bad[:25]}" if bad else ""))
        ok = ok and missing == 0 and not bad
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--dir", help="sandbox directory (default: a new temporary directory)")
    ap.add_argument("--skip-injury", action="store_true",
                    help="do not compare injury_features (e.g. while the project copy is being rebuilt)")
    a = ap.parse_args()
    T = pd.Timestamp(a.date)
    import tempfile
    box = Path(a.dir) if a.dir else Path(tempfile.mkdtemp(prefix=f"replay_{T.date()}_"))
    if a.skip_injury:
        COMPARE.pop("injury_features.parquet")
    print(f"replay {T.date()}: building sandbox in {box}")
    played_T = build_sandbox(T, box)
    print(f"  {len(played_T):,} scheduled player rows in {played_T.game_id.nunique()} games")
    if run_scripts(box):
        print("comparison of T rows (backtest = full history, live = sandbox):")
        print("PARITY OK" if compare(T, box, played_T) else "PARITY FAILED")


if __name__ == "__main__":
    main()
