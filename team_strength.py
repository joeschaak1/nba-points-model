"""
v2 step 1: pre-game team strength -> expected margin, expected total, blowout risk.

Run:  python team_strength.py

Reads:   data/raw/player_box_<season>.parquet   (regular season only)
Writes:  data/v2/team_strength.parquet           one row per (game_id, team_id)

Method
  Before each game DATE, fit a weighted ridge regression on every earlier regular-season game
  (look-back 365 days, weight 0.5 ** (days_ago / halflife)):
      team_points = mu + home_adv * is_home + off[team] - def[opponent]
  This gives offense/defense ratings adjusted for opponent strength. For the game:
      exp_pts      = mu + home_adv * is_home + off[team] - def[opp]
      exp_margin   = exp_pts(team) - exp_pts(opp)         (signed, from this team's side)
      exp_total    = exp_pts(team) + exp_pts(opp)
  A second stage, fit only on earlier SEASONS (walk-forward), adds rest effects:
      margin ~ exp_margin_raw + rest_capped + opp_rest_capped + b2b + opp_b2b
  and its residual SD gives p_blowout20 = P(|margin| >= 20) under a normal.

No leakage: ratings for a date use only games on earlier dates; stage 2 uses only earlier seasons.
Tuning: a grid of halflife x ridge strength is scored on margin RMSE for 2019-2025 only. The grid
size is printed. 2026 is reported but not used for the choice.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from scipy.stats import norm

DATA = Path("data")
OUT = DATA / "v2"
LOOKBACK_DAYS = 365
DEV_SEASONS = list(range(2019, 2026))          # tuning seasons (rule 4)
HALFLIVES = [30, 60, 120]                       # days
RIDGES = [2.0, 10.0, 40.0]                      # penalty on team effects, in weighted-game units
CHOSEN = (60, 2.0)                              # grid winner on 2019-2025, fixed for live parity
BLOWOUT = 20


def load_team_games() -> pd.DataFrame:
    cols = ["season", "season_type", "game_id", "game_date", "game_date_time", "team_id",
            "opponent_team_id", "home_away", "team_score", "opponent_team_score"]
    files = sorted((DATA / "raw").glob("player_box_*.parquet"))
    df = pd.concat([pd.read_parquet(p, columns=[c for c in cols + ["scheduled"]
                                                if c in pq.read_schema(p).names]) for p in files], ignore_index=True)
    df = df[df["season_type"] == 2].drop(columns="season_type")
    # Live/replay: scheduled games (scheduled = True, no scores yet) are kept so they get pre-game ratings.
    sched = df["scheduled"].fillna(False).astype(bool) if "scheduled" in df else pd.Series(False, index=df.index)
    df = df[df[["team_score", "opponent_team_score"]].notna().all(axis=1) | sched]
    df = df.drop(columns=["scheduled"], errors="ignore")
    tg = df.drop_duplicates(["game_id", "team_id"]).copy()
    for c in ["season", "game_id", "team_id", "opponent_team_id"]:
        tg[c] = pd.to_numeric(tg[c]).astype("int64")
    for c in ["team_score", "opponent_team_score"]:
        tg[c] = pd.to_numeric(tg[c], errors="coerce").astype("float64")
    tg["game_date"] = pd.to_datetime(tg["game_date"]).dt.tz_localize(None).dt.normalize()
    tg["is_home"] = (tg["home_away"] == "home").astype("float64")
    # Drop exhibition teams (All-Star etc.): real franchises play hundreds of games.
    real = tg["team_id"].value_counts()
    real = set(real[real >= 200].index)
    tg = tg[tg["team_id"].isin(real) & tg["opponent_team_id"].isin(real)]
    # Keep games that have both sides.
    tg = tg[tg.groupby("game_id")["team_id"].transform("size") == 2]
    tg = tg.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)

    # Rest, from this team's own schedule (known in advance).
    prev = tg.groupby("team_id")["game_date"].shift(1)
    tg["rest_days"] = (tg["game_date"] - prev).dt.days
    tg["rest_capped"] = tg["rest_days"].clip(upper=4).fillna(4)
    tg["b2b"] = (tg["rest_days"] == 1).astype("float64")
    opp = tg[["game_id", "team_id", "rest_capped", "b2b"]].rename(
        columns={"team_id": "opponent_team_id", "rest_capped": "opp_rest_capped", "b2b": "opp_b2b"})
    tg = tg.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    tg["margin"] = tg["team_score"] - tg["opponent_team_score"]
    tg["total"] = tg["team_score"] + tg["opponent_team_score"]
    tg["team_game_num"] = tg.groupby(["team_id", "season"]).cumcount() + 1   # pre-game: games before + 1
    return tg


def rate_all_dates(tg: pd.DataFrame, halflife: float, ridge: float) -> pd.DataFrame:
    """Expected points for each team-game from ratings fit on strictly earlier dates."""
    teams = np.sort(tg["team_id"].unique())
    tix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    ti = tg["team_id"].map(tix).to_numpy()
    oi = tg["opponent_team_id"].map(tix).to_numpy()
    home = tg["is_home"].to_numpy()
    y = tg["team_score"].to_numpy()
    days = (tg["game_date"] - tg["game_date"].min()).dt.days.to_numpy()

    # Design: [1, home, off one-hot (n), -def one-hot (n)]
    p = 2 + 2 * n
    X = np.zeros((len(tg), p))
    X[:, 0] = 1.0
    X[:, 1] = home
    X[np.arange(len(tg)), 2 + ti] = 1.0
    X[np.arange(len(tg)), 2 + n + oi] = -1.0
    pen = np.full(p, ridge)
    pen[:2] = 1e-6

    exp_pts = np.full(len(tg), np.nan)
    for d in np.unique(days):
        tr = (days < d) & (days >= d - LOOKBACK_DAYS)
        if tr.sum() < 300:
            continue
        w = 0.5 ** ((d - days[tr]) / halflife)
        Xw = X[tr] * w[:, None]
        A = X[tr].T @ Xw + np.diag(pen)
        b = Xw.T @ y[tr]
        beta = np.linalg.solve(A, b)
        te = days == d
        exp_pts[te] = X[te] @ beta
    out = tg[["game_id", "team_id", "opponent_team_id"]].copy()
    out["exp_pts"] = exp_pts
    opp = out[["game_id", "team_id", "exp_pts"]].rename(
        columns={"team_id": "opponent_team_id", "exp_pts": "opp_exp_pts"})
    out = out.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    return out


def stage2(tg: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward by season: linear margin model on raw rating margin + rest; residual SD."""
    feats = ["exp_margin_raw", "rest_capped", "opp_rest_capped", "b2b", "opp_b2b"]
    tg = tg.copy()
    tg["exp_margin"] = np.nan
    tg["exp_total"] = np.nan
    tg["margin_sd"] = np.nan
    ok = tg[feats + ["exp_total_raw"]].notna().all(axis=1)
    for s in sorted(tg["season"].unique()):
        tr = ok & (tg["season"] < s)
        te = ok & (tg["season"] == s)
        if tr.sum() < 2000:
            # Not enough history for stage 2: use the raw ratings directly.
            tg.loc[te, "exp_margin"] = tg.loc[te, "exp_margin_raw"]
            tg.loc[te, "exp_total"] = tg.loc[te, "exp_total_raw"]
            continue
        Xtr = np.column_stack([np.ones(tr.sum()), tg.loc[tr, feats].to_numpy()])
        beta, *_ = np.linalg.lstsq(Xtr, tg.loc[tr, "margin"].to_numpy(), rcond=None)
        Xte = np.column_stack([np.ones(te.sum()), tg.loc[te, feats].to_numpy()])
        tg.loc[te, "exp_margin"] = Xte @ beta
        sd = np.std(tg.loc[tr, "margin"].to_numpy() - Xtr @ beta)
        tg.loc[te, "margin_sd"] = sd
        # Total: the ratings' intercept already tracks league scoring level.
        tg.loc[te, "exp_total"] = tg.loc[te, "exp_total_raw"]
    # The home/away pair must be antisymmetric; average the two sides to enforce it.
    pair = tg[["game_id", "team_id", "exp_margin"]].rename(
        columns={"team_id": "opponent_team_id", "exp_margin": "_opp_m"})
    tg = tg.merge(pair, on=["game_id", "opponent_team_id"], how="left")
    tg["exp_margin"] = 0.5 * (tg["exp_margin"] - tg["_opp_m"])
    tg = tg.drop(columns="_opp_m")
    tg["abs_exp_margin"] = tg["exp_margin"].abs()
    z_hi = (BLOWOUT - tg["exp_margin"]) / tg["margin_sd"]
    z_lo = (-BLOWOUT - tg["exp_margin"]) / tg["margin_sd"]
    tg["p_blowout20"] = norm.sf(z_hi) + norm.cdf(z_lo)
    return tg


def rmse(a, b):
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tg = load_team_games()
    print(f"Team-games: {len(tg):,} ({tg['season'].min()}-{tg['season'].max()}), "
          f"{tg['team_id'].nunique()} teams")

    dev = tg["season"].isin(DEV_SEASONS).to_numpy()
    rows, cache = [], {}
    for hl, lam in product(HALFLIVES, RIDGES):
        r = rate_all_dates(tg, hl, lam)
        m = (r["exp_pts"] - r["opp_exp_pts"]).to_numpy()
        cache[(hl, lam)] = r
        rows.append({"halflife": hl, "ridge": lam,
                     "rmse_dev": rmse(tg["margin"].to_numpy()[dev], m[dev])})
    grid = pd.DataFrame(rows).sort_values("rmse_dev")
    print(f"\nGrid ({len(grid)} combinations), margin RMSE on {DEV_SEASONS[0]}-{DEV_SEASONS[-1]}:")
    print(grid.round(3).to_string(index=False))
    best = grid.iloc[0][["halflife", "ridge"]]
    print(f"Grid best on the full dev history: halflife {best.iloc[0]:.0f} days, ridge {best.iloc[1]:g}")
    # Fixed at the values chosen on 2019-2025 (2026-12-11), so a live system and the backtest use the same
    # settings: re-running the grid on a shorter history (e.g. a live morning) would pick different ones.
    hl, lam = CHOSEN
    print(f"Using fixed: halflife {hl:.0f} days, ridge {lam:g}")

    r = cache[(hl, lam)]
    tg = tg.merge(r[["game_id", "team_id", "exp_pts", "opp_exp_pts"]], on=["game_id", "team_id"])
    tg["exp_margin_raw"] = tg["exp_pts"] - tg["opp_exp_pts"]
    tg["exp_total_raw"] = tg["exp_pts"] + tg["opp_exp_pts"]
    tg = stage2(tg)

    # ---------------------------------------------------------------- report
    ev = tg[tg["season"] >= 2019].dropna(subset=["exp_margin", "margin_sd"])
    print("\nMargin RMSE by season (zero = always predict 0; raw = ratings only; final = + rest):")
    rep = ev.groupby("season").apply(lambda d: pd.Series({
        "n": len(d), "zero": rmse(d["margin"], 0.0), "raw": rmse(d["margin"], d["exp_margin_raw"]),
        "final": rmse(d["margin"], d["exp_margin"]),
        "corr": np.corrcoef(d["margin"], d["exp_margin"])[0, 1]}), include_groups=False)
    print(rep.round(3).to_string())
    print("\nTotal RMSE by season (ratings):")
    print(ev.groupby("season").apply(lambda d: rmse(d["total"], d["exp_total"]),
                                     include_groups=False).round(2).to_string())

    # Calibration of the blowout probability (dev seasons, one row per game).
    one = ev[ev["is_home"] == 1].copy()
    one["blowout"] = (one["margin"].abs() >= BLOWOUT).astype(float)
    one["bin"] = pd.qcut(one["p_blowout20"], 5)
    print(f"\nP(|margin| >= {BLOWOUT}) calibration, one row per game, 2019-2026:")
    print(one.groupby("bin", observed=True).agg(n=("blowout", "size"), pred=("p_blowout20", "mean"),
                                                 actual=("blowout", "mean")).round(3).to_string())

    # Compare with v1's spread proxy, if available.
    v1 = DATA / "team_games_rolling.parquet"
    if v1.exists():
        t1 = pd.read_parquet(v1, columns=["game_id", "team_id", "team_off20", "team_def20"])
        t1 = t1.astype({"game_id": "int64", "team_id": "int64"})
        t1["net20"] = t1["team_off20"] - t1["team_def20"]
        c = one.merge(t1[["game_id", "team_id", "net20"]], on=["game_id", "team_id"])
        c = c.merge(t1[["game_id", "team_id", "net20"]].rename(
            columns={"team_id": "opponent_team_id", "net20": "opp_net20"}), on=["game_id", "opponent_team_id"])
        c = c.dropna(subset=["net20", "opp_net20"])
        c["net_rtg_diff"] = c["net20"] - c["opp_net20"]
        cd = c[c["season"].isin(DEV_SEASONS)]
        print(f"\nCorrelation with actual margin, {len(cd):,} dev-season games: "
              f"v1 net_rtg_diff {np.corrcoef(cd['margin'], cd['net_rtg_diff'])[0, 1]:.3f}, "
              f"v2 exp_margin {np.corrcoef(cd['margin'], cd['exp_margin'])[0, 1]:.3f}")

    keep = ["game_id", "team_id", "opponent_team_id", "season", "game_date", "is_home",
            "rest_capped", "b2b", "opp_rest_capped", "opp_b2b", "team_game_num",
            "exp_margin", "abs_exp_margin", "exp_total", "margin_sd", "p_blowout20",
            "margin", "total"]
    out = tg[keep].copy()
    out.attrs = {}
    out.to_parquet(OUT / "team_strength.parquet", index=False)
    print(f"\nWrote {OUT / 'team_strength.parquet'} ({len(out):,} rows). "
          "margin/total are outcomes, for scoring only; never use them as features.")


if __name__ == "__main__":
    main()
