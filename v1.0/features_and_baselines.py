"""
Step 2: leakage-safe rolling features + three baselines, scored on a walk-forward split.

Run (after pull_nba_player_games_v2.py):  python features_and_baselines.py

Reads:   data/player_games_all.parquet
Writes:  data/features.parquet

Every rolling feature is built from PRIOR games only (shift(1) before any rolling op).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
MIN_THRESHOLD = 15.0         # expected-minutes filter (pre-game info only)
MIN_GAMES_PRIOR = 10         # need some history before evaluating a row
TEST_SEASONS = list(range(2019, 2027))   # season = year the season ends; each is tested on
                                         # a model/residual table fit on strictly earlier seasons
COVID_SEASONS = {2020, 2021}             # 2019-20 (bubble) and 2020-21 (72 games)


# ----------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["athlete_id", "game_date_time", "game_id"]).reset_index(drop=True)
    g = df.groupby("athlete_id", sort=False)

    # Prior-game series (current game excluded).
    df["_pp"] = g["points"].shift(1)
    df["_pm"] = g["minutes"].shift(1)
    g = df.groupby("athlete_id", sort=False)

    def ewm(col, hl, mp=3):
        return g[col].transform(lambda s: s.ewm(halflife=hl, min_periods=mp).mean())

    df["pts_ewm10"] = ewm("_pp", 10)
    df["pts_avg_prior"] = g["_pp"].transform(lambda s: s.expanding(min_periods=5).mean())
    df["min_ewm5"] = ewm("_pm", 5)

    # Season-to-date average, shifted WITHIN the season so last year's games don't leak in.
    df["pts_std"] = (
        df.groupby(["athlete_id", "season"], sort=False)["points"]
        .transform(lambda s: s.shift(1).expanding(min_periods=5).mean())
    )

    # Points per minute: slow-moving rate (halflife 20 games).
    df["ppm_ewm20"] = ewm("_pp", 20) / ewm("_pm", 20).replace(0, np.nan)

    # Rest and schedule (known before tip-off).
    prev_date = g["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - prev_date).dt.days
    df["is_b2b"] = (df["rest_days"] <= 1).astype(float).where(df["rest_days"].notna())

    # Baseline point forecasts.
    df["b1_season_avg"] = df["pts_std"].fillna(df["pts_avg_prior"])
    df["b2_ewm10"] = df["pts_ewm10"]
    df["b3_min_x_rate"] = df["min_ewm5"] * df["ppm_ewm20"]

    return df.drop(columns=["_pp", "_pm"])


# --------------------------------------------- point forecast -> quantiles
def quantile_forecast(train_p, train_y, test_p):
    """
    Turn a point forecast into quantile forecasts using training residuals,
    computed separately within deciles of the forecast (spread grows with the mean).
    """
    edges = np.unique(np.quantile(train_p, np.linspace(0, 1, 11)))
    inner = edges[1:-1]
    tr_bin = np.digitize(train_p, inner)
    te_bin = np.digitize(test_p, inner)
    resid = train_y - train_p
    table = np.vstack([np.quantile(resid[tr_bin == b], QS) for b in range(len(inner) + 1)])
    return np.clip(test_p[:, None] + table[te_bin], 0, None)


def pinball(y, p, q):
    d = y - p
    return np.mean(np.maximum(q * d, (q - 1) * d))


# ---------------------------------------------------------------- evaluate
def main():
    df = pd.read_parquet(DATA / "player_games_all.parquet")
    # pandas 3 keeps the loader's pyarrow dtypes; cast numerics to plain numpy floats
    # so np.mean / np.quantile etc. work.
    for c in ["points", "minutes", "min_ewm_prior", "min_avg_prior"]:
        df[c] = df[c].astype("float64")
    df = add_features(df)
    df.to_parquet(DATA / "features.parquet", index=False)

    baselines = ["b1_season_avg", "b2_ewm10", "b3_min_x_rate"]

    # Evaluation universe: players a book would plausibly post, using pre-game info only.
    ok = (
        (df["min_ewm_prior"] >= MIN_THRESHOLD)
        & (df["games_prior"] >= MIN_GAMES_PRIOR)
        & df[baselines].notna().all(axis=1)
    )
    ev = df[ok].reset_index(drop=True)
    print(f"Evaluation rows: {len(ev):,}  ({ev['season'].min()}-{ev['season'].max()})")

    # Walk-forward: for each test season, residual tables come from earlier seasons only.
    parts = []
    for ts in TEST_SEASONS:
        tr, te = ev[ev["season"] < ts], ev[ev["season"] == ts]
        if len(tr) < 5000 or te.empty:
            continue
        out = te[["season", "points", "min_ewm_prior", "is_home", "is_b2b"]].copy()
        for b in baselines:
            qf = quantile_forecast(tr[b].values, tr["points"].values, te[b].values)
            for i, q in enumerate(QS):
                out[f"{b}_q{q}"] = qf[:, i]
        parts.append(out)
    res = pd.concat(parts, ignore_index=True)
    y = res["points"].to_numpy(dtype="float64")

    # ---- overall scores
    rows = []
    for b in baselines:
        pin = [pinball(y, res[f"{b}_q{q}"].values, q) for q in QS]
        cov = [np.mean(y < res[f"{b}_q{q}"].values) for q in QS]
        mae = np.mean(np.abs(y - res[f"{b}_q0.5"].values))
        rows.append({"baseline": b, "mean_pinball": np.mean(pin), "MAE_median": mae,
                     **{f"cov_{q}": c for q, c in zip(QS, cov)}})
    summary = pd.DataFrame(rows).set_index("baseline")
    print("\nOverall (lower pinball/MAE is better; coverage should match the quantile):")
    print(summary.round(3).to_string())

    # ---- per-season mean pinball
    per = {}
    for b in baselines:
        per[b] = res.groupby("season").apply(
            lambda d: np.mean([pinball(d["points"].values, d[f"{b}_q{q}"].values, q) for q in QS]),
            include_groups=False,
        )
    per = pd.DataFrame(per)
    per["covid_season"] = per.index.isin(COVID_SEASONS)
    print("\nMean pinball by test season:")
    print(per.round(3).to_string())

    # ---- conditional calibration of the median for the best baseline
    best = summary["mean_pinball"].idxmin()
    print(f"\nBest baseline: {best}")
    below = (y < res[f"{best}_q0.5"].values)
    cond = res.assign(below_median=below)
    print("\nShare of outcomes below predicted median (target 0.50), by expected minutes:")
    print(cond.groupby(pd.cut(cond["min_ewm_prior"], [15, 20, 25, 30, 35, 50]),
                       observed=True)["below_median"].agg(["count", "mean"]).round(3).to_string())
    print("\n...by home/away:")
    print(cond.groupby("is_home")["below_median"].agg(["count", "mean"]).round(3).to_string())
    print("\n...by back-to-back:")
    print(cond.groupby("is_b2b")["below_median"].agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()