"""
Step 7a (replaces lgbm_lineup_blind.py): points model RETRAINED THROUGH THE SEASON.

Run (after lgbm_points_model_v2.py and build_lines_table.py):
    python lgbm_rolling.py                       # blind variant, retrain every 7 days
    python lgbm_rolling.py --every-days 14       # about half the runtime
    python lgbm_rolling.py --variants blind nostarter starter

How it works
  The season is cut into windows of --every-days days. For each window the model is trained on
  EVERY eligible player-game dated strictly before the window starts, including games from the
  current season, then predicts the games inside the window. So a game in mid-January is predicted
  by a model that has seen everything through the previous retrain date, as it would live.
  The script asserts that no training row is dated on or after its window's start.

Variants
  blind      : prior games, rest, home/away, prior-game team ratings. Nothing that depends on who
               actually played or started. THIS is the fair comparison with opening lines.
  nostarter  : adds teammate-absence features, which are built from the final box score
  starter    : also adds the starter flag (both of these know the final lineup)

Date range: defaults to the dates covered by data/bdl/lines_points.parquet (so it doesn't predict
months you have no lines for). Override with --first / --last (YYYY-MM-DD).

Runtime: roughly 9 LightGBM fits per window per variant. Finished windows are cached in
data/rolling_cache/, so an interrupted run resumes. Use --fresh after rebuilding features_v3.parquet.

Reads:   data/features_v3.parquet, data/bdl/lines_points.parquet (for the date range)
Writes:  data/predictions_rolling.parquet
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from extra_features import GAME_NEW, PLAYER_NEW
from features_and_baselines import QS, pinball
from lgbm_points_model import BASE, Q_PARAMS, TEAM, fit_minutes
from lgbm_points_model_v2 import prepare

DATA = Path("data")
CACHE = DATA / "rolling_cache"
LINE_SEASON = 2026                      # ESPN labels the 2025-26 season 2026
KEYS = ["season", "game_id", "athlete_id", "game_date", "points"]

VARIANTS = {
    "blind": BASE + PLAYER_NEW + GAME_NEW + ["pos"],
    "nostarter": BASE + TEAM + PLAYER_NEW + GAME_NEW + ["pos"],
    "starter": BASE + TEAM + PLAYER_NEW + GAME_NEW + ["pos", "starter_f"],
}


def fit_window(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> np.ndarray:
    tr, te = tr.copy(), te.copy()
    tr["min_hat"], te["min_hat"] = fit_minutes(tr, te, cols)       # out-of-fold minutes for tr
    for d in (tr, te):
        d["pts_hat"] = d["min_hat"] * d["ppm_ewm20"]
        d["pts_hat_shots"] = (d["min_hat"] * 2.0 * (d["fga_pm20"] + 0.44 * d["fta_pm20"])
                              * d["ts_ewm20"])
    pts_cols = cols + ["min_hat", "pts_hat", "pts_hat_shots"]
    preds = []
    for q in QS:
        m = lgb.LGBMRegressor(alpha=q, **Q_PARAMS).fit(tr[pts_cols], tr["points"])
        preds.append(m.predict(te[pts_cols]))
    return np.clip(np.sort(np.column_stack(preds), axis=1), 0, None)


def date_range(args, ev: pd.DataFrame):
    if args.first and args.last:
        return pd.Timestamp(args.first), pd.Timestamp(args.last)
    p = DATA / "bdl" / "lines_points.parquet"
    if p.exists():
        d = pd.to_datetime(pd.read_parquet(p, columns=["game_date"])["game_date"])
        lo, hi = d.min().normalize(), d.max().normalize()
        print(f"Using the date range of your lines file: {lo.date()} to {hi.date()}")
    else:
        d = ev.loc[ev["season"] == LINE_SEASON, "game_date"]
        lo, hi = d.min(), d.max()
        print(f"No lines file found; using the whole season: {lo.date()} to {hi.date()}")
    return (pd.Timestamp(args.first) if args.first else lo,
            pd.Timestamp(args.last) if args.last else hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-days", type=int, default=7)
    ap.add_argument("--variants", nargs="+", default=["blind"], choices=list(VARIANTS))
    ap.add_argument("--first")
    ap.add_argument("--last")
    ap.add_argument("--fresh", action="store_true", help="ignore cached windows")
    args = ap.parse_args()

    ev = prepare()
    ev["game_date"] = pd.to_datetime(ev["game_date"]).dt.normalize()
    ev["season"] = ev["season"].astype("float64")
    lo, hi = date_range(args, ev)
    starts = list(pd.date_range(lo, hi, freq=f"{args.every_days}D"))
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{len(starts)} windows of {args.every_days} days; variants: {args.variants}")

    results = {}
    t0 = time.time()
    for variant in args.variants:
        cols = VARIANTS[variant]
        parts = []
        for i, start in enumerate(starts, 1):
            end = start + pd.Timedelta(days=args.every_days)
            te = ev[(ev["season"] == LINE_SEASON) & (ev["game_date"] >= start)
                    & (ev["game_date"] < end) & (ev["game_date"] <= hi)]
            if te.empty:
                continue
            # The name includes the last date the window covers, so a window that was cut short by an
            # earlier, shorter lines file is recomputed once the lines (and --last) extend past it.
            covered_to = min(end - pd.Timedelta(days=1), hi)
            cache = CACHE / f"{variant}_{start.date()}_{args.every_days}d_to{covered_to.date()}.parquet"
            if cache.exists() and not args.fresh:
                parts.append(pd.read_parquet(cache))
                print(f"[{variant}] window {i}/{len(starts)} {start.date()}: cached")
                continue

            tr = ev[ev["game_date"] < start]
            assert tr["game_date"].max() < start, "training data must predate the window"
            qf = fit_window(tr, te, cols)
            out = te[KEYS].copy()
            for j, q in enumerate(QS):
                out[f"{variant}_q{q}"] = qf[:, j]
            out.to_parquet(cache, index=False)
            parts.append(out)
            n_cur = int((tr["season"] == LINE_SEASON).sum())
            print(f"[{variant}] window {i}/{len(starts)} {start.date()}: train {len(tr):,} rows "
                  f"({n_cur:,} from this season), predict {len(te):,}   "
                  f"[{(time.time() - t0) / 60:.1f} min elapsed]")
        results[variant] = pd.concat(parts, ignore_index=True)

    res = None
    for variant, df in results.items():
        qcols = [f"{variant}_q{q}" for q in QS]
        res = df if res is None else res.merge(df[["game_id", "athlete_id"] + qcols],
                                               on=["game_id", "athlete_id"], how="inner")
    res.to_parquet(DATA / "predictions_rolling.parquet", index=False)

    y = res["points"].to_numpy("float64")
    print(f"\nPredictions: {len(res):,} player-games, {res['game_date'].min().date()} to "
          f"{res['game_date'].max().date()}  ->  {DATA / 'predictions_rolling.parquet'}")
    month = pd.to_datetime(res["game_date"]).dt.to_period("M")
    rows = []
    for variant in results:
        pin = [pinball(y, res[f"{variant}_q{q}"].to_numpy(), q) for q in QS]
        row = {"variant": variant, "mean_pinball": np.mean(pin),
               "MAE_median": np.mean(np.abs(y - res[f"{variant}_q0.5"].to_numpy()))}
        for q in QS:
            row[f"cov_{q}"] = float(np.mean(y < res[f"{variant}_q{q}"].to_numpy()))
        rows.append(row)
    print(pd.DataFrame(rows).set_index("variant").round(3).to_string())
    print("\nMean pinball by month:")
    print(pd.DataFrame({v: [np.mean([pinball(y[month == m], res.loc[month == m, f"{v}_q{q}"].to_numpy(), q)
                                     for q in QS]) for m in sorted(month.unique())]
                        for v in results}, index=[str(m) for m in sorted(month.unique())]).round(3).to_string())


if __name__ == "__main__":
    main()