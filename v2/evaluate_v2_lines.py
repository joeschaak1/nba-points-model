"""
v2 one-time checkpoint against the 2025-26 sportsbook OPENING lines (balldontlie).

Run (after `minutes_model.py --holdout --variants t_big_tail` and
`shot_model.py --holdout --min-model t_big_tail --config big_vol --tag tuned`):
    python evaluate_v2_lines.py                 # player-games with >= 3 books posting
    python evaluate_v2_lines.py --min-books 1

NOT A TUNING SIGNAL. These lines were already used to evaluate v1 (CLAUDE.md rule 4). This script
compares v2 with v1's blind model and with the market on the same rows. Do not change features or
settings because of what it prints; development decisions stay on the 2019-2025 walk-forward.

Reads:  data/v2/points_pred_holdout_tuned.parquet (v2, with P(points > k) columns),
        data/predictions_rolling.parquet (v1 blind), data/features_v3.parquet (names),
        data/bdl/lines_points.parquet
Writes: data/v2/eval_lines_holdout.parquet

Name matching, push handling, the book filter and v1's P(over) from quantiles are v1's
(v1.0/evaluate_vs_lines.py). v2's P(over) comes from its simulated distribution: P(points > L)
for half-point lines; for whole-number lines P(over | no push) = P(> L) / (P(> L) + P(< L)).
Reported: log loss, Brier, MAE (median vs points; the market's "median" is its line), all as paired
differences with 95% CIs from 1,000 bootstraps over game dates; calibration by quintile; the
logistic test. No betting thresholds and no ROI (those invite threshold scanning).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1.0"))
from build_lines_table import normalize_name                                    # noqa: E402
from evaluate_vs_lines import (logit, logit_fit, logloss_rows, match,             # noqa: E402
                               matching_report, p_over_from_quantiles)

DATA = Path("data")
OUT = DATA / "v2"
SEASON = 2026
QS = [0.1, 0.25, 0.5, 0.75, 0.9]


def load_pred() -> tuple[pd.DataFrame, pd.DataFrame]:
    v2 = pd.read_parquet(OUT / "points_pred_holdout_tuned.parquet")
    gt = [c for c in v2.columns if c.startswith("v2_p_gt")]
    v2 = v2[["game_id", "athlete_id", "game_date", "points", "v2_q0.5"] + gt].copy()
    v1 = pd.read_parquet(DATA / "predictions_rolling.parquet")
    v1 = v1[v1["season"].astype("float64") == SEASON]
    v1 = v1[["game_id", "athlete_id"] + [f"blind_q{q}" for q in QS]].copy()
    for d in (v2, v1):
        d[["game_id", "athlete_id"]] = d[["game_id", "athlete_id"]].astype("int64")
    pred = v2.merge(v1, on=["game_id", "athlete_id"], how="outer", indicator=True)
    pred["has_v2"] = pred["_merge"] != "right_only"
    pred["has_v1"] = pred["_merge"] != "left_only"
    pred = pred.drop(columns="_merge")

    full = pd.read_parquet(DATA / "features_v3.parquet",
                           columns=["game_id", "athlete_id", "athlete_display_name", "game_date", "season",
                                    "points"])
    full = full[full["season"].astype("float64") == SEASON].copy()
    full[["game_id", "athlete_id"]] = full[["game_id", "athlete_id"]].astype("int64")
    full["game_date"] = pd.to_datetime(full["game_date"]).dt.date
    full["name_norm"] = [normalize_name(str(n), "") for n in full["athlete_display_name"]]
    full = full.drop_duplicates(["game_date", "name_norm"], keep=False)

    # v1 rows lack game_date/points: take both from the box-score table.
    pred = pred.drop(columns=["game_date", "points"]).merge(
        full[["game_id", "athlete_id", "game_date", "points", "name_norm"]], on=["game_id", "athlete_id"],
        how="inner")
    pred["points"] = pred["points"].astype("float64")
    pred = pred.drop_duplicates(["game_date", "name_norm"], keep=False)
    return pred, full


def v2_p_over(ev: pd.DataFrame) -> np.ndarray:
    line = ev["line"].to_numpy("float64")
    gt = ev[[c for c in ev.columns if c.startswith("v2_p_gt")]].to_numpy("float64")
    kmax = gt.shape[1] - 1
    fl = np.clip(np.floor(line).astype(int), 0, kmax)
    p_gt_floor = gt[np.arange(len(ev)), fl]                       # P(points > floor(L))
    whole = np.isclose(line, np.round(line))
    below = np.clip(fl - 1, 0, kmax)
    p_lt = np.where(fl >= 1, 1 - gt[np.arange(len(ev)), below], 0.0)  # P(points < L) for whole L
    p_whole = p_gt_floor / np.maximum(p_gt_floor + p_lt, 1e-9)
    return np.clip(np.where(whole, p_whole, p_gt_floor), 1e-4, 1 - 1e-4)


def cluster_ci(x, clusters, n_boot=1000, seed=0):
    d = pd.Series(x).groupby(clusters).agg(["sum", "size"])
    s, n = d["sum"].to_numpy(), d["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def evaluate(ev: pd.DataFrame, models: list[str], title: str):
    y = ev["points"].to_numpy("float64")
    line = ev["line"].to_numpy("float64")
    ok = y != line                                                # pushes out of log loss / Brier
    y_over = (y > line).astype(float)
    dates = ev["game_date"].astype(str).to_numpy()
    probs = {"market": ev["p_over_fair"].to_numpy("float64")}
    center = {"market": line}
    if "v2" in models:
        probs["v2"] = v2_p_over(ev)
        center["v2"] = ev["v2_q0.5"].to_numpy("float64")
    if "v1_blind" in models:
        probs["v1_blind"] = p_over_from_quantiles(ev[[f"blind_q{q}" for q in QS]].to_numpy("float64"), line)
        center["v1_blind"] = ev["blind_q0.5"].to_numpy("float64")

    print(f"\n=== {title}: {len(ev):,} player-games, {int((~ok).sum())} pushes excluded from log loss/Brier, "
          f"{ev['game_date'].min()} to {ev['game_date'].max()} ===")
    ll = {n: logloss_rows(p[ok], y_over[ok]) for n, p in probs.items()}
    br = {n: (p[ok] - y_over[ok]) ** 2 for n, p in probs.items()}
    ae = {n: np.abs(y - c) for n, c in center.items()}
    print(pd.DataFrame({n: {"log_loss": ll[n].mean(), "brier": br[n].mean(), "MAE": ae[n].mean()}
                        for n in probs}).T.round(4).to_string())

    print("\nPaired differences, 95% CI from 1,000 bootstraps over game dates (negative = first better):")
    pairs = [(m, "market") for m in models] + ([("v2", "v1_blind")] if len(models) == 2 else [])
    for a, b in pairs:
        for metric, d, rows in [("log loss", ll, ok), ("Brier", br, ok), ("MAE", ae, slice(None))]:
            m, lo, hi = cluster_ci(d[a] - d[b], dates[rows])
            print(f"  {a:8s} - {b:8s} {metric:8s}: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]   "
                  f"({100 * m / d[b].mean():+.2f}%)")

    print("\nCalibration by quintile of predicted P(over) (predicted vs realized):")
    for n, p in probs.items():
        t = pd.DataFrame({"p": p[ok], "y": y_over[ok]})
        t["bin"] = pd.qcut(t["p"], 5, duplicates="drop")
        print(f"  {n}")
        print(t.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                   realized=("y", "mean")).round(3).to_string())

    print("\nLogistic regression of 'went over' on logit(market) and logit(model) "
          "(model coefficient > 0 = information beyond the price):")
    for n in models:
        b, se = logit_fit(np.column_stack([logit(probs["market"][ok]), logit(probs[n][ok])]), y_over[ok])
        print(f"  {n:8s} coef_market {b[1]:+.3f} (se {se[1]:.3f})   coef_model {b[2]:+.3f} (se {se[2]:.3f})")
    print("  (Standard errors treat rows as independent, so they are somewhat too small.)")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-books", type=int, default=3)
    args = ap.parse_args()
    print("One-time checkpoint on lines already used for v1. NOT a tuning signal.")

    lines = pd.read_parquet(DATA / "bdl" / "lines_points.parquet")
    n_all = len(lines)
    lines = lines[lines["n_books"] >= args.min_books].reset_index(drop=True)
    lines["line"] = lines["line"].astype("float64")
    print(f"Lines with >= {args.min_books} books: {len(lines):,} of {n_all:,}")

    pred, full = load_pred()
    merged, keyset = match(lines, pred, full)
    matching_report(merged, keyset)

    ev = merged[merged["in_eval_set"]].reset_index(drop=True)
    both = ev[ev["has_v2"].astype(bool) & ev["has_v1"].astype(bool)].reset_index(drop=True)
    evaluate(both, ["v2", "v1_blind"], "Rows with both v2 and v1 blind predictions (main comparison)")
    v2_all = ev[ev["has_v2"].astype(bool)].reset_index(drop=True)
    if len(v2_all) > len(both):
        evaluate(v2_all, ["v2"], "All rows with a v2 prediction")

    out = ev.drop(columns=["name_match"])
    out.attrs = {}
    out.to_parquet(OUT / "eval_lines_holdout.parquet", index=False)
    print(f"\nSaved the joined table to {OUT / 'eval_lines_holdout.parquet'}")


if __name__ == "__main__":
    main()
