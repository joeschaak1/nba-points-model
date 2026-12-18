"""
Step 5: two-stage LightGBM model for points quantiles, walk-forward by season.

Run (after teammate_availability.py):  pip install lightgbm   then   python lgbm_points_model.py

Stage 1: predict MINUTES (out-of-fold on the training seasons, so stage 2 isn't fed
         over-optimistic in-sample minutes).
Stage 2: predict the 10/25/50/75/90th percentiles of POINTS, using predicted minutes,
         per-minute rate, recent scoring, rest, position, and teammate/opponent availability.

Two variants are run, because they rest on different timing assumptions:
  lgbm_nostarter : no starter flag (usable earlier in the day)
  lgbm_starter   : includes the starter flag (only valid if you bet after lineups are announced)

Reads:   data/features_v2.parquet
Writes:  data/predictions_lgbm.parquet   (out-of-sample quantile forecasts, for later line comparison)

Runtime: expect roughly 5-15 minutes. Same evaluation rows, split and metrics as the earlier scripts.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from features_and_baselines import (
    MIN_GAMES_PRIOR, MIN_THRESHOLD, QS, TEST_SEASONS, pinball, quantile_forecast,
)

DATA = Path("data")

AVAIL = ["absent_n", "absent_min", "absent_pts", "absent_fga", "absent_max_min",
         "new_absent_n", "new_absent_min", "new_absent_pts"]
BASE = ["min_ewm5", "min_ewm_prior", "min_avg_prior", "pts_ewm10", "pts_std", "pts_avg_prior",
        "ppm_ewm20", "is_home", "is_b2b", "rest_capped", "games_prior"]
TEAM = AVAIL + [f"opp_{c}" for c in AVAIL]

COMMON = dict(learning_rate=0.04, num_leaves=15, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=-1,
              random_state=0)
MIN_PARAMS = dict(objective="regression", n_estimators=300, **COMMON)
Q_PARAMS = dict(objective="quantile", n_estimators=300, **COMMON)


def prepare() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "features_v2.parquet")
    numeric = (["points", "minutes", "season", "rest_days", "is_home", "is_b2b", "games_prior",
                "min_ewm5", "min_ewm_prior", "min_avg_prior", "pts_ewm10", "pts_std",
                "pts_avg_prior", "ppm_ewm20", "b3_min_x_rate"] + TEAM)
    for c in numeric:
        df[c] = df[c].astype("float64")
    df["starter_f"] = df["starter"].fillna(False).astype(bool).astype("float64")
    df["rest_capped"] = df["rest_days"].clip(upper=7).fillna(7)
    df["is_b2b"] = df["is_b2b"].fillna(0)
    df["pos"] = pd.Categorical(df["athlete_position_abbreviation"].astype(str))

    ok = ((df["min_ewm_prior"] >= MIN_THRESHOLD) & (df["games_prior"] >= MIN_GAMES_PRIOR)
          & df[["min_ewm5", "ppm_ewm20", "b3_min_x_rate"]].notna().all(axis=1))
    return df[ok].reset_index(drop=True)


def fit_minutes(tr, te, cols):
    """Out-of-fold minutes for tr (grouped by season), plus predictions for te."""
    X, y, groups = tr[cols], tr["minutes"], tr["season"].to_numpy()
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(n_splits=min(3, len(np.unique(groups)))).split(X, y, groups):
        m = lgb.LGBMRegressor(**MIN_PARAMS).fit(X.iloc[a], y.iloc[a])
        oof[b] = m.predict(X.iloc[b])
    full = lgb.LGBMRegressor(**MIN_PARAMS).fit(X, y)
    return np.clip(oof, 0, 48), np.clip(full.predict(te[cols]), 0, 48)


def run_variant(tr, te, use_starter):
    min_cols = BASE + TEAM + ["pos"] + (["starter_f"] if use_starter else [])
    tr, te = tr.copy(), te.copy()
    tr["min_hat"], te["min_hat"] = fit_minutes(tr, te, min_cols)
    for d in (tr, te):
        d["pts_hat"] = d["min_hat"] * d["ppm_ewm20"]
    pts_cols = min_cols + ["min_hat", "pts_hat"]

    preds, models = [], {}
    for q in QS:
        m = lgb.LGBMRegressor(alpha=q, **Q_PARAMS).fit(tr[pts_cols], tr["points"])
        preds.append(m.predict(te[pts_cols]))
        models[q] = m
    out = np.clip(np.sort(np.column_stack(preds), axis=1), 0, None)   # no crossing quantiles
    return out, models, pts_cols


def main():
    ev = prepare()
    print(f"Evaluation rows: {len(ev):,}")

    variants = {"lgbm_nostarter": False, "lgbm_starter": True}
    names = ["b3_baseline"] + list(variants)
    parts, last_models = [], {}

    for ts in TEST_SEASONS:
        tr, te = ev[ev["season"] < ts], ev[ev["season"] == ts]
        if len(tr) < 5000 or te.empty:
            continue
        print(f"Test season {int(ts)}: train {len(tr):,} / test {len(te):,}")
        out = te[["season", "game_id", "athlete_id", "game_date", "points",
                  "min_ewm_prior", "is_home", "is_b2b"]].copy()
        b3 = quantile_forecast(tr["b3_min_x_rate"].to_numpy(), tr["points"].to_numpy(),
                               te["b3_min_x_rate"].to_numpy())
        for i, q in enumerate(QS):
            out[f"b3_baseline_q{q}"] = b3[:, i]
        for name, use_starter in variants.items():
            qf, models, cols = run_variant(tr, te, use_starter)
            for i, q in enumerate(QS):
                out[f"{name}_q{q}"] = qf[:, i]
            last_models[name] = (models, cols)
        parts.append(out)

    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(DATA / "predictions_lgbm.parquet", index=False)
    y = res["points"].to_numpy("float64")

    rows = []
    for n in names:
        pin = [pinball(y, res[f"{n}_q{q}"].to_numpy(), q) for q in QS]
        cov = [np.mean(y < res[f"{n}_q{q}"].to_numpy()) for q in QS]
        rows.append({"model": n, "mean_pinball": np.mean(pin),
                     "MAE_median": np.mean(np.abs(y - res[f"{n}_q0.5"].to_numpy())),
                     **{f"cov_{q}": c for q, c in zip(QS, cov)}})
    summary = pd.DataFrame(rows).set_index("model")
    print("\nOverall (walk-forward, out-of-sample):")
    print(summary.round(3).to_string())

    base = summary.loc["b3_baseline", "mean_pinball"]
    for n in variants:
        print(f"{n}: {100 * (base - summary.loc[n, 'mean_pinball']) / base:.2f}% lower pinball than b3")

    per = pd.DataFrame({n: res.groupby("season").apply(
        lambda d, n=n: np.mean([pinball(d["points"].to_numpy("float64"),
                                        d[f"{n}_q{q}"].to_numpy(), q) for q in QS]),
        include_groups=False) for n in names})
    per.index = per.index.astype(int)
    print("\nMean pinball by test season:")
    print(per.round(3).to_string())

    best = min(variants, key=lambda n: summary.loc[n, "mean_pinball"])
    below = pd.Series(y < res[f"{best}_q0.5"].to_numpy(), index=res.index, name="below_median")
    cond = res.assign(below_median=below)
    print(f"\nShare of outcomes below the {best} median (target 0.50):")
    print(cond.groupby(pd.cut(cond["min_ewm_prior"], [15, 20, 25, 30, 35, 50]),
                       observed=True)["below_median"].agg(["count", "mean"]).round(3).to_string())
    print(cond.groupby("is_home")["below_median"].agg(["count", "mean"]).round(3).to_string())
    print(cond.groupby("is_b2b")["below_median"].agg(["count", "mean"]).round(3).to_string())

    models, cols = last_models[best]
    imp = pd.Series(models[0.5].booster_.feature_importance("gain"), index=cols)
    print(f"\nTop features by gain ({best}, median model, last test season):")
    print((100 * imp / imp.sum()).sort_values(ascending=False).head(15).round(1).to_string())


if __name__ == "__main__":
    main()