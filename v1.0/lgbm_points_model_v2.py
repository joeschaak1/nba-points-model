"""
Step 6b: the two-stage LightGBM points model, now with the extended feature set.

Run (after extra_features.py):  python lgbm_points_model_v2.py

Same evaluation rows, walk-forward split and metrics as lgbm_points_model.py, so the numbers are
directly comparable. New inputs: shot volume / efficiency / volatility, pace, opponent strength,
and a net-rating differential (spread proxy). Stage 2 also gets a shot-based points estimate:
    pts_hat_shots = predicted minutes * 2 * (FGA/min + 0.44 * FTA/min) * true-shooting %

Reads:   data/features_v3.parquet
Writes:  data/predictions_lgbm3.parquet
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from extra_features import GAME_NEW, PLAYER_NEW
from features_and_baselines import (
    MIN_GAMES_PRIOR, MIN_THRESHOLD, QS, TEST_SEASONS, pinball, quantile_forecast,
)
from lgbm_points_model import BASE, Q_PARAMS, TEAM, fit_minutes

DATA = Path("data")

# Results from the previous run (same rows, same split), for reference only.
PREVIOUS = {"lgbm_nostarter": 1.675, "lgbm_starter": 1.663}


def prepare() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "features_v3.parquet")
    numeric = (["points", "minutes", "season", "rest_days", "is_home", "is_b2b", "games_prior",
                "min_ewm5", "min_ewm_prior", "min_avg_prior", "pts_ewm10", "pts_std",
                "pts_avg_prior", "ppm_ewm20", "b3_min_x_rate"] + TEAM + PLAYER_NEW + GAME_NEW)
    for c in numeric:
        df[c] = df[c].astype("float64")
    df["starter_f"] = df["starter"].fillna(False).astype(bool).astype("float64")
    df["rest_capped"] = df["rest_days"].clip(upper=7).fillna(7)
    df["is_b2b"] = df["is_b2b"].fillna(0)
    df["pos"] = pd.Categorical(df["athlete_position_abbreviation"].astype(str))

    ok = ((df["min_ewm_prior"] >= MIN_THRESHOLD) & (df["games_prior"] >= MIN_GAMES_PRIOR)
          & df[["min_ewm5", "ppm_ewm20", "b3_min_x_rate"]].notna().all(axis=1))
    return df[ok].reset_index(drop=True)


def run_variant(tr, te, use_starter):
    min_cols = BASE + TEAM + PLAYER_NEW + GAME_NEW + ["pos"] + (["starter_f"] if use_starter else [])
    tr, te = tr.copy(), te.copy()
    tr["min_hat"], te["min_hat"] = fit_minutes(tr, te, min_cols)
    for d in (tr, te):
        d["pts_hat"] = d["min_hat"] * d["ppm_ewm20"]
        d["pts_hat_shots"] = (d["min_hat"] * 2.0 * (d["fga_pm20"] + 0.44 * d["fta_pm20"])
                              * d["ts_ewm20"])
    pts_cols = min_cols + ["min_hat", "pts_hat", "pts_hat_shots"]

    preds, models = [], {}
    for q in QS:
        m = lgb.LGBMRegressor(alpha=q, **Q_PARAMS).fit(tr[pts_cols], tr["points"])
        preds.append(m.predict(te[pts_cols]))
        models[q] = m
    out = np.clip(np.sort(np.column_stack(preds), axis=1), 0, None)
    return out, models, pts_cols


def main():
    ev = prepare()
    print(f"Evaluation rows: {len(ev):,}")

    variants = {"lgbm3_nostarter": False, "lgbm3_starter": True}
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
    res.to_parquet(DATA / "predictions_lgbm3.parquet", index=False)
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
    for n, old in zip(variants, PREVIOUS):
        new = summary.loc[n, "mean_pinball"]
        print(f"{n}: {100 * (base - new) / base:.2f}% lower pinball than b3; "
              f"previous feature set ({old}) was {PREVIOUS[old]:.3f}, now {new:.3f}")

    per = pd.DataFrame({n: res.groupby("season").apply(
        lambda d, n=n: np.mean([pinball(d["points"].to_numpy("float64"),
                                        d[f"{n}_q{q}"].to_numpy(), q) for q in QS]),
        include_groups=False) for n in names})
    per.index = per.index.astype(int)
    print("\nMean pinball by test season:")
    print(per.round(3).to_string())

    best = min(variants, key=lambda n: summary.loc[n, "mean_pinball"])
    cond = res.assign(below_median=(y < res[f"{best}_q0.5"].to_numpy()))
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