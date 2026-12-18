"""
Step 3: how much of the points forecast error comes from not knowing minutes?

Run (after features_and_baselines.py):  python oracle_minutes_diagnostic.py

Compares four points forecasts, all of the form  minutes_estimate x ppm_ewm20:
  1. projected   : min_ewm5 (the b3 baseline)
  2. ols_basic   : OLS minutes model on prior-game features (no lineup info)
  3. ols_starter : same, plus the player's starter flag for that game
  4. oracle      : ACTUAL minutes (not available before tip -- this is a ceiling)

Same walk-forward split and quantile construction as features_and_baselines.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from features_and_baselines import (
    MIN_GAMES_PRIOR, MIN_THRESHOLD, QS, TEST_SEASONS, pinball, quantile_forecast,
)

DATA = Path("data")


def fit_predict_minutes(tr, te, cols):
    """OLS of actual minutes on `cols`, fit on `tr`, returns (train_pred, test_pred)."""
    def design(d):
        return np.column_stack([np.ones(len(d))] + [d[c].to_numpy("float64") for c in cols])
    beta, *_ = np.linalg.lstsq(design(tr), tr["minutes"].to_numpy("float64"), rcond=None)
    return np.clip(design(tr) @ beta, 0, 48), np.clip(design(te) @ beta, 0, 48)


def main():
    df = pd.read_parquet(DATA / "features.parquet")
    for c in ["points", "minutes", "min_ewm_prior", "min_ewm5", "ppm_ewm20", "b3_min_x_rate",
              "rest_days", "is_home", "is_b2b", "season", "games_prior"]:
        df[c] = df[c].astype("float64")
    df["starter_f"] = df["starter"].fillna(False).astype(bool).astype("float64")
    df["rest_capped"] = df["rest_days"].clip(upper=7).fillna(7)
    df["is_b2b"] = df["is_b2b"].fillna(0)

    ok = (
        (df["min_ewm_prior"] >= MIN_THRESHOLD)
        & (df["games_prior"] >= MIN_GAMES_PRIOR)
        & df[["min_ewm5", "ppm_ewm20", "b3_min_x_rate"]].notna().all(axis=1)
    )
    ev = df[ok].reset_index(drop=True)
    print(f"Evaluation rows: {len(ev):,}")

    basic_cols = ["min_ewm5", "min_ewm_prior", "is_b2b", "rest_capped", "is_home"]
    starter_cols = basic_cols + ["starter_f"]

    names = ["projected", "ols_basic", "ols_starter", "oracle"]
    qf = {n: [] for n in names}           # quantile forecasts, one array per test season
    min_pred = {n: [] for n in names}     # the minutes estimate each model used
    ys, seasons, exp_min, act_min = [], [], [], []

    for ts in TEST_SEASONS:
        tr, te = ev[ev["season"] < ts], ev[ev["season"] == ts]
        if len(tr) < 5000 or te.empty:
            continue
        rate_tr, rate_te = tr["ppm_ewm20"].to_numpy(), te["ppm_ewm20"].to_numpy()
        y_tr = tr["points"].to_numpy()

        m = {
            "projected": (tr["min_ewm5"].to_numpy(), te["min_ewm5"].to_numpy()),
            "ols_basic": fit_predict_minutes(tr, te, basic_cols),
            "ols_starter": fit_predict_minutes(tr, te, starter_cols),
            "oracle": (tr["minutes"].to_numpy(), te["minutes"].to_numpy()),
        }
        for n, (mtr, mte) in m.items():
            qf[n].append(quantile_forecast(mtr * rate_tr, y_tr, mte * rate_te))
            min_pred[n].append(mte)
        ys.append(te["points"].to_numpy())
        seasons.append(te["season"].to_numpy())
        exp_min.append(te["min_ewm_prior"].to_numpy())
        act_min.append(te["minutes"].to_numpy())

    y = np.concatenate(ys)
    season = np.concatenate(seasons)
    exp_min = np.concatenate(exp_min)
    actual_min = np.concatenate(act_min)
    qf = {n: np.vstack(v) for n, v in qf.items()}
    min_pred = {n: np.concatenate(v) for n, v in min_pred.items()}

    # ---- overall
    rows = []
    for n in names:
        pin = np.mean([pinball(y, qf[n][:, i], q) for i, q in enumerate(QS)])
        mae_pts = np.mean(np.abs(y - qf[n][:, 2]))
        mae_min = np.mean(np.abs(actual_min - min_pred[n]))
        rows.append({"model": n, "mean_pinball": pin, "MAE_points": mae_pts, "MAE_minutes": mae_min})
    out = pd.DataFrame(rows).set_index("model")
    print("\nOverall:")
    print(out.round(3).to_string())

    base, orc = out.loc["projected", "mean_pinball"], out.loc["oracle", "mean_pinball"]
    print(f"\nPinball ceiling from perfect minutes: {base:.3f} -> {orc:.3f} "
          f"({100 * (base - orc) / base:.1f}% reduction)")
    for n in ["ols_basic", "ols_starter"]:
        closed = (base - out.loc[n, "mean_pinball"]) / (base - orc)
        print(f"{n}: closes {100 * closed:.1f}% of the gap between projected and oracle")

    # ---- by season
    per = pd.DataFrame({n: [np.mean([pinball(y[season == s], qf[n][season == s, i], q)
                                     for i, q in enumerate(QS)]) for s in sorted(set(season))]
                        for n in names}, index=sorted(set(season)))
    print("\nMean pinball by test season:")
    print(per.round(3).to_string())

    # ---- where do minutes errors live?
    err = pd.DataFrame({"bucket": pd.cut(exp_min, [15, 20, 25, 30, 35, 50]),
                        "proj_err": np.abs(actual_min - min_pred["projected"]),
                        "ols_starter_err": np.abs(actual_min - min_pred["ols_starter"])})
    print("\nMean absolute minutes error by expected-minutes bucket:")
    print(err.groupby("bucket", observed=True).mean().round(2).to_string())


if __name__ == "__main__":
    main()