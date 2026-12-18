"""Calibration of P(points >= k) at Kalshi-style strikes k = 5, 10, ..., 40 on the 2019-2025 walk-forward.

Needs a points prediction file with v2_p_gt{k} columns (shot_model.py --p-gt).

    python multistrike_calibration.py [--file data/v2/points_pred_x_pgt.parquet]

For each strike: rows where the model gives 0.03 < p < 0.97 (Kalshi rarely lists strikes that lopsided),
log loss and Brier, mean predicted vs realized, calibration intercept and slope (logistic fit of the
outcome on logit p; slope < 1 means overconfident), and a 10-bin reliability table. Also the same pooled
over strikes, and by distance of the strike from the model's median.
No lines involved, dev seasons only.
"""
import argparse

import numpy as np
import pandas as pd

STRIKES = [5, 10, 15, 20, 25, 30, 35, 40]
LO, HI = 0.03, 0.97


def calib(p, y):
    """Logistic regression of y on [1, logit p] by Newton steps; returns intercept, slope and their SEs."""
    X = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    w = np.array([0.0, 1.0])
    for _ in range(25):
        mu = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        w = w + np.linalg.solve(H, X.T @ (y - mu))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return w[0], w[1], se[0], se[1]


def one(p, y):
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    a, b, sa, sb = calib(p, y)
    return dict(n=len(p), pred=p.mean(), actual=y.mean(), logloss=ll, brier=np.mean((p - y) ** 2),
                intercept=a, slope=b, slope_se=sb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/v2/points_pred_x_pgt.parquet")
    f = ap.parse_args().file
    d = pd.read_parquet(f)
    y_pts = d["points"].astype("float64").to_numpy()
    med = d["v2_q0.5"].astype("float64").to_numpy()
    rows, pooled = [], []
    for k in STRIKES:
        p = d[f"v2_p_gt{k - 1}"].astype("float64").to_numpy()
        y = (y_pts >= k).astype(float)
        keep = (p > LO) & (p < HI)
        rows.append(dict(strike=f"{k}+", **one(p[keep], y[keep])))
        pooled.append(pd.DataFrame({"k": k, "p": p[keep], "y": y[keep], "dist": k - med[keep],
                                    "season": d["season"].to_numpy()[keep]}))
    pd.set_option("display.width", 200)
    print(f"{f}: {len(d):,} player-games, rows with {LO} < p < {HI} per strike\n")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    P = pd.concat(pooled, ignore_index=True)
    print("\nPooled over strikes:")
    print(pd.DataFrame([one(P.p.to_numpy(), P.y.to_numpy())]).round(4).to_string(index=False))

    print("\nBy distance of strike from the model median (k - median):")
    P["dbin"] = pd.cut(P["dist"], [-60, -8, -4, -1, 1, 4, 8, 60])
    print(pd.DataFrame([dict(dist=str(b), **one(g.p.to_numpy(), g.y.to_numpy()))
                        for b, g in P.groupby("dbin", observed=True)]).round(4).to_string(index=False))

    print("\nReliability, pooled (10 bins of predicted probability):")
    P["pbin"] = pd.cut(P["p"], np.linspace(0, 1, 11))
    print(P.groupby("pbin", observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean"))
          .round(3).to_string())

    print("\nBy season (pooled strikes):")
    print(pd.DataFrame([dict(season=s, **one(g.p.to_numpy(), g.y.to_numpy()))
                        for s, g in P.groupby("season")]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
