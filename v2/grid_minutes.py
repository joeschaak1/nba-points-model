"""
Quick LightGBM capacity check for the minutes model (overnight round 2026-12-12). Dev seasons only.

For each split season S in SPLITS: train once on all training rows before S starts, score S's
evaluation rows. Central quantiles only (0.25, 0.5, 0.75), since the goal is over/under accuracy.
Settings that clearly beat t_big here earn a full walk-forward run; nothing is chosen from this alone.

Run: python grid_minutes.py [--feats eos|wowy]
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from minutes_model import PARAMS, VARIANTS, load

SPLITS = [2022, 2024]
QS = [0.25, 0.5, 0.75]
GRID = {
    "t_big":      dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
    "t1200":      dict(n_estimators=1200, learning_rate=0.03, num_leaves=31, min_child_samples=100),
    "l63":        dict(n_estimators=1200, learning_rate=0.03, num_leaves=63, min_child_samples=50),
    "l63_slow":   dict(n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=100),
    "l127":       dict(n_estimators=1000, learning_rate=0.03, num_leaves=127, min_child_samples=200),
}
SEEDS_BAG = 3            # also: t_big averaged over this many seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="t_big", help="minutes variant whose feature list to use")
    args = ap.parse_args()
    cols = VARIANTS[args.feats]
    df = load()
    rows = []
    for S in SPLITS:
        start = df.loc[df["season"] == S, "game_date"].min()
        tr = df[df["train_ok"] & (df["game_date"] < start)]
        te = df[(df["season"] == S) & df["eval_ok"]]
        y = te["minutes"].to_numpy("float64")
        configs = {n: [dict(p, random_state=0)] for n, p in GRID.items()}
        configs[f"t_big_bag{SEEDS_BAG}"] = [dict(GRID["t_big"], random_state=s) for s in range(SEEDS_BAG)]
        for name, plist in configs.items():
            t0 = time.time()
            loss = []
            for q in QS:
                pred = np.mean([lgb.LGBMRegressor(alpha=q, **{**PARAMS, **p}).fit(tr[cols], tr["minutes"])
                                .predict(te[cols]) for p in plist], axis=0)
                d = y - pred
                loss.append(np.maximum(q * d, (q - 1) * d))
                if q == 0.5:
                    mae = np.mean(np.abs(d))
            rows.append(dict(season=S, config=name, pinball_c3=np.mean(loss), mae_median=mae,
                             secs=round(time.time() - t0)))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    piv = r.pivot(index="config", columns="season", values=["pinball_c3", "mae_median"])
    base = piv.loc["t_big"]
    print(f"\nfeatures: {args.feats} ({len(cols)}), train before each season, central quantiles 0.25/0.5/0.75")
    print(piv.round(4).to_string())
    print("\nrelative to t_big (%):")
    print((100 * (piv / base - 1)).round(2).to_string())


if __name__ == "__main__":
    main()
