"""
v2 step 3: minutes distribution model, retrained through the season, scored on 2019-2025.

Run (after minutes_features.py):
    python minutes_model.py                         # default variants, retrain every 28 days
    python minutes_model.py --variants v2 v2_eos    # a subset
    python minutes_model.py --fresh                 # ignore cached windows

Each window of --every-days days is predicted by models trained on every eligible row dated
strictly BEFORE the window start (asserted). Each season starts a new window sequence.
Every variant is cached per window in data/v2/minutes_cache/<variant>_<start>_<n>d.parquet.

Variants (same training rows, same windows, same quantile method):
  ewm5        min_ewm5 plus empirical residual quantiles by decile of min_ewm5 (no model)
  v1_blind    LightGBM quantiles on v1's blind feature set (data/features_v3.parquet)
  v2_noblow   v2 features without the blowout/team-strength columns (not in the default run)
  v2          FEATURES
  v2_plus     FEATURES_PLUS = v2 + season-split and age features
  v2_eos      FEATURES_EOS  = v2_plus + standings / end-of-season features
  oracle_abs  v2_eos + v1's SAME-GAME teammate/opponent absence features. DIAGNOSTIC ONLY: it
              knows who actually sat out, i.e. perfect injury news. It measures what injury-report
              data could be worth. Written to a separate file and never used downstream.

Quantiles fit: 0.05 0.1 0.25 0.5 0.75 0.9 0.95 (sorted so they never cross). Scored on the five
v1 quantiles (0.1 ... 0.9) so pinball numbers are on the same footing as v1.

Training rows:   games_prior >= 5 and min_ewm_prior >= 10 (pre-game information only)
Evaluation rows: games_prior >= 10 and min_ewm_prior >= 15 (the v1 universe), seasons 2019-2025

Reads:   data/v2/minutes_features.parquet, data/features_v3.parquet, data/features_v2.parquet
Writes:  data/v2/minutes_pred.parquet (pre-game variants only)
         data/v2/minutes_pred_oracle.parquet (oracle_abs, diagnostic)
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from minutes_features import BLOWOUT_COLS, FEATURES, FEATURES_EOS, FEATURES_PLUS
from extra_features import ROT_COLS
from injury_features import INJ_COLS

DATA = Path("data")
OUT = DATA / "v2"
CACHE = OUT / "minutes_cache"
DEV_SEASONS = list(range(2019, 2026))
HOLDOUT_SEASONS = [2026]     # 2025-26: lines already used for v1; --holdout only, never for tuning
QS_FIT = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
KEYS = ["season", "game_id", "athlete_id", "game_date", "minutes"]
INFO = ["start_ewm5", "games_since_return", "abs_exp_margin", "min_ewm_prior", "games_season_prior",
        "age", "games_remaining", "gap10"]

PARAMS = dict(objective="quantile", n_estimators=300, learning_rate=0.04, num_leaves=15,
              min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=5.0, verbose=-1, n_jobs=-1, random_state=0)

V1_BASE = ["min_ewm5", "min_ewm_prior", "min_avg_prior", "pts_ewm10", "pts_std", "pts_avg_prior",
           "ppm_ewm20", "is_home", "is_b2b", "rest_capped", "games_prior"]
V1_NEW = ["fga_ewm10", "fta_ewm10", "fg3a_ewm10", "tov_ewm10", "fga_pm20", "fta_pm20", "fg3a_pm20",
          "tov_pm20", "usage_pm20", "ts_ewm20", "pts_sd20", "min_sd10", "team_pace10",
          "opp_team_pace10", "exp_pace_rel", "team_off_rel", "team_def_rel", "opp_off_rel",
          "opp_def_rel", "net_rtg_diff"]
V1_COLS = [f"v1_{c}" for c in V1_BASE + V1_NEW] + ["pos"]
ORACLE_RAW = ["absent_n", "absent_min", "absent_pts", "absent_fga", "absent_max_min",
              "new_absent_n", "new_absent_min", "new_absent_pts"]
ORACLE_COLS = [f"orc_{c}" for c in ORACLE_RAW + [f"opp_{c}" for c in ORACLE_RAW]]

VARIANTS = {
    "v1_blind": V1_COLS,
    "v2_noblow": [c for c in FEATURES if c not in BLOWOUT_COLS],
    "v2": FEATURES,
    "v2_plus": FEATURES_PLUS,
    "v2_eos": FEATURES_EOS,
    "oracle_abs": FEATURES_EOS + ORACLE_COLS,
}
DIAGNOSTIC = {"oracle_abs"}
DEFAULT = ["v1_blind", "v2", "v2_plus", "v2_eos", "oracle_abs"]

# ---- tail fix and tuning pass (all on FEATURES_EOS). Per-variant settings; others use the defaults.
QS_TAIL = np.array([0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99])
BIG = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100)
RECENCY_HL_DAYS = 730                     # training-row weight halves every two years before the window
VARIANTS.update({
    "v2_eos_tail": FEATURES_EOS,          # same model as v2_eos, plus 1/2/98/99% quantiles
    "t_recency": FEATURES_EOS,
    "t_big": FEATURES_EOS,
    "t_big_recency": FEATURES_EOS,
    "t_big_tail": FEATURES_EOS,           # t_big settings with the 1/2/98/99% tail quantiles
    # overnight round 2026-12-12 (extra_features.py), all with t_big settings, compared with t_big
    "x_wowy": FEATURES_EOS + ["wowy_min", "wowy_n"],
    "x_rot": FEATURES_EOS + ROT_COLS,
    "x_all": FEATURES_EOS + ["wowy_min", "wowy_n"] + ROT_COLS,
    "x_rot_tail": FEATURES_EOS + ROT_COLS,    # x_rot with the 1/2/98/99% tail quantiles
    # injury reports (injury_features.py): x_rot_tail + pre-game report statuses
    "x_inj": FEATURES_EOS + ROT_COLS + INJ_COLS,
    # same columns, rebuilt 2026-12-14: every injury report (decision-hour snapshot) + live-parity feature fixes
    "x_inj2": FEATURES_EOS + ROT_COLS + INJ_COLS,
})
CFG = {
    "v2_eos_tail": dict(qs=QS_TAIL),
    "t_recency": dict(recency=True),
    "t_big": dict(params=BIG),
    "t_big_recency": dict(params=BIG, recency=True),
    "t_big_tail": dict(params=BIG, qs=QS_TAIL),
    "x_wowy": dict(params=BIG),
    "x_rot": dict(params=BIG),
    "x_all": dict(params=BIG),
    "x_rot_tail": dict(params=BIG, qs=QS_TAIL),
    "x_inj": dict(params=BIG, qs=QS_TAIL),
    "x_inj2": dict(params=BIG, qs=QS_TAIL),
}

# Outcome columns that must never be features of a pre-game variant.
FORBIDDEN = {"minutes", "points", "starter_f", "margin", "total"}
for _n, _c in VARIANTS.items():
    assert not FORBIDDEN & set(_c), f"{_n} uses an outcome column"
    if _n not in DIAGNOSTIC:
        assert not any(c.startswith("orc_") for c in _c), f"{_n} uses same-game absence features"


def pinball(y, p, q):
    d = y - p
    return np.mean(np.maximum(q * d, (q - 1) * d))


def load(wide=False) -> pd.DataFrame:
    df = pd.read_parquet(OUT / "minutes_features.parquet")
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.normalize()

    v1 = pd.read_parquet(DATA / "features_v3.parquet",
                         columns=["game_id", "athlete_id", "rest_days"] + [c for c in V1_BASE + V1_NEW
                                                                         if c != "rest_capped"])
    for c in v1.columns:
        v1[c] = pd.to_numeric(v1[c]).astype("float64")
    v1["rest_capped"] = v1["rest_days"].clip(upper=7).fillna(7)
    v1["is_b2b"] = v1["is_b2b"].fillna(0)
    v1 = v1.drop(columns="rest_days")
    v1 = v1.rename(columns={c: f"v1_{c}" for c in v1.columns if c not in ("game_id", "athlete_id")})
    v1[["game_id", "athlete_id"]] = v1[["game_id", "athlete_id"]].astype("int64")
    df = df.merge(v1, on=["game_id", "athlete_id"], how="left", validate="one_to_one")

    orc = pd.read_parquet(DATA / "features_v2.parquet",
                          columns=["game_id", "athlete_id"] + ORACLE_RAW + [f"opp_{c}" for c in ORACLE_RAW])
    for c in orc.columns:
        orc[c] = pd.to_numeric(orc[c]).astype("float64")
    orc = orc.rename(columns={c: f"orc_{c}" for c in orc.columns if c not in ("game_id", "athlete_id")})
    orc[["game_id", "athlete_id"]] = orc[["game_id", "athlete_id"]].astype("int64")
    df = df.merge(orc, on=["game_id", "athlete_id"], how="left", validate="one_to_one")

    xp = OUT / "extra_features.parquet"
    if xp.exists():
        df = df.merge(pd.read_parquet(xp), on=["game_id", "athlete_id"], how="left", validate="one_to_one")
    ip = OUT / "injury_features.parquet"
    if ip.exists():
        df = df.merge(pd.read_parquet(ip), on=["game_id", "athlete_id"], how="left", validate="one_to_one")

    df["train_ok"] = (df["games_prior"] >= 5) & (df["min_ewm_prior"] >= 10) & df["minutes"].notna()
    df["eval_ok"] = ((df["games_prior"] >= 5) & (df["min_ewm_prior"] >= 10) if wide
                     else (df["games_prior"] >= 10) & (df["min_ewm_prior"] >= 15))
    return df


def ewm5_quantiles(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    tp, ty, xp = tr["min_ewm5"].to_numpy(), tr["minutes"].to_numpy(), te["min_ewm5"].to_numpy()
    edges = np.unique(np.quantile(tp, np.linspace(0, 1, 11)))[1:-1]
    tb, xb = np.digitize(tp, edges), np.digitize(xp, edges)
    table = np.vstack([np.quantile(ty[tb == b] - tp[tb == b], QS_FIT) for b in range(len(edges) + 1)])
    return np.clip(xp[:, None] + table[xb], 0, 58)


def gbm_quantiles(tr, te, cols, qs=QS_FIT, params=None, weight=None):
    preds = []
    pr = {**PARAMS, **(params or {})}
    for q in qs:
        m = lgb.LGBMRegressor(alpha=q, **pr).fit(tr[cols], tr["minutes"], sample_weight=weight)
        preds.append(m.predict(te[cols]))
    return np.clip(np.sort(np.column_stack(preds), axis=1), 0, 58)


def windows(df, every, seasons=DEV_SEASONS):
    out = []
    for s in seasons:
        d = df.loc[df["season"] == s, "game_date"]
        for start in pd.date_range(d.min(), d.max(), freq=f"{every}D"):
            out.append((s, start, min(start + pd.Timedelta(days=every), d.max() + pd.Timedelta(days=1))))
    return out


def cluster_ci(loss_a, loss_b, clusters, n_boot=1000, seed=0):
    """Mean of (a - b) with a 95% bootstrap CI that resamples whole game dates."""
    d = pd.Series(loss_a - loss_b).groupby(clusters).agg(["sum", "size"])
    s, n = d["sum"].to_numpy(), d["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def row_pinball(y, qf):
    """Per-row mean pinball over the 5 scoring quantiles. qf columns follow QS_FIT."""
    cols = [list(QS_FIT).index(q) for q in QS]
    d = y[:, None] - qf[:, cols]
    return np.mean(np.maximum(QS * d, (QS - 1) * d), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-days", type=int, default=28)
    ap.add_argument("--variants", nargs="+", default=DEFAULT, choices=list(VARIANTS))
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--holdout", action="store_true",
                    help="predict the 2025-26 holdout season instead (frozen settings; not for tuning)")
    ap.add_argument("--wide", action="store_true",
                    help="evaluate the wider universe games_prior >= 5, min_ewm_prior >= 10 (= training filter); "
                         "cache suffix _w, writes minutes_pred[_holdout]_wide.parquet")
    args = ap.parse_args()

    df = load(args.wide)
    W = "_w" if args.wide else ""
    CACHE.mkdir(parents=True, exist_ok=True)
    seasons = HOLDOUT_SEASONS if args.holdout else DEV_SEASONS
    wins = windows(df, args.every_days, seasons)
    label = f"{seasons[0]}-{seasons[-1]}" if len(seasons) > 1 else f"{seasons[0]} (holdout)"
    print(f"{len(wins)} windows of {args.every_days} days over seasons {label}; "
          f"variants: {args.variants}")

    parts = []
    t0 = time.time()
    for i, (season, start, end) in enumerate(wins, 1):
        te = df[(df["season"] == season) & (df["game_date"] >= start) & (df["game_date"] < end)
                & df["eval_ok"]]
        if te.empty:
            continue
        tr = df[df["train_ok"] & (df["game_date"] < start)]
        assert tr["game_date"].max() < start, "training data must predate the window"
        out = te[KEYS + INFO].copy()
        qf = ewm5_quantiles(tr, te)
        for j, q in enumerate(QS_FIT):
            out[f"ewm5_q{q}"] = qf[:, j]
        fitted = []
        for name in args.variants:
            path = CACHE / f"{name}{W}_{start.date()}_{args.every_days}d.parquet"
            if path.exists() and not args.fresh:
                ex = pd.read_parquet(path)
            else:
                cfg = CFG.get(name, {})
                qs = cfg.get("qs", QS_FIT)
                w = (0.5 ** ((start - tr["game_date"]).dt.days.to_numpy() / RECENCY_HL_DAYS)
                     if cfg.get("recency") else None)
                qf = gbm_quantiles(tr, te, VARIANTS[name], qs=qs, params=cfg.get("params"), weight=w)
                ex = te[["game_id", "athlete_id"]].copy()
                for j, q in enumerate(qs):
                    ex[f"{name}_q{q}"] = qf[:, j]
                ex.attrs = {}
                ex.to_parquet(path, index=False)
                fitted.append(name)
            assert len(ex) == len(te), f"stale cache {path.name}: rerun with --fresh"
            out = out.merge(ex, on=["game_id", "athlete_id"], how="left", validate="one_to_one")
        parts.append(out)
        if fitted:
            print(f"window {i}/{len(wins)} {start.date()}: train {len(tr):,}, predict {len(te):,}, "
                  f"fit {', '.join(fitted)} [{(time.time() - t0) / 60:.1f} min]", flush=True)

    res = pd.concat(parts, ignore_index=True)
    res.attrs = {}
    pre = [c for c in res.columns if not any(c.startswith(f"{d}_q") for d in DIAGNOSTIC)]
    keep = res[pre]
    old_path = OUT / (("minutes_pred_holdout" if args.holdout else "minutes_pred") + ("_wide" if args.wide else "") + ".parquet")
    if old_path.exists() and not args.holdout:
        old = pd.read_parquet(old_path)
        extra = [c for c in old.columns if c not in keep.columns and "_q" in c]
        if extra:
            keep = keep.merge(old[["game_id", "athlete_id"] + extra], on=["game_id", "athlete_id"], how="left")
    keep.to_parquet(old_path, index=False)
    diag = [n for n in args.variants if n in DIAGNOSTIC]
    if diag and not args.holdout and not args.wide:
        res[KEYS + [c for c in res.columns if any(c.startswith(f"{d}_q") for d in diag)]].to_parquet(
            OUT / "minutes_pred_oracle.parquet", index=False)

    names = ["ewm5"] + list(args.variants)
    y = res["minutes"].to_numpy("float64")
    print(f"\nPredictions: {len(res):,} player-games, {res['game_date'].min().date()} to "
          f"{res['game_date'].max().date()} -> {old_path}")

    qmat = {n: res[[f"{n}_q{q}" for q in QS_FIT]].to_numpy() for n in names}
    loss = {n: row_pinball(y, qmat[n]) for n in names}

    rows = []
    for n in names:
        r = {"model": n + (" (DIAGNOSTIC)" if n in DIAGNOSTIC else ""), "mean_pinball": loss[n].mean(),
             "MAE_median": np.mean(np.abs(y - res[f"{n}_q0.5"].to_numpy()))}
        for q in QS_FIT:
            r[f"cov_{q}"] = float(np.mean(y < res[f"{n}_q{q}"].to_numpy()))
        r["width_80"] = float(np.mean(res[f"{n}_q0.9"] - res[f"{n}_q0.1"]))
        rows.append(r)
    print(f"\nMinutes, walk-forward {label} (coverage = share of actuals below each quantile):")
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())

    dates = res["game_date"].to_numpy()
    pairs = [("v2", "v1_blind"), ("v2_plus", "v2"), ("v2_eos", "v2_plus"), ("oracle_abs", "v2_eos"),
             ("v1_blind", "ewm5"), ("v2_eos_tail", "v2_eos"), ("t_recency", "v2_eos"), ("t_big", "v2_eos"),
             ("t_big_recency", "v2_eos"), ("t_big_tail", "t_big"),
             ("x_wowy", "t_big"), ("x_rot", "t_big"), ("x_all", "t_big"), ("x_all", "x_wowy"), ("x_rot_tail", "x_rot"), ("x_inj", "x_rot_tail"), ("x_inj2", "x_inj")]
    print("\nPaired differences in mean pinball (negative = first model better), "
          "95% CI from 1,000 bootstraps over game dates:")
    for a, b in pairs:
        if a in loss and b in loss:
            m, lo, hi = cluster_ci(loss[a], loss[b], dates)
            print(f"  {a:10s} - {b:9s}: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]   ({100 * m / loss[b].mean():+.2f}%)")

    print("\nMean pinball by season:")
    print(pd.DataFrame({n: pd.Series(loss[n]).groupby(res["season"].to_numpy()).mean() for n in names})
            .round(3).to_string())

    month = pd.to_datetime(res["game_date"]).dt.month.to_numpy()
    seg = {
        "starter (start_ewm5>=0.8)": res["start_ewm5"] >= 0.8,
        "bench (start_ewm5<=0.2)": res["start_ewm5"] <= 0.2,
        "mixed role": res["start_ewm5"].between(0.2, 0.8, inclusive="neither"),
        "first 2 games back": res["games_since_return"] <= 1,
        "|exp_margin| >= 10": res["abs_exp_margin"] >= 10,
        "first 10 games of season": res["games_season_prior"] < 10,
        "last 15 team games": res["games_remaining"] <= 15,
        "last 15, out of play-in race": (res["games_remaining"] <= 15) & (res["gap10"] < -3),
        "last 15, safely in (gap10>8)": (res["games_remaining"] <= 15) & (res["gap10"] > 8),
        "April": pd.Series(month == 4, index=res.index),
        "Nov-Mar": pd.Series(np.isin(month, [11, 12, 1, 2, 3]), index=res.index),
    }
    print("\nMean pinball by segment:")
    print(pd.DataFrame({k: {"n": int(v.sum()), **{n: loss[n][v.to_numpy()].mean() for n in names}}
                        for k, v in seg.items()}).T.round(3).to_string())

    best = [n for n in args.variants if n not in DIAGNOSTIC and n in VARIANTS][-1]
    qv = qmat[best]
    pos = (y[:, None] >= qv).sum(1)
    expected = np.diff(np.concatenate([[0], QS_FIT, [1]]))
    labels = ["<q.05", ".05-.1", ".1-.25", ".25-.5", ".5-.75", ".75-.9", ".9-.95", ">q.95"]
    print(f"\n{best} calibration: share of actuals in each band between fitted quantiles (target in brackets):")
    print("  " + "  ".join(f"{l} {np.mean(pos == k):.3f} [{e:.3f}]" for k, (l, e) in enumerate(zip(labels, expected))))

    s, start, _ = wins[-1]
    tr = df[df["train_ok"] & (df["game_date"] < start)]
    cols = VARIANTS[best]
    m = lgb.LGBMRegressor(alpha=0.5, **{**PARAMS, **CFG.get(best, {}).get("params", {})}).fit(tr[cols], tr["minutes"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
    print(f"\nTop {best} features by gain (median model, trained before {start.date()}):")
    print((100 * imp / imp.sum()).sort_values(ascending=False).head(20).round(1).to_string())


if __name__ == "__main__":
    main()
