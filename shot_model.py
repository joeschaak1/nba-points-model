"""
v2 step 5: shot-volume and shooting stages, combined with the minutes distribution by simulation.

Run (after minutes_model.py and shot_features.py):
    python shot_model.py            # retrain every 28 days, same windows as minutes_model.py
    python shot_model.py --fresh    # ignore cached windows

Per window (training rows dated strictly before the window start, asserted):
  Volume   three LightGBM Poisson models for 2PA, 3PA, FTA with log(actual minutes) as offset, so
           each predicts a per-minute rate from pre-game features.
  Shooting three LightGBM cross-entropy models for 2P%, 3P%, FT% (label makes/attempts, weight
           attempts).
  Points   Monte Carlo, N_SIM draws per player-game:
             minutes  M  ~ the v2_eos minutes distribution (data/v2/minutes_pred.parquet), or the
                           ACTUAL minutes for the "oracle-minutes" diagnostic
             G ~ Gamma(mean 1, var v_att)          shared volume shock for the game (role, usage)
             2PA ~ Poisson(r2 M G), 3PA ~ Poisson(r3 M G), FTA = 2 * Poisson(rft M G / 2)  (FT pairs)
             Z ~ Normal(0, s2_shoot)               shared shooting shock ("hot night"), on the logit scale
             makes ~ Binomial(attempts, expit(logit p + Z));  points = 2*2PM + 3*3PM + FTM
           Rates per minute are scaled by h_k(M / min_ewm_prior): players who play far fewer minutes
           than usual (injury exits, foul trouble, early hooks) also shoot less per minute. h is a
           step function of the minutes ratio, fit as actual/predicted attempts on calibration rows.
           v_att and s2_shoot are estimated each window from cross-type covariances of residuals on
           the window's own training rows (last two seasons before the window), so no test data.
  Benchmarks on the same rows and windows:
    direct   LightGBM quantiles fit straight on points with the same features (no structure)
    nb_ewm   negative binomial with mean pts_ewm10 and dispersion fit on the training rows
    v1 lgbm3_nostarter / b3 from data/predictions_lgbm3.parquet where rows overlap (v1 used
             season-level training and SAME-GAME absences, so this is a reference, not a match)

Scored on 2019-2025 (rule 4): pinball on the five v1 quantiles, coverage, log-likelihood of actual
points (simulated pmf, smoothed), randomized PIT, and calibration of P(over) at a synthetic line
(floor(pts_ewm10) + 0.5), which is where v1 was overconfident.

Writes: data/v2/points_pred.parquet, cache in data/v2/shot_cache/
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from minutes_features import FEATURES_EOS
from shot_features import SHOT_FEATURES, TARGETS
from extra_features import OPPPOS_COLS, OPPPOSL_COLS, OPPROLE_COLS, ROT_COLS, WOWY_COLS
from injury_features import INJ_COLS

DATA = Path("data")
OUT = DATA / "v2"
CACHE = OUT / "shot_cache"
DEV_SEASONS = list(range(2019, 2026))
HOLDOUT_SEASONS = [2026]     # 2025-26: lines already used for v1; --holdout only, never for tuning
P_GT_MAX = 70                # holdout output keeps P(points > k), k = 0..P_GT_MAX, for scoring at real lines
QS_FIT = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
N_SIM = 4000
PMF_EPS = 0.1                       # pseudo-count per points value when smoothing the simulated pmf
MAX_PTS = 90
FEATS = FEATURES_EOS + SHOT_FEATURES
MIN_MODEL = "v2_eos"

COMMON = dict(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=-1, random_state=0)
VOLUME = {"fg2a": "fg2a", "fg3a": "fg3a", "fta": "fta"}
SHOOT = {"fg2": ("fg2m", "fg2a"), "fg3": ("fg3m", "fg3a"), "ft": ("ftm", "fta")}

FORBIDDEN = set(TARGETS) | {"minutes", "points", "starter_f"}
assert not FORBIDDEN & set(FEATS), "a feature is an outcome of the game being predicted"


def min_qs(df, model):
    """Quantile levels available for a minutes variant, from its column names."""
    qs = sorted(float(c.split("_q")[-1]) for c in df.columns if c.startswith(f"{model}_q"))
    return np.array(qs)


def load(min_model=MIN_MODEL, holdout=False, wide=False) -> pd.DataFrame:
    df = pd.read_parquet(OUT / "shot_features.parquet")
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.normalize()
    df["points"] = df["points"].astype("float64")
    mp = pd.read_parquet(OUT / (("minutes_pred_holdout" if holdout else "minutes_pred") + ("_wide" if wide else "") + ".parquet"))
    mp = mp[["game_id", "athlete_id"] + [c for c in mp.columns if c.startswith(f"{min_model}_q")]]
    df = df.merge(mp, on=["game_id", "athlete_id"], how="left", validate="one_to_one")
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


def windows(df, every, seasons=DEV_SEASONS):
    out = []
    for s in seasons:
        d = df.loc[df["season"] == s, "game_date"]
        for start in pd.date_range(d.min(), d.max(), freq=f"{every}D"):
            out.append((s, start, min(start + pd.Timedelta(days=every), d.max() + pd.Timedelta(days=1))))
    return out


# ----------------------------------------------------------------- models
TUNE_CFG = {
    "base": {},
    "recency": dict(recency=True),
    "big": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100)),
    "big_recency": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                        recency=True),
    # winners of --tune per stage: big trees for volume (and the direct benchmark), base for shooting
    "big_vol": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                    shoot_params={}),
    # overnight round 2026-12-12: big_vol plus extra_features.py columns
    "x_vol": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                  shoot_params={}, feats_add=WOWY_COLS + OPPPOS_COLS),
    "x_vol_wowy": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                       shoot_params={}, feats_add=WOWY_COLS),
    "x_vol_opp": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                      shoot_params={}, feats_add=OPPPOS_COLS),
    "x_vol_opp2": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                       shoot_params={}, feats_add=OPPPOS_COLS + OPPROLE_COLS + OPPPOSL_COLS),
    # injury reports (injury_features.py): x_vol_opp + pre-game report statuses
    "x_inj": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                  shoot_params={}, feats_add=OPPPOS_COLS + INJ_COLS),
    # same settings as x_inj; features rebuilt 2026-12-14 (all injury reports, live-parity fixes)
    "x_inj2": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                   shoot_params={}, feats_add=OPPPOS_COLS + INJ_COLS),
    "x_vol2": dict(params=dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100),
                   shoot_params={}, feats_add=WOWY_COLS + OPPPOS_COLS + ROT_COLS),
}


def cfg_feats(cfg):
    return FEATS + cfg.get("feats_add", [])
RECENCY_HL_DAYS = 730


def cfg_weight(cfg, tr, start):
    if not cfg.get("recency"):
        return None
    return 0.5 ** ((start - tr["game_date"]).dt.days.to_numpy() / RECENCY_HL_DAYS)


def fit_volume(tr, frames, params=None, weight=None, feats=None):
    """Returns {name: [per-minute rate for each frame in frames]}."""
    FEATS = feats or globals()["FEATS"]
    rates = {}
    off_tr = np.log(tr["minutes"].to_numpy())
    pr = {**COMMON, **(params or {})}
    for name, col in VOLUME.items():
        m = lgb.LGBMRegressor(objective="poisson", **pr)
        m.fit(tr[FEATS], tr[col], init_score=off_tr, sample_weight=weight)
        rates[name] = [np.exp(m.predict(f[FEATS], raw_score=True)) for f in frames]
    return rates


def fit_shooting(tr, frames, params=None, weight=None, feats=None):
    FEATS = feats or globals()["FEATS"]
    probs = {}
    pr = {**COMMON, **(params or {})}
    for name, (mk, at) in SHOOT.items():
        ok = (tr[at] > 0).to_numpy()
        t = tr[ok]
        w = t[at].to_numpy() * (weight[ok] if weight is not None else 1.0)
        m = lgb.LGBMRegressor(objective="cross_entropy", **pr)
        m.fit(t[FEATS], (t[mk] / t[at]).clip(0, 1), sample_weight=w)
        probs[name] = [np.clip(m.predict(f[FEATS]), 0.01, 0.99) for f in frames]
    return probs


RATIO_EDGES = np.array([0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3])


def minutes_curve(cal, rates):
    """h_k per bin of (actual minutes / min_ewm_prior): sum(actual) / sum(predicted) on calibration
    rows (training data). Also absorbs any overall level bias of the recent seasons."""
    x = cal["minutes"].to_numpy() / cal["min_ewm_prior"].to_numpy()
    b = np.digitize(x, RATIO_EDGES)
    h = {}
    for k in VOLUME:
        a, mu = cal[k].to_numpy(), rates[k] * cal["minutes"].to_numpy()
        h[k] = np.array([a[b == i].sum() / max(mu[b == i].sum(), 1e-9) if (b == i).sum() > 200 else 1.0
                         for i in range(len(RATIO_EDGES) + 1)])
    return h


def apply_curve(h_k, minutes, base_min):
    return h_k[np.digitize(minutes / base_min[:, None], RATIO_EDGES)]


def shared_shocks(cal, rates, probs):
    """Estimate the shared volume variance v_att and shooting variance s2_shoot from cross-type
    residual covariances on calibration rows (training data). With a shared multiplier G,
    Cov(A_j, A_k) = mu_j mu_k Var(G); with a shared logit shift Z, Cov(M_j, M_k) is about
    a_j a_k p_j q_j p_k q_k Var(Z)."""
    mins = cal["minutes"].to_numpy()
    cnt = {"fg2a": cal["fg2a"].to_numpy(), "fg3a": cal["fg3a"].to_numpy(), "fta": cal["fta"].to_numpy() / 2}
    mu = {"fg2a": rates["fg2a"] * mins, "fg3a": rates["fg3a"] * mins, "fta": rates["fta"] * mins / 2}
    keys = list(cnt)
    num = den = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = keys[i], keys[j]
            num += np.sum((cnt[a] - mu[a]) * (cnt[b] - mu[b]))
            den += np.sum(mu[a] * mu[b])
    v_att = max(num / den, 0.0)

    res, var = {}, {}
    for k, (mk, at) in SHOOT.items():
        a, m, p = cal[at].to_numpy(), cal[mk].to_numpy(), probs[k]
        res[k] = m - a * p
        var[k] = a * p * (1 - p)
    ks = list(SHOOT)
    num = den = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            num += np.sum(res[ks[i]] * res[ks[j]])
            den += np.sum(var[ks[i]] * var[ks[j]])
    s2 = max(num / den, 0.0)
    return v_att, s2


def fit_direct(tr, te, params=None, weight=None, feats=None):
    FEATS = feats or globals()["FEATS"]
    preds = []
    pr = {**COMMON, **(params or {})}
    for q in QS_FIT:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **pr).fit(tr[FEATS], tr["points"], sample_weight=weight)
        preds.append(m.predict(te[FEATS]))
    return np.clip(np.sort(np.column_stack(preds), axis=1), 0, None)


def nb_size(tr):
    """Negative-binomial size r for points around pts_ewm10, by moments on training rows."""
    mu = tr["pts_ewm10"].to_numpy()
    y = tr["points"].to_numpy()
    ok = np.isfinite(mu) & (mu > 0)
    excess = np.sum((y[ok] - mu[ok]) ** 2 - mu[ok])
    return max(np.sum(mu[ok] ** 2) / max(excess, 1e-9), 0.5)


# ------------------------------------------------------------- simulation
def minutes_draws(qmat, rng, n, qs=QS_FIT):
    """Inverse-CDF draws through the fitted minutes quantiles qs, with linear tails beyond them."""
    lo = np.maximum(qmat[:, 0] - 2 * (qmat[:, 1] - qmat[:, 0]), 0)
    hi = np.minimum(qmat[:, -1] + 2 * (qmat[:, -1] - qmat[:, -2]), 58)
    xs = np.column_stack([lo, qmat, hi])
    ps = np.concatenate([[0.0], qs, [1.0]])
    u = rng.random((len(qmat), n))
    idx = np.clip(np.searchsorted(ps, u, side="right") - 1, 0, len(ps) - 2)
    p0, p1 = ps[idx], ps[idx + 1]
    x0 = np.take_along_axis(xs, idx, 1)
    x1 = np.take_along_axis(xs, idx + 1, 1)
    return x0 + (x1 - x0) * (u - p0) / (p1 - p0)


TAIL_GRID = np.linspace(0, 1, 41)
MIN_RECAL_ROWS = 20000
RECAL_BANDS = [0, 15, 22, 28, 60]        # min_ewm_prior bands for --min-recal-band (fixed in advance)
MIN_BAND_ROWS = 5000


def minutes_recal(prior, qcols, qs, min_rows=None):
    """Walk-forward recalibration of the minutes quantiles from earlier out-of-sample predictions
    (prior: rows dated before the window, with actual minutes and the model's quantiles).
    Returns (levels, lower_ratio_grid, upper_excess_grid) or None when there are too few rows:
      levels[j]          share of actual minutes below quantile j (monotone, used in place of qs[j])
      lower_ratio_grid   quantiles over TAIL_GRID of minutes / q_first among rows below the first quantile
      upper_excess_grid  quantiles of (minutes - q_last) / (q_last - q_second_last) among rows above the last"""
    if len(prior) < (MIN_RECAL_ROWS if min_rows is None else min_rows):
        return None
    y = prior["minutes"].to_numpy("float64")
    q = prior[qcols].to_numpy("float64")
    lev = np.maximum.accumulate(np.array([np.mean(y < q[:, j]) for j in range(len(qs))]))
    lev = np.clip(lev + np.arange(len(qs)) * 1e-6, 1e-4, 1 - 1e-4)
    b = y < q[:, 0]
    lo = np.quantile(np.clip(y[b] / np.maximum(q[b, 0], 1e-6), 0, 1), TAIL_GRID)
    a = y > q[:, -1]
    hi = np.quantile((y[a] - q[a, -1]) / np.maximum(q[a, -1] - q[a, -2], 0.25), TAIL_GRID)
    return lev, lo, hi


def minutes_draws_recal(qmat, rng, n, recal):
    """Inverse-CDF draws through the quantiles placed at their recalibrated levels; below the first and
    above the last quantile the draw follows the empirical tail shapes from minutes_recal."""
    lev, lo_grid, hi_grid = recal
    u = rng.random((len(qmat), n))
    out = np.empty_like(u)
    ps = lev
    idx = np.clip(np.searchsorted(ps, u, side="right") - 1, 0, len(ps) - 2)
    x0 = np.take_along_axis(qmat, idx, 1)
    x1 = np.take_along_axis(qmat, idx + 1, 1)
    out = x0 + (x1 - x0) * np.clip((u - ps[idx]) / (ps[idx + 1] - ps[idx]), 0, 1)
    low = u < ps[0]
    if low.any():
        r = np.interp(u[low] / ps[0], TAIL_GRID, lo_grid)
        out[low] = (qmat[:, [0]] * np.ones_like(u))[low] * r
    high = u > ps[-1]
    if high.any():
        e = np.interp((u[high] - ps[-1]) / (1 - ps[-1]), TAIL_GRID, hi_grid)
        step = np.maximum(qmat[:, -1] - qmat[:, -2], 0.25)[:, None] * np.ones_like(u)
        out[high] = (qmat[:, [-1]] * np.ones_like(u))[high] + step[high] * e
    return np.clip(out, 0, 63)



def simulate(rates, probs, minutes, rng, v_att=0.0, s2=0.0, h=None, base_min=None):
    """minutes: (rows, N) array. Returns simulated points (rows, N), int."""
    shape = minutes.shape
    g = rng.gamma(1 / v_att, v_att, shape) if v_att > 0 else 1.0

    def adj(k):
        return apply_curve(h[k], minutes, base_min) if h is not None else 1.0
    a2 = rng.poisson(rates["fg2a"][:, None] * minutes * g * adj("fg2a"))
    a3 = rng.poisson(rates["fg3a"][:, None] * minutes * g * adj("fg3a"))
    aft = 2 * rng.poisson(rates["fta"][:, None] * minutes * g * adj("fta") / 2.0)
    z = rng.normal(0, np.sqrt(s2), shape) if s2 > 0 else 0.0

    def shift(p):
        return 1 / (1 + np.exp(-(np.log(p / (1 - p))[:, None] + z)))
    m2 = rng.binomial(a2, shift(probs["fg2"]))
    m3 = rng.binomial(a3, shift(probs["fg3"]))
    mft = rng.binomial(aft, shift(probs["ft"]))
    return 2 * m2 + 3 * m3 + mft


def summarize(sims, y, line, rng, tag, p_gt=False):
    """Quantiles, log-lik of actual points, randomized PIT and P(over line) from simulated points."""
    out = {}
    qs = np.quantile(sims, QS_FIT, axis=1).T
    for j, q in enumerate(QS_FIT):
        out[f"{tag}_q{q}"] = qs[:, j]
    out[f"{tag}_mean"] = sims.mean(1)
    yi = y.astype(int)
    n = sims.shape[1]
    cnt_eq = (sims == yi[:, None]).sum(1)
    cnt_lt = (sims < yi[:, None]).sum(1)
    out[f"{tag}_loglik"] = np.log((cnt_eq + PMF_EPS) / (n + PMF_EPS * (MAX_PTS + 1)))
    out[f"{tag}_pit"] = (cnt_lt + rng.random(len(y)) * cnt_eq) / n
    out[f"{tag}_p_over"] = (sims > line[:, None]).mean(1)
    if p_gt:                                       # (count + 0.5) / (n + 1) keeps it off 0 and 1
        for k in range(P_GT_MAX + 1):
            out[f"{tag}_p_gt{k}"] = ((sims > k).sum(1) + 0.5) / (n + 1)
    return out


# ------------------------------------------------------------------ scoring
def row_pinball(y, qf):
    cols = [list(QS_FIT).index(q) for q in QS]
    d = y[:, None] - qf[:, cols]
    return np.mean(np.maximum(QS * d, (QS - 1) * d), axis=1)


def cluster_ci(a, b, clusters, n_boot=1000, seed=0):
    d = pd.Series(a - b).groupby(clusters).agg(["sum", "size"])
    s, n = d["sum"].to_numpy(), d["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def poisson_dev(y, mu):
    mu = np.maximum(mu, 1e-9)
    return 2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu))


def binom_ll(m, a, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ok = a > 0
    return np.sum(m[ok] * np.log(p[ok]) + (a[ok] - m[ok]) * np.log(1 - p[ok])) / np.sum(a[ok])


def tune(df, wins, every, configs=None):
    """Stage-level tuning with ACTUAL minutes (no simulation): per-row Poisson deviance of the three
    attempt counts and binomial log-likelihood of makes, for each TUNE_CFG setting."""
    tc = OUT / "shot_tune_cache"
    tc.mkdir(parents=True, exist_ok=True)
    parts = []
    t0 = time.time()
    for i, (season, start, end) in enumerate(wins, 1):
        te = df[(df["season"] == season) & (df["game_date"] >= start) & (df["game_date"] < end) & df["eval_ok"]]
        if te.empty:
            continue
        tr = df[df["train_ok"] & (df["game_date"] < start)]
        assert tr["game_date"].max() < start, "training data must predate the window"
        out = te[["game_id", "athlete_id", "game_date"]].copy()
        fitted = []
        for name, cfg in TUNE_CFG.items():
            if configs is not None and name not in configs:
                continue
            if configs is None and "shoot_params" in cfg:   # combinations: only when asked for
                continue
            path = tc / f"{name}_{start.date()}_{every}d.parquet"
            if path.exists():
                ex = pd.read_parquet(path)
            else:
                w = cfg_weight(cfg, tr, start)
                rv = fit_volume(tr, [te], cfg.get("params"), w, cfg_feats(cfg))
                pv = fit_shooting(tr, [te], cfg.get("shoot_params", cfg.get("params")), w, cfg_feats(cfg))
                ex = te[["game_id", "athlete_id"]].copy()
                mins = te["minutes"].to_numpy()
                dev = 0.0
                for k in VOLUME:
                    y, mu = te[k].to_numpy(), np.maximum(rv[k][0] * mins, 1e-9)
                    dev = dev + 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu))
                ex[f"{name}_dev"] = dev
                ll = 0.0
                for k, (mk, at) in SHOOT.items():
                    a, m, p = te[at].to_numpy(), te[mk].to_numpy(), np.clip(pv[k][0], 1e-6, 1 - 1e-6)
                    ll = ll + m * np.log(p) + (a - m) * np.log(1 - p)
                ex[f"{name}_ll"] = ll
                ex.attrs = {}
                ex.to_parquet(path, index=False)
                fitted.append(name)
            out = out.merge(ex, on=["game_id", "athlete_id"], how="left", validate="one_to_one")
        out["fga_all"] = (te["fg2a"] + te["fg3a"] + te["fta"]).to_numpy()
        parts.append(out)
        if fitted:
            print(f"tune window {i}/{len(wins)} {start.date()}: fit {', '.join(fitted)} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    res = pd.concat(parts, ignore_index=True)
    tuned = [n for n in TUNE_CFG if f"{n}_dev" in res.columns]
    dates = res["game_date"].to_numpy()
    att = res["fga_all"].sum()
    print(f"\nShot-stage tuning, {len(res):,} player-games, actual minutes. "
          f"{len(tuned)} settings (the base plus {len(tuned) - 1} alternatives).")
    print("Volume: mean Poisson deviance summed over 2PA, 3PA, FT trips-as-FTA (lower is better)")
    for n in tuned:
        m, lo, hi = cluster_ci(res[f"{n}_dev"].to_numpy(), res["base_dev"].to_numpy(), dates)
        print(f"  {n:12s} {res[f'{n}_dev'].mean():.4f}   vs base {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("Shooting: log-likelihood per attempt over 2P, 3P, FT (higher is better)")
    scale = len(res) / att
    for n in tuned:
        m, lo, hi = cluster_ci(res[f"{n}_ll"].to_numpy(), res["base_ll"].to_numpy(), dates)
        print(f"  {n:12s} {res[f'{n}_ll'].sum() / att:.5f}   vs base {m * scale:+.5f} "
              f"[{lo * scale:+.5f}, {hi * scale:+.5f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-days", type=int, default=28)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N windows (smoke test; not cached)")
    ap.add_argument("--tune", action="store_true", help="stage-level tuning of TUNE_CFG, then exit")
    ap.add_argument("--tune-configs", nargs="+", help="with --tune: only these settings (plus cached ones in the report)")
    ap.add_argument("--config", default="base", choices=list(TUNE_CFG),
                    help="settings for the volume, shooting and direct models")
    ap.add_argument("--min-model", default=MIN_MODEL, help="minutes variant to draw from")
    ap.add_argument("--tag", default="", help="suffix for the output file and cache folder")
    ap.add_argument("--p-gt", action="store_true", help="also store v2_p_gt{k} = P(points > k), k = 0..70")
    ap.add_argument("--holdout", action="store_true",
                    help="predict the 2025-26 holdout season (frozen settings; not for tuning)")
    ap.add_argument("--min-recal", action="store_true",
                    help="walk-forward recalibration of the minutes quantile levels and empirical tails "
                         "(from earlier out-of-sample minutes predictions; give a distinct --tag)")
    ap.add_argument("--min-recal-band", action="store_true",
                    help="with --min-recal: recalibrate separately within min_ewm_prior bands RECAL_BANDS "
                         "(falls back to the pooled recalibration for a band with < MIN_BAND_ROWS earlier rows)")
    ap.add_argument("--wide", action="store_true",
                    help="evaluate games_prior >= 5, min_ewm_prior >= 10, minutes from minutes_pred[_holdout]_wide.parquet "
                         "(give a distinct --tag)")
    args = ap.parse_args()
    if args.wide:
        assert args.tag, "--wide needs its own --tag"
    if args.holdout:
        assert not args.tune, "never tune on the holdout season"
        args.tag = "holdout" + (f"_{args.tag}" if args.tag else "")

    df = load(args.min_model, args.holdout, args.wide)
    mcal = None
    if args.min_recal:
        assert args.tag, "--min-recal needs its own --tag"
        mq = [c for c in df.columns if c.startswith(f"{args.min_model}_q")]
        src = [OUT / ("minutes_pred" + ("_wide" if args.wide else "") + ".parquet")]
        if args.holdout:
            src.append(OUT / ("minutes_pred_holdout" + ("_wide" if args.wide else "") + ".parquet"))
        mcal = pd.concat([pd.read_parquet(f, columns=["game_date", "minutes", "min_ewm_prior"] + mq) for f in src],
                         ignore_index=True)
        mcal["band"] = pd.cut(mcal["min_ewm_prior"].astype("float64"), RECAL_BANDS, labels=False)
        mcal["game_date"] = pd.to_datetime(mcal["game_date"]).dt.normalize()
        mcal = mcal.dropna()
    wins = windows(df, args.every_days, HOLDOUT_SEASONS if args.holdout else DEV_SEASONS)
    if args.limit:
        wins = wins[:args.limit]
    if args.tune:
        tune(df, wins, args.every_days, args.tune_configs and ["base"] + args.tune_configs)
        return
    cache = CACHE.with_name(CACHE.name + (f"_{args.tag}" if args.tag else ""))
    cache.mkdir(parents=True, exist_ok=True)
    cfg = TUNE_CFG[args.config]
    print(f"{len(wins)} windows of {args.every_days} days, {N_SIM} simulations per player-game")

    parts = []
    t0 = time.time()
    for i, (season, start, end) in enumerate(wins, 1):
        te = df[(df["season"] == season) & (df["game_date"] >= start) & (df["game_date"] < end) & df["eval_ok"]]
        if te.empty:
            continue
        path = cache / f"{start.date()}_{args.every_days}d.parquet"
        if path.exists() and not args.fresh and not args.limit:
            parts.append(pd.read_parquet(path))
            continue
        tr = df[df["train_ok"] & (df["game_date"] < start)]
        assert tr["game_date"].max() < start, "training data must predate the window"
        qcols = [f"{args.min_model}_q{q}" for q in min_qs(df, args.min_model)]
        assert te[qcols].notna().all().all(), "missing minutes predictions for this window"

        cal = tr[tr["season"] >= season - 2]                # calibration rows: training data only
        w = cfg_weight(cfg, tr, start)
        rv = fit_volume(tr, [te, cal], cfg.get("params"), w, cfg_feats(cfg))
        pv = fit_shooting(tr, [te, cal], cfg.get("shoot_params", cfg.get("params")), w, cfg_feats(cfg))
        rates = {k: v[0] for k, v in rv.items()}
        probs = {k: v[0] for k, v in pv.items()}
        h = minutes_curve(cal, {k: v[1] for k, v in rv.items()})
        cal_b = cal["min_ewm_prior"].to_numpy()
        cal_rates = {k: v[1] * apply_curve(h[k], cal["minutes"].to_numpy()[:, None], cal_b)[:, 0]
                     for k, v in rv.items()}
        v_att, s2 = shared_shocks(cal, cal_rates, {k: v[1] for k, v in pv.items()})
        base = te["min_ewm_prior"].to_numpy()
        direct = fit_direct(tr, te, cfg.get("params"), w, cfg_feats(cfg))
        r_nb = nb_size(tr)

        y = te["points"].to_numpy()
        line = np.floor(te["pts_ewm10"].to_numpy()) + 0.5
        rng = np.random.default_rng(int(start.strftime("%Y%m%d")))
        out = te[["season", "game_id", "athlete_id", "game_date", "points", "minutes", "pts_ewm10",
                  "start_ewm5", "games_season_prior"] + TARGETS].copy()
        out["line"] = line
        m_te = te["minutes"].to_numpy()[:, None]
        for k, v in rates.items():
            out[f"rate_{k}"] = v * apply_curve(h[k], m_te, base)[:, 0]     # at actual minutes
        for k, v in probs.items():
            out[f"p_{k}"] = v

        # Oracle minutes (diagnostic): the actual minutes, repeated.
        m_act = np.repeat(te["minutes"].to_numpy()[:, None], N_SIM, axis=1)
        for k, v in summarize(simulate(rates, probs, m_act, rng, v_att, s2, h, base), y, line, rng, "orcmin").items():
            out[k] = v
        # Full model: minutes drawn from the pre-game minutes distribution.
        recal = None
        if mcal is not None:
            prior = mcal[mcal["game_date"] < start]
            assert prior["game_date"].max() < start if len(prior) else True
            recal = minutes_recal(prior, qcols, min_qs(df, args.min_model))
        if recal is not None and args.min_recal_band:
            qm = te[qcols].to_numpy("float64")
            tb = pd.cut(te["min_ewm_prior"].astype("float64"), RECAL_BANDS, labels=False).to_numpy()
            m_draw = np.empty((len(te), N_SIM))
            lev0 = np.empty(len(te))
            for b in np.unique(tb):
                sel = tb == b
                pb = prior[prior["band"] == b]
                rb = minutes_recal(pb, qcols, min_qs(df, args.min_model), MIN_BAND_ROWS)
                rb = rb or recal
                m_draw[sel] = minutes_draws_recal(qm[sel], rng, N_SIM, rb)
                lev0[sel] = rb[0][0]
            out["min_recal_lev0"] = lev0
        elif recal is not None:
            m_draw = minutes_draws_recal(te[qcols].to_numpy("float64"), rng, N_SIM, recal)
            out["min_recal_lev0"] = recal[0][0]
        else:
            m_draw = minutes_draws(te[qcols].to_numpy(), rng, N_SIM, min_qs(df, args.min_model))
        for k, v in summarize(simulate(rates, probs, m_draw, rng, v_att, s2, h, base), y, line, rng, "v2",
                                p_gt=args.holdout or args.p_gt).items():
            out[k] = v
        out["v_att"], out["s2_shoot"] = v_att, s2
        for j, q in enumerate(QS_FIT):
            out[f"direct_q{q}"] = direct[:, j]
        # Negative-binomial baseline around pts_ewm10.
        mu = np.maximum(te["pts_ewm10"].to_numpy(), 0.5)
        pnb = r_nb / (r_nb + mu)
        for q in QS_FIT:
            out[f"nb_ewm_q{q}"] = nbinom.ppf(q, r_nb, pnb)
        out["nb_ewm_loglik"] = nbinom.logpmf(y.astype(int), r_nb, pnb)
        out["nb_ewm_p_over"] = nbinom.sf(np.floor(line), r_nb, pnb)
        out["nb_ewm_pit"] = nbinom.cdf(y - 1, r_nb, pnb) + rng.random(len(y)) * nbinom.pmf(y, r_nb, pnb)
        out.attrs = {}
        if not args.limit:
            out.to_parquet(path, index=False)
        parts.append(out)
        print(f"window {i}/{len(wins)} {start.date()}: train {len(tr):,}, predict {len(te):,}, "
              f"v_att {v_att:.3f}, s2_shoot {s2:.3f}, h(fg2a) {np.round(h["fg2a"], 2).tolist()} [{(time.time() - t0) / 60:.1f} min]", flush=True)

    res = pd.concat(parts, ignore_index=True)
    res.attrs = {}
    out_path = OUT / f"points_pred{('_' + args.tag) if args.tag else ''}.parquet"
    if not args.limit:
        res.to_parquet(out_path, index=False)
    print(f"minutes model {args.min_model}, settings {args.config} -> {out_path}")
    report(res, "2026 (holdout)" if args.holdout else "2019-2025")


def report(res, label="2019-2025"):
    y = res["points"].to_numpy("float64")
    dates = res["game_date"].to_numpy()
    print(f"\nPoints predictions: {len(res):,} player-games, {res['game_date'].min().date()} to "
          f"{res['game_date'].max().date()}")

    # ---- stage checks with ACTUAL minutes
    mins = res["minutes"].to_numpy()
    print("\nStage 2 (volume), mean Poisson deviance with actual minutes (lower is better):")
    base_cols = {"fg2a": "fg2a_pm20", "fg3a": "fg3a_pm20", "fta": "fta_pm20"}
    feats = pd.read_parquet(OUT / "shot_features.parquet", columns=["game_id", "athlete_id"] + list(base_cols.values()))
    r2 = res.merge(feats, on=["game_id", "athlete_id"], how="left")
    for k, b in base_cols.items():
        yk = r2[k].to_numpy()
        base = r2[b].fillna(r2[b].mean()).to_numpy() * mins
        print(f"  {k:5s} model {poisson_dev(yk, r2[f'rate_{k}'].to_numpy() * mins):.4f}   "
              f"baseline (EWM20 rate x minutes) {poisson_dev(yk, base):.4f}")
    sf = pd.read_parquet(OUT / "shot_features.parquet",
                         columns=["game_id", "athlete_id", "fg2_pct_eb", "fg3_pct_eb", "ft_pct_eb"])
    r3 = res.merge(sf, on=["game_id", "athlete_id"], how="left")
    print("\nStage 3 (shooting), binomial log-likelihood per attempt (higher is better):")
    for k, (mk, at) in SHOOT.items():
        print(f"  {k:4s} model {binom_ll(r3[mk].to_numpy(), r3[at].to_numpy(), r3[f'p_{k}'].to_numpy()):.4f}   "
              f"baseline (shrunk EWM %) {binom_ll(r3[mk].to_numpy(), r3[at].to_numpy(), r3[f'{k}_pct_eb'].to_numpy()):.4f}")

    # ---- points: pinball, coverage
    # Blend: average of the simulation's and the direct model's quantiles (pinball only; it has no
    # full distribution, so no log-likelihood or P(over)).
    for q in QS_FIT:
        res[f"blend_q{q}"] = 0.5 * (res[f"v2_q{q}"] + res[f"direct_q{q}"])
    names = ["nb_ewm", "direct", "v2", "blend", "orcmin"]
    loss = {n: row_pinball(y, res[[f"{n}_q{q}" for q in QS_FIT]].to_numpy()) for n in names}
    rows = []
    for n in names:
        r = {"model": n, "mean_pinball": loss[n].mean(),
             "MAE_median": np.mean(np.abs(y - res[f"{n}_q0.5"].to_numpy()))}
        for q in QS:
            r[f"cov_{q}"] = float(np.mean(y <= res[f"{n}_q{q}"].to_numpy()))
        if f"{n}_loglik" in res:
            r["loglik"] = res[f"{n}_loglik"].mean()
        rows.append(r)
    print(f"\nPoints, walk-forward {label}. orcmin uses ACTUAL minutes (diagnostic ceiling for this stage).")
    print("Coverage is the share of actuals <= each quantile (points are integers).")
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())

    print("\nPaired differences in mean pinball, 95% CI over game dates (negative = first better):")
    for a, b in [("v2", "direct"), ("blend", "v2"), ("v2", "nb_ewm"), ("direct", "nb_ewm"), ("orcmin", "v2")]:
        m, lo, hi = cluster_ci(loss[a], loss[b], dates)
        print(f"  {a:7s} - {b:7s}: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]   ({100 * m / loss[b].mean():+.2f}%)")
    m, lo, hi = cluster_ci(res["v2_loglik"].to_numpy(), res["nb_ewm_loglik"].to_numpy(), dates)
    print(f"  log-lik per game v2 - nb_ewm: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (positive = v2 better)")

    # v1 reference on overlapping rows.
    v1p = DATA / "predictions_lgbm3.parquet"
    if v1p.exists():
        v1 = pd.read_parquet(v1p)
        v1[["game_id", "athlete_id"]] = v1[["game_id", "athlete_id"]].astype("int64")
        cols = [f"lgbm3_nostarter_q{q}" for q in QS] + [f"b3_baseline_q{q}" for q in QS]
        j = res.merge(v1[["game_id", "athlete_id"] + cols], on=["game_id", "athlete_id"], how="inner")
        yj = j["points"].to_numpy("float64")

        def pin5(prefix):
            return np.mean([np.mean(np.maximum(q * (yj - j[f"{prefix}_q{q}"]), (q - 1) * (yj - j[f"{prefix}_q{q}"])))
                            for q in QS])
        print(f"\nReference vs v1 on {len(j):,} overlapping rows (v1 trained once per season and used "
              f"SAME-GAME absences):")
        for n in ["b3_baseline", "lgbm3_nostarter", "direct", "v2", "blend"]:
            print(f"  {n:16s} pinball {pin5(n):.3f}")

    # ---- calibration
    print("\nRandomized PIT of actual points, share in each decile (target 0.100 each):")
    for n in ["nb_ewm", "v2", "orcmin"]:
        h = np.histogram(res[f"{n}_pit"], bins=np.linspace(0, 1, 11))[0] / len(res)
        print(f"  {n:7s} " + " ".join(f"{x:.3f}" for x in h))

    over = (y > res["line"].to_numpy()).astype(float)
    print("\nP(over) at line floor(pts_ewm10)+0.5, by quintile of predicted probability:")
    for n in ["nb_ewm", "v2"]:
        p = res[f"{n}_p_over"].to_numpy()
        b = pd.qcut(p, 5, duplicates="drop")
        t = pd.DataFrame({"pred": p, "actual": over}).groupby(b, observed=True).agg(
            n=("pred", "size"), pred=("pred", "mean"), actual=("actual", "mean"))
        pc = np.clip(p, 1e-4, 1 - 1e-4)
        ll = -np.mean(over * np.log(pc) + (1 - over) * np.log(1 - pc))
        print(f"  {n}: log loss {ll:.4f}, Brier {np.mean((p - over) ** 2):.4f}")
        print("   " + t.round(3).to_string().replace("\n", "\n   "))

    print("\nMean pinball by season:")
    print(pd.DataFrame({n: pd.Series(loss[n]).groupby(res["season"].to_numpy()).mean() for n in names})
            .round(3).to_string())


if __name__ == "__main__":
    main()
