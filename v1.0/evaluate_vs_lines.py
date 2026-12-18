"""
Step 7b: join model forecasts to the sportsbook opening lines and test for edge.

Run (after build_lines_table.py and lgbm_rolling.py):
    python evaluate_vs_lines.py                 # default: use player-games with >= 3 books posting
    python evaluate_vs_lines.py --min-books 1

Reads:  data/predictions_rolling.parquet (models retrained through the season, see lgbm_rolling.py),
        data/features_v3.parquet (player names), data/bdl/lines_points.parquet
Writes: data/bdl/eval_table.parquet   (the joined table, for your own digging)

Join key: game date + normalized player name (no team abbreviations needed, since ESPN and
balldontlie spell several teams differently). Names that don't match exactly are retried on
(date, last name, first initial) and listed, so you can eyeball them.

Model P(over): each model gives 5 quantiles (10/25/50/75/90). P(points > line) is read off a
piecewise-linear CDF through those quantiles, with tails extended linearly to the 1st/99th percentile.

What is reported
  1. Matching report (what was matched, what was lost and why)
  2. Market vs model: log loss, Brier, and median-vs-line MAE, with a paired test vs the market
  3. Calibration by quintile
  4. Logistic regression: does the model add information beyond the market price?
  5. Flat-stake betting results by disagreement threshold
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_lines_table import normalize_name

DATA = Path("data")
BDL = DATA / "bdl"
LINE_SEASON = 2026
QS = [0.1, 0.25, 0.5, 0.75, 0.9]
THRESHOLDS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30]


# ------------------------------------------------------------------ helpers
# balldontlie name -> ESPN name, for nicknames the fuzzy rule can't bridge. Add to this as needed.
ALIASES = {"carlton carrington": "bub carrington", "airious bailey": "ace bailey"}


def alt_key(name: str) -> str:
    t = name.split()
    return f"{t[-1]}|{t[0][0]}" if t else ""


def first_names_compatible(a: str, b: str) -> bool:
    """Same last name + first initial is not enough (Tre/Tyus Jones, Lonzo/LaMelo Ball). Also require
    the first names to share their first 3 letters (Nic/Nicolas, Cam/Cameron, Alex/Alexandre)."""
    fa, fb = a.split()[0], b.split()[0]
    k = min(len(fa), len(fb), 3)
    return fa[:k] == fb[:k]


def p_over_from_quantiles(qmat: np.ndarray, line: np.ndarray) -> np.ndarray:
    probs = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    out = np.empty(len(line))
    for i in range(len(line)):
        q = np.maximum.accumulate(qmat[i])
        lo = max(q[0] - 0.6 * (q[1] - q[0]), 0.0)
        hi = q[4] + 0.6 * (q[4] - q[3])
        x = np.concatenate([[lo], q, [hi]]) + np.arange(7) * 1e-6
        out[i] = 1.0 - np.interp(line[i], x, probs)
    return np.clip(out, 0.01, 0.99)


def am2dec(o: np.ndarray) -> np.ndarray:
    o = np.asarray(o, dtype="float64")
    pos, neg = np.where(o > 0, o, np.nan), np.where(o < 0, -o, np.nan)
    return np.where(o > 0, 1.0 + pos / 100.0, 1.0 + 100.0 / neg)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def logloss_rows(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit_fit(X, y, iters=30):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(len(b))
        b = b + np.linalg.solve(H, X.T @ (y - p))
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


# --------------------------------------------------------------------- load
def load_model_table() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    pred = pd.read_parquet(DATA / "predictions_rolling.parquet")
    pred = pred[pred["season"].astype("float64") == LINE_SEASON].copy()
    for c in ["game_id", "athlete_id"]:
        pred[c] = pred[c].astype("int64")
    pred["points"] = pred["points"].astype("float64")

    found = [c[:-5] for c in pred.columns if c.endswith("_q0.5")]
    order = ["blind", "nostarter", "starter"]
    models = sorted(found, key=lambda m: order.index(m) if m in order else 99)
    print(f"Models in predictions_rolling.parquet: {models}")
    if "blind" not in models:
        print("NOTE: no 'blind' model found. Only the blind variant is a fair test against opening "
              "lines, because the others use the final lineup.")

    full = pd.read_parquet(DATA / "features_v3.parquet",
                           columns=["game_id", "athlete_id", "athlete_display_name", "game_date", "season"])
    full = full[full["season"].astype("float64") == LINE_SEASON].copy()
    for c in ["game_id", "athlete_id"]:
        full[c] = full[c].astype("int64")
    full["game_date"] = pd.to_datetime(full["game_date"]).dt.date
    full["name_norm"] = [normalize_name(str(n), "") for n in full["athlete_display_name"]]
    full = full.drop_duplicates(["game_date", "name_norm"], keep=False)

    pred = pred.merge(full[["game_id", "athlete_id", "athlete_display_name", "name_norm"]],
                      on=["game_id", "athlete_id"], how="left")
    pred["game_date"] = pd.to_datetime(pred["game_date"]).dt.date
    pred = pred.drop_duplicates(["game_date", "name_norm"], keep=False)
    return pred, full, models


# ---------------------------------------------------------------- matching
def match(lines: pd.DataFrame, pred: pd.DataFrame, full: pd.DataFrame):
    lines = lines.copy()
    lines["game_date"] = pd.to_datetime(lines["game_date"]).dt.date
    keyset = set(zip(full["game_date"], full["name_norm"]))
    alt_map: dict = {}
    for d, n in zip(full["game_date"], full["name_norm"]):
        alt_map.setdefault((d, alt_key(n)), set()).add(n)

    resolved, how, rejected = [], [], set()
    for d, n in zip(lines["game_date"], lines["name_norm"]):
        n = ALIASES.get(n, n)
        if (d, n) in keyset:
            resolved.append(n); how.append("exact")
            continue
        found = alt_map.get((d, alt_key(n)), set())
        cand = {c for c in found if first_names_compatible(n, c)}
        if len(cand) == 1:
            resolved.append(next(iter(cand))); how.append("fuzzy")
        else:
            resolved.append(n); how.append("none")
            if found and not cand:
                rejected.add((n, sorted(found)[0]))
    lines["name_match"], lines["match_how"] = resolved, how

    keep = [c for c in pred.columns if c not in ("name_norm",)]
    merged = lines.merge(pred[keep + ["name_norm"]].rename(columns={"name_norm": "name_match"}),
                         on=["game_date", "name_match"], how="left", suffixes=("", "_espn"))
    merged["in_eval_set"] = merged["points"].notna()
    merged.attrs["rejected"] = sorted(rejected)
    merged.attrs["pred_range"] = (pred["game_date"].min(), pred["game_date"].max())
    return merged, keyset


def matching_report(m: pd.DataFrame, keyset: set):
    n = len(m)
    print(f"Lines (player-games): {n:,}")
    print(f"  name matched exactly : {(m.match_how == 'exact').sum():,}")
    print(f"  matched on last name + first initial: {(m.match_how == 'fuzzy').sum():,}")
    print(f"  not found among players who played that day: {(m.match_how == 'none').sum():,} "
          f"(DNPs, or a spelling mismatch)")
    played = m[m.match_how != "none"]
    no_pred = played[~played.in_eval_set]
    rng = m.attrs.get("pred_range")
    n_outside = 0
    if rng:
        outside = (no_pred["game_date"] < rng[0]) | (no_pred["game_date"] > rng[1])
        n_outside = int(outside.sum())
        print(f"  played, but dated outside the predictions file ({rng[0]} to {rng[1]}): {n_outside:,}")
        if n_outside:
            print("    -> rerun lgbm_rolling.py (it takes its dates from your lines file) to cover these")
    print(f"  played, but not in the model's evaluation set (under 15 expected minutes or <10 prior "
          f"games): {len(no_pred) - n_outside:,}")
    print(f"  usable for evaluation: {int(m.in_eval_set.sum()):,}")

    fz = m[m.match_how == "fuzzy"][["player_name", "name_match"]].drop_duplicates().head(12)
    if len(fz):
        print("\nSample of fuzzy matches (check these are the same person):")
        print(fz.to_string(index=False))
    rej = m.attrs.get("rejected") or []
    if rej:
        print(f"\nFuzzy candidates REJECTED because the first names differ ({len(rej)} pairs; these are "
              f"usually different people, but if one is a nickname, add it to ALIASES):")
        for a, b in rej[:15]:
            print(f"  {a}  vs  {b}")
    miss = m[m.match_how == "none"]
    if len(miss):
        one_day = set()
        for d, nm in zip(miss.game_date, miss.name_norm):
            for k in (-1, 1):
                if (d + pd.Timedelta(days=k), nm) in keyset:
                    one_day.add((d, nm))
        print(f"\nUnmatched lines whose name appears the day before/after: {len(one_day):,} "
              f"(a player who sat one day and played the next shows up here too, so the exact-match "
              f"rate above is the better check for a date offset)")
        top = miss["player_name"].value_counts().head(15)
        print("Most frequent unmatched names (a name that fails on many dates is a spelling mismatch; "
              "scattered single misses are mostly DNPs):")
        print(top.to_string())


# ---------------------------------------------------------------- evaluation
def evaluate(ev: pd.DataFrame, models: list[str]):
    y_over = (ev["points"] > ev["line"]).astype(float).to_numpy()
    push = (ev["points"] == ev["line"]).to_numpy()
    ok = ~push
    print(f"\nEvaluation rows: {len(ev):,} ({push.sum()} pushes excluded from log loss/Brier)")

    probs = {"market": ev["p_over_fair"].to_numpy("float64")}
    for m in models:
        q = ev[[f"{m}_q{x}" for x in QS]].to_numpy("float64")
        if np.isnan(q).any():
            print(f"  (skipping {m}: missing quantiles for some rows)")
            continue
        probs[m] = p_over_from_quantiles(q, ev["line"].to_numpy("float64"))
        ev[f"p_over_{m}"] = probs[m]
    ev["p_over_market"] = probs["market"]

    pts = ev["points"].to_numpy("float64")
    rows, ll = [], {}
    for name, p in probs.items():
        ll[name] = logloss_rows(p[ok], y_over[ok])
        center = ev["line"].to_numpy() if name == "market" else ev[f"{name}_q0.5"].to_numpy()
        row = {"source": name, "log_loss": ll[name].mean(),
               "brier": np.mean((p[ok] - y_over[ok]) ** 2),
               "MAE_vs_points": np.mean(np.abs(pts - center))}
        if name != "market":
            d = ll["market"] - ll[name]                       # positive = model better
            se = d.std(ddof=1) / np.sqrt(len(d))
            row["dLL_vs_market"] = d.mean()
            row["95%_CI"] = f"[{d.mean() - 1.96 * se:+.4f}, {d.mean() + 1.96 * se:+.4f}]"
        rows.append(row)
    print("\nMarket (no-vig opening line) vs model. Lower log loss/Brier/MAE is better; "
          "dLL_vs_market > 0 means the model beats the market:")
    print(pd.DataFrame(rows).set_index("source").round(4).to_string())
    print("(Confidence intervals treat rows as independent; rows within a game are correlated, "
          "so the true intervals are somewhat wider.)")

    print("\nCalibration by quintile of predicted P(over) (predicted vs realized over rate):")
    for name, p in probs.items():
        t = pd.DataFrame({"p": p[ok], "y": y_over[ok]})
        t["bin"] = pd.qcut(t["p"], 5, duplicates="drop")
        print(f"\n  {name}")
        print(t.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                   realized=("y", "mean")).round(3).to_string())

    print("\nDoes the model add information beyond the market? Logistic regression of "
          "'went over' on logit(market) and logit(model):")
    for name, p in probs.items():
        if name == "market":
            continue
        X = np.column_stack([logit(probs["market"][ok]), logit(p[ok])])
        b, se = logit_fit(X, y_over[ok])
        print(f"  {name:16s} coef_market {b[1]:+.3f} (se {se[1]:.3f})   "
              f"coef_model {b[2]:+.3f} (se {se[2]:.3f})")
    print("  Reading: a model coefficient clearly above 0 means it carries information the price "
          "doesn't. Zero means the market already contains what the model knows.")
    return probs


def simulate(ev: pd.DataFrame, probs: dict):
    pts, line = ev["points"].to_numpy("float64"), ev["line"].to_numpy("float64")
    dec_over_typ, dec_under_typ = 1 / ev["p_over_raw"].to_numpy(), 1 / ev["p_under_raw"].to_numpy()
    dec_over_best, dec_under_best = am2dec(ev["over_odds_best"]), am2dec(ev["under_odds_best"])
    fair = probs["market"]

    for name, p in probs.items():
        if name == "market":
            continue
        edge = p - fair
        over_side = edge > 0
        won = np.where(over_side, pts > line, pts < line)
        push = pts == line
        dec_typ = np.where(over_side, dec_over_typ, dec_under_typ)
        dec_best = np.where(over_side, dec_over_best, dec_under_best)

        rows = []
        for t in THRESHOLDS:
            sel = np.abs(edge) >= t if t > 0 else np.ones(len(ev), bool)
            if sel.sum() < 30:
                continue
            res = {}
            for tag, dec in (("typical", dec_typ), ("best", dec_best)):
                profit = np.where(push, 0.0, np.where(won, dec - 1.0, -1.0))[sel]
                profit = profit[~np.isnan(profit)]
                se = profit.std(ddof=1) / np.sqrt(len(profit))
                res[tag] = (profit.mean(), 1.96 * se)
            decided = sel & ~push
            rows.append({"min_edge": t, "bets": int(sel.sum()),
                         "pct_overs": 100 * over_side[sel].mean(),
                         "win_rate": 100 * won[decided].mean(),
                         "ROI_typical_%": 100 * res["typical"][0], "+/-": 100 * res["typical"][1],
                         "ROI_bestodds_%": 100 * res["best"][0]})
        print(f"\nFlat 1-unit bets, {name}: bet the side the model prefers when |model P(over) - "
              f"market P(over)| >= min_edge")
        print(pd.DataFrame(rows).set_index("min_edge").round(2).to_string())
    print("\nmin_edge 0.00 is 'bet every row'. With no real information this lands near minus the "
          "vig (about -3 to -5%). 'typical' uses the average book price, 'bestodds' the best price "
          "across books (needs accounts at several books). +/- is a 95% interval on the typical ROI.")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-books", type=int, default=3,
                    help="require this many books posting a line for the player-game")
    args = ap.parse_args()

    lines = pd.read_parquet(BDL / "lines_points.parquet")
    n_all = len(lines)
    lines = lines[lines["n_books"] >= args.min_books].reset_index(drop=True)
    print(f"Lines with >= {args.min_books} books: {len(lines):,} of {n_all:,}")
    lines["line"] = lines["line"].astype("float64")

    pred, full, models = load_model_table()
    merged, keyset = match(lines, pred, full)
    matching_report(merged, keyset)

    ev = merged[merged["in_eval_set"]].reset_index(drop=True)
    if len(ev) < 200:
        raise SystemExit("Too few matched rows to evaluate; look at the matching report above.")
    print(f"\nDate range of evaluated lines: {ev['game_date'].min()} to {ev['game_date'].max()}")
    probs = evaluate(ev, models)
    simulate(ev, probs)
    out = ev.drop(columns=["name_match"])
    out.attrs = {}          # attrs hold python dates, which parquet can't serialize
    out.to_parquet(BDL / "eval_table.parquet", index=False)
    print(f"\nSaved the joined table to {BDL / 'eval_table.parquet'}")


if __name__ == "__main__":
    main()