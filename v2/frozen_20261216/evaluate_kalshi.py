"""Model vs Kalshi player-points prices, 2025-26 regular season (development set for the Kalshi stage).

2026-27 is RESERVED as the clean test (user decision 2026-12-12): this script refuses any market that
closes on or after 2026-07-01.

    python evaluate_kalshi.py --pred data/v2/points_pred_holdout_inj.parquet [--tag inj]

Joins every settled yes/no KXNBAPTS strike (fair-price 'scalar' settlements = player did not play, dropped)
to the ESPN game (date + team codes) and player (name within his team), then takes the market quote from the
last hourly candle ending at or before DECISION = tip-off minus 60 minutes (the model's injury report is
published at least 60 minutes before tip, so both use information from the same time).

Model probability for "k+": P(points >= k) = v2_p_gt{k-1}. Only rows the model predicts (its eligibility
filter: >= 10 prior games, EWM minutes >= 15) are scored.

Reports (no tuning on any of it; all thresholds fixed in advance and all reported):
  - log loss and Brier, model vs market mid, paired CIs clustered by game date
  - logistic test: outcome on logit(market mid) and logit(model)
  - calibration of both by bins of the market price
  - trading at the quoted ask/bid with the Kalshi taker fee 0.07 p (1 - p) per contract:
    buy YES when p_model - ask >= t, buy NO when bid - p_model >= t, t in 0.02..0.10
  - walk-forward blend: logistic on (logit mid, logit model) fit on earlier months only, applied to the next
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/v2")
RESERVED = pd.Timestamp("2026-07-01", tz="UTC")
LEAD = pd.Timedelta(minutes=60)
NBA2ESPN = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
THRESH = [0.02, 0.04, 0.06, 0.08, 0.10]
FEE = 0.07


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    toks = re.sub(r"[^a-z ]", " ", s.replace("-", " ").replace(".", "")).split()
    return " ".join(t for t in toks if t not in SUFFIXES)


def cluster_ci(d, g, n=1000, seed=0):
    """Mean of d with a 95% CI from a bootstrap over clusters g."""
    codes, G = pd.factorize(g)[0], None
    G = codes.max() + 1
    sd, sc = np.bincount(codes, d, G), np.bincount(codes, minlength=G)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1 / G), size=n)
    bs = (W @ sd) / (W @ sc)
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def logreg(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(X.shape[1])
        w = w + np.linalg.solve(H, X.T @ (y - mu))
    return w, np.sqrt(np.diag(np.linalg.inv(H)))


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def build(pred_path):
    j = match()
    j["decision_ts"] = ((j["game_date_time"] - LEAD).astype("int64") // 10**6).astype("int64")  # seconds
    q = attach_quote(j)
    return attach_model(q, pred_path)


def load_candles(events):
    cs = []
    for ev_t in events:
        f = OUT / "kalshi" / "candles" / f"{ev_t}.parquet"
        if f.exists():
            c = pd.read_parquet(f)
            if len(c):
                cs.append(c)
    return pd.concat(cs, ignore_index=True).sort_values("ts")


def match():
    """Settled yes/no strikes before RESERVED joined to the played regular-season game and player."""
    m = pd.read_parquet(OUT / "kalshi" / "markets.parquet")
    m = m[(m["close_time"] < RESERVED) & m["result"].isin(["yes", "no"])].copy()
    ev = m["event_ticker"].str.split("-").str[1]
    m["kdate"] = pd.to_datetime(ev.str[:7], format="%y%b%d")
    m["away"], m["home"] = ev.str[7:10], ev.str[10:13]
    m["kteam"] = m["ticker"].str.split("-").str[2].str[:3]
    m["k"] = m["strike"].round().astype(int)
    m["y"] = (m["result"] == "yes").astype(float)
    n0 = len(m)

    pg = pd.read_parquet("data/player_games_all.parquet",
                         columns=["game_id", "season", "game_date", "game_date_time", "athlete_id",
                                  "athlete_display_name", "team_abbreviation"])
    pg = pg[pg["season"] == 2026].copy()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    pg["nm"] = pg["athlete_display_name"].map(norm)
    pg["last"] = pg["nm"].map(lambda s: s.split()[-1] if s else "")
    pg["ini"] = pg["nm"].str[:1]
    m["team"] = m["kteam"].map(lambda a: NBA2ESPN.get(a, a))
    m["nm"] = m["player"].map(norm)
    m["last"], m["ini"] = m["nm"].map(lambda s: s.split()[-1] if s else ""), m["nm"].str[:1]
    key = ["game_date", "team_abbreviation"]
    j = m.merge(pg, left_on=["kdate", "team", "nm"], right_on=key + ["nm"], how="left")
    miss = j["athlete_id"].isna()
    if miss.any():                                # fallback: last name + first initial, unique within team-game
        pg2 = pg.drop_duplicates(key + ["last", "ini"], keep=False)
        fb = m.loc[m["ticker"].isin(j.loc[miss, "ticker"])].merge(
            pg2, left_on=["kdate", "team", "last", "ini"], right_on=key + ["last", "ini"], how="inner",
            suffixes=("", "_pg"))
        j = pd.concat([j[~miss], fb], ignore_index=True)
    unmatched = n0 - j["athlete_id"].notna().sum()
    j = j[j["athlete_id"].notna()].copy()
    j[["game_id", "athlete_id"]] = j[["game_id", "athlete_id"]].astype("int64")
    print(f"settled yes/no strikes before 2026-07-01: {n0:,}; matched to a played regular-season game: "
          f"{len(j):,}; unmatched (playoffs, name or DNP) {unmatched:,}")

    return j


def attach_quote(j, c=None):
    """Quote from the last hourly candle ending at or before j['decision_ts'] (seconds); two-sided only."""
    if c is None:
        c = load_candles(j["event_ticker"].unique())
    c = c[["ticker", "ts", "yes_bid_close", "yes_ask_close", "volume"]]
    j = j.sort_values("decision_ts")
    q = pd.merge_asof(j, c.rename(columns={"ts": "candle_ts"}), left_on="decision_ts", right_on="candle_ts",
                      by="ticker", direction="backward")
    q["bid"], q["ask"] = q["yes_bid_close"], q["yes_ask_close"]
    ok = q["bid"].notna() & q["ask"].notna() & (q["ask"] > q["bid"]) & (q["bid"] > 0) & (q["ask"] < 1)
    print(f"with a two-sided quote at tip - 60 min: {ok.sum():,} of {len(q):,}")
    q = q[ok].copy()
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["spread"] = q["ask"] - q["bid"]
    return q


def attach_model(q, pred_path):
    p = pd.read_parquet(pred_path)
    assert (pd.to_datetime(p["game_date"]) < RESERVED.tz_localize(None)).all()
    cols = [c for c in p.columns if c.startswith("v2_p_gt")]
    assert cols, f"{pred_path} has no v2_p_gt columns (run shot_model.py with --holdout or --p-gt)"
    p[["game_id", "athlete_id"]] = p[["game_id", "athlete_id"]].astype("int64")
    q = q.merge(p[["game_id", "athlete_id", "points"] + cols], on=["game_id", "athlete_id"], how="inner")
    q["p_model"] = [row[f"v2_p_gt{k - 1}"] if f"v2_p_gt{k - 1}" in row else np.nan
                    for row, k in zip(q[cols].to_dict("records"), q["k"])]
    q = q[q["p_model"].notna()].copy()
    chk = ((q["points"].astype(float) >= q["k"]).astype(float) == q["y"]).mean()
    print(f"scored rows (model eligibility filter): {len(q):,}, {q.game_id.nunique():,} games, "
          f"{q.athlete_id.nunique():,} players; settlement agrees with box-score points on {chk:.2%}")
    return q


def trade(q, p, t):
    """Flat 1 contract per signal at the quoted price with the taker fee; returns per-trade profit and cost."""
    buy_yes = p - q["ask"].to_numpy() >= t
    buy_no = q["bid"].to_numpy() - p >= t
    ask, bid, y = q["ask"].to_numpy(), q["bid"].to_numpy(), q["y"].to_numpy()
    price = np.where(buy_yes, ask, 1 - bid)
    win = np.where(buy_yes, y, 1 - y)
    fee = FEE * price * (1 - price)
    sel = buy_yes | buy_no
    return sel, (win - price - fee)[sel], (price + fee)[sel]


def report(q, tag):
    y, mid, pm = q["y"].to_numpy(), q["mid"].to_numpy(), q["p_model"].to_numpy()
    d = q["game_date"].to_numpy()
    print(f"\n=== {tag}: {len(q):,} strikes, median spread {q.spread.median():.3f}, "
          f"mean |model - mid| {np.abs(pm - mid).mean():.3f}")
    for name, a in [("model", pm)]:
        for metric, f in [("log loss", ll), ("Brier", lambda p, y: (p - y) ** 2)]:
            dm, lo, hi = cluster_ci(f(a, y) - f(mid, y), d)
            print(f"  {metric:8s} {name} {f(a, y).mean():.4f}  market {f(mid, y).mean():.4f}  "
                  f"diff {dm:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    w, se = logreg(np.column_stack([logit(mid), logit(pm)]), y)
    print(f"  logistic test: market {w[1]:+.3f} (se {se[1]:.3f}), model {w[2]:+.3f} (se {se[2]:.3f}), "
          f"intercept {w[0]:+.3f}")
    b = pd.cut(q["mid"], [0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 1])
    print("  calibration by market price:")
    print(q.assign(model=pm).groupby(b, observed=True).agg(n=("y", "size"), market=("mid", "mean"),
                                                            model=("model", "mean"), actual=("y", "mean"))
          .round(3).to_string().replace("\n", "\n    "))
    print("  trading at quoted prices, taker fee 0.07 p (1-p), 1 contract per signal (5 thresholds, all shown):")
    for t in THRESH:
        sel, prof, cost = trade(q, pm, t)
        if sel.sum() < 20:
            print(f"    t={t:.2f}: {sel.sum()} trades")
            continue
        roi, lo, hi = cluster_ci(prof / cost.mean(), d[sel])
        print(f"    t={t:.2f}: {sel.sum():6,} trades, win {np.mean(prof + cost > 0.5 * cost):.3f}, "
              f"ROI {roi:+.2%} [{lo:+.2%}, {hi:+.2%}]")


def blend(q):
    """Walk-forward by month: fit on all earlier months, predict the next."""
    q = q.sort_values("game_date").copy()
    q["month"] = q["game_date"].dt.to_period("M")
    months = sorted(q["month"].unique())
    q["p_blend"] = np.nan
    for i, mo in enumerate(months[2:], start=2):
        tr, te = q["month"] < mo, q["month"] == mo
        w, _ = logreg(np.column_stack([logit(q.loc[tr, "mid"]), logit(q.loc[tr, "p_model"])]), q.loc[tr, "y"].to_numpy())
        X = np.column_stack([np.ones(te.sum()), logit(q.loc[te, "mid"]), logit(q.loc[te, "p_model"])])
        q.loc[te, "p_blend"] = 1 / (1 + np.exp(-X @ w))
        print(f"  blend fit before {mo}: market {w[1]:+.3f}, model {w[2]:+.3f}, intercept {w[0]:+.3f}")
    b = q[q["p_blend"].notna()].copy()
    b["p_model"] = b["p_blend"]
    report(b, "walk-forward blend (months 3+), scored like the model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    q = build(a.pred)
    report(q, f"model {Path(a.pred).name}")
    print("\nWalk-forward blend:")
    blend(q)


if __name__ == "__main__":
    main()
