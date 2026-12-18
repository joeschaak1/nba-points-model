"""Maker (resting limit order) simulation vs Kalshi player-points markets, 2025-26 regular season only
(development set; 2026-27 is RESERVED and refused, see evaluate_kalshi.py).

    python evaluate_kalshi_maker.py --pred data/v2/points_pred_holdout_inj1.parquet

Rule, fixed before looking at results (all thresholds and both fill rules reported):
  decision time D = tip - 60 min rounded DOWN to the hour, so the quote (close of the candle ending at D) and the
  fill window (the candles ending after D and no later than tip, also rounded down to the hour) never overlap and
  never include in-game trading. Games where D falls before the injury report the model used (13:30 or 17:30 ET,
  whichever is the latest at or before tip - 60 min) are dropped: the model would know something not yet public at D.
  Signal: probability p (raw model, or the walk-forward monthly blend of logit mid and logit model).
  Buy YES: rest a bid at L = bid + 0.01 (or at bid when the spread is 0.01) when p - L - fee >= t.
  Buy NO:  rest a YES ask at L = ask - 0.01 (or at ask) when L - p - fee >= t.
  Fill rules: 'through' = some trade in the window strictly beyond L (price < L for a bid, > L for an ask): price-
  time priority means our resting order must have been hit first, so this is conservative (it misses fills at
  exactly L). 'touch' = some trade at or beyond L (optimistic: assumes we were first in the queue).
  Fee: maker fee 0.0175 p (1 - p) per contract (a quarter of the taker 0.07; check Kalshi's current schedule;
  rounding up to the cent per order is ignored, i.e. assumes orders of many contracts).
  Unfilled orders cost nothing. One contract per fill; ROI = profit / cost, CIs by bootstrap over game dates.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_kalshi as ek

MAKER_FEE = ek.FEE / 4
THRESH = [0.00, 0.02, 0.04, 0.06, 0.08]


def build(pred_path):
    j = ek.match()
    tip = j["game_date_time"]
    tip_et = tip.dt.tz_convert("America/New_York") if tip.dt.tz is not None else \
        tip.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    t60 = tip_et - ek.LEAD
    D = t60.dt.floor("h")
    mins = t60.dt.hour * 60 + t60.dt.minute
    rep = np.where(mins >= 17 * 60 + 30, 17 * 60 + 30, np.where(mins >= 13 * 60 + 30, 13 * 60 + 30, -1))
    dmin = D.dt.hour * 60 + D.dt.minute
    keep = (rep < 0) | (dmin >= rep)
    print(f"dropped {int((~keep).sum()):,} strikes whose decision hour precedes the injury report the model used")
    j = j[keep.to_numpy()].copy()
    D = D[keep.to_numpy()]
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    secs = lambda s: ((s.dt.tz_convert("UTC") - epoch) // pd.Timedelta(seconds=1)).astype("int64")
    j["decision_ts"] = secs(D)
    j["fill_end_ts"] = secs(tip_et[keep.to_numpy()].dt.floor("h"))
    c = ek.load_candles(j["event_ticker"].unique())
    q = ek.attach_quote(j, c)
    q = ek.attach_model(q, pred_path)

    # Trade extremes in the fill window (D, fill_end].
    w = c[["ticker", "ts", "price_low", "price_high"]].merge(q[["ticker", "decision_ts", "fill_end_ts"]], on="ticker")
    w = w[(w["ts"] > w["decision_ts"]) & (w["ts"] <= w["fill_end_ts"])]
    agg = w.groupby("ticker").agg(win_low=("price_low", "min"), win_high=("price_high", "max"),
                                  win_candles=("ts", "size"))
    q = q.merge(agg, left_on="ticker", right_index=True, how="left")
    print(f"maker rows: {len(q):,}; with a fill window: {q.win_candles.notna().sum():,}; "
          f"with any trade in it: {q.win_low.notna().sum():,}")
    return q


def blend_p(q):
    """Walk-forward monthly logistic of (logit mid, logit model) as in evaluate_kalshi.blend; NaN in months 1-2."""
    q = q.sort_values("game_date").copy()
    mo = q["game_date"].dt.to_period("M")
    q["p_blend"] = np.nan
    for m in sorted(mo.unique())[2:]:
        tr, te = mo < m, mo == m
        w, _ = ek.logreg(np.column_stack([ek.logit(q.loc[tr, "mid"]), ek.logit(q.loc[tr, "p_model"])]),
                         q.loc[tr, "y"].to_numpy())
        X = np.column_stack([np.ones(te.sum()), ek.logit(q.loc[te, "mid"]), ek.logit(q.loc[te, "p_model"])])
        q.loc[te, "p_blend"] = 1 / (1 + np.exp(-X @ w))
    return q


def simulate(q, p, t, rule):
    bid, ask, y = q["bid"].to_numpy(), q["ask"].to_numpy(), q["y"].to_numpy()
    L_yes = np.where(ask - bid >= 0.02, bid + 0.01, bid)
    L_no = np.where(ask - bid >= 0.02, ask - 0.01, ask)
    f_yes, f_no = MAKER_FEE * L_yes * (1 - L_yes), MAKER_FEE * L_no * (1 - L_no)
    want_yes = p - L_yes - f_yes >= t
    want_no = (L_no - p - f_no >= t) & ~want_yes
    lo, hi = q["win_low"].to_numpy(), q["win_high"].to_numpy()
    if rule == "through":
        fy, fn = lo < L_yes - 1e-9, hi > L_no + 1e-9
    else:
        fy, fn = lo <= L_yes + 1e-9, hi >= L_no - 1e-9
    fy, fn = want_yes & np.nan_to_num(fy, nan=0).astype(bool), want_no & np.nan_to_num(fn, nan=0).astype(bool)
    price = np.where(fy, L_yes, 1 - L_no)              # cost of one YES at L_yes, or one NO at 1 - L_no
    fee = np.where(fy, f_yes, f_no)
    win = np.where(fy, y, 1 - y)
    sel = fy | fn
    return want_yes | want_no, sel, (win - price - fee)[sel], (price + fee)[sel], (np.where(fy, p - L_yes, L_no - p))[sel]


def report(q, col, label):
    d = q["game_date"].to_numpy()
    p = q[col].to_numpy()
    print(f"\n=== {label}: {len(q):,} strikes, {q.game_id.nunique():,} games")
    for rule in ["through", "touch"]:
        print(f"  fill rule '{rule}':")
        for t in THRESH:
            want, sel, prof, cost, edge = simulate(q, p, t, rule)
            if sel.sum() < 20:
                print(f"    t={t:.2f}: {want.sum():,} orders, {sel.sum()} fills")
                continue
            roi, lo, hi = ek.cluster_ci(prof / cost.mean(), d[sel])
            print(f"    t={t:.2f}: {want.sum():6,} orders, {sel.sum():6,} fills ({sel.sum() / want.sum():.0%}), "
                  f"mean edge at fill {edge.mean():+.3f}, profit/contract {prof.mean():+.4f}, "
                  f"ROI {roi:+.2%} [{lo:+.2%}, {hi:+.2%}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    q = build(a.pred)
    print(f"median spread {q.spread.median():.3f}")
    report(q, "p_model", f"raw model {Path(a.pred).name}")
    b = blend_p(q)
    report(b[b["p_blend"].notna()], "p_blend", "walk-forward blend (months 3+)")
    # Sanity: the market mid itself as the signal (should lose about the adverse selection).
    b["p_mid"] = b["mid"]
    report(b[b["p_blend"].notna()], "p_mid", "control: market mid as the signal")


if __name__ == "__main__":
    main()
