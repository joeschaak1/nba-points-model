"""Bankroll path from $1,000 on opening night 2026-27 under the frozen rule (user request 2026-12-16).

    python v2/test_2027_bankroll.py > data/v2/test_2027_bankroll.log

Orders and fills are exactly the primary test's (blend, edge >= 0.02 after fee, 1 cent inside, 'through' fills).
Sizing, fixed before running:
  - quarter Kelly on the bankroll at the start of each game day: f = (q - c) / (1 - c), with q the blend's win
    probability for our side and c the price per contract including the maker fee; stake = 0.25 f B
  - contracts = floor(stake / c); orders under 5 contracts are skipped (fee rounding)
  - a player's ladder in one game is capped at 1.5x its largest single stake (all its orders scaled down)
  - the day's filled cost cannot exceed the bankroll (scaled down if needed); bets settle after the day
  - fee per order = 0.0175 * n * P * (1 - P), rounded UP to the cent (Kalshi's rounding)
  - fills are assumed in full at our price ('through' = a trade went through our price); capacity is unknown
"""
import numpy as np
import pandas as pd

import test_2027_score as ts          # applies the season widening and 2026-12-15 cutoff
import evaluate_kalshi_maker as km

START = 1000.0
KELLY = 0.25
LADDER_CAP = 1.5
MIN_CONTRACTS = 5


def main():
    q = km.build(ts.PRED)
    b = km.blend_p(q)
    t = b[(b["season"] == 2027) & b["p_blend"].notna()].reset_index(drop=True)
    want, sel, prof, cost, edge = km.simulate(t, t["p_blend"].to_numpy(), 0.02, "through")
    bid, ask, p = t["bid"].to_numpy(), t["ask"].to_numpy(), t["p_blend"].to_numpy()
    L_yes = np.where(ask - bid >= 0.02, bid + 0.01, bid)
    L_no = np.where(ask - bid >= 0.02, ask - 0.01, ask)
    is_yes = p - L_yes - km.MAKER_FEE * L_yes * (1 - L_yes) >= 0.02
    f = t[sel].copy()
    f["yes"] = is_yes[sel]
    f["P"] = np.where(f["yes"], L_yes[sel], 1 - L_no[sel])                  # price of the contract we buy
    f["q"] = np.where(f["yes"], p[sel], 1 - p[sel])                         # our win probability
    f["win"] = np.where(f["yes"], f["y"], 1 - f["y"])
    f["c"] = f["P"] + km.MAKER_FEE * f["P"] * (1 - f["P"])
    f["kelly"] = ((f["q"] - f["c"]) / (1 - f["c"])).clip(lower=0)
    f = f.sort_values(["game_date", "game_id", "athlete_id", "k"])

    B, rows, peak, mdd = START, [], START, 0.0
    n_orders = n_contracts = 0
    turnover = 0.0
    for day, g in f.groupby("game_date", sort=True):
        stake = KELLY * g["kelly"] * B
        lad = stake.groupby([g["game_id"], g["athlete_id"]]).transform(lambda s: min(1.0, LADDER_CAP * s.max() / s.sum()))
        stake = stake * lad
        tot = stake.sum()
        if tot > B:
            stake = stake * (B / tot)
        n = np.floor(stake / g["c"])
        n = n.where(n >= MIN_CONTRACTS, 0)
        fee = np.ceil(100 * km.MAKER_FEE * n * g["P"] * (1 - g["P"]) - 1e-9) / 100
        pnl = (n * (g["win"] - g["P"]) - fee).sum()
        n_orders += int((n > 0).sum())
        n_contracts += int(n.sum())
        turnover += float((n * g["P"] + fee).sum())
        B += pnl
        peak = max(peak, B)
        mdd = max(mdd, 1 - B / peak)
        rows.append((day.date(), int((n > 0).sum()), int(n.sum()), round(pnl, 2), round(B, 2)))
    path = pd.DataFrame(rows, columns=["date", "orders", "contracts", "pnl", "bankroll"])
    print(path.to_string(index=False))
    print(f"\nstart ${START:,.0f} -> end ${B:,.2f} ({B / START - 1:+.1%}) over {len(path)} game days; "
          f"{n_orders:,} orders filled, {n_contracts:,} contracts, ${turnover:,.0f} staked "
          f"(ROI on stake {(B - START) / turnover:+.2%}); max drawdown {mdd:.1%}; "
          f"lowest bankroll ${path.bankroll.min():,.2f}")


if __name__ == "__main__":
    main()
