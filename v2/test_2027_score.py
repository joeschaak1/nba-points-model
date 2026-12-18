"""Score the frozen inj2w7 model and rule on 2026-27 Kalshi strikes (protocol: data/v2/test_2027_protocol.md).

    python v2/test_2027_score.py > data/v2/test_2027_result.log

Uses the frozen evaluate_kalshi / evaluate_kalshi_maker code unchanged, except that the season filter in
match() is widened to 2025-26 + 2026-27 (2025-26 strikes are needed only as the blend's earlier history) and the
2026-07-01 refusal is lifted. 2026-27 strikes are limited to games played on or before CUTOFF.
"""
import inspect

import numpy as np
import pandas as pd

import evaluate_kalshi as ek
import evaluate_kalshi_maker as km

CUTOFF = pd.Timestamp("2026-12-15")
PRED = "data/v2/points_pred_holdout_inj2w7.parquet"

src = inspect.getsource(ek.match)
assert src.count('pg["season"] == 2026') == 1
exec(src.replace('pg["season"] == 2026', 'pg["season"].isin([2026, 2027])'), ek.__dict__)
ek.RESERVED = pd.Timestamp("2100-01-01", tz="UTC")
_match = ek.match


def match_cut():
    j = _match()
    keep = (j["season"] == 2026) | ((j["season"] == 2027) & (j["game_date"] <= CUTOFF))
    print(f"2026-27 strikes on games after {CUTOFF.date()} excluded: {int((~keep).sum()):,}")
    return j[keep].copy()


ek.match = match_cut


def main():
    q = km.build(PRED)
    assert set(q["season"].unique()) <= {2026, 2027}
    b = km.blend_p(q)
    t = b[(b["season"] == 2027) & b["p_blend"].notna()].copy()
    raw = q[q["season"] == 2027].copy()
    assert len(t) == len(raw), (len(t), len(raw))
    print(f"\n2026-27 test set: {len(t):,} strikes, {t.game_id.nunique():,} games, {t.athlete_id.nunique():,} players, "
          f"{t.game_date.min().date()} to {t.game_date.max().date()}")

    # PRIMARY: blend, t = 0.02, 'through'
    want, sel, prof, cost, edge = km.simulate(t, t["p_blend"].to_numpy(), 0.02, "through")
    d = t["game_date"].to_numpy()
    roi, lo, hi = ek.cluster_ci(prof / cost.mean(), d[sel])
    verdict = ("evidence of an edge" if lo > 0 else
               "consistent with an edge, not conclusive" if roi > 0 else "no evidence of an edge")
    print(f"\nPRIMARY (blend, edge >= 0.02, rest 1 cent inside, 'through'): {want.sum():,} orders, {sel.sum():,} fills, "
          f"profit/contract {prof.mean():+.4f}, ROI {roi:+.2%} [{lo:+.2%}, {hi:+.2%}] -> {verdict}")
    f = t[sel].assign(prof=prof, cost=cost)
    L_yes = np.where(t.ask - t.bid >= 0.02, t.bid + 0.01, t.bid)
    side_yes = (t["p_blend"].to_numpy() - L_yes - km.MAKER_FEE * L_yes * (1 - L_yes) >= 0.02)[sel]
    for name, s in [("YES", side_yes), ("NO", ~side_yes)]:
        if s.sum():
            print(f"  {name}: {s.sum():,} fills, ROI {f.prof[s].sum() / f.cost[s].sum():+.2%}")
    for mo, g in f.groupby(f["game_date"].dt.to_period("M")):
        print(f"  {mo}: {len(g):,} fills, ROI {g.prof.sum() / g.cost.sum():+.2%}")

    print("\nSECONDARY (all reported)")
    km.report(t, "p_blend", "blend (refit monthly on all earlier strikes)")
    km.report(raw, "p_model", "raw model")
    t["p_no"] = 0.0
    km.report(t, "p_no", "control: no model, always rest NO (t = 0 row)")
    t["p_mid"] = t["mid"]
    km.report(t, "p_mid", "control: market mid as the signal")
    qq = ek.attach_model(ek.attach_quote(ek.match().assign(
        decision_ts=lambda j: ((j["game_date_time"] - ek.LEAD).astype("int64") // 10**6).astype("int64"))), PRED)
    qq = qq[qq["season"] == 2027]
    ek.report(qq, "taker view, raw model (quote at tip - 60 min)")
    tb = t.copy()
    tb["p_model"] = tb["p_blend"]
    ek.report(tb, "taker view, blend (quote at the decision hour)")


if __name__ == "__main__":
    main()
