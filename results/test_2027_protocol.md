# 2026-27 clean test: protocol (written 2026-12-16, before any 2026-27 scoring)

Requested by the user on 2026-12-16 after freezing model `inj2w7` and the maker rule (CLAUDE.md, FROZEN section;
code in `frozen_20261216/`, checksums must pass).

## Data
- Kalshi KXNBAPTS strikes on 2026-27 regular-season games played up to and including 2026-12-15, settled yes/no,
  matched to the box score, two-sided quote at the decision hour. Games from 2026-12-16 on are NOT part of this
  look and stay unseen.
- Box scores, injury reports and Kalshi data are refreshed for 2026-27. Only data are added. The frozen scripts run
  unchanged; small wrappers (`test_2027.sh`) change only season lists (2026-27 added) and keep the 2025-26
  holdout predictions as the earlier history.

## Model
- `inj2w7` exactly: weekly retraining on all earlier games, 2026-27 windows predicted walk-forward.

## Primary result (decided now)
- Frozen rule: blend signal, rest one cent inside the spread, edge after the maker fee >= 0.02, 'through' fill rule.
- The blend is refit at the start of each month on all earlier settled strikes, 2025-26 regular season included,
  so October 2026 uses a fit on 2025-26 only.
- Metric: ROI per dollar staked, 95% CI by bootstrap over game dates.
- Verdict wording, fixed now: CI above 0 = "evidence of an edge"; point estimate > 0 but CI includes 0 =
  "consistent with an edge, not conclusive"; point estimate <= 0 = "no evidence of an edge".

## Secondary, all reported (no selection)
- Maker: raw and blend signals x 5 thresholds (0, .02, .04, .06, .08) x 2 fill rules; the no-model 'always NO'
  control; the market-mid control.
- Log loss and Brier of model and blend vs the Kalshi mid, with paired CIs; taker ROI at 5 thresholds.
- ROI by month, fills by side.

## Rules
- One look. Nothing about the model or rule is changed afterwards on the basis of this result.
- A later confirmation may use only games from 2026-12-16 on, with this same protocol.

## Added before any result (2026-12-16, user request)
- Bankroll path from $1,000 on opening night (`test_2027_bankroll.py`): same orders and fills as the primary
  result; quarter Kelly on the start-of-day bankroll, ladder cap 1.5x the largest single stake per player-game,
  minimum 5 contracts, Kalshi fee rounded up per order, the day's cost capped at the bankroll. Descriptive only;
  the verdict is the primary result.
- Box scores were available only through 2026-12-14, so the test covers games through 2026-12-14.
