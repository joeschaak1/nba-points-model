# NBA player-points prop model (archived)

A research project that predicts an NBA player's points in a game as a **full probability
distribution**, then asks whether that distribution can beat betting markets. It was
tested first against sportsbook opening lines and then against
[Kalshi](https://kalshi.com) player-points strike markets ("Player X scores 20+").

There are two versions. **v1** is a LightGBM quantile model. **v2** is a structural
simulation (minutes → shot attempts → makes → points) that uses official NBA injury
reports and was evaluated with a pre-registered, one-look test.

> **Status: archived. No edge was found.** The final frozen v2 model was scored once on
> unseen 2026-27 Kalshi data (Oct 20 – Dec 14 2026). Its trading rule returned
> **+0.4% ROI (95% CI −3.5% to +4.6%)**, and the model's raw probabilities were *less*
> accurate than the Kalshi mid-price. The +6% edge seen on the 2025-26 development data
> did not reproduce. Nothing here is betting or financial advice.

---

## Results at a glance

| Stage | Data | Result |
|---|---|---|
| v1 vs sportsbook opening lines | 15,439 lines, 2025-26 | Log loss 0.7083 vs market 0.6920. No edge; flat-stake ROI −5.2% |
| v2 vs v1 (points, no odds) | 137,747 player-games, walk-forward 2019-2025 | Pinball loss 1.643 vs 1.663. v2 beats v1 while using less information (v1 saw same-game absences) |
| v2 vs sportsbook opening lines | Same 15,439 lines | Better than v1 (log loss −0.0045, CI −0.0068 to −0.0024) but still worse than the market |
| v2 vs Kalshi, taker | 2025-26, about 15,400 strikes (development data) | Small information gain over the mid, but every ROI CI includes zero or is negative after spread and fees |
| v2 vs Kalshi, maker simulation | 2025-26 (development data) | +6.1% ROI (CI +1.9% to +10.2%), but over half of that came from a retail bias (YES overpriced) |
| **Frozen v2, clean test** | **2026-27, 17,310 strikes, 381 games** | **+0.4% ROI (CI −3.5% to +4.6%). The edge did not reproduce** |

Full numbers, confidence intervals and the count of variants tried at each step are in
[`CLAUDE.md`](CLAUDE.md), which served as the project's lab notebook. The test protocol
(written before scoring) and the raw result logs are in [`v2/results/`](v2/results/).

---

## How v2 works

```
box scores ─┬─> team strength (ridge ratings) ──────────────┐
            ├─> minutes features ─┬──────────────────────────┼─> minutes model (LightGBM quantiles)
injury PDFs ┴─> injury features ──┘                          │            │
            └─> shot features (rates, opponent defence) ─────┴─> shot model (Poisson volume + shooting %)
                                                                           │
                                       4,000-draw Monte Carlo per player-game
                                                                           │
                                  P(points ≥ k) for every Kalshi strike k
                                                                           │
                              logistic blend with the Kalshi mid ──> resting limit orders
```

1. **Team strength** (`team_strength.py`): date-by-date weighted ridge ratings give each game's expected margin, total and blowout probability.
2. **Minutes model** (`minutes_features.py`, `minutes_model.py`): LightGBM quantile regression (1st–99th percentile) on rest, role, rotation depth, season stage, age, standings and injury-report features.
3. **Injury reports** (`injury_reports_*.py`, `injury_features.py`): official NBA injury-report PDFs, parsed and snapshotted at the decision hour (one hour before tip). Features cover which rotation teammates and opponents are out, doubtful or questionable, and the player's own status.
4. **Shot model** (`shot_features.py`, `extra_features.py`, `shot_model.py`): Poisson LightGBM for 2PA/3PA/FTA per minute, and cross-entropy LightGBM for make rates. Inputs include opponent defence by position and role.
5. **Simulation:** each player-game draws minutes from the recalibrated quantiles, then attempts and makes. That gives a full points distribution and P(points ≥ k) at every strike.
6. **Market stage** (`evaluate_kalshi.py`, `evaluate_kalshi_maker.py`): a monthly walk-forward logistic blend of model and market. The trading simulation posts one cent inside the spread when the edge after fees is at least 2¢, and counts a fill only when a trade printed *through* the order's price.

The model retrains every 7 days, using only games dated before the prediction window.

---

## Methodology safeguards

Most of the effort went into making the backtest honest:

- **No leakage:** every rolling feature is shifted so a game never sees itself. Feature scripts have built-in truncation checks: rebuilding with history cut at 2021-02-01 and 2023-12-15 must give identical values.
- **Live parity** (`replay_check.py`): rebuilds the world as it looked on the morning of a past date, with tonight's games as unplayed scheduled rows. It then checks that every feature matches the backtest exactly. This caught several subtle leaks, for example injury-report names matched against a full-season roster, and league baselines that included earlier same-night games.
- **Walk-forward evaluation:** all development used 2019-2025. Uncertainty is reported as bootstrap CIs over game dates, along with how many variants were tried.
- **Pre-registered clean test:** the model, trading rule and sizing were frozen with SHA-256 checksums (`v2/frozen_20261216/`). The protocol and verdict wording were written before scoring, and the 2026-27 data was looked at once.

---

## What we learned

- **Minutes are the main source of error.** With perfect knowledge of minutes, pinball loss drops from 1.66 to 1.39. Official injury reports were the single biggest improvement (−1.7% minutes pinball), recovering about half of the gap to an oracle that knows who actually sat out.
- **Model capacity saturated early.** Bigger trees, more leaves, bagging and recency weighting added nothing. The gains came from information (injury reports, opponent defence by position), not from tuning.
- **Sportsbook opening lines were never beaten,** by either version.
- **The 2025-26 Kalshi edge was mostly the market, not the model.** Resting NO orders on every strike, with no model at all, earned +3.8%. By 2026-27 that retail bias was gone, Kalshi listed twice as many players, and the median spread had tightened from 4¢ to 1¢.
- **Sizing matters on its own.** In the 2026-27 test, per-order quarter Kelly across 20–100 simultaneous orders reached a 52% drawdown even though ROI was near zero.

---

## Repository layout

| Path | Contents |
|---|---|
| `v1.0/` | v1: LightGBM points quantiles, evaluated against balldontlie opening lines |
| `v2/` | v2 pipeline scripts (see "How v2 works") |
| `v2/frozen_20261216/` | Exact copies of the frozen v2 scripts plus `SHA256SUMS` |
| `v2/test_2027*.{sh,py}` | The pre-registered 2026-27 test and a $1,000 bankroll simulation |
| `v2/results/` | Test protocol and result logs |
| `CLAUDE.md` | Lab notebook: design rules, every experiment with CIs, variant counts |

## Data

**No data is included.** The scripts download it into `data/`, which is git-ignored:

| Source | Script | Notes |
|---|---|---|
| Box scores (ESPN, via `sportsdataverse`) | `v1.0/pull_nba_player_games.py` | Seasons 2016 onward |
| Player birth dates (ESPN) | `v2/minutes_features.py` | Downloaded on first run |
| Official NBA injury reports (PDF) | `v2/injury_reports_collect_all.py` | Archive starts mid-December 2018 |
| Kalshi markets and hourly candles | `v2/kalshi_collect.py` | Public API, no key |
| Sportsbook opening lines (balldontlie.io) | `v1.0/balldontlie_collect.py` | Needs `BALLDONTLIE_API_KEY` in the environment |

## Reproducing the frozen v2 model

Python 3.14 with the packages in `requirements.txt`. On macOS, LightGBM needs Homebrew
`libomp`. Run everything from the repo root so the relative `data/` paths resolve:

```bash
python v1.0/pull_nba_player_games.py
python v2/team_strength.py
python v2/minutes_features.py
python v2/shot_features.py
python v2/extra_features.py
python v2/injury_reports_collect_all.py
python v2/injury_reports_parse.py
python v2/injury_features.py
python v2/minutes_model.py --wide --variants x_inj2 --every-days 7
python v2/shot_model.py --wide --min-recal --min-recal-band --min-model x_inj2 \
    --config x_inj2 --tag inj2w7 --every-days 7 --p-gt
```

Add `--holdout` to both model commands to predict the held-out seasons. Then evaluate
against 2025-26 Kalshi (the scripts refuse later markets; the 2026-27 test is scored by
`v2/test_2027_score.py`):

```bash
python v2/kalshi_collect.py
python v2/evaluate_kalshi.py       --pred data/v2/points_pred_holdout_inj2w7.parquet
python v2/evaluate_kalshi_maker.py --pred data/v2/points_pred_holdout_inj2w7.parquet
```

A full walk-forward run takes several hours on a laptop. Model windows are cached in
`data/v2/`, so interrupted runs resume where they stopped.
