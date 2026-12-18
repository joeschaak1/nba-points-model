# NBA player-points prop model (archived)

A two-version research project that predicts NBA player points as a full probability
distribution and tests it against betting markets (sportsbook opening lines, then
Kalshi player-points strike markets).

**Status: archived.** The final frozen model showed no edge on a clean out-of-sample
test (2026-27 Kalshi, Oct 20 – Dec 14 2026): maker ROI +0.4% (95% CI −3.5% to +4.6%),
and its raw probabilities were less accurate than the Kalshi mid. See
[`v2/results/`](v2/results/) and the "2026-27 test result" section of [`CLAUDE.md`](CLAUDE.md).

## Layout

| Path | Contents |
|---|---|
| `v1.0/` | v1: LightGBM points quantiles; evaluated against balldontlie opening lines (no edge) |
| `v2/` | v2 pipeline: team strength → minutes features/model → shot features/model (Monte Carlo) → injury-report features → Kalshi evaluation |
| `v2/frozen_20261216/` | Exact copies of the frozen v2 scripts plus `SHA256SUMS` |
| `v2/test_2027*.{sh,py}` | The pre-registered 2026-27 clean test and bankroll simulation |
| `v2/results/` | Test protocol (written before scoring) and result logs |
| `CLAUDE.md` | Full lab notebook: design rules, every experiment, CIs and variant counts |

## Data

No data is included. Scripts download it into `data/` (git-ignored):
- Box scores: ESPN via `sportsdataverse` (`v1.0/pull_nba_player_games.py`)
- Opening lines: balldontlie.io (`v1.0/balldontlie_collect.py`; needs `BALLDONTLIE_API_KEY` in the environment)
- Injury reports: official NBA PDFs (`v2/injury_reports_collect_all.py`)
- Kalshi markets and candles: public API, no key (`v2/kalshi_collect.py`)

Run every script from the repo root (`python v1.0/<script>.py`, `python v2/<script>.py`) so the relative `data/` paths resolve. v2 run order is in `CLAUDE.md` ("v2 pipeline so far"). Python 3.14, see `requirements.txt`
(macOS needs Homebrew `libomp` for LightGBM).
