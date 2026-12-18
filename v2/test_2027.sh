#!/bin/zsh
# 2026-27 clean test, data + predictions (protocol: data/v2/test_2027_protocol.md).
# Frozen scripts run unchanged; wrappers only extend season lists. Scoring is a separate step (v2/test_2027_score.py).
set -e
cd "$(dirname "$0")/.."          # project root (data/ paths are relative to it)
PY=.venv/bin/python
export PYTHONPATH=v2              # lets the python -c wrappers import the v2 scripts
(cd v2/frozen_20261216 && shasum -a 256 -c SHA256SUMS >/dev/null) && echo "frozen checksums OK"
for f in team_strength minutes_features shot_features extra_features injury_reports_parse injury_features minutes_model shot_model evaluate_kalshi evaluate_kalshi_maker; do
  cmp -s v2/$f.py v2/frozen_20261216/$f.py || { echo "$f.py differs from frozen copy"; exit 1; }
done

A=data/v2/archive_pre2027test; mkdir -p $A
for f in data/player_games_all.parquet data/player_games_min15.parquet data/v2/player_core_raw.parquet \
         data/v2/minutes_pred_holdout_wide.parquet data/v2/points_pred_holdout_inj2w7.parquet \
         data/v2/injury_reports.parquet data/v2/injury_features.parquet data/v2/team_strength.parquet \
         data/v2/minutes_features.parquet data/v2/shot_features.parquet data/v2/extra_features.parquet \
         data/v2/kalshi/markets.parquet; do
  [ -f $A/$(basename $f) ] || cp -p $f $A/
done
echo "backups in $A"

echo "== box scores"; $PY -c "
import sys; sys.path.insert(0, 'v1.0'); import pull_nba_player_games as p
p.SEASONS = list(range(2016, 2028)); p.main()" > data/v2/t27_boxscores.log 2>&1
$PY -c "
import pandas as pd
a = pd.read_parquet('data/v2/archive_pre2027test/player_games_all.parquet'); b = pd.read_parquet('data/player_games_all.parquet')
b0 = b[b.season <= 2026].reset_index(drop=True)
print('old seasons identical:', a.reset_index(drop=True).equals(b0[a.columns]), len(a), len(b0)); print(b[b.season == 2027].game_date.agg(['min', 'max', 'size']))"

echo "== player core"; $PY -c "
import pandas as pd
from sportsdataverse.nba import load_nba_player_core
old = pd.read_parquet('data/v2/player_core_raw.parquet')
try:
    new = load_nba_player_core(seasons=[2027], return_as_pandas=True)
    new = new[[c for c in old.columns if c in new.columns]]
    pd.concat([old, new], ignore_index=True).to_parquet('data/v2/player_core_raw.parquet', index=False)
    print('added', len(new), 'player-core rows for 2027')
except Exception as e:
    print('player core 2027 unavailable, rookies get NaN age:', repr(e)[:200])"

echo "== injury reports"; $PY v2/injury_reports_collect_all.py > data/v2/t27_injury_collect.log 2>&1
$PY v2/injury_reports_parse.py > data/v2/t27_injury_parse.log 2>&1
echo "== kalshi"; $PY v2/kalshi_collect.py > data/v2/t27_kalshi_collect.log 2>&1

echo "== features"
$PY v2/team_strength.py > data/v2/t27_team_strength.log 2>&1
$PY v2/minutes_features.py > data/v2/t27_minutes_features.log 2>&1
$PY v2/shot_features.py > data/v2/t27_shot_features.log 2>&1
$PY v2/extra_features.py > data/v2/t27_extra_features.log 2>&1
$PY -c "
import sys; import injury_features as m
m.SEASONS = range(2019, 2028); sys.argv = ['injury_features.py']; m.main()" > data/v2/t27_injury_features.log 2>&1

echo "== minutes"; $PY -c "
import sys; import minutes_model as m
m.HOLDOUT_SEASONS = [2026, 2027]
sys.argv = ['minutes_model.py', '--holdout', '--wide', '--variants', 'x_inj2', '--every-days', '7']; m.main()" > data/v2/t27_minutes.log 2>&1
echo "== points"; $PY -c "
import sys; import shot_model as m
m.HOLDOUT_SEASONS = [2026, 2027]
sys.argv = ['shot_model.py', '--holdout', '--wide', '--min-recal', '--min-recal-band', '--min-model', 'x_inj2',
            '--config', 'x_inj2', '--tag', 'inj2w7', '--every-days', '7']; m.main()" > data/v2/t27_points.log 2>&1
echo "DONE"
