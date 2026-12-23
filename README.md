# npxg-scoreline-model

Minimal offline inference engine for forecasting football team non-penalty
expected goals (npxG) and full-match 1X2 scoreline probabilities in five
domestic leagues: Premier League, La Liga, Bundesliga, Serie A and Ligue 1.

## Quick start

Requirements: Python 3.13 and `uv`.

```sh
uv sync --python 3.13
uv run --python 3.13 python -m pytest -q

uv run --python 3.13 xg-predict --date 2025-08-15 --format table
uv run --python 3.13 xg-predict --next-days 7 --league epl --format json
```

Future fixture windows automatically fetch the latest FotMob fixture schedule and
completed results, updating the cached history and match summaries before
predicting. Pass `--refresh` to force a refresh.

Historical 2025/26 rows replay the frozen snapshot by default; pass
`use_frozen_snapshot=False` (or CLI `--live-model`) to run the bundled boosters
for every fixture.

## Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for 1X2 log loss, Brier, RPS and accuracy
for the current model and simple baselines in 2025/26 and 2026/27.

## What is included

- `src/xg_core/` — inference engine, CLI, frozen bundle registry, causal
  Poisson/Dixon–Coles scoring, venue additions and optional feature hooks.
- `artifacts/v1_placement_dc/` — frozen Model A/C boosters, hyperparameters,
  schemas, manifest and `match_summaries.json.bz2` (compact historical shot and
  team-stat summaries for 10,729 matches).
- `xg-model-a/team-matches.csv.gz` — completed-match history used for causal
  pre-match state.
- `xg-model-a/fixtures.json.gz` — bundled five-league fixture schedule.
- `xg-model-a/features.py`, `xg-model-a/engineer.py`,
  `xg-model-c/features.py` — feature constants/helpers loaded by inference.
- `tests/` — inference, registry and core math tests.

## Library API

```python
from xg_core import load_benchmark, predict_fixtures

bench = load_benchmark("v1_placement_dc")
rows = predict_fixtures(fixtures, history, bench)
```

## Limits

- All feature and state updates follow a strict UTC-day batch rule: same-day
  results never enter same-day features, ratings, additions or forecasts.
- The bundled boosters are the frozen 2024-reproduction fits; known 2025/26
  historical rows replay the frozen prediction snapshot by default.
- Future windows auto-refresh from FotMob HTML pages for the five supported
  leagues, downloading completed match pages into the compact history and
  summaries caches. If refresh fails, cached data is used with a warning.
- No training scripts are included; new fixtures or history can also be passed
  via the `fixtures`/`history` arguments.
