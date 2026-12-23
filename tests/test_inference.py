"""Inference, parity, causality and CLI tests for the frozen v1 benchmark."""
from __future__ import annotations

import bz2
import contextlib
import csv
import gzip
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA_ARCHIVE = ((ROOT / "xg-model-a" / "team-matches.csv.gz").is_file()
                      and (ROOT / "artifacts" / "v1_placement_dc" / "match_summaries.json.bz2").is_file())
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_core import cli, inference, refresh  # noqa: E402
from xg_core.features import FeatureProvider  # noqa: E402
from xg_core.registry import load_benchmark  # noqa: E402


def _team_matches() -> list[dict[str, str]]:
    with gzip.open(ROOT / "xg-model-a" / "team-matches.csv.gz", "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fixture_rows_for_date(bench, match_date: str) -> tuple[list[dict], list[dict[str, str]], list[dict[str, str]]]:
    forecasts = [r for r in bench.table("benchmark_forecasts_2025") if r["date"] == match_date]
    assert forecasts
    midad = {r["match_id"] for r in forecasts}
    team_rows = _team_matches()
    pairs: dict[str, dict[str, dict[str, str]]] = {}
    for row in team_rows:
        if row["match_id"] in midad:
            pairs.setdefault(row["match_id"], {})[row["venue"]] = row
    fixtures = []
    for f in forecasts:
        h, a = pairs[f["match_id"]]["home"], pairs[f["match_id"]]["away"]
        fixtures.append({
            "match_id": f["match_id"], "kickoff_utc": f["kickoff_utc"],
            "league": f["league"], "season": "2025/2026",
            "home_team_id": h["team_id"], "home_team": f["home"],
            "away_team_id": a["team_id"], "away_team": f["away"],
        })
    history = [r for r in team_rows if r["kickoff_utc"][:10] < match_date]
    return fixtures, history, forecasts


@pytest.mark.skipif(not LOCAL_DATA_ARCHIVE, reason="requires bundled history and match summaries")
def test_historical_matchday_parity_early_mid_late():
    bench = load_benchmark("v1_placement_dc")
    dates = ["2025-08-15", "2026-01-13", "2026-05-24"]
    max_diff = 0.0
    for match_date in dates:
        fixtures, history, expected_rows = _fixture_rows_for_date(bench, match_date)
        out = inference.predict_fixtures(fixtures, history, bench)
        assert len(out) == len(expected_rows)
        assert all(p["prediction_source"] == "snapshot" for p in out)
        by_mid = {r["match_id"]: r for r in expected_rows}
        for pred in out:
            exp = by_mid[pred["match_id"]]
            for key, exp_key in (
                ("home_xg", "placement_home_rate"), ("away_xg", "placement_away_rate"),
                ("p_home", "prob_home"), ("p_draw", "prob_draw"), ("p_away", "prob_away"),
            ):
                diff = abs(float(pred[key]) - float(exp[exp_key]))
                max_diff = max(max_diff, diff)
                assert diff < 1e-12, (match_date, pred["match_id"], key, diff)
    assert max_diff < 1e-12


@pytest.mark.skipif(not LOCAL_DATA_ARCHIVE, reason="requires bundled history and match summaries")
def test_live_model_path_matches_2024_reproduction():
    bench = load_benchmark("v1_placement_dc")
    team_rows = [r for r in _team_matches() if r["kickoff_utc"][:10] == "2024-08-15"
                 and r["season"] == "2024/2025"]
    pairs = {}
    for row in team_rows:
        pairs.setdefault(row["match_id"], {})[row["venue"]] = row
    fixtures = []
    for mid in ("4506745", "4506746"):
        h, a = pairs[mid]["home"], pairs[mid]["away"]
        fixtures.append({
            "match_id": mid, "kickoff_utc": h["kickoff_utc"], "league": h["league"],
            "season": "2024/2025", "home_team_id": h["team_id"], "home_team": h["team"],
            "away_team_id": a["team_id"], "away_team": a["team"],
        })
    history = [r for r in _team_matches() if r["kickoff_utc"][:10] < "2024-08-15"]
    out = inference.predict_fixtures(fixtures, history, bench, use_frozen_snapshot=False)
    assert all(r["prediction_source"] == "model" for r in out)
    expected = {
        "4506745": (1.393379823585929, 0.8664405443700802),
        "4506746": (1.3905968114915899, 1.3461531370102218),
    }
    max_diff = 0.0
    for row in out:
        exp_h, exp_a = expected[row["match_id"]]
        diff = max(abs(row["base_home_rate"] - exp_h), abs(row["base_away_rate"] - exp_a))
        max_diff = max(max_diff, diff)
        assert diff < 1e-7, (row["match_id"], diff)
        for key in ("p_home", "p_draw", "p_away", "home_xg", "away_xg"):
            assert math.isfinite(row[key]), key
    assert max_diff < 1e-7


@pytest.mark.skipif(not LOCAL_DATA_ARCHIVE, reason="requires bundled history and match summaries")
def test_same_day_and_future_history_mutation_does_not_leak():
    bench = load_benchmark("v1_placement_dc")
    fixtures, _history, _ = _fixture_rows_for_date(bench, "2025-08-15")
    team_rows = _team_matches()
    base_history = [dict(r) for r in team_rows if r["kickoff_utc"][:10] < "2025-08-15"]
    mutated_history = [dict(r) for r in team_rows]
    for row in mutated_history:
        if row["kickoff_utc"][:10] >= "2025-08-15":
            row["npxg_for"] = "7.5"
            row["npxg_against"] = "6.25"
            row["shot_count_mismatch"] = "1"
            row["team"] = "LEAK_PROBE"
    baseline = inference.predict_fixtures(fixtures, base_history, bench, use_frozen_snapshot=False)
    mutated = inference.predict_fixtures(fixtures, mutated_history, bench, use_frozen_snapshot=False)
    assert baseline == mutated


@pytest.mark.skipif(not LOCAL_DATA_ARCHIVE, reason="requires bundled history and match summaries")
def test_prediction_derived_markets_and_scorelines():
    bench = load_benchmark("v1_placement_dc")
    fixtures, history, _ = _fixture_rows_for_date(bench, "2025-08-15")
    out = inference.predict_fixtures(fixtures, history, bench)
    assert out
    for r in out:
        assert abs(r["p_home"] + r["p_draw"] + r["p_away"] - 1.0) < 1e-12
        assert abs(r["p_over_2_5"] + r["p_under_2_5"] - 1.0) < 1e-12
        assert 0.0 <= r["p_btts_yes"] <= 1.0
        assert 0.0 <= r["p_over_2_5"] <= 1.0
        assert r["fair_odds_home"] == pytest.approx(1.0 / r["p_home"], rel=1e-15)
        assert r["fair_odds_draw"] == pytest.approx(1.0 / r["p_draw"], rel=1e-15)
        assert r["fair_odds_away"] == pytest.approx(1.0 / r["p_away"], rel=1e-15)
        assert r["total_xg"] == pytest.approx(r["home_xg"] + r["away_xg"], rel=1e-15)
        scores = r["top_scores"]
        assert len(scores) == 3
        assert r["top_score"] == scores[0]["score"]
        assert all(scores[i]["probability"] >= scores[i + 1]["probability"] for i in range(2))
        assert all(str(s["score"]).replace("-", "").isdigit() for s in scores)


def test_first_seen_teams_low_history_and_model_fallback_path():
    bench = load_benchmark("v1_placement_dc")
    fixtures = [{
        "match_id": "synthetic-new-1",
        "kickoff_utc": "2025-08-15T15:00:00Z",
        "league": "Premier League",
        "season": "2025/2026",
        "home_team_id": "9001", "home_team": "New Home",
        "away_team_id": "9002", "away_team": "New Away",
    }]
    out = inference.predict_fixtures(fixtures, [], bench)
    assert len(out) == 1
    r = out[0]
    for key in ("home_xg", "away_xg", "p_home", "p_draw", "p_away",
                "p_over_2_5", "p_under_2_5", "p_btts_yes"):
        assert math.isfinite(r[key]), key
    assert r["low_history_warning"] is True
    assert r["missing_feature_fallback"] is False
    assert r["stale_data_days"] is None
    assert "low_history" in r["warnings"]
    assert abs(r["p_home"] + r["p_draw"] + r["p_away"] - 1.0) < 1e-12


def test_stale_data_and_missing_history_fallback_flags():
    bench = load_benchmark("v1_placement_dc")
    history = [
        {"kickoff_utc": "2025-01-01T15:00:00Z", "match_id": "old-1", "league": "Premier League",
         "season": "2024/2025", "venue": "home", "team_id": "1", "team": "A",
         "opponent_id": "2", "opponent": "B", "npxg_for": 1.2, "npxg_against": 0.8,
         "shot_count_mismatch": 0},
        {"kickoff_utc": "2025-01-01T15:00:00Z", "match_id": "old-1", "league": "Premier League",
         "season": "2024/2025", "venue": "away", "team_id": "2", "team": "B",
         "opponent_id": "1", "opponent": "A", "npxg_for": 0.8, "npxg_against": 1.2,
         "shot_count_mismatch": 0},
    ]
    fixtures = [{
        "match_id": "synthetic-new-2", "kickoff_utc": "2025-01-20T15:00:00Z",
        "league": "Premier League", "season": "2024/2025",
        "home_team_id": "1", "home_team": "A", "away_team_id": "2", "away_team": "B",
    }]
    out = inference.predict_fixtures(fixtures, history, bench)
    r = out[0]
    assert r["stale_data_days"] == 19
    assert "stale_data" in r["warnings"]
    assert r["missing_feature_fallback"] is True

    with pytest.MonkeyPatch.context() as mp:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "team-matches.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["kickoff_utc"])
                w.writerow(["2025-01-01T15:00:00Z"])
            fresh = refresh.check_freshness(path, "2025-01-20")
            assert fresh["latest_completed_date"] == "2025-01-01"
            assert fresh["stale_data_days"] == 19
            assert fresh["stale"] is True
            assert "stale" in fresh["warning"]


def test_one_row_history_format_works():
    bench = load_benchmark("v1_placement_dc")
    history = [{
        "match_id": "compact-1", "kickoff_utc": "2025-08-10T15:00:00Z",
        "league": "Premier League", "season": "2025/2026",
        "home_team_id": "1", "home_team": "A", "away_team_id": "2", "away_team": "B",
        "home_xg": 1.2, "away_xg": 0.8,
    }]
    fixtures = [{
        "match_id": "synthetic-compact-target", "kickoff_utc": "2025-08-15T15:00:00Z",
        "league": "Premier League", "season": "2025/2026",
        "home_team_id": "1", "home_team": "A", "away_team_id": "2", "away_team": "B",
    }]
    out = inference.predict_fixtures(fixtures, history, bench)
    assert len(out) == 1 and out[0]["prediction_source"] == "model"
    assert all(math.isfinite(out[0][key]) for key in ("p_home", "p_draw", "p_away"))
    assert out[0]["stale_data_days"] == 5


def test_missing_feature_fallback_is_per_latest_history_day_and_catches_missing_raw_stats(tmp_path):
    bench = load_benchmark("v1_placement_dc")

    def hist_pair(mid, kickoff, home_id="1", away_id="2"):
        return [
            {"kickoff_utc": kickoff, "match_id": mid, "league": "Premier League",
             "season": "2024/2025", "venue": "home", "team_id": home_id, "team": "A",
             "opponent_id": away_id, "opponent": "B", "npxg_for": "1.2",
             "npxg_against": "0.8", "shot_count_mismatch": "0"},
            {"kickoff_utc": kickoff, "match_id": mid, "league": "Premier League",
             "season": "2024/2025", "venue": "away", "team_id": away_id, "team": "B",
             "opponent_id": home_id, "opponent": "A", "npxg_for": "0.8",
             "npxg_against": "1.2", "shot_count_mismatch": "0"},
        ]

    history = (hist_pair("fb-1", "2025-01-01T15:00:00Z")
               + hist_pair("fb-2", "2025-01-05T15:00:00Z")
               + hist_pair("fb-3", "2025-01-07T15:00:00Z"))

    def compact_summary(complete=True):
        def side(npxg, shots, shot_xg, shot_count):
            return {
                "raw_stats": ({"npxg": npxg, "shots": shots, "shot_xg": shot_xg,
                               "shot_count": shot_count} if complete else None),
                "own_ew": {}, "open_stat": str(npxg), "set_stat": "0.0",
                "npxg_shot_count": shot_count, "parts": None, "xgot": None,
                "regular_goals": 1, "add_count": 0,
            }
        return {
            "home_id": "1", "away_id": "2", "team_stats_present": True,
            "sides": {"home": side(1.2, 10, 1.1, 8), "away": side(0.8, 8, 0.7, 6)},
        }

    summaries = {
        "fb-2": compact_summary(complete=True),
        "fb-3": compact_summary(complete=False),
    }
    summaries_path = tmp_path / "match_summaries.json.bz2"
    with bz2.open(summaries_path, "wt", encoding="utf-8") as fh:
        json.dump(summaries, fh)
    fixtures = [
        {"match_id": "target-fb-a", "kickoff_utc": "2025-01-06T15:00:00Z",
         "league": "Premier League", "season": "2024/2025",
         "home_team_id": "1", "home_team": "A", "away_team_id": "2", "away_team": "B"},
        {"match_id": "target-fb-b", "kickoff_utc": "2025-01-08T15:00:00Z",
         "league": "Premier League", "season": "2024/2025",
         "home_team_id": "1", "home_team": "A", "away_team_id": "2", "away_team": "B"},
    ]
    out = inference.predict_fixtures(fixtures, history, bench, summaries_path=summaries_path)
    after_clean, after_incomplete = out
    assert after_clean["missing_feature_fallback"] is False
    assert after_clean["history_missing_fallback_days"] == 1
    assert after_incomplete["missing_feature_fallback"] is True
    assert after_incomplete["history_missing_fallback_days"] == 2
    assert "missing_feature_fallback" in after_incomplete["warnings"]


def test_feature_provider_hook_is_called_and_causal():
    class FixtureFormProvider(FeatureProvider):
        name = "fixture_form"
        version = "1"
        output_columns = ("fixture_form_value",)

        def compute(self, records, context):
            return [{"fixture_form_value": float(r.get("form_value", 0.0))} for r in records]

    bench = load_benchmark("v1_placement_dc")
    fixtures = [{
        "match_id": "synthetic-new-3", "kickoff_utc": "2025-08-15T15:00:00Z",
        "league": "Premier League", "season": "2025/2026",
        "home_team_id": "9001", "home_team": "H", "away_team_id": "9002", "away_team": "A",
        "form_value": 2.5,
    }]
    out = inference.predict_fixtures(
        fixtures, [], bench,
        config={"features": {"providers": ["fixture_form"]}},
        extra_providers={"fixture_form": FixtureFormProvider()})
    assert out[0]["provider_features"] == {"fixture_form_value": 2.5}


def _run_cli(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


@pytest.mark.skipif(not LOCAL_DATA_ARCHIVE, reason="requires bundled history and match summaries")
def test_cli_smoke_offline_table_json_csv(tmp_path):
    code, table, _ = _run_cli(["--date", "2025-08-15", "--format", "table"])
    assert code == 0
    assert "Kickoff (UTC)" in table and "Girona vs Rayo Vallecano" in table
    assert "Warning Flags" in table

    code, payload, _ = _run_cli(["--date", "2025-08-15", "--format", "json", "--league", "laliga"])
    assert code == 0
    rows = json.loads(payload)
    assert isinstance(rows, list) and len(rows) == 2
    assert all(r["league"] == "La Liga" for r in rows)
    assert all("p_home" in r and "top_scores" in r for r in rows)
    assert all(r["prediction_source"] == "snapshot" for r in rows)

    out_path = tmp_path / "preds.csv"
    code, stdout, _ = _run_cli(["--date", "2025-08-15", "--format", "csv", "--out", str(out_path)])
    assert code == 0 and stdout == ""
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[0] == "match_id"
    assert "prediction_source" in lines[0]
    assert len(lines) == 5


def test_refresh_helpers_and_schedule_loading():
    assert refresh.normalize_league("epl") == "Premier League"
    assert refresh.normalize_league("seriea") == "Serie A"
    start, end = refresh.resolve_window(date_value="2025-08-15")
    assert (start.isoformat(), end.isoformat()) == ("2025-08-15", "2025-08-15")
    fixtures = refresh.load_schedule_fixtures(ROOT, date_value="2025-08-15", leagues=["laliga"])
    assert len(fixtures) == 2
    assert all(set(("kickoff_utc", "match_id", "league", "season",
                    "home_team_id", "home_team", "away_team_id", "away_team")) <= set(f) for f in fixtures)


def test_cli_catches_registry_and_config_errors_cleanly(tmp_path):
    code, stdout, stderr = _run_cli(["--benchmark", "no_such_benchmark",
                                     "--date", "2025-08-15"])
    assert code == 2 and stdout == ""
    assert "xg-predict: error:" in stderr and "Traceback" not in stderr
    bad_config = tmp_path / "bad.toml"
    bad_config.write_text("not valid toml [", encoding="utf-8")
    code, stdout, stderr = _run_cli(["--config", str(bad_config),
                                     "--date", "2025-08-15"])
    assert code == 2 and stdout == "" and "xg-predict: error:" in stderr
