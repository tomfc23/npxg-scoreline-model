"""Offline tests for FotMob refresh parsing and cache merging."""
from __future__ import annotations

import bz2
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_core import refresh  # noqa: E402


def _stat(key, values):
    return {"key": key, "stats": values}


def _match_props(mid="9001", kickoff="2026-08-15T15:00:00.000Z"):
    shots = [
        {"teamId": 1, "eventType": "Goal", "isOwnGoal": False, "situation": "RegularPlay",
         "expectedGoals": 0.5, "isOnTarget": True, "isBlocked": False,
         "expectedGoalsOnTarget": 0.6},
        {"teamId": 2, "eventType": "Miss", "isOwnGoal": False, "situation": "SetPiece",
         "expectedGoals": 0.2, "isOnTarget": False, "isBlocked": False,
         "expectedGoalsOnTarget": None},
    ]
    items = [
        _stat("expected_goals", ["0.50", "0.20"]),
        _stat("expected_goals_non_penalty", ["0.50", "0.20"]),
        _stat("total_shots", [1, 1]),
        _stat("expected_goals_open_play", ["0.50", "0.00"]),
        _stat("expected_goals_set_play", ["0.00", "0.20"]),
        _stat("shots_inside_box", [1, 1]),
        _stat("corners", [4, 3]),
        _stat("big_chance", [0, 1]),
        _stat("BallPossesion", [55, 45]),
    ]
    return {
        "general": {
            "matchId": mid, "leagueId": 47, "leagueName": "Premier League",
            "homeTeam": {"id": 1, "name": "Home FC"},
            "awayTeam": {"id": 2, "name": "Away FC"},
            "matchTimeUTCDate": kickoff,
        },
        "header": {"status": {"utcTime": kickoff}},
        "content": {
            "stats": {"Periods": {"All": {"stats": [{"stats": items}]}}},
            "shotmap": {"shots": shots},
        },
    }


def test_parse_match_page_builds_rows_and_compact_summary():
    rows, summary = refresh.parse_match_page(_match_props(), season="2026/2027")
    assert [r["venue"] for r in rows] == ["home", "away"]
    assert rows[0]["npxg_for"] == "0.5" and rows[0]["npxg_against"] == "0.2"
    assert rows[0]["shot_count_mismatch"] == "0"
    assert summary["home_id"] == "1" and summary["away_id"] == "2"
    home = summary["sides"]["home"]
    assert home["raw_stats"] == {"npxg": 0.5, "shots": 1, "shot_xg": 0.5, "shot_count": 1}
    assert home["parts"]["nonpenalty_xg"] == 0.5
    assert home["xgot"] == 0.6
    assert home["regular_goals"] == 1 and home["add_count"] == 0
    assert home["own_ew"] == {
        "box_shots": 1.0, "corners": 4.0, "big_chances": 0.0,
        "possession": 55.0, "open_play_xg": 0.5,
    }


def test_refresh_data_updates_cached_fixtures_history_summaries_and_manifest(tmp_path, monkeypatch):
    base = tmp_path
    data_dir = base / "xg-model-a"
    data_dir.mkdir()
    bundle = base / "artifacts" / "v1_placement_dc"
    bundle.mkdir(parents=True)

    old_rows = [{
        "kickoff_utc": "2026-05-24T15:00:00Z", "match_id": "8000",
        "league": "Premier League", "season": "2025/2026", "venue": "home",
        "team_id": "1", "team": "Home FC", "opponent_id": "2", "opponent": "Away FC",
        "npxg_for": "1", "npxg_against": "0.5", "shot_count_mismatch": "0",
    }]
    with gzip.open(data_dir / "team-matches.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=refresh.TEAM_MATCH_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(old_rows)
    with gzip.open(data_dir / "fixtures.json.gz", "wt", encoding="utf-8") as fh:
        json.dump([{"id": "8000", "date": "2026-05-24T15:00:00Z",
                    "league": {"id": 47, "name": "Premier League"},
                    "season": "2025/2026", "home": {"id": "1", "name": "Home FC"},
                    "away": {"id": "2", "name": "Away FC"}, "status": {}, "finalScore": None}], fh)
    (bundle / "match_summaries.json.bz2").write_bytes(bz2.compress(b"{}", 9))
    (bundle / "manifest.json").write_text(json.dumps({
        "artifacts": [{"id": "match_summaries", "path": "match_summaries.json.bz2",
                       "bytes": 1, "sha256": "0" * 64}],
        "expected_data": {"files": {"xg-model-a/team-matches.csv.gz": {
            "path": "xg-model-a/team-matches.csv.gz", "bytes": 1, "sha256": "0" * 64}}},
    }), encoding="utf-8")

    finished = {
        "id": "9001", "date": "2026-08-15T15:00:00Z",
        "league": {"id": 47, "name": "Premier League"}, "season": "2026/2027",
        "home": {"id": "1", "name": "Home FC"}, "away": {"id": "2", "name": "Away FC"},
        "status": {"utcTime": "2026-08-15T15:00:00Z", "finished": True, "scoreStr": "1 - 0"},
        "finalScore": {"home": 1, "away": 0},
    }
    upcoming = {
        "id": "9002", "date": "2026-12-26T15:00:00Z",
        "league": {"id": 47, "name": "Premier League"}, "season": "2026/2027",
        "home": {"id": "1", "name": "Home FC"}, "away": {"id": "2", "name": "Away FC"},
        "status": {"utcTime": "2026-12-26T15:00:00Z", "finished": False, "scoreStr": None},
        "finalScore": None,
    }
    monkeypatch.setattr(refresh, "fetch_league_fixtures",
                        lambda lid, *_args: ("2026/2027", [finished, upcoming] if lid == "47" else []))
    monkeypatch.setattr(refresh, "fetch_page_props",
                        lambda path: _match_props(mid=path.rsplit("/", 1)[-1]))

    report = refresh.refresh_data(base, max_workers=1)
    assert report["matches_added"] == 1
    assert report["failures"] == []

    with gzip.open(data_dir / "team-matches.csv.gz", "rt", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["match_id"] for r in rows] == ["8000", "9001", "9001"]
    with bz2.open(bundle / "match_summaries.json.bz2", "rt", encoding="utf-8") as fh:
        summaries = json.load(fh)
    assert set(summaries) == {"9001"}
    with gzip.open(data_dir / "fixtures.json.gz", "rt", encoding="utf-8") as fh:
        fixtures = json.load(fh)
    assert {f["id"] for f in fixtures} == {"8000", "9001", "9002"}
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"][0]["sha256"] != "0" * 64
    assert manifest["expected_data"]["files"]["xg-model-a/team-matches.csv.gz"]["bytes"] > 1


def test_needs_refresh_detects_missing_window_and_stale_history(tmp_path):
    data_dir = tmp_path / "xg-model-a"
    data_dir.mkdir()
    fixtures = [{
        "id": "7001", "date": "2026-12-20T15:00:00Z",
        "league": {"id": 47, "name": "Premier League"}, "season": "2026/2027",
        "home": {"id": "1", "name": "A"}, "away": {"id": "2", "name": "B"},
        "status": {}, "finalScore": None,
    }]
    with gzip.open(data_dir / "fixtures.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(fixtures, fh)
    with gzip.open(data_dir / "team-matches.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=refresh.TEAM_MATCH_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow({
            "kickoff_utc": "2026-12-20T15:00:00Z", "match_id": "7000",
            "league": "Premier League", "season": "2026/2027", "venue": "home",
            "team_id": "1", "team": "A", "opponent_id": "2", "opponent": "B",
            "npxg_for": "1", "npxg_against": "1", "shot_count_mismatch": "0",
        })
    assert refresh.needs_refresh(tmp_path, date_value="2026-12-20") is False
    assert refresh.needs_refresh(tmp_path, date_value="2026-12-21") is True
    assert refresh.needs_refresh(tmp_path, date_value="2030-01-01") is True
