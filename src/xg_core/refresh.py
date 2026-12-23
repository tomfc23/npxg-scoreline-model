"""Upcoming-fixture loading and local-data freshness checks."""
from __future__ import annotations

import csv
import gzip
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .additions import utc_date
from .inference import normalize_fixture, normalize_league_name

PLAYOFF_ID = "4185671"
STALE_AFTER_DAYS = 7


class RefreshError(RuntimeError):
    """Fixture loading or freshness failure."""


def normalize_league(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return normalize_league_name(value)
    except Exception as exc:
        raise RefreshError(
            f"unknown league filter {value!r}; use epl/laliga/bundesliga/seriea/ligue1") from exc


def resolve_window(date_value: str | None = None, next_days: int | None = None,
                   today: date | None = None) -> tuple[date, date]:
    if date_value:
        try:
            start = date.fromisoformat(str(date_value))
        except ValueError as exc:
            raise RefreshError(f"invalid --date {date_value!r}; expected YYYY-MM-DD") from exc
        return start, start
    days = 7 if next_days is None else int(next_days)
    if days < 1:
        raise RefreshError("--next-days must be >= 1")
    start = today or datetime.now(timezone.utc).date()
    return start, start + timedelta(days=days - 1)


def _repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is not None:
        return Path(repo_root)
    return Path(__file__).resolve().parents[2]


def load_schedule_fixtures(repo_root: str | Path | None = None,
                           date_value: str | None = None,
                           next_days: int | None = None,
                           leagues: Iterable[str] | None = None,
                           today: date | None = None) -> list[dict[str, Any]]:
    """Load normalized fixtures in the requested UTC date window from local cache."""
    root = _repo_root(repo_root)
    start, end = resolve_window(date_value, next_days, today)
    league_set = None
    if leagues:
        league_set = {normalize_league(v) for v in leagues}
    fixtures: list[dict[str, Any]] = []
    fixtures_path = root / "xg-model-a" / "fixtures.json.gz"
    if not fixtures_path.is_file():
        return []
    try:
        with gzip.open(fixtures_path, "rt", encoding="utf-8") as fh:
            rows = json.load(fh)
    except (OSError, gzip.BadGzipFile, json.JSONDecodeError) as exc:
        raise RefreshError(f"cannot read fixture cache {fixtures_path}: {exc}") from exc
    if not isinstance(rows, list):
        raise RefreshError(f"fixture cache is not a list: {fixtures_path}")
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        mid = str(row.get("id", ""))
        if not mid or mid == PLAYOFF_ID:
            continue
        kickoff = row.get("date")
        if not isinstance(kickoff, str) or not kickoff.endswith("Z"):
            continue
        try:
            day = date.fromisoformat(utc_date(kickoff))
        except ValueError:
            continue
        if not (start <= day <= end):
            continue
        league_doc = row.get("league") or {}
        league = league_doc.get("name") if isinstance(league_doc, Mapping) else str(league_doc)
        if league_set is not None and league not in league_set:
            continue
        normalized = normalize_fixture({
            "id": mid, "date": kickoff, "league": league, "season": row.get("season"),
            "home": row.get("home"), "away": row.get("away"),
        })
        normalized["status"] = row.get("status") or {}
        normalized["final_score"] = row.get("finalScore")
        fixtures.append(normalized)
    fixtures.sort(key=lambda r: (r["kickoff_utc"], r["league"], r["match_id"]))
    return fixtures


# Alias matching the user-facing terminology.
load_upcoming_fixtures = load_schedule_fixtures


def check_freshness(team_matches_path: str | Path, target_date: str | date,
                    stale_after_days: int = STALE_AFTER_DAYS) -> dict[str, Any]:
    """Compare latest completed local match UTC date against target date."""
    path = Path(team_matches_path)
    target = target_date if isinstance(target_date, date) else date.fromisoformat(str(target_date))
    if not path.is_file():
        return {"latest_completed_date": None, "target_date": target.isoformat(),
                "stale_data_days": None, "stale": True, "stale_after_days": stale_after_days,
                "warning": "local match table missing"}
    latest: date | None = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            kickoff = row.get("kickoff_utc")
            if not kickoff:
                continue
            day = date.fromisoformat(utc_date(kickoff))
            if latest is None or day > latest:
                latest = day
    if latest is None:
        return {"latest_completed_date": None, "target_date": target.isoformat(),
                "stale_data_days": None, "stale": True, "stale_after_days": stale_after_days,
                "warning": "no completed matches in local table"}
    days = (target - latest).days
    stale = days > stale_after_days
    warning = None
    if stale:
        warning = (f"local match data is stale: latest completed {latest.isoformat()}, "
                   f"target {target.isoformat()} ({days} days old)")
    return {
        "latest_completed_date": latest.isoformat(), "target_date": target.isoformat(),
        "stale_data_days": days, "stale": stale, "stale_after_days": stale_after_days,
        "warning": warning,
    }
