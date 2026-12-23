"""FotMob auto-refresh, fixture loading and local-data freshness checks."""
from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .additions import goal_counts, utc_date
from .inference import normalize_fixture, normalize_league_name

PLAYOFF_ID = "4185671"
STALE_AFTER_DAYS = 7
FOTMOB_BASE = "https://www.fotmob.com"
FOTMOB_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36")
FOTMOB_LEAGUES = (
    ("47", "Premier League", "premier-league"),
    ("87", "La Liga", "laliga"),
    ("54", "Bundesliga", "bundesliga"),
    ("55", "Serie A", "serie-a"),
    ("53", "Ligue 1", "ligue-1"),
)
FOTMOB_LEAGUE_BY_ID = {lid: name for lid, name, _ in FOTMOB_LEAGUES}
FOTMOB_LEAGUE_BY_NAME = {name: (lid, slug) for lid, name, slug in FOTMOB_LEAGUES}
EW_KEYS = (
    ("box_shots", "shots_inside_box"),
    ("corners", "corners"),
    ("big_chances", "big_chance"),
    ("possession", "BallPossesion"),
    ("open_play_xg", "expected_goals_open_play"),
)
OPEN_SITUATIONS = frozenset(("RegularPlay", "IndividualPlay", "FastBreak"))
FAST_SITUATION = "FastBreak"
TEAM_MATCH_COLUMNS = [
    "kickoff_utc", "match_id", "league", "season", "venue", "team_id", "team",
    "opponent_id", "opponent", "npxg_for", "npxg_against", "shot_count_mismatch",
]


class RefreshError(RuntimeError):
    """Fixture loading, refresh or freshness failure."""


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


def needs_refresh(repo_root: str | Path | None = None,
                  date_value: str | None = None,
                  next_days: int | None = None,
                  today: date | None = None) -> bool:
    """Refresh automatically when the requested window has no fixtures or stale history."""
    root = _repo_root(repo_root)
    start, _ = resolve_window(date_value, next_days, today)
    fixtures = load_schedule_fixtures(root, date_value=date_value, next_days=next_days, today=today)
    if not fixtures:
        return True
    fresh = check_freshness(root / "xg-model-a" / "team-matches.csv.gz", start)
    latest = fresh.get("latest_completed_date")
    return latest is None or date.fromisoformat(latest) < start


def _http_get(url: str, timeout: float = 30.0, retries: int = 2) -> str:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": FOTMOB_UA,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Encoding": "gzip",
                "Referer": "https://www.fotmob.com/",
            })
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", "replace")
        except Exception as exc:  # network / HTTP / decode
            last = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RefreshError(f"FotMob request failed for {url}: {last}")


def _page_props(html: str) -> dict[str, Any]:
    match = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not match:
        raise RefreshError("FotMob page missing __NEXT_DATA__")
    try:
        props = json.loads(match.group(1))["props"]["pageProps"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RefreshError(f"invalid FotMob page data: {exc}") from exc
    if not isinstance(props, dict):
        raise RefreshError("FotMob pageProps is not an object")
    return props


def fetch_page_props(path: str) -> dict[str, Any]:
    return _page_props(_http_get(FOTMOB_BASE + path))


def _stat(list_value: Any, index: int) -> Any:
    if isinstance(list_value, list) and len(list_value) > index:
        return list_value[index]
    return None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _iso_z(value: Any) -> str:
    raw = str(value or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise RefreshError(f"invalid kickoff timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _season_from_kickoff(kickoff: str) -> str:
    day = date.fromisoformat(kickoff[:10])
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}/{start + 1}"


def _flat_stats(content: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    stats = content.get("stats")
    if not isinstance(stats, Mapping):
        return flat
    periods = stats.get("Periods")
    if not isinstance(periods, Mapping):
        return flat
    all_stats = (periods.get("All") or {}).get("stats") or []
    for group in all_stats:
        if not isinstance(group, Mapping):
            continue
        for item in group.get("stats", []) or []:
            if not isinstance(item, Mapping):
                continue
            key = item.get("key")
            if key and key not in flat:
                flat[str(key)] = item.get("stats")
    return flat


def _shot_parts(shots: list[dict[str, Any]], team_id: str) -> dict[str, Any]:
    team_shots = [
        shot for shot in shots
        if str(shot.get("teamId")) == str(team_id)
        and not shot.get("isOwnGoal")
        and shot.get("situation") != "Penalty"
    ]
    open_xg = fast_xg = nonpenalty_xg = 0.0
    open_count = missing_xg = missing_situation = 0
    for shot in team_shots:
        situation = shot.get("situation")
        if not isinstance(situation, str) or not situation.strip():
            missing_situation += 1
        xg = _num(shot.get("expectedGoals"))
        if xg is None:
            missing_xg += 1
            xg = 0.0
        nonpenalty_xg += xg
        if situation in OPEN_SITUATIONS:
            open_count += 1
            open_xg += xg
            if situation == FAST_SITUATION:
                fast_xg += xg
    fast_share = fast_xg / open_xg if open_xg > 0 else 0.0
    return {
        "count": len(team_shots), "open_count": open_count,
        "open_xg": open_xg, "fast_xg": fast_xg, "fast_share": fast_share,
        "nonpenalty_xg": nonpenalty_xg,
        "missing_xg": missing_xg, "missing_situation": missing_situation,
    }


def _xgot_detail(shots: list[dict[str, Any]], team_id: str) -> float | None:
    total = 0.0
    for shot in shots:
        if (str(shot.get("teamId")) != str(team_id)
                or shot.get("isOwnGoal") or shot.get("situation") == "Penalty"):
            continue
        on_target = bool(shot.get("isOnTarget")) and not bool(shot.get("isBlocked"))
        xgot = shot.get("expectedGoalsOnTarget")
        if shot.get("eventType") == "Goal" and (
                not on_target or xgot is None or _num(xgot) is None or float(xgot) <= 0):
            return None
        if on_target:
            if xgot is None or _num(xgot) is None:
                return None
            total += float(xgot)
    return total


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "0"
    return format(float(value), "g")


def parse_match_page(props: Mapping[str, Any], season: str | None = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    general = props.get("general") or {}
    header = props.get("header") or {}
    content = props.get("content") or {}
    league_id = str(general.get("leagueId"))
    league = FOTMOB_LEAGUE_BY_ID.get(league_id)
    if league is None:
        raise RefreshError(f"unsupported FotMob league id: {league_id}")
    home_team = general.get("homeTeam") or {}
    away_team = general.get("awayTeam") or {}
    home_id = str(home_team.get("id"))
    away_id = str(away_team.get("id"))
    home_name = str(home_team.get("name") or home_id)
    away_name = str(away_team.get("name") or away_id)
    match_id = str(general.get("matchId") or props.get("matchId") or "")
    if not match_id or not home_id or not away_id:
        raise RefreshError("match page missing matchId/home/away")
    kickoff = _iso_z(general.get("matchTimeUTCDate")
                     or ((header.get("status") or {}).get("utcTime")))
    season = season or _season_from_kickoff(kickoff)
    flat = _flat_stats(content)
    team_stats_present = isinstance(content.get("stats"), Mapping) and bool(flat)
    shotmap = content.get("shotmap")
    raw_shots = shotmap.get("shots") if isinstance(shotmap, Mapping) else None
    shots = raw_shots if isinstance(raw_shots, list) else None
    sides: dict[str, Any] = {}
    mismatch = False
    for side, index, team_id in (("home", 0, home_id), ("away", 1, away_id)):
        parts = _shot_parts(shots, team_id) if shots is not None else None
        npxg_stat = _num(_stat(flat.get("expected_goals_non_penalty"), index))
        if npxg_stat is None:
            npxg_stat = _num(_stat(flat.get("expected_goals"), index))
        shots_stat_raw = _stat(flat.get("total_shots"), index)
        shots_stat = int(_num(shots_stat_raw)) if _num(shots_stat_raw) is not None else None
        played = [s for s in (shots or [])
                  if str(s.get("teamId")) == team_id and not s.get("isOwnGoal")]
        if shots_stat is None or shots_stat != len(played):
            mismatch = True
        npxg_shot_count = parts["count"] if parts is not None else None
        raw_stats = None
        if (npxg_stat is not None and shots_stat is not None
                and parts is not None and npxg_shot_count is not None):
            raw_stats = {
                "npxg": npxg_stat,
                "shots": shots_stat,
                "shot_xg": round(float(parts["nonpenalty_xg"]), 10),
                "shot_count": npxg_shot_count,
            }
        own_ew = {name: _num(_stat(flat.get(key), index)) for name, key in EW_KEYS}
        open_stat = _stat(flat.get("expected_goals_open_play"), index)
        set_stat = _stat(flat.get("expected_goals_set_play"), index)
        regular_goals = add_count = None
        if shots is not None:
            try:
                regular, penalties, own = goal_counts(shots, int(home_id), int(away_id))
                tid = int(team_id)
                regular_goals = int(regular[tid])
                add_count = int(penalties[tid] + own[tid])
            except (KeyError, TypeError, ValueError):
                regular_goals = add_count = None
        sides[side] = {
            "raw_stats": raw_stats,
            "own_ew": own_ew,
            "open_stat": open_stat,
            "set_stat": set_stat,
            "npxg_shot_count": npxg_shot_count,
            "parts": parts,
            "xgot": _xgot_detail(shots, team_id) if shots is not None else None,
            "regular_goals": regular_goals,
            "add_count": add_count,
        }
    summary = {
        "home_id": home_id, "away_id": away_id,
        "team_stats_present": team_stats_present,
        "sides": sides,
    }
    home_npxg = _num(_stat(flat.get("expected_goals_non_penalty"), 0))
    away_npxg = _num(_stat(flat.get("expected_goals_non_penalty"), 1))
    if home_npxg is None:
        home_npxg = _num(_stat(flat.get("expected_goals"), 0))
    if away_npxg is None:
        away_npxg = _num(_stat(flat.get("expected_goals"), 1))
    mismatch_flag = "1" if mismatch else "0"
    rows = [
        {
            "kickoff_utc": kickoff, "match_id": match_id, "league": league,
            "season": season, "venue": "home", "team_id": home_id, "team": home_name,
            "opponent_id": away_id, "opponent": away_name,
            "npxg_for": _fmt_num(home_npxg), "npxg_against": _fmt_num(away_npxg),
            "shot_count_mismatch": mismatch_flag,
        },
        {
            "kickoff_utc": kickoff, "match_id": match_id, "league": league,
            "season": season, "venue": "away", "team_id": away_id, "team": away_name,
            "opponent_id": home_id, "opponent": home_name,
            "npxg_for": _fmt_num(away_npxg), "npxg_against": _fmt_num(home_npxg),
            "shot_count_mismatch": mismatch_flag,
        },
    ]
    return rows, summary


def fetch_league_fixtures(league_id: str, league_name: str, slug: str) -> tuple[str, list[dict[str, Any]]]:
    props = fetch_page_props(f"/leagues/{league_id}/fixtures/{slug}")
    details = props.get("details") or {}
    season = str(details.get("selectedSeason") or details.get("latestSeason") or "")
    matches = (props.get("fixtures") or {}).get("allMatches") or []
    rows: list[dict[str, Any]] = []
    for item in matches:
        if not isinstance(item, Mapping):
            continue
        status = item.get("status") or {}
        kickoff = status.get("utcTime")
        if not isinstance(kickoff, str) or not kickoff.endswith("Z"):
            continue
        home = item.get("home") or {}
        away = item.get("away") or {}
        if not home.get("id") or not away.get("id"):
            continue
        score_match = re.search(r"(\d+)\s*-\s*(\d+)", str(status.get("scoreStr") or ""))
        final_score = None
        if score_match:
            final_score = {"home": int(score_match.group(1)), "away": int(score_match.group(2))}
        rows.append({
            "id": str(item.get("id")), "date": kickoff,
            "league": {"id": int(league_id), "name": league_name},
            "season": season,
            "home": {"id": str(home.get("id")), "name": home.get("name")},
            "away": {"id": str(away.get("id")), "name": away.get("name")},
            "status": status, "finalScore": final_score,
        })
    return season, rows


def _write_gzip_json(path: Path, payload: Any) -> None:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=False).encode("utf-8")
    with path.open("wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9, mtime=0) as gz:
            gz.write(raw)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_history(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or list(TEAM_MATCH_COLUMNS)
        return list(reader), fieldnames


def _write_history(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    with path.open("wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9, mtime=0) as gz:
            gz.write(data)


def _load_summaries(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with bz2.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise RefreshError(f"cannot read match summaries {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _write_summaries(path: Path, summaries: Mapping[str, Any]) -> None:
    raw = json.dumps(summaries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.write_bytes(bz2.compress(raw, 9))


def refresh_data(repo_root: str | Path | None = None,
                 *, date_value: str | None = None, next_days: int | None = None,
                 leagues: Iterable[str] | None = None,
                 max_workers: int = 8) -> dict[str, Any]:
    """Fetch the latest FotMob fixtures/results and update cached history/summaries."""
    root = _repo_root(repo_root)
    filter_set = {normalize_league(v) for v in leagues} if leagues else None
    selected = [(lid, name, slug) for lid, name, slug in FOTMOB_LEAGUES
                if filter_set is None or name in filter_set]
    all_fixture_rows: list[dict[str, Any]] = []
    failed_leagues: list[str] = []
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(selected)))) as pool:
        futures = {pool.submit(fetch_league_fixtures, lid, name, slug): name
                   for lid, name, slug in selected}
        for future, name in futures.items():
            try:
                _season, rows = future.result()
                all_fixture_rows.extend(rows)
            except Exception as exc:
                failed_leagues.append(f"{name}: {exc}")
    if not all_fixture_rows:
        detail = "; ".join(failed_leagues) if failed_leagues else "no fixtures returned"
        raise RefreshError(f"FotMob refresh returned no fixtures: {detail}")
    deduped: dict[str, dict[str, Any]] = {}
    for row in all_fixture_rows:
        deduped.setdefault(str(row["id"]), row)
    all_fixture_rows = list(deduped.values())

    fixtures_path = root / "xg-model-a" / "fixtures.json.gz"
    existing_fixtures: list[dict[str, Any]] = []
    if fixtures_path.is_file():
        try:
            with gzip.open(fixtures_path, "rt", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, list):
                existing_fixtures = [r for r in loaded if isinstance(r, dict)]
        except (OSError, gzip.BadGzipFile, json.JSONDecodeError) as exc:
            raise RefreshError(f"cannot read fixture cache {fixtures_path}: {exc}") from exc
    by_id = {str(row.get("id")): row for row in existing_fixtures}
    fixtures_before = set(by_id)
    fixtures_changed = False
    for row in all_fixture_rows:
        mid = str(row["id"])
        if by_id.get(mid) != row:
            by_id[mid] = row
            fixtures_changed = True
    if fixtures_changed:
        ordered = sorted(by_id.values(), key=lambda r: (str(r.get("date") or ""), str(r.get("id") or "")))
        _write_gzip_json(fixtures_path, ordered)

    history_path = root / "xg-model-a" / "team-matches.csv.gz"
    summaries_path = root / "artifacts" / "v1_placement_dc" / "match_summaries.json.bz2"
    history_rows, fieldnames = _load_history(history_path)
    existing_ids = {str(row.get("match_id")) for row in history_rows}
    summaries = _load_summaries(summaries_path)
    completed = [
        row for row in all_fixture_rows
        if (row.get("status") or {}).get("finished") and str(row["id"]) not in existing_ids
    ]
    completed.sort(key=lambda r: (str(r.get("date") or ""), str(r.get("id") or "")))
    failures: list[str] = list(failed_leagues)
    new_rows: list[dict[str, str]] = []
    new_summaries = 0
    if completed:
        def parse_one(fixture: dict[str, Any]):
            props = fetch_page_props(f"/match/{fixture['id']}")
            return fixture, parse_match_page(props, season=fixture.get("season"))

        workers = max(1, min(int(max_workers), 16))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(parse_one, fixture): fixture for fixture in completed}
            for future, fixture in futures.items():
                try:
                    _fixture, (rows, summary) = future.result()
                    new_rows.extend(rows)
                    if str(fixture["id"]) not in summaries:
                        new_summaries += 1
                    summaries[str(fixture["id"])] = summary
                except Exception as exc:
                    failures.append(f"match {fixture.get('id')}: {exc}")
    if new_rows:
        all_rows = history_rows + new_rows
        all_rows.sort(key=lambda r: (
            str(r.get("kickoff_utc") or ""), str(r.get("match_id") or ""),
            0 if r.get("venue") == "home" else 1,
        ))
        _write_history(history_path, all_rows, fieldnames)
        _write_summaries(summaries_path, summaries)
    elif new_summaries:
        _write_summaries(summaries_path, summaries)

    if fixtures_changed or new_rows:
        manifest_path = root / "artifacts" / "v1_placement_dc" / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if new_rows:
                for entry in manifest.get("artifacts", []):
                    if entry.get("id") == "match_summaries":
                        entry["bytes"] = summaries_path.stat().st_size
                        entry["sha256"] = _sha256(summaries_path)
                expected_files = manifest.setdefault("expected_data", {}).setdefault("files", {})
                for key in list(expected_files):
                    if key.startswith("xg-model-a/team-matches.csv"):
                        expected_files[key].update({
                            "path": "xg-model-a/team-matches.csv.gz",
                            "bytes": history_path.stat().st_size,
                            "sha256": _sha256(history_path),
                        })
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "fixtures_added": sum(1 for row in all_fixture_rows if str(row["id"]) not in fixtures_before),
        "matches_added": new_summaries,
        "history_rows_added": len(new_rows),
        "failures": failures,
    }
