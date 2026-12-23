"""Reusable row-alignment and causality assertions.

All failures raise ValidationError, a ValueError subclass, with a message naming
the offending record or match.
"""
import math

from .additions import compute_additions, utc_date

_ADD_TOL = 1e-12


class ValidationError(ValueError):
    pass


def _parse_int(value, label):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label}: invalid integer {value!r}") from exc
    return number


def _parse_float(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label}: non-numeric value {value!r}") from exc
    if not math.isfinite(number):
        raise ValidationError(f"{label}: non-finite value {value!r}")
    return number


def assert_utc_z_date(kickoff, label="kickoff"):
    """Validate a UTC Z kickoff timestamp and return its UTC calendar date."""
    try:
        return utc_date(kickoff)
    except ValueError as exc:
        raise ValidationError(f"{label}: {exc}") from exc


def assert_utc_z_dates(records, key="kickoff_utc", label="records"):
    """Validate UTC Z timestamps on dict records; return their UTC dates."""
    dates = []
    for i, row in enumerate(records):
        if not isinstance(row, dict) or key not in row:
            raise ValidationError(f"{label}[{i}]: missing {key}")
        dates.append(assert_utc_z_date(row[key], f"{label}[{i}] {key}"))
    return dates


def assert_row_contiguity(rows, start_row=0, end_row=None, label="rows"):
    """Assert row-index values are consecutive starting at start_row."""
    numbers = []
    for i, row in enumerate(rows):
        if isinstance(row, dict):
            if "row" not in row:
                raise ValidationError(f"{label}[{i}]: missing row")
            number = _parse_int(row["row"], f"{label}[{i}] row")
        else:
            number = _parse_int(row, f"{label}[{i}] row")
        expected = start_row + i
        if number != expected:
            raise ValidationError(f"{label}: row {number} != expected {expected}")
        numbers.append(number)
    if end_row is not None:
        expected_n = end_row - start_row + 1
        if len(rows) != expected_n:
            raise ValidationError(
                f"{label}: expected {expected_n} rows for {start_row}..{end_row}, got {len(rows)}")
    return numbers


def assert_paired_rows(team_rows, start_row=None, label="team-matches"):
    """Assert home-then-away row pairs with matching match ids, venues, seasons and teams."""
    if len(team_rows) == 0 or len(team_rows) % 2:
        raise ValidationError(f"{label}: expected non-empty paired rows, got {len(team_rows)}")
    if any(not isinstance(r, dict) for r in team_rows):
        raise ValidationError(f"{label}: rows must be dicts")
    if start_row is None and "row" in team_rows[0]:
        start_row = _parse_int(team_rows[0]["row"], f"{label}[0] row")
    pairs = []
    for i in range(0, len(team_rows), 2):
        h, a = team_rows[i], team_rows[i + 1]
        if start_row is not None and "row" in h and "row" in a:
            exp_h, exp_a = start_row + i, start_row + i + 1
            got_h = _parse_int(h["row"], f"{label}[{i}] row")
            got_a = _parse_int(a["row"], f"{label}[{i + 1}] row")
            if got_h != exp_h or got_a != exp_a:
                raise ValidationError(
                    f"{label}: non-contiguous rows {got_h}/{got_a} != expected {exp_h}/{exp_a}")
        if h.get("venue") != "home" or a.get("venue") != "away":
            raise ValidationError(f"{label} rows {i}/{i + 1}: not home then away")
        if "match_id" not in h or "match_id" not in a:
            raise ValidationError(f"{label} rows {i}/{i + 1}: missing match_id")
        mid = _parse_int(h["match_id"], f"{label} row {i} match_id")
        amid = _parse_int(a["match_id"], f"{label} row {i + 1} match_id")
        if amid != mid:
            raise ValidationError(f"{label} rows {i}/{i + 1}: match_id mismatch")
        if h.get("kickoff_utc") != a.get("kickoff_utc"):
            raise ValidationError(f"match {mid}: kickoff mismatch in pair")
        if h.get("league") != a.get("league") or h.get("league") is None:
            raise ValidationError(f"match {mid}: league mismatch in pair")
        if "season" in h or "season" in a:
            if not h.get("season") or h.get("season") != a.get("season"):
                raise ValidationError(f"match {mid}: season mismatch in pair")
        if "team_id" in h or "team_id" in a:
            home_id = _parse_int(h.get("team_id"), f"match {mid} home team_id")
            away_id = _parse_int(a.get("team_id"), f"match {mid} away team_id")
            h_opp = _parse_int(h.get("opponent_id"), f"match {mid} home opponent_id")
            a_opp = _parse_int(a.get("opponent_id"), f"match {mid} away opponent_id")
        elif "team" in h or "team" in a:
            home_id = _parse_int(h.get("team"), f"match {mid} home team")
            away_id = _parse_int(a.get("team"), f"match {mid} away team")
            h_opp = _parse_int(h.get("opp"), f"match {mid} home opp")
            a_opp = _parse_int(a.get("opp"), f"match {mid} away opp")
        else:
            raise ValidationError(f"match {mid}: missing team id columns")
        if home_id == away_id or h_opp != away_id or a_opp != home_id:
            raise ValidationError(f"match {mid}: reversed or inconsistent venue pairing")
        pairs.append({
            "match_id": mid, "home_row": start_row + i if start_row is not None else i,
            "away_row": start_row + i + 1 if start_row is not None else i + 1,
            "league": h.get("league"), "home_id": home_id, "away_id": away_id,
        })
    return pairs


def assert_aligned_rows(pred_rows, team_rows, start_row=0, year=None, season=None,
                        target_columns=("target",), target_tol=1e-9, label="predictions"):
    """Assert prediction rows align by row index, year, season, match/team ids and target."""
    if len(pred_rows) == 0 or len(pred_rows) != len(team_rows):
        raise ValidationError(
            f"{label}: expected aligned non-empty rows, got {len(pred_rows)} vs {len(team_rows)}")
    assert_row_contiguity(pred_rows, start_row=start_row, end_row=start_row + len(pred_rows) - 1,
                          label=label)
    for i, (pred, team) in enumerate(zip(pred_rows, team_rows)):
        expected_row = start_row + i
        if "year" in pred:
            got_year = _parse_int(pred["year"], f"{label} row {expected_row} year")
            if year is not None and got_year != year:
                raise ValidationError(f"{label}: row {expected_row} year {got_year} != {year}")
        elif year is not None:
            raise ValidationError(f"{label}: row {expected_row} missing year")
        if "row" in team:
            got_team_row = _parse_int(team["row"], f"team row {expected_row} row")
            if got_team_row != expected_row:
                raise ValidationError(f"team row {got_team_row} != expected {expected_row}")
        if season is not None:
            if team.get("season") != season:
                raise ValidationError(
                    f"team-matches row {expected_row}: season {team.get('season')!r} != {season!r}")
        for key in ("match_id", "team_id", "opponent_id", "venue"):
            if key in team and key in pred:
                if str(pred[key]) != str(team[key]):
                    raise ValidationError(
                        f"row {expected_row}: {key} {pred[key]!r} != team-matches {team[key]!r}")
        if target_columns:
            if "npxg_for" not in team:
                raise ValidationError(f"team-matches row {expected_row}: missing npxg_for")
            target = _parse_float(team["npxg_for"], f"team-matches row {expected_row} npxg_for")
            for col in target_columns:
                if col not in pred:
                    raise ValidationError(f"{label} row {expected_row}: missing column {col}")
                value = _parse_float(pred[col], f"{label} row {expected_row} {col}")
                if abs(value - target) > target_tol:
                    raise ValidationError(
                        f"row {expected_row}: {col} {value!r} differs from npxg_for {target!r}")
    return list(range(start_row, start_row + len(pred_rows)))


def _normalize_utc_date(value, label="date"):
    if isinstance(value, str) and value.endswith("Z"):
        return assert_utc_z_date(value, label)
    if isinstance(value, str) and len(value) == 10:
        try:
            return utc_date(value + "T00:00:00Z")
        except ValueError as exc:
            raise ValidationError(f"{label}: invalid date {value!r}") from exc
    raise ValidationError(f"{label}: expected YYYY-MM-DD or UTC Z timestamp, got {value!r}")


def assert_strictly_before(history_dates, fixture_date, label="history"):
    """Assert every history date is strictly before fixture_date (no same-day use)."""
    fixture_day = _normalize_utc_date(fixture_date, "fixture_date")
    for i, raw in enumerate(history_dates):
        history_day = _normalize_utc_date(raw, f"{label}[{i}]")
        if not history_day < fixture_day:
            raise ValidationError(
                f"{label}[{i}]: history date {history_day} is not strictly before {fixture_day}")
    return fixture_day


def assert_no_same_day_leakage(fixtures, additions=None, tolerance=_ADD_TOL,
                               label="additions"):
    """Verify per-match additions use only strictly earlier UTC-day history.

    Recomputes additions with same-day batching and, if additions is supplied,
    compares every match against it. Returns the expected additions mapping.
    """
    ordered = sorted(fixtures, key=lambda f: (f["kickoff_utc"], f["match_id"]))
    for i, f in enumerate(ordered):
        for key in ("match_id", "date", "league", "home_add_count", "away_add_count"):
            if key not in f:
                raise ValidationError(f"{label} fixture {i}: missing {key}")
        if "kickoff_utc" in f:
            day = assert_utc_z_date(f["kickoff_utc"], f"{label} match {f['match_id']} kickoff")
            if day != f["date"]:
                raise ValidationError(
                    f"{label} match {f['match_id']}: date {f['date']!r} != kickoff UTC date {day}")
    expected = compute_additions(ordered)
    if additions is not None:
        missing = [mid for mid in expected if mid not in additions]
        if missing:
            raise ValidationError(f"{label}: missing match ids {missing[:5]}")
        for mid, (exp_h, exp_a) in expected.items():
            got_h, got_a = additions[mid]
            if abs(float(got_h) - exp_h) > tolerance or abs(float(got_a) - exp_a) > tolerance:
                raise ValidationError(
                    f"{label} match {mid}: leaked same-day history? "
                    f"expected ({exp_h}, {exp_a}), got ({got_h}, {got_a})")
    return expected
