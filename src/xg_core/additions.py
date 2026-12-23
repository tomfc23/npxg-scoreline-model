"""UTC-day historical league/venue penalty + own-goal additions."""
from collections import defaultdict
from datetime import datetime, timezone


def utc_date(kickoff):
    """Return the UTC calendar date, rejecting non-UTC Z or malformed timestamps."""
    if not isinstance(kickoff, str) or not kickoff.endswith("Z"):
        raise ValueError(f"kickoff is not UTC Z: {kickoff!r}")
    try:
        dt = datetime.fromisoformat(kickoff[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError(f"malformed kickoff: {kickoff!r}") from exc
    if dt.tzinfo != timezone.utc:
        raise ValueError(f"kickoff is not UTC: {kickoff!r}")
    return dt.strftime("%Y-%m-%d")


def goal_counts(shots, home_id, away_id):
    """Count regular, penalty and own goals; own goals credit the beneficiary."""
    regular = {home_id: 0, away_id: 0}
    penalties = {home_id: 0, away_id: 0}
    own = {home_id: 0, away_id: 0}
    for s in shots:
        if s.get("eventType") != "Goal":
            continue
        try:
            team = int(s["teamId"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"goal event has invalid teamId: {s.get('teamId')!r}") from exc
        if team not in regular:
            raise ValueError(f"goal teamId {team} is not in the fixture")
        if s.get("isOwnGoal"):
            own[home_id if team == away_id else away_id] += 1
        elif s.get("situation") == "Penalty":
            penalties[team] += 1
        else:
            regular[team] += 1
    return regular, penalties, own


def compute_additions(fixtures):
    """Per-match venue additions with same UTC-day batching and league isolation.

    Each fixture on a UTC date uses history from strictly earlier dates; only after
    all fixtures on that date are scored are their goal counts applied.
    """
    ordered = sorted(fixtures, key=lambda f: (f["kickoff_utc"], f["match_id"]))
    history = defaultdict(lambda: {"home": [0, 0], "away": [0, 0]})
    adds = {}
    i = 0
    while i < len(ordered):
        date = ordered[i]["date"]
        j = i
        while j < len(ordered) and ordered[j]["date"] == date:
            j += 1
        day = ordered[i:j]
        for f in day:
            mid = f["match_id"]
            if mid in adds:
                raise ValueError(f"duplicate match in additions history: {mid}")
            state = history[f["league"]]
            adds[mid] = tuple(
                0.0 if state[v][1] == 0 else state[v][0] / state[v][1]
                for v in ("home", "away"))
        for f in day:
            state = history[f["league"]]
            state["home"][0] += f["home_add_count"]
            state["home"][1] += 1
            state["away"][0] += f["away_add_count"]
            state["away"][1] += 1
        i = j
    return adds
