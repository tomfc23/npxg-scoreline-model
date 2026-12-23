"""Matchday inference for the frozen v1_placement_dc benchmark.

Strict UTC-day causality: completed history rows are advanced only for dates
strictly before a fixture's UTC date. Model features, placement ratios, venue
additions and scoreline probabilities are computed causally from local data.
"""
from __future__ import annotations

import bz2
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .additions import utc_date
from .poisson import dc_exact, dc_joint
from .registry import Benchmark, load_benchmark

SKIP_MATCH = 4356379
LEAGUES = (
    ("league_premier_league", "Premier League"),
    ("league_laliga", "La Liga"),
    ("league_bundesliga", "Bundesliga"),
    ("league_serie_a", "Serie A"),
    ("league_ligue_1", "Ligue 1"),
)
LEAGUE_ALIASES = {
    "epl": "Premier League", "premier-league": "Premier League", "premier_league": "Premier League",
    "premier league": "Premier League", "pl": "Premier League",
    "laliga": "La Liga", "la-liga": "La Liga", "la_liga": "La Liga", "la liga": "La Liga",
    "bundesliga": "Bundesliga",
    "seriea": "Serie A", "serie-a": "Serie A", "serie_a": "Serie A", "serie a": "Serie A",
    "ligue1": "Ligue 1", "ligue-1": "Ligue 1", "ligue_1": "Ligue 1", "ligue 1": "Ligue 1",
}
DEFAULT_STALE_AFTER_DAYS = 7
_MODULE_CACHE: dict[tuple[str, str], Any] = {}
_SUMMARY_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


class InferenceError(RuntimeError):
    """Fatal inference input, artifact or causality error."""


def normalize_league_name(value: Any) -> str:
    """Normalize user league aliases to canonical league names."""
    if value is None:
        raise InferenceError("missing league")
    key = str(value).strip().lower()
    if key in LEAGUE_ALIASES:
        return LEAGUE_ALIASES[key]
    for name in set(LEAGUE_ALIASES.values()):
        if name.lower() == key:
            return name
    raise InferenceError(
        f"unknown league {value!r}; use one of the five supported leagues or aliases")


def _load_repo_module(relative: str, name: str):
    root = Path(__file__).resolve().parents[2]
    key = (str(root / relative), name)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    path = root / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise InferenceError(f"cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[key] = module
    return module


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _records(obj: Any) -> list[dict[str, Any]]:
    if obj is None:
        return []
    if hasattr(obj, "to_dict") and not isinstance(obj, (list, tuple, dict)):
        try:
            rows = obj.to_dict("records")
        except Exception:
            rows = []
        return [{k: _clean(v) for k, v in dict(row).items()} for row in rows]
    if isinstance(obj, Mapping):
        return [{k: _clean(v) for k, v in dict(obj).items()}]
    return [{k: _clean(v) for k, v in dict(row).items()} for row in obj]


def _num(value: Any, default: float | None = None) -> float | None:
    value = _clean(value)
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _int_str(value: Any) -> str:
    value = _clean(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def normalize_fixture(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize fixture aliases to the canonical upcoming-fixture schema."""
    r = dict(row)
    home = r.get("home") if isinstance(r.get("home"), Mapping) else None
    away = r.get("away") if isinstance(r.get("away"), Mapping) else None
    kickoff = r.get("kickoff_utc") or r.get("kickoff") or r.get("date")
    if kickoff is None and isinstance(r.get("fixture"), Mapping):
        fx = r["fixture"]
        kickoff = fx.get("kickoffUtc") or fx.get("date")
        r.setdefault("league", fx.get("league"))
        r.setdefault("season", fx.get("season"))
        home = home or fx.get("home")
        away = away or fx.get("away")
    league = r.get("league")
    if isinstance(league, Mapping):
        league = league.get("name") or league.get("slug")
    home_id = r.get("home_team_id", r.get("home_id", r.get("homeId")))
    away_id = r.get("away_team_id", r.get("away_id", r.get("awayId")))
    home_name = r.get("home_team", r.get("home_name", r.get("home")))
    away_name = r.get("away_team", r.get("away_name", r.get("away")))
    if home_id is None and home:
        home_id = home.get("id")
    if away_id is None and away:
        away_id = away.get("id")
    if isinstance(home_name, Mapping):
        home_name = home_name.get("name")
    if isinstance(away_name, Mapping):
        away_name = away_name.get("name")
    if home_name is None and home:
        home_name = home.get("name")
    if away_name is None and away:
        away_name = away.get("name")
    match_id = r.get("match_id", r.get("id"))
    if isinstance(match_id, float) and match_id.is_integer():
        match_id = int(match_id)
    if not kickoff or not isinstance(kickoff, str) or not kickoff.endswith("Z"):
        raise InferenceError(f"fixture missing UTC Z kickoff: {kickoff!r}")
    if match_id is None or home_id is None or away_id is None or not league:
        raise InferenceError(f"fixture missing match_id/teams/league: {r!r}")
    league = normalize_league_name(league)
    season = r.get("season")
    if not season:
        # Football season changes around July; derive only when absent.
        dt = date.fromisoformat(utc_date(kickoff))
        start = dt.year if dt.month >= 7 else dt.year - 1
        season = f"{start}/{start + 1}"
    out = {
        "match_id": _int_str(match_id),
        "kickoff_utc": kickoff,
        "date": utc_date(kickoff),
        "league": str(league),
        "season": str(season),
        "home_team_id": _int_str(home_id),
        "home_team": str(home_name if home_name is not None else home_id),
        "away_team_id": _int_str(away_id),
        "away_team": str(away_name if away_name is not None else away_id),
    }
    for key, value in r.items():
        if key not in out:
            out[key] = value
    return out


def _load_summaries(path: Path) -> dict[str, dict[str, Any]]:
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    try:
        with bz2.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    _SUMMARY_CACHE[key] = data
    return data


def _side_stats(raw_stats: Mapping[str, Any] | None, fallback_npxg: float) -> tuple[float, float, float]:
    if raw_stats is None:
        return float(fallback_npxg), 0.0, 0.1
    count = raw_stats.get("shot_count") or 0
    shot_xg = raw_stats.get("shot_xg")
    quality = float(shot_xg) / float(count) if count and count > 0 and shot_xg is not None else 0.1
    return float(raw_stats["npxg"]), float(raw_stats.get("shots") or 0.0), quality


class _CausalState:
    def __init__(self, benchmark: Benchmark, summaries: Mapping[str, Any]):
        self.benchmark = benchmark
        self.summaries = summaries
        self.features_mod = _load_repo_module("xg-model-a/features.py", "xg_infer_model_a")
        self.engineer_mod = _load_repo_module("xg-model-a/engineer.py", "xg_infer_engineer")
        self.mc_mod = _load_repo_module("xg-model-c/features.py", "xg_infer_model_c")
        self.hyp = benchmark.hyperparameters
        self.ma_cfg = self.hyp["model_a"]
        self.selected_rating = self.ma_cfg["selected_rating"]
        self.rating_cfg = next(cfg for cfg in self.engineer_mod.CONFIGS
                               if f"cand_ga{cfg[0]}_gd{cfg[1]}_c{cfg[2]}" == self.selected_rating)
        self.placement_k1 = int(self.hyp["placement"]["k1"])
        self.placement_carry = float(self.hyp["placement"]["carry"])
        self.placement_prior = float(self.hyp["placement"].get("prior", 100.0))
        # Model A base features
        self.sums: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0])
        self.attack: dict[str, float] = defaultdict(float)
        self.defence: dict[str, float] = defaultdict(float)
        self.last_played: dict[str, date] = {}
        self.history: dict[str, list[tuple[float, ...]]] = defaultdict(list)
        # Model A engineered features
        self.ew_state: dict[tuple[str, str, str], tuple[float, float]] = {}
        self.npxg_fast: dict[str, dict[str, tuple[float, float]]] = defaultdict(self._npxg_default)
        self.npxg_slow: dict[str, dict[str, tuple[float, float]]] = defaultdict(self._npxg_default)
        self.cand_att: dict[str, float] = defaultdict(float)
        self.cand_deff: dict[str, float] = defaultdict(float)
        self.engineer_season: str | None = None
        # Model C state
        self.c_for_sum: dict[tuple[str, str], float] = defaultdict(float)
        self.c_for_n: dict[tuple[str, str], int] = defaultdict(int)
        self.c_against_sum: dict[tuple[str, str], float] = defaultdict(float)
        self.c_against_n: dict[tuple[str, str], int] = defaultdict(int)
        # Placement state
        self.p_att: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        self.p_def: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        self.p_lg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.p_lp: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.p_ls: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.p_year: int | None = None
        # Additions state per league: [home_add, home_n, away_add, away_n]
        self.add_state: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        # Diagnostics: track dates whose causal update needed a fallback.
        self.team_match_counts: dict[str, int] = defaultdict(int)
        self.fallback_dates: set[str] = set()
        self.latest_history_date: str | None = None
        self.processed_match_ids: set[str] = set()

    @staticmethod
    def _npxg_default() -> dict[str, tuple[float, float]]:
        return {"for": (1.3, 4.0), "against": (1.3, 4.0)}

    @staticmethod
    def _update_ew(value: float, weight: float, obs: float, alpha: float) -> tuple[float, float]:
        new_weight = 1.0 + (1.0 - alpha) * weight
        return (((1.0 - alpha) * weight * value + obs) / new_weight, new_weight)

    def _prepare_engineer_season(self, season: str) -> None:
        if self.engineer_season is not None and season != self.engineer_season:
            carry = float(self.rating_cfg[2])
            for table in (self.cand_att, self.cand_deff):
                for team in list(table):
                    table[team] *= carry
        self.engineer_season = season

    def _base_row(self, team_id: str, opp_id: str, league: str, season: str,
                  day: date, side: str, target: float | None) -> dict[str, float]:
        venue = "home" if side == "home" else "away"
        total, count = self.sums[(league, venue)]
        baseline = (total + 20.0 * 1.3) / (count + 20.0)
        rating = baseline + self.attack[team_id] + self.defence[opp_id]
        row: dict[str, float] = {
            "year": float(season[:4]) if season and season[:4].isdigit() else float(day.year),
            "target": float(target) if target is not None else 0.0,
            "baseline": baseline, "rating": rating,
            "venue_home": 1.0 if side == "home" else 0.0,
            "self_rest_days": float((day - self.last_played[team_id]).days) if team_id in self.last_played else -1.0,
            "opp_rest_days": float((day - self.last_played[opp_id]).days) if opp_id in self.last_played else -1.0,
            "self_history_count": float(len(self.history[team_id])),
            "opp_history_count": float(len(self.history[opp_id])),
        }
        for col, lname in LEAGUES:
            row[col] = 1.0 if league == lname else 0.0
        for side_label, tm in (("self", team_id), ("opp", opp_id)):
            hist = self.history[tm]
            for w in self.features_mod.WINDOWS:
                recent = hist[-w:]
                n = len(recent)
                for j, prior in enumerate(self.features_mod.ROLL_PRIORS):
                    total_obs = sum(obs[j] for obs in recent)
                    row[f"{side_label}_{self.features_mod.ROLL_STATS[j]}_{w}"] = (
                        (total_obs + 5.0 * prior) / (n + 5.0))
        return row

    def _engineer_features(self, record: Mapping[str, Any], base_row: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for side_label, tm in (("self", record["team"]), ("opp", record["opp"])):
            for name, _, prior in self.engineer_mod.EW_STATS:
                for_col = self.ew_state.get((tm, name, "for"), (prior, 4.0))[0]
                against_col = self.ew_state.get((tm, name, "against"), (prior, 4.0))[0]
                out[f"ew_{side_label}_{name}_for"] = for_col
                out[f"ew_{side_label}_{name}_against"] = against_col
            for direction in ("for", "against"):
                out[f"ew_{side_label}_npxg_trend_{direction}"] = (
                    self.npxg_fast[tm][direction][0] - self.npxg_slow[tm][direction][0])
        base = float(base_row["baseline"])
        out[self.selected_rating] = base + self.cand_att[record["team"]] + self.cand_deff[record["opp"]]
        return out

    def _model_c_predictors(self, team: str, opp: str) -> dict[str, float]:
        mc = self.mc_mod
        out: dict[str, float] = {}
        for side_label, tm in (("self", team), ("opp", opp)):
            for comp in mc.COMPONENTS:
                out[f"{side_label}_{comp}_for"] = mc._smoothed(
                    self.c_for_sum[(tm, comp)], self.c_for_n[(tm, comp)], mc.PRIORS[comp])
                out[f"{side_label}_{comp}_against"] = mc._smoothed(
                    self.c_against_sum[(tm, comp)], self.c_against_n[(tm, comp)], mc.PRIORS[comp])
        return out

    def _model_c_label(self, target: float, summary: Mapping[str, Any] | None,
                       side: str, mismatch: bool) -> dict[str, Any]:
        zero = {"valid": False, "reason": "missing_match",
                "open": 0.0, "set": 0.0, "other": 0.0, "fast": 0.0}
        if summary is None:
            return zero
        if mismatch:
            return {**zero, "reason": "shot_count_mismatch"}
        mc = self.mc_mod
        sd = summary["sides"][side]
        reason = mc.split_issue(target, sd["open_stat"], sd["set_stat"])
        if reason is not None:
            return {**zero, "reason": reason}
        parts = sd["parts"]
        if parts is None:
            return {**zero, "reason": "missing_shots"}
        if sd["npxg_shot_count"] is None or parts["count"] != sd["npxg_shot_count"]:
            return {**zero, "reason": "mismatched_shots"}
        if parts["missing_xg"]:
            return {**zero, "reason": "missing_shot_xg"}
        if parts["missing_situation"]:
            return {**zero, "reason": "missing_shot_situation"}
        if float(target) == 0 and parts["nonpenalty_xg"] > 0.01:
            return {**zero, "reason": "contradictory_zero_npxg"}
        values = mc.allocate(target, sd["open_stat"], sd["set_stat"], parts["fast_share"])
        if values[0] > 0 and (parts["open_count"] == 0 or parts["open_xg"] <= 0):
            return {**zero, "reason": "positive_open_no_shots"}
        return {"valid": True, "reason": None,
                "open": values[0], "set": values[1], "other": values[2], "fast": values[3]}

    def process_day(self, matches: Sequence[dict[str, Any]]) -> None:
        if not matches:
            return
        day_str = matches[0]["date"]
        day = date.fromisoformat(day_str)
        season = matches[0]["season"]
        self._prepare_engineer_season(season)
        year = int(season[:4]) if season and season[:4].isdigit() else day.year
        if self.p_year is not None and year != self.p_year:
            for state in (self.p_att, self.p_def):
                for v in state.values():
                    for j in range(4):
                        v[j] *= self.placement_carry
            self.p_year = year
        elif self.p_year is None:
            self.p_year = year

        pending: list[dict[str, Any]] = []
        day_fallback = False
        for m in matches:
            summary = self.summaries.get(str(m["match_id"]))
            home_id, away_id = m["home_team_id"], m["away_team_id"]
            if summary is not None and (summary["home_id"] != home_id or summary["away_id"] != away_id):
                summary = None
            if summary is None:
                day_fallback = True
            npxg_home, npxg_away = m["home_npxg"], m["away_npxg"]
            home_stats = None if summary is None else summary["sides"]["home"]["raw_stats"]
            away_stats = None if summary is None else summary["sides"]["away"]["raw_stats"]
            if home_stats is None or away_stats is None:
                day_fallback = True
            stats_pair = {
                "home": _side_stats(home_stats, npxg_home),
                "away": _side_stats(away_stats, npxg_away),
            }
            rows: dict[str, dict[str, float]] = {}
            eng: dict[str, dict[str, float]] = {}
            labels: dict[str, dict[str, Any]] = {}
            for side, tm, opp, target in (
                ("home", home_id, away_id, npxg_home), ("away", away_id, home_id, npxg_away)
            ):
                base_row = self._base_row(tm, opp, m["league"], season, day, side, target)
                rows[side] = base_row
                if summary is None:
                    own_ew = {name: None for name, _, _ in self.engineer_mod.EW_STATS}
                else:
                    own_ew = summary["sides"][side]["own_ew"]
                record = {
                    "kickoff": m["kickoff_utc"], "season": season, "match_id": m["match_id"],
                    "team": tm, "opp": opp, "npxg_for": float(target), "stats": own_ew,
                }
                eng[side] = self._engineer_features(record, base_row)
                mismatch = bool(int(float(m.get("shot_count_mismatch") or 0)))
                labels[side] = self._model_c_label(float(target), summary, side, mismatch)
                if summary is not None and not summary["team_stats_present"]:
                    day_fallback = True
            pending.append({"match": m, "summary": summary, "rows": rows, "eng": eng,
                            "labels": labels, "stats": stats_pair,
                            "home_id": home_id, "away_id": away_id})

        # ---- End-of-UTC-day updates (only after every same-day feature row was computed).
        attack_delta: dict[str, float] = defaultdict(float)
        defence_delta: dict[str, float] = defaultdict(float)
        for p in pending:
            m = p["match"]
            home, away = p["home_id"], p["away_id"]
            hrow, arow = p["rows"]["home"], p["rows"]["away"]
            htarget, atarget = p["stats"]["home"][0], p["stats"]["away"][0]
            for side, team, opp in (("home", home, away), ("away", away, home)):
                row = p["rows"][side]
                pub = p["summary"]
                raw = None if pub is None else pub["sides"][side]["raw_stats"]
                vals = _side_stats(raw, float(row["target"]))
                if raw is None:
                    vals = (float(row["target"]), 0.0, 0.1)
                other = p["stats"]["away" if side == "home" else "home"]
                self.history[team].append((
                    vals[0], other[0], vals[1], other[1], vals[2], other[2]))
            self.sums[(m["league"], "home")][0] += htarget
            self.sums[(m["league"], "home")][1] += 1
            self.sums[(m["league"], "away")][0] += atarget
            self.sums[(m["league"], "away")][1] += 1
            for team, opp, side, target in (
                (home, away, "home", htarget), (away, home, "away", atarget)
            ):
                base = p["rows"][side]["baseline"]
                error = (target - base) - (self.attack[team] + self.defence[opp])
                attack_delta[team] += 0.03 * error
                defence_delta[opp] += 0.03 * error
            self.last_played[home] = day
            self.last_played[away] = day
        for team, delta in attack_delta.items():
            self.attack[team] += delta
        for team, delta in defence_delta.items():
            self.defence[team] += delta

        # Engineer EWMA / candidate-rating updates.
        for p in pending:
            m = p["match"]
            for side, const_side in (("home", "home"), ("away", "away")):
                team = p["home_id"] if side == "home" else p["away_id"]
                opp = p["away_id"] if side == "home" else p["home_id"]
                own_rec = {"stats": ({} if p["summary"] is None else p["summary"]["sides"][side]["own_ew"]),
                           "npxg_for": float(p["rows"][side]["target"])}
                other_side = "away" if side == "home" else "home"
                other_rec = {"stats": ({} if p["summary"] is None else p["summary"]["sides"][other_side]["own_ew"]),
                             "npxg_for": float(p["rows"][other_side]["target"])}
                for name, _, prior in self.engineer_mod.EW_STATS:
                    for direction, src in (("for", own_rec), ("against", other_rec)):
                        obs = src["stats"].get(name)
                        if obs is not None:
                            key = (team, name, direction)
                            cur = self.ew_state.get(key, (prior, 4.0))
                            self.ew_state[key] = self._update_ew(cur[0], cur[1], float(obs), 0.1)
                for direction, src in (("for", own_rec), ("against", other_rec)):
                    obs = src["npxg_for"]
                    fast = self.npxg_fast[team][direction]
                    slow = self.npxg_slow[team][direction]
                    self.npxg_fast[team][direction] = self._update_ew(fast[0], fast[1], obs, 0.3)
                    self.npxg_slow[team][direction] = self._update_ew(slow[0], slow[1], obs, 0.05)
        ca_delta: dict[str, float] = defaultdict(float)
        cd_delta: dict[str, float] = defaultdict(float)
        ga, gd, _ = self.rating_cfg
        for p in pending:
            home, away = p["home_id"], p["away_id"]
            h = p["rows"]["home"]
            a = p["rows"]["away"]
            h_err_base = h["target"] - h["baseline"]
            a_err_base = a["target"] - a["baseline"]
            h_err = h_err_base - self.cand_att[home] - self.cand_deff[away]
            a_err = a_err_base - self.cand_att[away] - self.cand_deff[home]
            ca_delta[home] += ga * h_err
            cd_delta[away] += gd * h_err
            ca_delta[away] += ga * a_err
            cd_delta[home] += gd * a_err
        for team, delta in ca_delta.items():
            self.cand_att[team] += delta
        for team, delta in cd_delta.items():
            self.cand_deff[team] += delta

        # Model C component history updates.
        for p in pending:
            for side, team, opp in (("home", p["home_id"], p["away_id"]),
                                    ("away", p["away_id"], p["home_id"])):
                label = p["labels"][side]
                if not label["valid"]:
                    continue
                for comp in self.mc_mod.COMPONENTS:
                    value = float(label[comp])
                    self.c_for_sum[(team, comp)] += value
                    self.c_for_n[(team, comp)] += 1
                    self.c_against_sum[(opp, comp)] += value
                    self.c_against_n[(opp, comp)] += 1

        # Placement state updates per team-side record.
        p_records = []
        for p in pending:
            m = p["match"]
            if m["match_id"] == str(SKIP_MATCH):
                continue
            summary = p["summary"]
            if summary is None:
                continue
            for side, team, opp in (("home", p["home_id"], p["away_id"]),
                                    ("away", p["away_id"], p["home_id"])):
                sd = summary["sides"][side]
                goals = sd["regular_goals"]
                if goals is None:
                    continue
                mismatch = bool(int(float(m.get("shot_count_mismatch") or 0)))
                xgot = None if mismatch else sd.get("xgot")
                p_records.append((m["match_id"], 0 if side == "home" else 1, m["league"],
                                  str(team), str(opp), float(p["rows"][side]["target"]),
                                  int(goals), xgot))
        for _, _, league, team, opp, npxg, goals, xgot in sorted(p_records):
            a, d = self.p_att[team], self.p_def[opp]
            a[0] += goals
            a[1] += npxg
            d[0] += goals
            d[1] += npxg
            self.p_lg[league][0] += goals
            self.p_lg[league][1] += npxg
            if xgot is not None:
                a[2] += xgot
                a[3] += npxg
                d[2] += goals
                d[3] += xgot
                self.p_lp[league][0] += xgot
                self.p_lp[league][1] += npxg
                self.p_ls[league][0] += goals
                self.p_ls[league][1] += xgot

        # Additions state updates (same UTC-day batching and league isolation).
        for p in pending:
            m = p["match"]
            if m["match_id"] == str(SKIP_MATCH):
                continue
            summary = p["summary"]
            if summary is None:
                continue
            h_add = summary["sides"]["home"]["add_count"]
            a_add = summary["sides"]["away"]["add_count"]
            if h_add is None or a_add is None:
                continue
            state = self.add_state[m["league"]]
            state[0] += h_add
            state[1] += 1
            state[2] += a_add
            state[3] += 1

        if day_fallback:
            self.fallback_dates.add(day_str)
        for p in pending:
            m = p["match"]
            for side in ("home", "away"):
                tm = p["home_id"] if side == "home" else p["away_id"]
                self.team_match_counts[tm] += 1
            self.processed_match_ids.add(m["match_id"])
        self.latest_history_date = day_str

    def additions_for(self, league: str) -> tuple[float, float]:
        state = self.add_state[league]
        return (0.0 if state[1] == 0 else state[0] / state[1],
                0.0 if state[3] == 0 else state[2] / state[3])

    def placement_for(self, team: str, league: str, base: float) -> float:
        lp = self.p_lp[league]
        league_p = ((lp[0] + self.placement_prior) /
                    (lp[1] + self.placement_prior))
        att = self.p_att[team]
        ratio = (att[2] + self.placement_k1 * league_p) / (att[3] + self.placement_k1)
        return max(base * ratio, 1e-6)


class _HistoryFeeder:
    def __init__(self, history_df: Any):
        rows = _records(history_df)
        by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        order: list[str] = []
        for idx, row in enumerate(rows):
            row = dict(row)
            row["_idx"] = idx
            mid = row.get("match_id", row.get("id"))
            if mid is None:
                raise InferenceError("history row missing match_id")
            mid = _int_str(mid)
            if mid not in by_mid:
                order.append(mid)
            by_mid[mid].append(row)
        matches = []
        for mid in order:
            rs = by_mid[mid]
            if len(rs) == 1:
                r = rs[0]
                kickoff = r.get("kickoff_utc") or r.get("kickoff") or r.get("date")
                league = r.get("league")
                season = r.get("season")
                home_id = r.get("home_team_id", r.get("home_id"))
                away_id = r.get("away_team_id", r.get("away_id"))
                if None in (kickoff, league, season, home_id, away_id):
                    raise InferenceError(f"history match {mid} needs home and away rows")
                home_row = {
                    "kickoff_utc": kickoff, "league": league, "season": season,
                    "team_id": home_id, "team": r.get("home_team", home_id),
                    "opponent_id": away_id,
                    "npxg_for": r.get("home_xg", r.get("npxg_for")),
                    "shot_count_mismatch": r.get("shot_count_mismatch", 0),
                }
                away_row = {
                    "kickoff_utc": kickoff, "league": league, "season": season,
                    "team_id": away_id, "team": r.get("away_team", away_id),
                    "opponent_id": home_id,
                    "npxg_for": r.get("away_xg", r.get("npxg_against")),
                    "shot_count_mismatch": r.get("shot_count_mismatch", 0),
                }
                rs = [home_row, away_row]
            else:
                home_row = next((r for r in rs if str(r.get("venue", "")).lower() == "home"), None)
                away_row = next((r for r in rs if str(r.get("venue", "")).lower() == "away"), None)
                if home_row is None and away_row is None and len(rs) == 2:
                    home_row, away_row = rs[0], rs[1]
                if home_row is None or away_row is None:
                    raise InferenceError(f"history match {mid}: expected home and away rows")
            kickoff = home_row.get("kickoff_utc") or home_row.get("kickoff") or home_row.get("date")
            league = home_row.get("league") or away_row.get("league")
            season = home_row.get("season") or away_row.get("season")
            if not kickoff or not league or not season:
                raise InferenceError(f"history match {mid}: missing kickoff/league/season")
            if not str(kickoff).endswith("Z"):
                raise InferenceError(f"history match {mid}: kickoff not UTC Z")
            npxg_home = _num(home_row.get("npxg_for"), _num(home_row.get("npxg"), 0.0))
            npxg_away = _num(away_row.get("npxg_for"), _num(away_row.get("npxg"), 0.0))
            if npxg_home is None or npxg_away is None:
                raise InferenceError(f"history match {mid}: missing npxg")
            matches.append({
                "match_id": mid,
                "kickoff_utc": str(kickoff),
                "date": utc_date(str(kickoff)),
                "league": str(league),
                "season": str(season),
                "home_team_id": _int_str(home_row.get("team_id")),
                "away_team_id": _int_str(away_row.get("team_id")),
                "home_team": str(home_row.get("team", home_row.get("team_id"))),
                "away_team": str(away_row.get("team", away_row.get("team_id"))),
                "home_npxg": float(npxg_home),
                "away_npxg": float(npxg_away),
                "shot_count_mismatch": home_row.get("shot_count_mismatch", 0),
                "_order": min(int(r.get("_idx", 0)) for r in rs),
            })
        matches.sort(key=lambda m: (m["kickoff_utc"], m["match_id"], m["_order"]))
        days: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in matches:
            days[m["date"]].append(m)
        self.days = [(d, sorted(days[d], key=lambda x: (x["kickoff_utc"], x["match_id"])))
                     for d in sorted(days)]
        self.index = 0

    def advance_before(self, state: _CausalState, target_date: str) -> None:
        while self.index < len(self.days) and self.days[self.index][0] < target_date:
            day, matches = self.days[self.index]
            state.process_day(matches)
            self.index += 1


class _Boosters:
    def __init__(self, benchmark: Benchmark):
        self.benchmark = benchmark
        self._loaded = False
        self._xgb = None
        self._cat = None
        self._mc = {}

    def _artifact_path(self, artifact_id: str, fallback_name: str) -> Path:
        if artifact_id in self.benchmark.artifacts:
            return self.benchmark.path(artifact_id)
        p = self.benchmark.bundle_dir / "boosters" / fallback_name
        if p.is_file():
            return p
        raise InferenceError(f"missing frozen booster artifact {artifact_id} ({fallback_name})")

    def _validate_names(self, label: str, names: Any, expected: Sequence[str]) -> None:
        if names is None:
            return
        names = list(names)
        if len(names) != len(expected):
            raise InferenceError(
                f"{label}: booster has {len(names)} features, expected {len(expected)}")
        if names == [str(i) for i in range(len(expected))]:
            return  # positional feature names from numpy training matrices
        aliases = {
            str(self.benchmark.hyperparameters["model_a"]["selected_rating"]): "selected_rating",
        }
        mapped = [aliases.get(str(name), str(name)) for name in names]
        if mapped != list(expected):
            raise InferenceError(f"{label}: booster feature names/order differ from frozen schema")

    def load(self) -> None:
        if self._loaded:
            return
        import xgboost
        from catboost import CatBoostRegressor
        ma_schema = self.benchmark.schemas["model_a"]
        mc_schema = self.benchmark.schemas["model_c"]
        expected_a = (list(ma_schema["original_feature_columns"])
                      + list(ma_schema["ew_feature_columns"]) + ["selected_rating"])
        expected_c = list(mc_schema["predictor_columns"])
        xgb_path = self._artifact_path("booster_model_a_xgboost", "model_a_xgboost.json")
        cat_path = self._artifact_path("booster_model_a_catboost", "model_a_catboost.cbm")
        self._xgb = xgboost.Booster(model_file=str(xgb_path))
        if int(self._xgb.num_features()) != len(expected_a):
            raise InferenceError(
                f"model_a xgboost: booster has {self._xgb.num_features()} features, expected {len(expected_a)}")
        self._validate_names("model_a xgboost", self._xgb.feature_names, expected_a)
        self._cat = CatBoostRegressor()
        self._cat.load_model(str(cat_path))
        self._validate_names("model_a catboost", self._cat.feature_names_, expected_a)
        self._mc = {}
        for comp in ("open", "set", "other", "fast"):
            model = CatBoostRegressor()
            model.load_model(str(self._artifact_path(
                f"booster_model_c_{comp}", f"model_c_{comp}.cbm")))
            self._validate_names(f"model_c {comp}", model.feature_names_, expected_c)
            self._mc[comp] = model
        self._loaded = True

    def predict_a(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.load()
        import xgboost
        xgb_raw = np.asarray(self._xgb.predict(xgboost.DMatrix(np.asarray(X, dtype=np.float64))),
                             dtype=np.float64)
        cat_raw = np.asarray(self._cat.predict(np.asarray(X, dtype=np.float64)), dtype=np.float64)
        return xgb_raw, cat_raw

    def predict_c(self, X: np.ndarray) -> dict[str, np.ndarray]:
        self.load()
        arr = np.asarray(X, dtype=np.float64)
        return {comp: np.asarray(model.predict(arr), dtype=np.float64)
                for comp, model in self._mc.items()}


def _boosters(benchmark: Benchmark) -> _Boosters:
    cached = getattr(benchmark, "_inference_boosters", None)
    if cached is None:
        cached = _Boosters(benchmark)
        try:
            setattr(benchmark, "_inference_boosters", cached)
        except Exception:
            pass
    return cached


def _model_matrices(benchmark: Benchmark, base_row: Mapping[str, float],
                    eng: Mapping[str, float], c_preds: Mapping[str, float],
                    shape: str) -> tuple[list[str], np.ndarray]:
    ma_schema = benchmark.schemas["model_a"]
    mc_schema = benchmark.schemas["model_c"]
    if shape == "a":
        names = list(ma_schema["original_feature_columns"]) + list(ma_schema["ew_feature_columns"]) + ["selected_rating"]
        values = []
        for name in names:
            if name == "selected_rating":
                values.append(float(eng[benchmark.hyperparameters["model_a"]["selected_rating"]]))
            elif name in eng:
                values.append(float(eng[name]))
            else:
                values.append(float(base_row[name]))
        vals = np.asarray([values], dtype=np.float64)
        caps = benchmark.hyperparameters["model_a"].get("caps", {}).get("columns", {})
        for j, name in enumerate(names):
            if name in caps:
                vals[0, j] = min(vals[0, j], float(caps[name]))
        return names, vals
    names = list(mc_schema["predictor_columns"])
    values = []
    for name in names:
        if name in c_preds:
            values.append(float(c_preds[name]))
        elif name in eng and name != benchmark.hyperparameters["model_a"]["selected_rating"]:
            values.append(float(eng[name]))
        elif name in base_row:
            values.append(float(base_row[name]))
        else:
            raise InferenceError(f"missing model C feature {name!r}")
    vals = np.asarray([values], dtype=np.float64)
    mc_caps = benchmark.hyperparameters["model_c"].get("caps", {})
    hcap = float(mc_caps.get("history_count", 38))
    rcap = float(mc_caps.get("rest_days", 30))
    for j, name in enumerate(names):
        if name.endswith("_history_count"):
            vals[0, j] = min(vals[0, j], hcap)
        elif name.endswith("_rest_days"):
            vals[0, j] = min(vals[0, j], rcap)
    return names, vals


def _snapshot_map(benchmark: Benchmark) -> dict[tuple[str, str, str], tuple[float, float]]:
    out: dict[tuple[str, str, str], tuple[float, float]] = {}
    if "predictions_2025" not in benchmark.artifacts:
        return out
    for row in benchmark.table("predictions_2025"):
        key = (str(row.get("match_id")), str(row.get("team_id")), str(row.get("venue")))
        try:
            out[key] = (float(row["a_tuned"]), float(row["c_three"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _scoreline_outputs(home_rate: float, away_rate: float, rho: float,
                       home_xg_base: float, away_xg_base: float) -> dict[str, Any]:
    p_home, p_draw, p_away = dc_exact(home_rate, away_rate, rho)
    joint = dc_joint(home_rate, away_rate, rho)
    total = float(joint.sum())
    if total <= 0 or not math.isfinite(total):
        raise InferenceError(f"invalid DC joint mass {total}")
    joint = joint / total
    hg = np.arange(joint.shape[0])[:, None]
    ag = np.arange(joint.shape[1])[None, :]
    p_over = float(joint[(hg + ag) >= 3].sum())
    p_under = float(joint[(hg + ag) <= 2].sum())
    p_btts = float(joint[(hg >= 1) & (ag >= 1)].sum())
    flat_order = np.argsort(joint, axis=None, kind="stable")[::-1]
    top = []
    for flat_idx in flat_order[:3]:
        i, j = divmod(int(flat_idx), joint.shape[1])
        top.append({
            "score": f"{i}-{j}", "home_goals": int(i), "away_goals": int(j),
            "probability": float(joint[i, j]),
        })
    return {
        "p_home": float(p_home), "p_draw": float(p_draw), "p_away": float(p_away),
        "prob_home": float(p_home), "prob_draw": float(p_draw), "prob_away": float(p_away),
        "fair_odds_home": float(1.0 / p_home) if p_home > 0 else math.inf,
        "fair_odds_draw": float(1.0 / p_draw) if p_draw > 0 else math.inf,
        "fair_odds_away": float(1.0 / p_away) if p_away > 0 else math.inf,
        "p_over_2_5": p_over, "p_under_2_5": p_under, "p_btts_yes": p_btts,
        "top_scores": top, "top_score": top[0]["score"] if top else "",
        "home_xg": float(home_rate), "away_xg": float(away_rate),
        "total_xg": float(home_rate + away_rate),
        "base_home_rate": float(home_xg_base), "base_away_rate": float(away_xg_base),
    }


def _provider_features(config: Mapping[str, Any] | None,
                       fixtures: Sequence[dict[str, Any]],
                       extra_providers: Mapping[str, Any] | None,
                       history_dates: Iterable[str]) -> list[dict[str, Any]]:
    if not config:
        return [{} for _ in fixtures]
    from .features import build_feature_registry
    features_cfg = config.get("features", {}) if isinstance(config, Mapping) else {}
    if not isinstance(features_cfg, Mapping):
        return [{} for _ in fixtures]
    if not features_cfg.get("providers"):
        return [{} for _ in fixtures]
    registry = build_feature_registry(config, extra_providers=extra_providers)
    if len(registry) == 0:
        return [{} for _ in fixtures]
    dates = sorted({m["date"] for m in fixtures})
    earliest = dates[0] if dates else None
    hist = sorted({d for d in history_dates if earliest is None or d < earliest})
    context = {"history_dates": hist}
    records = [dict(m, kickoff_utc=m["kickoff_utc"], kickoff=m["kickoff_utc"]) for m in fixtures]
    return registry.compute_all(records, context)


def predict_fixtures(fixtures: Any, history_df: Any, bundle: Benchmark | str | None = None,
                     *, config: Mapping[str, Any] | None = None,
                     summaries_path: str | Path | None = None,
                     stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
                     extra_providers: Mapping[str, Any] | None = None,
                     use_frozen_snapshot: bool = True) -> list[dict[str, Any]]:
    """Forecast fixtures causally from frozen v1_placement_dc.

    History rows dated on or after a fixture's UTC date are never used to update
    feature, placement or addition state for that fixture.

    Known 2025/26 benchmark rows use the frozen prediction snapshot by default
    (reported as prediction_source="snapshot") for exact benchmark replay; pass
    use_frozen_snapshot=False to run the bundled booster models for every row
    (prediction_source="model").
    """
    if bundle is None or isinstance(bundle, str):
        benchmark = load_benchmark(bundle or "v1_placement_dc")
    else:
        benchmark = bundle
    fixture_rows = [normalize_fixture(r) for r in _records(fixtures)]
    if not fixture_rows:
        return []
    fixture_rows.sort(key=lambda r: (r["kickoff_utc"], r["league"], r["match_id"]))
    if summaries_path is None:
        summaries_path = benchmark.bundle_dir / "match_summaries.json.bz2"
    summaries = _load_summaries(Path(summaries_path))
    state = _CausalState(benchmark, summaries)
    feeder = _HistoryFeeder(history_df)
    snap = _snapshot_map(benchmark) if use_frozen_snapshot else {}
    model_boosters = _boosters(benchmark)
    rho = float(benchmark.hyperparameters["score_model"]["rho_placement"])
    weights = benchmark.hyperparameters["ensemble_ac"]["weights"]
    wa = float(weights.get("model_a_winner", 0.5))
    wc = float(weights.get("model_c_three", 0.5))
    xgb_shrink = float(benchmark.hyperparameters["model_a"]["xgboost"]["shrink"])
    cat_shrink = float(benchmark.hyperparameters["model_a"]["catboost"]["shrink"])
    provider_outputs = _provider_features(config, fixture_rows, extra_providers,
                                          [d for d, _ in feeder.days])
    results: list[dict[str, Any]] = []
    for idx, fx in enumerate(fixture_rows):
        target_date = fx["date"]
        feeder.advance_before(state, target_date)
        state._prepare_engineer_season(fx["season"])
        day = date.fromisoformat(target_date)
        home_id, away_id = fx["home_team_id"], fx["away_team_id"]
        association = None
        if snap:
            hk = (fx["match_id"], home_id, "home")
            ak = (fx["match_id"], away_id, "away")
            if hk in snap and ak in snap:
                association = (snap[hk][0], snap[hk][1], snap[ak][0], snap[ak][1])
        if association is not None:
            prediction_source = "snapshot"
            a_home, c_home, a_away, c_away = association
        else:
            prediction_source = "model"
            rows, engs, cpreds = {}, {}, {}
            for side, tm, opp in (("home", home_id, away_id), ("away", away_id, home_id)):
                base_row = state._base_row(tm, opp, fx["league"], fx["season"], day, side, None)
                records_eng = {"team": tm, "opp": opp, "stats": {}}
                eng = state._engineer_features(records_eng, base_row)
                cp = state._model_c_predictors(tm, opp)
                rows[side], engs[side], cpreds[side] = base_row, eng, cp
            _, xa_home = _model_matrices(benchmark, rows["home"], engs["home"], cpreds["home"], "a")
            _, xa_away = _model_matrices(benchmark, rows["away"], engs["away"], cpreds["away"], "a")
            _, xc_home = _model_matrices(benchmark, rows["home"], engs["home"], cpreds["home"], "c")
            _, xc_away = _model_matrices(benchmark, rows["away"], engs["away"], cpreds["away"], "c")
            XA = np.vstack([xa_home, xa_away])
            XC = np.vstack([xc_home, xc_away])
            xgb_raw, cat_raw = model_boosters.predict_a(XA)
            # Selected rating values are the last A feature column.
            sel_values = XA[:, -1]
            xgb_comp = np.maximum(sel_values + xgb_shrink * xgb_raw, 0.0)
            cat_comp = np.maximum(sel_values + cat_shrink * cat_raw, 0.0)
            a_tuned = np.maximum((xgb_comp + cat_comp) / 2.0, 0.0)
            c_parts = model_boosters.predict_c(XC)
            comp = {k: np.maximum(v, 0.0) for k, v in c_parts.items()}
            c_three = np.maximum(comp["other"] + comp["fast"] + comp["set"], 0.0)
            a_home, c_home = float(a_tuned[0]), float(c_three[0])
            a_away, c_away = float(a_tuned[1]), float(c_three[1])
        base_home = wa * a_home + wc * c_home
        base_away = wa * a_away + wc * c_away
        add_h, add_a = state.additions_for(fx["league"])
        home_rate = state.placement_for(home_id, fx["league"], base_home) + add_h
        away_rate = state.placement_for(away_id, fx["league"], base_away) + add_a
        market = _scoreline_outputs(home_rate, away_rate, rho, base_home, base_away)
        hist_home = state.team_match_counts.get(home_id, 0)
        hist_away = state.team_match_counts.get(away_id, 0)
        low_history = hist_home < 5 or hist_away < 5
        stale_days = None
        if state.latest_history_date is not None:
            stale_days = max(0, (day - date.fromisoformat(state.latest_history_date)).days)
        stale_warning = stale_days is not None and stale_days > stale_after_days
        missing_fallback = (state.latest_history_date in state.fallback_dates)
        flags: list[str] = []
        if low_history:
            flags.append("low_history")
        if stale_warning:
            flags.append("stale_data")
        if missing_fallback:
            flags.append("missing_feature_fallback")
        result = {
            "match_id": fx["match_id"], "kickoff_utc": fx["kickoff_utc"],
            "date": target_date, "league": fx["league"], "season": fx["season"],
            "home_team_id": home_id, "home_team": fx["home_team"],
            "away_team_id": away_id, "away_team": fx["away_team"],
            "prediction_source": prediction_source,
            **market,
            "home_add": float(add_h), "away_add": float(add_a),
            "low_history_warning": bool(low_history),
            "stale_data_days": stale_days,
            "stale_data_warning": bool(stale_warning),
            "missing_feature_fallback": bool(missing_fallback),
            "history_missing_fallback_days": len(state.fallback_dates),
            "warnings": flags,
        }
        if provider_outputs and idx < len(provider_outputs) and provider_outputs[idx]:
            result["provider_features"] = provider_outputs[idx]
        results.append(result)
    return results
