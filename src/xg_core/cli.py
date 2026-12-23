"""Matchday prediction CLI for xg-model (xg-predict)."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .features import FeatureError
from .inference import InferenceError, predict_fixtures
from .refresh import (
    RefreshError,
    check_freshness,
    load_schedule_fixtures,
    needs_refresh,
    normalize_league,
    refresh_data,
)
from .registry import BenchmarkError, load_benchmark

ROOT = Path(__file__).resolve().parents[2]
CSV_FIELDS = [
    "match_id", "kickoff_utc", "date", "league", "season",
    "home_team_id", "home_team", "away_team_id", "away_team",
    "prediction_source",
    "home_xg", "away_xg", "total_xg",
    "p_home", "p_draw", "p_away",
    "fair_odds_home", "fair_odds_draw", "fair_odds_away",
    "p_over_2_5", "p_under_2_5", "p_btts_yes",
    "top_score", "top_scores",
    "low_history_warning", "stale_data_days", "stale_data_warning",
    "missing_feature_fallback", "history_missing_fallback_days",
    "warnings", "provider_features",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ValueError(f"config not found: {cfg_path}")
    with cfg_path.open("rb") as fh:
        return tomllib.load(fh)


def _parse_leagues(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out = []
    for value in values:
        for part in str(value).split(","):
            if part.strip():
                out.append(normalize_league(part.strip()))
    return out or None


def format_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Kickoff (UTC)", "League", "Matchup", "Exp Goals (H–A)", "1X2 %",
        "Fair Odds (H/D/A)", "O2.5 %", "BTTS %", "Top Score", "Warning Flags",
    ]
    body = []
    for r in rows:
        flags = list(r.get("warnings") or [])
        body.append([
            str(r["kickoff_utc"]),
            str(r["league"]),
            f"{r['home_team']} vs {r['away_team']}",
            f"{r['home_xg']:.2f} - {r['away_xg']:.2f}",
            f"{100*r['p_home']:.1f}/{100*r['p_draw']:.1f}/{100*r['p_away']:.1f}",
            f"{r['fair_odds_home']:.2f}/{r['fair_odds_draw']:.2f}/{r['fair_odds_away']:.2f}",
            f"{100*r['p_over_2_5']:.1f}",
            f"{100*r['p_btts_yes']:.1f}",
            str(r["top_score"]),
            ",".join(flags) if flags else "-",
        ])
    widths = [len(h) for h in headers]
    for line in body:
        for i, value in enumerate(line):
            widths[i] = max(widths[i], len(value))
    def fmt(vals: list[str]) -> str:
        return " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals))
    lines = [fmt(headers), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt(line) for line in body)
    return "\n".join(lines)


def _sanitize(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def _json_ready_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_sanitize(r) for r in rows]


def format_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        row = _sanitize(dict(r))
        for key in ("top_scores", "provider_features"):
            if key in row and row[key] is not None:
                row[key] = json.dumps(row[key], separators=(",", ":"), sort_keys=True)
        row["warnings"] = ";".join(r.get("warnings") or [])
        writer.writerow(row)
    return buf.getvalue()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xg-predict",
        description="Causal matchday forecasts using the frozen v1_placement_dc benchmark.")
    parser.add_argument("--date", help="single UTC date YYYY-MM-DD")
    parser.add_argument("--next-days", type=int, default=None,
                        help="UTC date window size starting today (default: 7)")
    parser.add_argument("--league", action="append", default=[],
                        help="filter: epl, laliga, bundesliga, seriea, ligue1 (repeatable/comma-separated)")
    parser.add_argument("--format", choices=("table", "json", "csv"), default="table")
    parser.add_argument("--out", help="write output to path instead of stdout")
    parser.add_argument("--benchmark", default="v1_placement_dc")
    parser.add_argument("--config", default=None, help="optional feature-provider config")
    parser.add_argument("--live-model", action="store_true",
                        help="run bundled booster models instead of frozen 2025/26 snapshot replay")
    parser.add_argument("--stale-after-days", type=int, default=7)
    parser.add_argument("--offline", action="store_true",
                        help="skip automatic FotMob refresh and use the bundled cached data")
    parser.add_argument("--refresh", action="store_true",
                        help="force a FotMob refresh before predicting")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.date and args.next_days is not None:
        parser.error("use either --date or --next-days, not both")
    try:
        leagues = _parse_leagues(args.league)
        if not args.offline and (args.refresh or needs_refresh(
                ROOT, date_value=args.date, next_days=args.next_days)):
            try:
                report = refresh_data(ROOT, date_value=args.date, next_days=args.next_days,
                                      leagues=leagues)
                if report.get("matches_added") or report.get("fixtures_added"):
                    print(f"Refreshed FotMob data: {report.get('matches_added', 0)} new matches, "
                          f"{report.get('fixtures_added', 0)} new fixtures", file=sys.stderr)
                if report.get("failures"):
                    print(f"WARNING: refresh had {len(report['failures'])} failure(s): "
                          f"{'; '.join(report['failures'][:3])}", file=sys.stderr)
            except Exception as exc:
                print(f"WARNING: automatic refresh failed ({exc}); using cached data",
                      file=sys.stderr)
        fixtures = load_schedule_fixtures(ROOT, date_value=args.date,
                                          next_days=args.next_days, leagues=leagues)
        team_matches_path = ROOT / "xg-model-a" / "team-matches.csv.gz"
        target = args.date or datetime.now(timezone.utc).date()
        freshness = check_freshness(team_matches_path, target,
                                    stale_after_days=args.stale_after_days)
        if freshness.get("warning"):
            print(f"WARNING: {freshness['warning']}", file=sys.stderr)
        history = _read_csv(team_matches_path) if team_matches_path.is_file() else []
        config = None
        if args.config:
            config = _load_config(args.config)
        elif (ROOT / "configs" / "benchmark_v1.toml").is_file():
            config = _load_config(ROOT / "configs" / "benchmark_v1.toml")
        benchmark = load_benchmark(args.benchmark)
        rows = predict_fixtures(
            fixtures, history, benchmark, config=config,
            stale_after_days=args.stale_after_days,
            use_frozen_snapshot=not args.live_model)
        if args.format == "table":
            output = format_table(rows)
        elif args.format == "json":
            output = json.dumps(_json_ready_rows(rows), indent=2) + "\n"
        else:
            output = format_csv(rows)
        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output, encoding="utf-8")
        else:
            sys.stdout.write(output)
            if not output.endswith("\n"):
                sys.stdout.write("\n")
        return 0
    except (InferenceError, RefreshError, BenchmarkError, FeatureError,
            ValueError, OSError) as exc:
        print(f"xg-predict: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
