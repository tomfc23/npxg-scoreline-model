"""Pre-match feature provider hooks for the xg-model inference engine.

Feature providers append model-specific pre-match predictors without changing the
frozen benchmark stages. A provider is an explicit, versioned contract:

    class FeatureProvider(ABC):
        name: str                 # unique registry key
        version: str              # provider schema/data version
        output_columns: tuple     # ordered new predictor columns
        compute(records, context) -> list[dict] | dict[str, list]

Column safety: column names must be valid identifiers, non-reserved, and unique
across providers and existing base columns. Outputs must be aligned row-for-row
with `records`, contain every declared column and only numeric finite values.

Causality contract: every feature row for a fixture on UTC date D must depend
only on pre-match fields of that fixture and history from strictly earlier UTC
dates. Same-day results/outcomes must never enter a feature. The registry offers
`assert_provider_causal(provider, records, context)`, which mutates outcome-like
fields (`target`, `goals`, `npxg_for`, `home_goals`, `outcome`, ...) on the
current and later UTC days and requires earlier/current-day outputs to stay
unchanged. Providers using explicit history dates in `context` must pass dates
strictly before every fixture date (validated via `validation.assert_strictly_before`).

Default providers: none. The frozen benchmark therefore runs unchanged.

Upcoming feature examples (documented hooks, not implemented here):
- Squad value:
    class SquadValueProvider(FeatureProvider):
        name = "squad_value"; version = "0.1.0"
        output_columns = ("squad_value_self_delta", "squad_value_opp_delta")
        def compute(self, records, context):
            # Look up pre-match squad values from context["squad_values"] keyed by
            # (UTC date strictly earlier than fixture, team); return aligned rows.
- All-competition congestion:
    class CongestionProvider(FeatureProvider):
        name = "all_competition_congestion"; version = "0.1.0"
        output_columns = ("self_matches_14d_all_comps", "opp_matches_14d_all_comps")
        def compute(self, records, context):
            # Count strictly earlier UTC-day matches in all competitions; never
            # include matches on the fixture's own UTC date.
"""
from __future__ import annotations

import copy
import math
import re
from abc import ABC, abstractmethod
from typing import Any, Iterable, Mapping, Sequence

from .additions import utc_date
from .validation import ValidationError, assert_strictly_before

COLUMN_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED_COLUMNS = frozenset({
    "year", "target", "valid", "row", "match_id", "kickoff_utc", "kickoff", "date",
    "league", "season", "venue", "team_id", "team", "opponent_id", "opponent",
    "npxg", "npxg_for", "npxg_against", "goals", "xgot", "base", "shot_count_mismatch",
    "open", "set", "other", "fast", "home_goals", "away_goals", "actual_outcome",
})
RESULT_FIELDS = (
    "target", "goals", "npxg", "npxg_for", "npxg_against", "home_goals", "away_goals",
    "outcome", "actual_outcome", "home_score", "away_score", "score",
)


class FeatureError(ValueError):
    """Invalid feature provider, column contract, output or configuration."""


class LeakageError(FeatureError):
    """A feature provider violated the strict UTC-day causality contract."""


class FeatureProvider(ABC):
    """Base contract for an opt-in pre-match feature provider."""

    name: str = ""
    version: str = "1"
    output_columns: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()

    def is_available(self, context: Mapping[str, Any] | None = None) -> bool:
        """Optional availability hook for providers with external data/code."""
        return True

    def validate_columns(self, base_columns: Iterable[str] = ()) -> tuple[str, ...]:
        if not isinstance(self.name, str) or not self.name.strip():
            raise FeatureError("provider name must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise FeatureError(f"provider {self.name!r}: version must be a non-empty string")
        cols = tuple(self.output_columns or ())
        if not cols:
            raise FeatureError(f"provider {self.name!r}: output_columns must be non-empty")
        if len(set(cols)) != len(cols):
            raise FeatureError(f"provider {self.name!r}: duplicate output columns")
        forbidden = set(base_columns) | RESERVED_COLUMNS
        for col in cols:
            if not isinstance(col, str) or not COLUMN_NAME_RE.match(col) or "__" in col:
                raise FeatureError(f"provider {self.name!r}: unsafe column name {col!r}")
            if col in RESERVED_COLUMNS:
                raise FeatureError(f"provider {self.name!r}: reserved column {col!r}")
            if col in base_columns:
                raise FeatureError(f"provider {self.name!r}: collides with base column {col!r}")
            if col in forbidden:
                raise FeatureError(f"provider {self.name!r}: unsafe column name {col!r}")
        return cols

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "output_columns": list(self.output_columns),
            "dependencies": list(self.dependencies),
        }

    def validate_context_history(self, records: Sequence[Mapping[str, Any]],
                                  context: Mapping[str, Any] | None) -> None:
        """Check explicit history dates in context are strictly before fixtures."""
        if not context:
            return
        history_dates = context.get("history_dates")
        if history_dates is None:
            return
        dates = [_record_utc_date(rec) for rec in records]
        if not dates:
            return
        earliest = min(dates)
        try:
            assert_strictly_before(list(history_dates), earliest, label=f"{self.name} history")
        except ValidationError as exc:
            raise LeakageError(str(exc)) from exc

    @abstractmethod
    def compute(self, records: Sequence[Mapping[str, Any]],
                context: Mapping[str, Any] | None) -> Any:
        """Return aligned feature rows or a column -> sequence mapping."""


class FeatureRegistry:
    """Registry enforcing unique provider names and safe/unique output columns."""

    def __init__(self, base_columns: Iterable[str] = (),
                 reserved_columns: Iterable[str] = RESERVED_COLUMNS):
        self.base_columns = tuple(base_columns)
        self.reserved_columns = frozenset(reserved_columns) | RESERVED_COLUMNS
        self._providers: dict[str, FeatureProvider] = {}
        self._columns: dict[str, str] = {}
        self._order: list[str] = []

    def register(self, provider: FeatureProvider) -> FeatureProvider:
        if not isinstance(provider, FeatureProvider):
            raise FeatureError("provider must implement FeatureProvider")
        name = provider.name
        if not isinstance(name, str) or not name.strip():
            raise FeatureError("provider name must be a non-empty string")
        if name in self._providers:
            raise FeatureError(f"duplicate provider name {name!r}")
        cols = provider.validate_columns(self.base_columns)
        collisions = [c for c in cols if c in self._columns]
        if collisions:
            raise FeatureError(f"provider {name!r}: duplicate output columns {collisions}")
        self._providers[name] = provider
        self._order.append(name)
        for col in cols:
            self._columns[col] = name
        return provider

    def get(self, name: str) -> FeatureProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise FeatureError(f"unknown feature provider {name!r}") from exc

    def names(self) -> list[str]:
        return list(self._order)

    def providers(self) -> list[FeatureProvider]:
        return [self._providers[name] for name in self._order]

    def output_columns(self) -> list[str]:
        return list(self._columns)

    def __len__(self) -> int:
        return len(self._providers)

    def compute(self, provider: FeatureProvider | str,
                records: Sequence[Mapping[str, Any]],
                context: Mapping[str, Any] | None = None, *,
                validate_causality: bool = False) -> list[dict[str, float]]:
        prov = self.get(provider) if isinstance(provider, str) else provider
        if not isinstance(prov, FeatureProvider):
            raise FeatureError("provider must implement FeatureProvider")
        if prov.name not in self._providers:
            self.register(prov)
        prov.validate_context_history(records, context)
        raw = prov.compute(records, context)
        output = validate_provider_output(prov, records, raw)
        if validate_causality:
            assert_provider_causal(prov, records, context)
        return output

    def compute_all(self, records: Sequence[Mapping[str, Any]],
                    context: Mapping[str, Any] | None = None, *,
                    validate_causality: bool = False) -> list[dict[str, float]]:
        outputs = {prov.name: self.compute(prov, records, context,
                                           validate_causality=validate_causality)
                   for prov in self.providers()}
        rows = [{} for _ in records]
        for name in self._order:
            for i, row in enumerate(outputs[name]):
                rows[i].update(row)
        return rows


def _as_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise FeatureError(f"{label}: expected finite numeric value, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FeatureError(f"{label}: expected finite numeric value, got {value!r}") from exc
    if not math.isfinite(number):
        raise FeatureError(f"{label}: non-finite value {value!r}")
    return number


def validate_provider_output(provider: FeatureProvider,
                             records: Sequence[Mapping[str, Any]],
                             raw: Any) -> list[dict[str, float]]:
    """Validate and normalise provider output to one dict per record."""
    cols = provider.validate_columns()
    n = len(records)
    if isinstance(raw, Mapping):
        missing = [c for c in cols if c not in raw]
        extra = [c for c in raw if c not in cols]
        if missing or extra:
            raise FeatureError(
                f"provider {provider.name!r}: output columns mismatch; missing={missing}, extra={extra}")
        lengths = {len(raw[c]) for c in cols if isinstance(raw[c], Sequence) and not isinstance(raw[c], (str, bytes))}
        if len(lengths) != 1 or next(iter(lengths), None) != n:
            raise FeatureError(f"provider {provider.name!r}: output length must equal {n} records")
        return [{c: _as_float(raw[c][i], f"{provider.name}.{c}[{i}]") for c in cols}
                for i in range(n)]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != n:
            raise FeatureError(f"provider {provider.name!r}: expected {n} rows, got {len(raw)}")
        out = []
        for i, row in enumerate(raw):
            if not isinstance(row, Mapping):
                raise FeatureError(f"provider {provider.name!r}: row {i} must be a mapping")
            missing = [c for c in cols if c not in row]
            extra = [c for c in row if c not in cols]
            if missing or extra:
                raise FeatureError(
                    f"provider {provider.name!r}: row {i} columns mismatch; missing={missing}, extra={extra}")
            out.append({c: _as_float(row[c], f"{provider.name}.{c}[{i}]") for c in cols})
        return out
    raise FeatureError(f"provider {provider.name!r}: unsupported output type {type(raw).__name__}")


def _record_utc_date(record: Mapping[str, Any]) -> str:
    if not isinstance(record, Mapping):
        raise LeakageError("record must be a mapping")
    if isinstance(record.get("date"), str) and len(record["date"]) == 10:
        try:
            return utc_date(record["date"] + "T00:00:00Z")
        except ValueError as exc:
            raise LeakageError(str(exc)) from exc
    for key in ("kickoff_utc", "kickoff"):
        value = record.get(key)
        if isinstance(value, str):
            try:
                return utc_date(value)
            except ValueError as exc:
                raise LeakageError(str(exc)) from exc
    raise LeakageError("record missing date/kickoff_utc for causality validation")


def _future_date_samples(records: Sequence[Mapping[str, Any]], max_samples: int) -> list[str]:
    dates = sorted({_record_utc_date(rec) for rec in records})
    if len(dates) <= max_samples:
        return dates
    step = max(1, len(dates) // max_samples)
    picked = dates[::step][:max_samples - 1] + [dates[-1]]
    return sorted(set(picked))


def assert_provider_causal(provider: FeatureProvider,
                           records: Sequence[Mapping[str, Any]],
                           context: Mapping[str, Any] | None = None,
                           *, max_date_samples: int = 5,
                           result_fields: Iterable[str] = RESULT_FIELDS) -> list[dict[str, float]]:
    """Empirically reject same-day/future outcome leakage for a provider.

    Mutates outcome-like fields on records dated on or after sampled UTC dates
    and requires outputs for rows on earlier/equal dates to remain identical.
    Returns the validated baseline output.
    """
    provider.validate_context_history(records, context)
    baseline = validate_provider_output(provider, records, provider.compute(records, context))
    dates = [_record_utc_date(rec) for rec in records]
    if not dates:
        return baseline
    fields = tuple(result_fields)
    for cutoff in _future_date_samples(records, max_date_samples):
        mutated = copy.deepcopy(list(records))
        for rec, day in zip(mutated, dates):
            if day >= cutoff:
                for key in fields:
                    if key in rec:
                        value = rec[key]
                        if isinstance(value, bool):
                            rec[key] = not value
                        elif isinstance(value, (int, float)):
                            rec[key] = float(value) + 7.25
                        elif isinstance(value, str):
                            rec[key] = "LEAK_PROBE"
                        else:
                            rec[key] = 99.0
        probed = validate_provider_output(provider, mutated, provider.compute(mutated, context))
        for i, (day, before, after) in enumerate(zip(dates, baseline, probed)):
            if day <= cutoff and before != after:
                raise LeakageError(
                    f"provider {provider.name!r} leaked same-day/future result data "
                    f"for row {i} on {day} (cutoff {cutoff})")
    return baseline


def build_feature_registry(config: Mapping[str, Any] | None = None,
                           *, extra_providers: Mapping[str, FeatureProvider] | None = None,
                           base_columns: Iterable[str] = ()) -> FeatureRegistry:
    """Build a registry from configured/extra feature providers."""
    registry = FeatureRegistry(base_columns=base_columns)
    features_cfg = (config or {}).get("features", {}) if isinstance(config, Mapping) else {}
    if not isinstance(features_cfg, Mapping):
        raise FeatureError("[features] config must be a table")
    specs = features_cfg.get("providers", [])
    if not isinstance(specs, list) or not all(isinstance(s, str) for s in specs):
        raise FeatureError("features.providers must be a list of provider names")
    extra = dict(extra_providers or {})
    seen = set()
    for name in specs:
        if name in seen:
            raise FeatureError(f"duplicate feature provider name {name!r} in config")
        seen.add(name)
        provider = extra.get(name)
        if provider is None:
            raise FeatureError(f"unknown feature provider {name!r}; pass it via extra_providers")
        registry.register(provider)
    return registry
