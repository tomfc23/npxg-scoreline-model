"""Frozen benchmark artifact registry for xg-model.

The v1 benchmark bundle lives under `artifacts/<release>/` and is self-contained:
schemas, frozen hyperparameters, snapshot tables and reference results are all
resolved relative to the bundle directory. Loading validates every manifest
artifact (size + SHA-256 + row count) and required schema/parameter/metrics
presence; it never reads research folders and performs no I/O at import time.

Public API:
    load_benchmark(name="v1_placement_dc", root=None) -> Benchmark
    Benchmark.table(artifact_id) -> list[dict]   (lazy CSV load, cached)
    Benchmark.read_json(artifact_id) -> dict     (lazy JSON load, cached)
    Benchmark.path(artifact_id) -> Path
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class BenchmarkError(Exception):
    """Base error for benchmark registry failures."""


class BenchmarkNotFoundError(BenchmarkError, FileNotFoundError):
    """Unknown release name or missing benchmark bundle."""


class BenchmarkIntegrityError(BenchmarkError, ValueError):
    """Manifest, artifact checksum/size/row count, or required schema check failed."""


DEFAULT_BENCHMARK = "v1_placement_dc"
REQUIRED_SCHEMAS = ("model_a", "model_c", "placement", "team_matches")
REQUIRED_ARTIFACT_IDS = (
    "hyperparameters",
    "schema_model_a",
    "schema_model_c",
    "schema_placement",
    "schema_team_matches",
    "predictions_2025",
    "benchmark_forecasts_2025",
    "placement_2025",
    "placement_2024_inputs",
    "reference_2024",
    "match_summaries",
)


def default_artifacts_root() -> Path:
    """Repository-local artifacts directory (no import-time reads)."""
    return Path(__file__).resolve().parents[2] / "artifacts"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_table(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return path.open(newline="", encoding="utf-8")


def _csv_rows(path: Path) -> int:
    with _open_table(path) as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return sum(1 for _ in reader)


def _resolve_artifact(bundle_dir: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise BenchmarkIntegrityError(f"invalid artifact path: {relative!r}")
    rel = Path(relative)
    if rel.is_absolute():
        raise BenchmarkIntegrityError(f"artifact path must be bundle-relative: {relative!r}")
    resolved = (bundle_dir / rel).resolve()
    try:
        resolved.relative_to(bundle_dir.resolve())
    except ValueError as exc:
        raise BenchmarkIntegrityError(f"artifact path escapes bundle: {relative!r}") from exc
    return resolved


@dataclass
class Benchmark:
    """Validated, lazily-loaded frozen benchmark bundle."""

    name: str
    root: Path
    bundle_dir: Path
    manifest: dict[str, Any]
    hyperparameters: dict[str, Any]
    schemas: dict[str, Any]
    artifacts: dict[str, Path]
    entries: dict[str, dict[str, Any]]
    _table_cache: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    _json_cache: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.manifest.get("version", ""))

    @property
    def paths(self) -> dict[str, Path]:
        """Resolved artifact paths keyed by manifest artifact id."""
        return dict(self.artifacts)

    @property
    def expected_metrics(self) -> dict[str, Any]:
        return self.manifest["expected_metrics"]

    @property
    def market_frontier(self) -> dict[str, Any]:
        return self.manifest["market_frontier"]

    def path(self, artifact_id: str) -> Path:
        try:
            return self.artifacts[artifact_id]
        except KeyError as exc:
            raise BenchmarkError(f"unknown artifact id {artifact_id!r}") from exc

    def entry(self, artifact_id: str) -> dict[str, Any]:
        try:
            return self.entries[artifact_id]
        except KeyError as exc:
            raise BenchmarkError(f"unknown artifact id {artifact_id!r}") from exc

    def table(self, artifact_id: str) -> list[dict[str, str]]:
        """Load, validate row count, and cache a frozen CSV table."""
        if artifact_id in self._table_cache:
            return self._table_cache[artifact_id]
        path = self.path(artifact_id)
        try:
            with _open_table(path) as fh:
                rows = list(csv.DictReader(fh))
        except OSError as exc:
            raise BenchmarkIntegrityError(f"cannot read artifact {artifact_id!r}: {exc}") from exc
        expected = self.entry(artifact_id).get("rows")
        if expected is not None and len(rows) != int(expected):
            raise BenchmarkIntegrityError(
                f"artifact {artifact_id!r}: expected {expected} rows, got {len(rows)}")
        self._table_cache[artifact_id] = rows
        return rows

    def load_table(self, artifact_id: str) -> list[dict[str, str]]:
        """Alias for table()."""
        return self.table(artifact_id)

    def headers(self, artifact_id: str) -> list[str]:
        path = self.path(artifact_id)
        with _open_table(path) as fh:
            return next(csv.reader(fh))

    def read_json(self, artifact_id: str) -> Any:
        if artifact_id in self._json_cache:
            return self._json_cache[artifact_id]
        path = self.path(artifact_id)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BenchmarkIntegrityError(f"cannot read artifact {artifact_id!r}: {exc}") from exc
        self._json_cache[artifact_id] = doc
        return doc


def _validate_bundle(bundle_dir: Path, manifest: dict[str, Any]) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    if not isinstance(manifest, dict):
        raise BenchmarkIntegrityError("manifest must be a JSON object")
    for key in ("release", "name", "version", "expected_metrics", "market_frontier", "expected_data"):
        if key not in manifest:
            raise BenchmarkIntegrityError(f"manifest missing required key {key!r}")
    arts = manifest.get("artifacts")
    if not isinstance(arts, list) or not arts:
        raise BenchmarkIntegrityError("manifest must list artifacts")
    paths: dict[str, Path] = {}
    entries: dict[str, dict[str, Any]] = {}
    for entry in arts:
        if not isinstance(entry, dict):
            raise BenchmarkIntegrityError("artifact entry must be an object")
        aid = entry.get("id")
        rel = entry.get("path")
        if not isinstance(aid, str) or not aid:
            raise BenchmarkIntegrityError(f"artifact entry missing id: {entry!r}")
        if aid in paths:
            raise BenchmarkIntegrityError(f"duplicate artifact id {aid!r}")
        path = _resolve_artifact(bundle_dir, rel)
        if not path.is_file():
            raise BenchmarkIntegrityError(f"missing artifact {aid!r}: {rel!r}")
        size = path.stat().st_size
        if "bytes" in entry and size != int(entry["bytes"]):
            raise BenchmarkIntegrityError(
                f"artifact {aid!r} size mismatch: expected {entry['bytes']}, got {size}")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise BenchmarkIntegrityError(f"artifact {aid!r} missing valid sha256")
        actual_hash = _sha256(path)
        if actual_hash != expected_hash:
            raise BenchmarkIntegrityError(
                f"artifact {aid!r} sha256 mismatch: expected {expected_hash}, got {actual_hash}")
        if "rows" in entry and (path.suffix.lower() == ".csv" or path.name.endswith(".csv.gz")):
            actual_rows = _csv_rows(path)
            if actual_rows != int(entry["rows"]):
                raise BenchmarkIntegrityError(
                    f"artifact {aid!r} row count mismatch: expected {entry['rows']}, got {actual_rows}")
        paths[aid] = path
        entries[aid] = entry
    missing = [aid for aid in REQUIRED_ARTIFACT_IDS if aid not in paths]
    if missing:
        raise BenchmarkIntegrityError(f"manifest missing artifacts: {missing}")
    return paths, entries


def load_benchmark(name: str = DEFAULT_BENCHMARK, root: str | Path | None = None) -> Benchmark:
    """Load and validate a frozen benchmark bundle.

    `root` overrides the artifacts directory (default: repo `artifacts/`). A path
    may also point directly at a bundle directory containing manifest.json.
    """
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise BenchmarkNotFoundError(f"invalid benchmark name: {name!r}")
    artifacts_root = Path(root).expanduser() if root is not None else default_artifacts_root()
    candidate = artifacts_root / name
    if candidate.is_dir():
        bundle_dir = candidate.resolve()
    elif (artifacts_root / "manifest.json").is_file() and artifacts_root.name == name:
        bundle_dir = artifacts_root.resolve()
    else:
        if root is None:
            available = sorted(p.name for p in artifacts_root.iterdir()
                               if p.is_dir() and (p / "manifest.json").is_file()) if artifacts_root.is_dir() else []
            raise BenchmarkNotFoundError(
                f"unknown benchmark {name!r} under {artifacts_root}; available: {available}")
        raise BenchmarkNotFoundError(f"benchmark bundle {name!r} not found under {artifacts_root}")
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise BenchmarkIntegrityError(f"missing manifest.json in {bundle_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkIntegrityError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise BenchmarkIntegrityError("manifest must be a JSON object")
    release = manifest.get("release") or manifest.get("name")
    if release != name:
        raise BenchmarkIntegrityError(
            f"manifest release {release!r} does not match requested benchmark {name!r}")

    paths, entries = _validate_bundle(bundle_dir, manifest)
    hyper = json.loads(paths["hyperparameters"].read_text(encoding="utf-8"))
    if not isinstance(hyper, dict):
        raise BenchmarkIntegrityError("hyperparameters artifact must be a JSON object")
    for key in ("model_a", "model_c", "ensemble_ac", "placement", "score_model", "bootstrap",
                "expected_frozen_data"):
        if key not in hyper:
            raise BenchmarkIntegrityError(f"hyperparameters missing required key {key!r}")
    schemas = {
        "model_a": json.loads(paths["schema_model_a"].read_text(encoding="utf-8")),
        "model_c": json.loads(paths["schema_model_c"].read_text(encoding="utf-8")),
        "placement": json.loads(paths["schema_placement"].read_text(encoding="utf-8")),
        "team_matches": json.loads(paths["schema_team_matches"].read_text(encoding="utf-8")),
    }
    for schema_name in REQUIRED_SCHEMAS:
        schema = schemas[schema_name]
        if not isinstance(schema, dict):
            raise BenchmarkIntegrityError(f"schema {schema_name!r} must be a JSON object")
        if schema_name == "placement":
            for part in ("finishing_data", "predictions_2024", "placement_2025"):
                col_list = (schema.get(part) or {}).get("columns")
                if not isinstance(col_list, list) or not col_list or not all(isinstance(c, str) for c in col_list):
                    raise BenchmarkIntegrityError(f"schema placement.{part} missing ordered columns list")
        else:
            columns = schema.get("columns")
            if not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns):
                raise BenchmarkIntegrityError(f"schema {schema_name!r} missing ordered columns list")
    if len(schemas["model_a"]["columns"]) != 122:
        raise BenchmarkIntegrityError("schema model_a must contain 122 ordered columns")
    if len(schemas["model_c"]["columns"]) != 95:
        raise BenchmarkIntegrityError("schema model_c must contain 95 ordered columns")
    if len((schemas["placement"]["finishing_data"]).get("columns", [])) != 11:
        raise BenchmarkIntegrityError("schema placement.finishing_data must contain 11 columns")
    if len((schemas["placement"]["placement_2025"]).get("columns", [])) != 12:
        raise BenchmarkIntegrityError("schema placement.placement_2025 must contain 12 columns")
    expected = manifest.get("expected_metrics")
    if not isinstance(expected, dict) or not {"2024/2025", "2025/2026"}.issubset(expected):
        raise BenchmarkIntegrityError("manifest expected_metrics must contain 2024/2025 and 2025/2026")
    if not isinstance(manifest.get("market_frontier"), dict):
        raise BenchmarkIntegrityError("manifest market_frontier must be an object")
    return Benchmark(
        name=name,
        root=artifacts_root,
        bundle_dir=bundle_dir,
        manifest=manifest,
        hyperparameters=hyper,
        schemas=schemas,
        artifacts=paths,
        entries=entries,
    )
