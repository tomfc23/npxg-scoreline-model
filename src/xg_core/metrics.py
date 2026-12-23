"""Regression, probabilistic, calibration and paired-bootstrap metrics.

Probabilistic outcomes use the fixed order H, D, A (home win, draw, away win).
"""
import math
from datetime import date, datetime, timezone

import numpy as np

from .additions import utc_date

ORDER = ("H", "D", "A")


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def _validate_bootstrap_args(draws, chunk):
    if not isinstance(draws, int) or isinstance(draws, bool) or draws <= 0:
        raise ValueError(f"draws must be a positive integer: {draws!r}")
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk <= 0:
        raise ValueError(f"chunk must be a positive integer: {chunk!r}")


def _cluster_inverse(clusters, n_rows):
    arr = np.asarray(clusters)
    if arr.ndim != 1 or len(arr) != n_rows or n_rows == 0:
        raise ValueError("cluster labels must be a non-empty 1D array aligned with rows")
    _, inverse = np.unique(arr, return_inverse=True)
    return inverse


def paired_bootstrap(diff, draws=5000, seed=42, chunk=250, clusters=None):
    """Percentile interval for the mean of per-match differences.

    Without clusters, resamples individual matches (preserving the original RNG
    stream and results). With clusters, resamples whole clusters as blocks,
    keeping all rows of a selected cluster together.
    """
    diff = np.asarray(diff, dtype=np.float64)
    if diff.ndim != 1 or len(diff) == 0:
        raise ValueError("bootstrap differences must be a non-empty 1D array")
    if any(not math.isfinite(x) for x in diff):
        raise ValueError("bootstrap differences contain non-finite values")
    _validate_bootstrap_args(draws, chunk)
    rng = np.random.default_rng(seed)
    means = []
    remaining = draws
    if clusters is None:
        n = len(diff)
        while remaining:
            k = min(chunk, remaining)
            picks = rng.integers(0, n, size=(k, n))
            means.extend(diff[picks].mean(axis=1).tolist())
            remaining -= k
    else:
        inverse = _cluster_inverse(clusters, len(diff))
        n_clusters = int(inverse.max()) + 1
        sums = np.bincount(inverse, weights=diff)
        counts = np.bincount(inverse).astype(np.float64)
        while remaining:
            k = min(chunk, remaining)
            picks = rng.integers(0, n_clusters, size=(k, n_clusters))
            means.extend((sums[picks].sum(axis=1) / counts[picks].sum(axis=1)).tolist())
            remaining -= k
    return {
        "draws": draws, "seed": seed,
        "observed": float(diff.mean()),
        "mean": sum(means) / len(means),
        "lo": percentile(means, 0.025), "hi": percentile(means, 0.975),
        "fraction_negative": sum(1 for x in means if x < 0) / len(means),
    }


def bootstrap_rmse_difference(pred_a, pred_b, target, draws=5000,
                              seed=42, chunk=250, clusters=None):
    """Paired whole-match bootstrap of RMSE(pred_a) - RMSE(pred_b).

    Arrays may be (matches, 2) or flat even-length vectors whose consecutive
    home/away rows are kept together. Optional cluster labels are per match
    (or per row for paired flat inputs, requiring equal labels within each pair).
    """
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred_a.shape != pred_b.shape or pred_a.shape != target.shape:
        raise ValueError("misaligned bootstrap inputs")
    for name, arr in (("pred_a", pred_a), ("pred_b", pred_b), ("target", target)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    _validate_bootstrap_args(draws, chunk)
    flat_input = pred_a.ndim == 1
    if flat_input:
        if len(pred_a) == 0 or len(pred_a) % 2:
            raise ValueError("flat inputs must have a non-empty even number of rows")
        pred_a = pred_a.reshape(-1, 2)
        pred_b = pred_b.reshape(-1, 2)
        target = target.reshape(-1, 2)
    elif pred_a.ndim != 2 or pred_a.shape[1] != 2 or len(pred_a) == 0:
        raise ValueError("inputs must be (matches, 2) or flat paired rows")
    sq_a = (pred_a - target) ** 2
    sq_b = (pred_b - target) ** 2
    n = len(pred_a)
    rng = np.random.default_rng(seed)
    diffs = []
    remaining = draws
    if clusters is None:
        while remaining:
            k = min(chunk, remaining)
            picks = rng.integers(0, n, size=(k, n))
            rmse_a = np.sqrt(sq_a[picks].mean(axis=(1, 2)))
            rmse_b = np.sqrt(sq_b[picks].mean(axis=(1, 2)))
            diffs.extend((rmse_a - rmse_b).tolist())
            remaining -= k
    else:
        c = np.asarray(clusters)
        if flat_input and c.ndim == 1 and len(c) == 2 * n:
            if np.any(c[::2] != c[1::2]):
                raise ValueError("paired rows must share a cluster label within each match")
            c = c[::2]
        inverse = _cluster_inverse(c, n)
        n_clusters = int(inverse.max()) + 1
        sums_a = np.bincount(inverse, weights=sq_a.sum(axis=1))
        sums_b = np.bincount(inverse, weights=sq_b.sum(axis=1))
        rows = np.bincount(inverse).astype(np.float64) * 2.0
        while remaining:
            k = min(chunk, remaining)
            picks = rng.integers(0, n_clusters, size=(k, n_clusters))
            denom = rows[picks].sum(axis=1)
            rmse_a = np.sqrt(sums_a[picks].sum(axis=1) / denom)
            rmse_b = np.sqrt(sums_b[picks].sum(axis=1) / denom)
            diffs.extend((rmse_a - rmse_b).tolist())
            remaining -= k
    observed = math.sqrt(float(sq_a.mean())) - math.sqrt(float(sq_b.mean()))
    return {
        "draws": draws, "seed": seed,
        "observed": observed,
        "mean": sum(diffs) / len(diffs),
        "lo": percentile(diffs, 0.025), "hi": percentile(diffs, 0.975),
        "fraction_negative": sum(1 for x in diffs if x < 0) / len(diffs),
    }


def _as_utc_date(value):
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(value):
            raise ValueError(f"datetime is not UTC: {value!r}")
        return value.astimezone(timezone.utc).date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        if value.endswith("Z"):
            return date.fromisoformat(utc_date(value))
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid UTC date value: {value!r}") from exc
        if len(value) != 10:
            raise ValueError(f"date must be YYYY-MM-DD or UTC Z timestamp: {value!r}")
        return parsed
    raise ValueError(f"invalid UTC date value: {value!r}")


def week_cluster_keys(values):
    """Map UTC dates or UTC Z kickoffs to ISO week keys like '2024-W23'."""
    keys = []
    for value in values:
        iso = _as_utc_date(value).isocalendar()
        keys.append(f"{iso.year}-W{iso.week:02d}")
    return keys


def matchday_cluster_keys(values):
    """Map UTC dates or UTC Z kickoffs to UTC calendar-day keys like '2024-06-05'."""
    return [_as_utc_date(value).isoformat() for value in values]


def _prob_inputs(probs, actual, sum_tol=None):
    probs = np.asarray(probs, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] < 2 or len(probs) == 0:
        raise ValueError("probabilities must be a non-empty (matches, K) array")
    if actual.ndim != 1 or len(actual) != len(probs):
        raise ValueError("misaligned probabilities or outcomes")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("invalid probabilities")
    if np.any(actual < 0) or np.any(actual >= probs.shape[1]):
        raise ValueError("invalid outcome index")
    if sum_tol is not None:
        if np.any(np.abs(probs.sum(axis=1) - 1.0) > sum_tol):
            raise ValueError("probability rows must sum to 1")
    return probs, actual


def regression_metrics(targets, forecasts):
    if len(targets) == 0 or len(targets) != len(forecasts):
        raise ValueError("need equal non-empty targets and forecasts")
    errors = [float(f) - float(t) for t, f in zip(targets, forecasts)]
    if any(not math.isfinite(e) for e in errors):
        raise ValueError("non-finite regression error")
    n = len(errors)
    return {
        "n": n,
        "rmse": math.sqrt(math.fsum(e * e for e in errors) / n),
        "mae": math.fsum(abs(e) for e in errors) / n,
        "bias": math.fsum(errors) / n,
    }


def evaluate_probs(probs, actual):
    probs = np.asarray(probs, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != 3 or len(actual) != len(probs) or len(actual) == 0:
        raise ValueError("misaligned probabilities or outcomes")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("invalid probabilities")
    if np.any(actual < 0) or np.any(actual > 2):
        raise ValueError("invalid outcome index")
    p_actual = probs[np.arange(len(actual)), actual]
    if np.any(p_actual <= 0):
        raise ValueError("zero probability for an observed outcome")
    onehot = np.eye(3)[actual]
    top = probs.argmax(axis=1)
    draw = (actual == 1).astype(np.float64)
    return {
        "matches": int(len(actual)),
        "accuracy": float((top == actual).mean()),
        "correct": int((top == actual).sum()),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
        "log_loss": float(-np.log(p_actual).mean()),
        "predicted_frequency": {k: float(probs[:, i].mean()) for i, k in enumerate(ORDER)},
        "draw_brier": float(np.mean((probs[:, 1] - draw) ** 2)),
        "draw_top_picks": int((top == 1).sum()),
    }


def ranked_probability_score(probs, actual):
    """Mean normalized ranked probability score for ordered outcomes (H/D/A by default).

    For K ordered outcomes: 1/(K-1) * sum_{k=1}^{K-1} (F_k - O_k)^2, averaged over rows.
    """
    probs, actual = _prob_inputs(probs, actual, sum_tol=1e-6)
    n_outcomes = probs.shape[1]
    cumulative_p = np.cumsum(probs, axis=1)[:, :-1]
    onehot = np.eye(n_outcomes)[actual]
    cumulative_o = np.cumsum(onehot, axis=1)[:, :-1]
    scores = ((cumulative_p - cumulative_o) ** 2).sum(axis=1) / (n_outcomes - 1)
    return float(scores.mean())


rps = ranked_probability_score


def expected_calibration_error(probs, actual, bins=10):
    """Top-label equal-width bin ECE: sum_b (n_b/n) * |accuracy_b - confidence_b|."""
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError(f"bins must be a positive integer: {bins!r}")
    probs, actual = _prob_inputs(probs, actual, sum_tol=1e-6)
    n = len(actual)
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = (predicted == actual).astype(np.float64)
    bin_index = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    ece_value = 0.0
    for b in range(bins):
        mask = bin_index == b
        count = int(mask.sum())
        if count:
            ece_value += (count / n) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece_value)


ece = expected_calibration_error
