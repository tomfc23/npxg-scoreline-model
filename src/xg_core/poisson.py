"""Canonical independent-Poisson and Dixon-Coles exact score probabilities."""
import math

import numpy as np

TAIL = 1e-15
MAX_RATE = 100.0  # football scores never approach this; caps loop work for pathological rates


def poisson_pmf(lam):
    """Poisson pmf from 0 through a cutoff whose omitted upper tail is <= TAIL."""
    if not (math.isfinite(lam) and lam >= 0):
        raise ValueError(f"invalid Poisson rate: {lam!r}")
    if lam > MAX_RATE:
        raise ValueError(f"Poisson rate above supported maximum {MAX_RATE}: {lam!r}")
    pmf = [math.exp(-lam)]
    if lam > 0:
        term = pmf[0]
        k = 0
        total = term
        while 1.0 - total > TAIL:
            k += 1
            prev_term, prev_total = term, total
            term *= lam / k
            pmf.append(term)
            total += term
            # After the mode term decreases, so a total that no longer advances
            # can never recover; only stop then (or on zero term), not on ascent.
            if term == 0.0 or (term < prev_term and total == prev_total):
                break
    return np.asarray(pmf, dtype=np.float64)


def exact(home, away):
    """Return exact (home win, draw, away win) probabilities for independent Poisson scores."""
    if not (math.isfinite(home) and math.isfinite(away) and home >= 0 and away >= 0):
        raise ValueError(f"invalid rates: {home!r}, {away!r}")
    joint = np.outer(poisson_pmf(home), poisson_pmf(away))
    total = float(joint.sum())
    if 1.0 - total > 1e-12:
        raise ValueError(f"Poisson tail mass loss too large: {1.0 - total}")
    return (float(np.tril(joint, -1).sum()) / total,
            float(np.trace(joint)) / total,
            float(np.triu(joint, 1).sum()) / total)


def dc_joint(home, away, rho):
    """Dixon-Coles tau-adjusted joint score matrix (unnormalized, mass checked)."""
    if not (math.isfinite(home) and math.isfinite(away) and home >= 0 and away >= 0):
        raise ValueError(f"invalid rates: {home!r}, {away!r}")
    if not math.isfinite(rho):
        raise ValueError(f"invalid rho: {rho!r}")
    ph, pa = poisson_pmf(home), poisson_pmf(away)
    # Pad zero-rate teams so the four tau cells always exist.
    if len(ph) < 2:
        ph = np.append(ph, 0.0)
    if len(pa) < 2:
        pa = np.append(pa, 0.0)
    joint = np.outer(ph, pa)
    joint[0, 0] *= 1.0 - home * away * rho
    joint[0, 1] *= 1.0 + home * rho
    joint[1, 0] *= 1.0 + away * rho
    joint[1, 1] *= 1.0 - rho
    total = float(joint.sum())
    if abs(1.0 - total) > 1e-12:
        raise ValueError(f"DC probability mass error: {1.0 - total}")
    return joint


def dc_exact(home, away, rho):
    """Exact (home win, draw, away win) under Dixon-Coles tau adjustment."""
    if not (math.isfinite(home) and math.isfinite(away) and home >= 0 and away >= 0):
        raise ValueError(f"invalid rates: {home!r}, {away!r}")
    if not math.isfinite(rho):
        raise ValueError(f"invalid rho: {rho!r}")
    joint = dc_joint(home, away, rho)
    total = float(joint.sum())
    if np.any(joint < 0):
        raise ValueError(f"negative DC joint probability at rho={rho}")
    if not total > 0:
        raise ValueError("zero DC probability mass")
    return (float(np.tril(joint, -1).sum()) / total,
            float(np.trace(joint)) / total,
            float(np.triu(joint, 1).sum()) / total)


def outcome_indices(home_goals, away_goals):
    home_goals = np.asarray(home_goals, dtype=np.int64)
    away_goals = np.asarray(away_goals, dtype=np.int64)
    return np.where(home_goals > away_goals, 0, np.where(home_goals == away_goals, 1, 2))
