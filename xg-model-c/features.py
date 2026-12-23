"""Model C split/allocator helpers loaded by the inference engine."""
import math

TOLERANCE = 0.010001
COMPONENTS = ('open', 'set', 'other', 'fast')
# Fixed priors: 1.3 npxG per team, 70% open play, 30% set pieces, 10% of open as fast breaks.
PRIOR_GAMES = 10.0
PRIORS = {'open': 1.3 * 0.7, 'set': 1.3 * 0.3, 'other': 1.3 * 0.7 * 0.9, 'fast': 1.3 * 0.7 * 0.1}
PRIOR_WEIGHT = PRIOR_GAMES


def _stat(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def split_issue(target, open_stat, set_stat):
    """Return the first split problem, or None when the reported split is usable."""
    open_xg, set_xg = _stat(open_stat), _stat(set_stat)
    target = _stat(target)
    if target is None or open_xg is None or set_xg is None:
        return 'missing_split'
    if open_xg < 0 or set_xg < 0:
        return 'inconsistent_split'
    if open_xg + set_xg == 0 and target > 0:
        return 'zero_split_positive_target'
    if abs(open_xg + set_xg - target) > TOLERANCE:
        return 'inconsistent_split'
    return None


def allocate(target, open_stat, set_stat, fast_share):
    """Return (open, set, other, fast) npxG, or None when the split is invalid."""
    if split_issue(target, open_stat, set_stat) is not None:
        return None
    target = float(target)
    open_stat, set_stat = float(open_stat), float(set_stat)
    total = open_stat + set_stat
    if total == 0:
        return (0.0, 0.0, 0.0, 0.0)  # target must be 0 by split_issue
    open_xg = target * open_stat / total
    set_xg = target * set_stat / total
    fast = open_xg * fast_share
    other = open_xg - fast
    return (open_xg, set_xg, other, fast)


def _smoothed(total, count, prior):
    return (total + PRIOR_WEIGHT * prior) / (count + PRIOR_WEIGHT)
