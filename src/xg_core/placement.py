"""Canonical frozen shot-placement ratio and rate helpers (standard library only).

Frozen parameters from xg-finishing/results/settings.json: k1=25, carry=1.0, with
an expanding league prior exposure of 100 numerator/denominator units. Features
store team reliable-xGOT numerator/denominator (att[2], att[3]) and the league
prior rate (league_p); the placement ratio applies the empirical-Bayes shrinkage
formula from xg-finishing/fit.py, and the rate multiplies the base A+C forecast
with a positive floor.
"""

PLACEMENT_K1 = 25
PLACEMENT_CARRY = 1.0
LEAGUE_PRIOR = 100.0
PLACEMENT_FLOOR = 1e-6


def league_prior_rate(numerator, denominator, prior=LEAGUE_PRIOR):
    """Expanding league rate with prior exposure: (num + prior) / (den + prior)."""
    return (numerator + prior) / (denominator + prior)


def ratio(numerator, denominator, k, league_rate):
    """Shrink a team rate toward the league prior: (num + k * rate) / (den + k)."""
    return (numerator + k * league_rate) / (denominator + k)


def placement_ratio(xgot_sum, npxg_sum, league_p, k1=PLACEMENT_K1):
    """Frozen shot-placement ratio from team sums and the league prior rate."""
    return ratio(xgot_sum, npxg_sum, k1, league_p)


def placement_ratio_from_feature(feature, k1=PLACEMENT_K1):
    """Placement ratio for an xg-finishing feature dict (att[2:4], league_p)."""
    return placement_ratio(feature["att"][2], feature["att"][3], feature["league_p"], k1)


def predict_placement(base, feature, k1=PLACEMENT_K1, floor=PLACEMENT_FLOOR):
    """Expected goals rate for the frozen placement family."""
    return max(base * placement_ratio_from_feature(feature, k1), floor)
