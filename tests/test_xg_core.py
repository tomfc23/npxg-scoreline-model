"""Unit tests for src/xg_core (run with PYTHONPATH=src or from repo root)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_core import additions, metrics, placement, poisson, validation  # noqa: E402


def fixture(mid, kickoff, league, home_add, away_add):
    return {
        "match_id": mid, "kickoff_utc": kickoff, "date": kickoff[:10], "league": league,
        "home_add_count": home_add, "away_add_count": away_add,
    }


class PoissonTest(unittest.TestCase):
    def test_poisson_pmf_hand_values(self):
        self.assertEqual(poisson.poisson_pmf(0.0).tolist(), [1.0])
        pmf = poisson.poisson_pmf(1.0)
        self.assertAlmostEqual(pmf[0], math.exp(-1.0), places=15)
        self.assertAlmostEqual(pmf[1], math.exp(-1.0), places=15)
        self.assertAlmostEqual(pmf[2], math.exp(-1.0) / 2.0, places=15)
        self.assertLessEqual(abs(float(pmf.sum()) - 1.0), 1e-12)

    def test_exact_hand_values(self):
        self.assertEqual(poisson.exact(0.0, 0.0), (0.0, 1.0, 0.0))
        home, draw, away = poisson.exact(1.0, 0.0)
        self.assertAlmostEqual(home, 1.0 - math.exp(-1.0), places=15)
        self.assertAlmostEqual(draw, math.exp(-1.0), places=15)
        self.assertEqual(away, 0.0)
        home, draw, away = poisson.exact(1.3, 1.1)
        self.assertAlmostEqual(home + draw + away, 1.0, delta=1e-12)
        self.assertTrue(0 < home and 0 < draw and 0 < away)

    def test_dc_rho_zero_equals_exact(self):
        for h, a in ((0.0, 0.0), (1.4, 0.9), (2.1, 1.7), (0.3, 3.0), (1.3, 1.1),
                     (0.4, 2.5), (2.0, 0.0), (5.0, 3.0)):
            for x, y in zip(poisson.dc_exact(h, a, 0.0), poisson.exact(h, a)):
                self.assertAlmostEqual(x, y, places=12)

    def test_dc_tau_adjustment_hand_values(self):
        home, away, rho = 1.4, 1.1, -0.05
        joint = poisson.dc_joint(home, away, rho)
        indep = np.outer(poisson.poisson_pmf(home), poisson.poisson_pmf(away))
        self.assertAlmostEqual(joint[0, 0] / indep[0, 0], 1.0 - home * away * rho, places=15)
        self.assertAlmostEqual(joint[0, 1] / indep[0, 1], 1.0 + home * rho, places=15)
        self.assertAlmostEqual(joint[1, 0] / indep[1, 0], 1.0 + away * rho, places=15)
        self.assertAlmostEqual(joint[1, 1] / indep[1, 1], 1.0 - rho, places=15)
        self.assertAlmostEqual(float(joint.sum()), 1.0, delta=1e-12)
        probs = poisson.dc_exact(home, away, rho)
        self.assertAlmostEqual(sum(probs), 1.0, delta=1e-12)
        # Negative rho lifts 0-0 and 1-1 mass and lowers 0-1 and 1-0 mass.
        self.assertGreater(joint[0, 0], indep[0, 0])
        self.assertGreater(joint[1, 1], indep[1, 1])
        self.assertLess(joint[0, 1], indep[0, 1])
        self.assertLess(joint[1, 0], indep[1, 0])

    def test_poisson_validation(self):
        for bad in (-0.1, float("nan"), float("inf"), 100.000001):
            with self.assertRaises(ValueError):
                poisson.poisson_pmf(bad)
        with self.assertRaises(ValueError):
            poisson.exact(-1.0, 1.0)
        with self.assertRaises(ValueError):
            poisson.exact(1.0, 101.0)
        with self.assertRaises(ValueError):
            poisson.dc_joint(1.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            poisson.dc_exact(-1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            poisson.dc_exact(1.0, 1.0, 2.0)
        self.assertLessEqual(abs(sum(poisson.exact(100.0, 99.5)) - 1.0), 1e-12)

    def test_outcome_indices(self):
        out = poisson.outcome_indices([2, 1, 0], [0, 1, 2])
        self.assertEqual(out.tolist(), [0, 1, 2])


class AdditionsTest(unittest.TestCase):
    def test_utc_date_validation(self):
        self.assertEqual(additions.utc_date("2024-01-02T23:30:00Z"), "2024-01-02")
        for bad in ("2024-01-02T23:30:00+00:00", "2024-01-02", "not-a-date", None):
            with self.assertRaises(ValueError):
                additions.utc_date(bad)

    def test_goal_counts_credits_own_goals_to_beneficiary(self):
        shots = [
            {"eventType": "Goal", "teamId": "10", "situation": "RegularPlay"},
            {"eventType": "Goal", "teamId": "10", "situation": "Penalty"},
            {"eventType": "Goal", "teamId": "10", "isOwnGoal": True},
            {"eventType": "Shot", "teamId": "20"},
            {"eventType": "Goal", "teamId": "20", "isOwnGoal": True},
        ]
        regular, penalties, own = additions.goal_counts(shots, 10, 20)
        self.assertEqual(regular, {10: 1, 20: 0})
        self.assertEqual(penalties, {10: 1, 20: 0})
        self.assertEqual(own, {10: 1, 20: 1})
        with self.assertRaises(ValueError):
            additions.goal_counts([{"eventType": "Goal", "teamId": "99"}], 10, 20)
        with self.assertRaises(ValueError):
            additions.goal_counts([{"eventType": "Goal", "teamId": None}], 10, 20)

    def test_utc_day_batch_and_league_isolation(self):
        fixtures = [
            # Day 1 Liga: home 2, away 0.
            fixture(1, "2024-01-01T12:00:00Z", "Liga", 2, 0),
            # Day 2 Liga: two same-day games with different additions; both see day 1 only.
            fixture(2, "2024-01-02T12:00:00Z", "Liga", 4, 2),
            fixture(3, "2024-01-02T18:00:00Z", "Liga", 0, 0),
            # Day 2 Other league isolated from Liga.
            fixture(4, "2024-01-02T18:00:00Z", "Other", 0, 1),
            # Day 3 Liga sees all of day 2 (2 games: home 2+4=6, away 2+0=2 over 3 total).
            fixture(5, "2024-01-03T12:00:00Z", "Liga", 0, 0),
        ]
        adds = additions.compute_additions(fixtures)
        self.assertEqual(adds[1], (0.0, 0.0))
        # Same-day matches 2 and 3 must have identical pre-day additions despite
        # match 2 adding 4 home goals that day.
        self.assertEqual(adds[2], (2.0, 0.0))
        self.assertEqual(adds[3], (2.0, 0.0))
        self.assertEqual(adds[4], (0.0, 0.0))
        self.assertEqual(adds[5], (6.0 / 3.0, 2.0 / 3.0))
        # Order-insensitive: shuffling fixtures does not change same-day batching.
        self.assertEqual(additions.compute_additions(list(reversed(fixtures))), adds)

    def test_duplicate_match_rejected(self):
        dup = fixture(1, "2024-01-01T12:00:00Z", "Liga", 1, 0)
        with self.assertRaises(ValueError):
            additions.compute_additions([dup, dict(dup)])


class MetricsTest(unittest.TestCase):
    def test_regression_metrics_hand_values(self):
        out = metrics.regression_metrics([0.0, 0.0], [1.0, -2.0])
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["rmse"], math.sqrt(2.5), places=15)
        self.assertAlmostEqual(out["mae"], 1.5, places=15)
        self.assertAlmostEqual(out["bias"], -0.5, places=15)
        with self.assertRaises(ValueError):
            metrics.regression_metrics([], [])
        with self.assertRaises(ValueError):
            metrics.regression_metrics([0.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            metrics.regression_metrics([0.0], [float("nan")])

    def test_evaluate_probs_hand_values(self):
        probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
        actual = np.array([0, 2])
        out = metrics.evaluate_probs(probs, actual)
        self.assertEqual(out["matches"], 2)
        self.assertEqual(out["correct"], 2)
        self.assertAlmostEqual(out["accuracy"], 1.0, places=15)
        self.assertAlmostEqual(out["brier"], 0.26, places=15)
        self.assertAlmostEqual(out["log_loss"], -(math.log(0.5) + math.log(0.7)) / 2, places=15)
        self.assertAlmostEqual(out["draw_brier"], (0.3 ** 2 + 0.2 ** 2) / 2, places=15)
        self.assertEqual(out["draw_top_picks"], 0)
        self.assertAlmostEqual(out["predicted_frequency"]["H"], 0.3, places=15)
        with self.assertRaises(ValueError):
            metrics.evaluate_probs(np.array([[1.0, 0.0, 0.0]]), np.array([2]))

    def test_rps_hand_values(self):
        self.assertAlmostEqual(metrics.rps(np.array([[0.5, 0.3, 0.2]]), np.array([0])),
                               0.145, places=15)
        self.assertAlmostEqual(metrics.rps(np.array([[0.5, 0.3, 0.2]]), np.array([2])),
                               0.445, places=15)
        uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])
        self.assertAlmostEqual(metrics.rps(uniform, np.array([0])), 5 / 18, places=15)
        both = metrics.rps(np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]]), np.array([0, 2]))
        self.assertAlmostEqual(both, (0.145 + 0.445) / 2, places=15)
        with self.assertRaises(ValueError):
            metrics.rps(np.array([[0.5, 0.3, 0.1]]), np.array([0]))
        with self.assertRaises(ValueError):
            metrics.rps(np.array([[0.5, 0.3, 0.2]]), np.array([3]))

    def test_ece_hand_values_and_bins(self):
        probs = np.array([
            [0.6, 0.4, 0.0], [0.6, 0.2, 0.2], [0.4, 0.3, 0.3], [0.4, 0.35, 0.25],
        ])
        actual = np.array([0, 1, 1, 0])
        # conf=.6 rows: top H correct 1/0 -> acc .5 vs conf .6 -> .5*.1=.05;
        # conf=.4 rows: top H correct 0/1 -> acc .5 vs conf .4 -> .5*.1=.05.
        self.assertAlmostEqual(metrics.ece(probs, actual, bins=2), 0.10, places=15)
        self.assertAlmostEqual(metrics.expected_calibration_error(probs, actual, bins=2),
                               0.10, places=15)
        self.assertAlmostEqual(metrics.ece(probs, actual, bins=10), 0.10, places=15)
        for bad_bins in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                metrics.ece(probs, actual, bins=bad_bins)
        with self.assertRaises(ValueError):
            metrics.ece(np.array([[0.6, 0.6, -0.2]]), np.array([0]))

    def test_percentile_linear_interpolation(self):
        self.assertAlmostEqual(metrics.percentile([0.0, 10.0], 0.25), 2.5, places=15)
        self.assertAlmostEqual(metrics.percentile([1.0, 2.0, 3.0], 0.5), 2.0, places=15)

    def test_cluster_keys(self):
        dates = ["2024-01-01T15:00:00Z", "2024-01-07T20:00:00Z",
                 "2024-01-08T12:00:00Z", "2024-01-08"]
        self.assertEqual(metrics.week_cluster_keys(dates),
                         ["2024-W01", "2024-W01", "2024-W02", "2024-W02"])
        self.assertEqual(metrics.matchday_cluster_keys(dates),
                         ["2024-01-01", "2024-01-07", "2024-01-08", "2024-01-08"])
        with self.assertRaises(ValueError):
            metrics.week_cluster_keys(["2024-01-01T00:00:00+01:00"])

    def test_paired_bootstrap_unclustered_deterministic(self):
        diff = np.array([0.1, -0.2, 0.3, 0.05])
        a = metrics.paired_bootstrap(diff, draws=200, seed=42, chunk=25)
        b = metrics.paired_bootstrap(diff, draws=200, seed=42, chunk=25)
        self.assertEqual(a, b)
        self.assertEqual(a["draws"], 200)
        self.assertEqual(a["seed"], 42)
        self.assertAlmostEqual(a["observed"], float(diff.mean()), places=15)
        self.assertLessEqual(a["lo"], a["hi"])
        self.assertEqual(metrics.paired_bootstrap(-np.abs(diff) - 0.01, draws=50,
                                                  seed=42)["fraction_negative"], 1.0)
        self.assertEqual(metrics.paired_bootstrap(np.abs(diff) + 0.01, draws=50,
                                                  seed=42)["fraction_negative"], 0.0)
        with self.assertRaises(ValueError):
            metrics.paired_bootstrap(np.array([]), draws=10)

    def test_paired_bootstrap_clustered_deterministic_and_blocked(self):
        diff = np.array([1.0, 1.0, -1.0, -1.0])
        clusters = np.array(["w1", "w1", "w2", "w2"])
        a = metrics.paired_bootstrap(diff, draws=300, seed=7, chunk=50, clusters=clusters)
        b = metrics.paired_bootstrap(diff, draws=300, seed=7, chunk=50, clusters=clusters)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["observed"], 0.0, places=15)
        # Draws pick whole clusters, so every draw mean is in {-1, 0, 1}.
        self.assertGreaterEqual(a["lo"], -1.0)
        self.assertLessEqual(a["hi"], 1.0)
        with self.assertRaises(ValueError):
            metrics.paired_bootstrap(diff, draws=10, clusters=["a", "b"])

    def test_bootstrap_rmse_difference_pairs_and_clusters(self):
        target = np.array([[1.5, 1.5], [3.5, 3.5], [5.5, 5.5], [2.0, 4.0]])
        pred_a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [2.5, 3.5]])
        pred_b = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [1.0, 5.0]])
        r1 = metrics.bootstrap_rmse_difference(pred_a, pred_b, target, draws=60,
                                               seed=42, chunk=25)
        r2 = metrics.bootstrap_rmse_difference(pred_a, pred_b, target, draws=60,
                                               seed=42, chunk=25)
        self.assertEqual(r1, r2)
        sq_a = (pred_a - target) ** 2
        sq_b = (pred_b - target) ** 2
        observed = math.sqrt(float(sq_a.mean())) - math.sqrt(float(sq_b.mean()))
        self.assertAlmostEqual(r1["observed"], observed, places=15)
        r_flat = metrics.bootstrap_rmse_difference(
            pred_a.reshape(-1), pred_b.reshape(-1), target.reshape(-1),
            draws=60, seed=42, chunk=25)
        self.assertEqual(r1, r_flat)
        clusters = ["2024-W01", "2024-W01", "2024-W02", "2024-W02"]
        c1 = metrics.bootstrap_rmse_difference(pred_a, pred_b, target, draws=60,
                                               seed=42, chunk=25, clusters=clusters)
        c2 = metrics.bootstrap_rmse_difference(pred_a.reshape(-1), pred_b.reshape(-1),
                                               target.reshape(-1), draws=60, seed=42,
                                               chunk=25,
                                               clusters=np.repeat(clusters, 2))
        self.assertEqual(c1, c2)
        self.assertAlmostEqual(c1["observed"], observed, places=15)
        self.assertLessEqual(c1["lo"], c1["hi"])
        bad_flat = np.array(["a", "b", "b", "a", "c", "c", "d", "d"])
        with self.assertRaises(ValueError):
            metrics.bootstrap_rmse_difference(pred_a.reshape(-1), pred_b.reshape(-1),
                                              target.reshape(-1), draws=10,
                                              clusters=bad_flat)


class PlacementTest(unittest.TestCase):
    def test_frozen_constants_and_ratio_formula(self):
        self.assertEqual(placement.PLACEMENT_K1, 25)
        self.assertEqual(placement.PLACEMENT_CARRY, 1.0)
        self.assertEqual(placement.LEAGUE_PRIOR, 100.0)
        self.assertEqual(placement.PLACEMENT_FLOOR, 1e-6)
        self.assertEqual(placement.league_prior_rate(20.0, 10.0), 120.0 / 110.0)
        self.assertEqual(placement.league_prior_rate(0.0, 0.0), 1.0)
        self.assertEqual(placement.ratio(10.0, 20.0, 10.0, 0.5), 15.0 / 30.0)
        self.assertEqual(placement.ratio(0.0, 0.0, 25.0, 0.7), 0.7)

    def test_placement_ratio_and_prediction_match_explicit_formula(self):
        feature = {"att": (0.0, 0.0, 7.5, 6.0), "league_p": 120.0 / 110.0}
        expected_ratio = (7.5 + 25.0 * (120.0 / 110.0)) / (6.0 + 25.0)
        self.assertEqual(
            placement.placement_ratio(7.5, 6.0, 120.0 / 110.0),
            expected_ratio,
        )
        self.assertEqual(
            placement.placement_ratio_from_feature(feature, k1=25),
            expected_ratio,
        )
        self.assertEqual(
            placement.predict_placement(1.4, feature, k1=25),
            1.4 * expected_ratio,
        )
        tiny_feature = {"att": (0.0, 0.0, 0.0, 0.0), "league_p": 0.0}
        self.assertEqual(placement.predict_placement(1.4, tiny_feature), 1e-6)


class ValidationTest(unittest.TestCase):
    def team_rows(self):
        rows = []
        for i, (mid, kickoff, league, season, hid, aid, venue) in enumerate([
            (1, "2025-08-15T17:00:00Z", "La Liga", "2025/2026", 10, 20, "home"),
            (1, "2025-08-15T17:00:00Z", "La Liga", "2025/2026", 10, 20, "away"),
            (2, "2025-08-16T17:00:00Z", "La Liga", "2025/2026", 30, 40, "home"),
            (2, "2025-08-16T17:00:00Z", "La Liga", "2025/2026", 30, 40, "away"),
        ]):
            rows.append({
                "row": 100 + i, "year": 2025, "match_id": mid, "kickoff_utc": kickoff,
                "league": league, "season": season, "venue": venue,
                "team_id": hid if venue == "home" else aid,
                "opponent_id": aid if venue == "home" else hid,
                "team": "A", "opponent": "B", "npxg_for": 1.25,
            })
        return rows

    def test_utc_z_dates(self):
        self.assertEqual(validation.assert_utc_z_date("2025-08-15T17:00:00Z"), "2025-08-15")
        with self.assertRaises(validation.ValidationError):
            validation.assert_utc_z_date("2025-08-15T17:00:00+00:00")
        rows = [{"kickoff_utc": "2025-08-15T17:00:00Z"}]
        self.assertEqual(validation.assert_utc_z_dates(rows), ["2025-08-15"])
        with self.assertRaises(ValueError):
            validation.assert_utc_z_dates([{"kickoff_utc": "2025-08-15"}])

    def test_row_contiguity(self):
        rows = [{"row": 10}, {"row": 11}, {"row": 12}]
        self.assertEqual(validation.assert_row_contiguity(rows, start_row=10, end_row=12),
                         [10, 11, 12])
        bad = [{"row": 10}, {"row": 12}]
        with self.assertRaises(validation.ValidationError):
            validation.assert_row_contiguity(bad, start_row=10)
        with self.assertRaises(validation.ValidationError):
            validation.assert_row_contiguity(rows, start_row=10, end_row=11)

    def test_paired_rows(self):
        rows = self.team_rows()
        pairs = validation.assert_paired_rows(rows)
        self.assertEqual([p["match_id"] for p in pairs], [1, 2])
        reversed_venue = [dict(r) for r in rows]
        reversed_venue[0]["venue"], reversed_venue[1]["venue"] = "away", "home"
        with self.assertRaises(validation.ValidationError):
            validation.assert_paired_rows(reversed_venue)
        bad_match = [dict(r) for r in rows]
        bad_match[1]["match_id"] = 99
        with self.assertRaises(validation.ValidationError):
            validation.assert_paired_rows(bad_match)
        bad_season = [dict(r) for r in rows]
        bad_season[1]["season"] = "2024/2025"
        with self.assertRaises(validation.ValidationError):
            validation.assert_paired_rows(bad_season)
        bad_venue_pairing = [dict(r) for r in rows]
        bad_venue_pairing[0]["opponent_id"] = 99
        with self.assertRaises(validation.ValidationError):
            validation.assert_paired_rows(bad_venue_pairing)

    def test_aligned_rows(self):
        team = self.team_rows()
        preds = [
            {"row": 100 + i, "year": 2025, "target": "1.25",
             "match_id": str(r["match_id"]), "team_id": str(r["team_id"]),
             "venue": r["venue"]}
            for i, r in enumerate(team)
        ]
        self.assertEqual(
            validation.assert_aligned_rows(preds, team, start_row=100, year=2025,
                                           season="2025/2026"),
            [100, 101, 102, 103])
        bad_target = [dict(p) for p in preds]
        bad_target[2]["target"] = "1.30"
        with self.assertRaises(validation.ValidationError):
            validation.assert_aligned_rows(bad_target, team, start_row=100, year=2025)
        bad_year = [dict(p) for p in preds]
        bad_year[0]["year"] = 2024
        with self.assertRaises(validation.ValidationError):
            validation.assert_aligned_rows(bad_year, team, start_row=100, year=2025)
        bad_row = [dict(p) for p in preds]
        bad_row[3]["row"] = 999
        with self.assertRaises(validation.ValidationError):
            validation.assert_aligned_rows(bad_row, team, start_row=100, year=2025)
        bad_team = [dict(p) for p in preds]
        bad_team[0]["team_id"] = "99"
        with self.assertRaises(validation.ValidationError):
            validation.assert_aligned_rows(bad_team, team, start_row=100, year=2025)

    def test_strictly_before_history(self):
        self.assertEqual(
            validation.assert_strictly_before(
                ["2024-01-01", "2024-01-02T23:59:59Z"], "2024-01-03T12:00:00Z"),
            "2024-01-03")
        for bad in ("2024-01-03", "2024-01-04"):
            with self.assertRaises(validation.ValidationError):
                validation.assert_strictly_before(["2024-01-01", bad], "2024-01-03")

    def test_no_same_day_leakage_helper(self):
        fixtures = [
            fixture(1, "2024-01-01T12:00:00Z", "Liga", 2, 0),
            fixture(2, "2024-01-02T12:00:00Z", "Liga", 4, 2),
            fixture(3, "2024-01-02T18:00:00Z", "Liga", 0, 0),
            fixture(4, "2024-01-03T12:00:00Z", "Liga", 0, 0),
        ]
        adds = additions.compute_additions(fixtures)
        self.assertEqual(validation.assert_no_same_day_leakage(fixtures, adds), adds)
        leaked = dict(adds)
        leaked[3] = (6.0 / 3.0, 2.0 / 3.0)  # incorrectly includes same-day match 2
        with self.assertRaises(validation.ValidationError):
            validation.assert_no_same_day_leakage(fixtures, leaked)
        with self.assertRaises(validation.ValidationError):
            validation.assert_no_same_day_leakage(fixtures, {1: adds[1]})


if __name__ == "__main__":
    unittest.main()
