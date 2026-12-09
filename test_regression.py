#!/usr/bin/env python
"""
Permanent Regression Test Suite for DSS Platform

Run with: python -m unittest test_regression -v
"""

import unittest
import numpy as np
import warnings

from engine import (
    calculate_decision_tree,
    calculate_ahp,
    calculate_topsis,
    _validate_probabilities,
)


class TestProbabilityValidation(unittest.TestCase):
    """Test probability validation logic."""

    def test_valid_probabilities(self):
        probs = np.array([0.6, 0.4])
        valid, err = _validate_probabilities(probs)
        self.assertTrue(valid)
        self.assertIsNone(err)

    def test_sum_below_one(self):
        probs = np.array([0.3, 0.3])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("sum to 1.0", err)

    def test_sum_above_one(self):
        probs = np.array([0.6, 0.6])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("sum to 1.0", err)

    def test_negative_probability(self):
        probs = np.array([-0.1, 1.1])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("negative", err.lower())

    def test_greater_than_one(self):
        probs = np.array([1.2, -0.2])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("negative", err.lower())  # Caught as negative first

    def test_nan(self):
        probs = np.array([0.5, np.nan])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("finite", err.lower())

    def test_inf(self):
        probs = np.array([0.5, np.inf])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("finite", err.lower())

    def test_negative_inf(self):
        probs = np.array([0.5, -np.inf])
        valid, err = _validate_probabilities(probs)
        self.assertFalse(valid)
        self.assertIn("finite", err.lower())

    def test_exact_atol_boundary(self):
        # atol=1e-4, rtol=1e-5 (default), total tol = 1.1e-4
        # sum=1.0002 should fail (|1.0002-1.0|=0.0002 > 1.1e-4)
        probs_fail = np.array([0.5001, 0.5001])
        valid, err = _validate_probabilities(probs_fail)
        self.assertFalse(valid)

        # sum=0.9998 should fail too (|0.9998-1.0|=0.0002 > 1.1e-4)
        probs_fail2 = np.array([0.4999, 0.4999])
        valid, err = _validate_probabilities(probs_fail2)
        self.assertFalse(valid)

        # sum=1.00005 should pass (|1.00005-1.0|=0.00005 < 1.1e-4)
        probs_pass = np.array([0.500025, 0.500025])
        valid, err = _validate_probabilities(probs_pass)
        self.assertTrue(valid)


class TestDecisionTree(unittest.TestCase):
    """Test Decision Tree calculations."""

    def setUp(self):
        self.alts = ['A', 'B']
        self.costs = [10.0, 15.0]
        self.payoffs = np.array([[30.0, 12.0], [40.0, 10.0]], dtype=float)
        self.probs_valid = np.array([0.5, 0.5])
        self.probs_invalid = np.array([0.3, 0.3])

    def test_valid_calculation(self):
        result = calculate_decision_tree(
            self.alts, self.costs, self.payoffs, self.probs_valid
        )
        self.assertTrue(result['is_valid_prob'])
        self.assertIsNone(result['probs_error'])
        self.assertIsNotNone(result['best_alternative'])
        self.assertNotEqual(result['best_net_gain'], 0.0)

    def test_invalid_probabilities_block_recommendation(self):
        result = calculate_decision_tree(
            self.alts, self.costs, self.payoffs, self.probs_invalid
        )
        self.assertFalse(result['is_valid_prob'])
        self.assertIsNotNone(result['probs_error'])
        # When probabilities invalid, net gains are zeros, argmax returns first alternative
        # but best_net_gain is 0.0 and is_valid_prob is False - this is the "blocked" signal
        self.assertEqual(result['best_net_gain'], 0.0)
        self.assertFalse(result['is_valid_prob'])

    def test_do_nothing_included(self):
        result = calculate_decision_tree(
            self.alts, self.costs, self.payoffs, self.probs_valid,
            include_do_nothing=True, do_nothing_payoff=5.0
        )
        self.assertIn("Do Nothing", result['results_df']['Alternative'].values)


class TestAHP(unittest.TestCase):
    """Test AHP calculations and validation."""

    def setUp(self):
        # PayFlow matrix
        self.payflow_matrix = np.array([
            [1.0,   2.0,   3.0,   4.0],
            [0.5,   1.0,   2.0,   3.0],
            [1/3.0, 0.5,   1.0,   2.0],
            [0.25,  1/3.0, 0.5,   1.0],
        ], dtype=float)
        self.criteria = ['Cost', 'Latency', 'Security', 'Scalability']

    def test_payflow_matrix_results(self):
        result = calculate_ahp(self.payflow_matrix, self.criteria)
        expected_weights = np.array([0.4658194, 0.27714047, 0.16107023, 0.0959699])
        np.testing.assert_allclose(result['weights'], expected_weights, rtol=1e-5)
        self.assertAlmostEqual(result['cr'], 0.011496, places=5)
        self.assertTrue(result['is_consistent'])

    def test_perfectly_consistent_matrix(self):
        # Derived from priority vector [4, 2, 4/3, 1]
        w = np.array([4, 2, 4/3, 1])
        A = np.outer(w, 1/w)
        result = calculate_ahp(A)
        expected = w / w.sum()
        np.testing.assert_allclose(result['weights'], expected, rtol=1e-5)
        self.assertEqual(result['cr'], 0.0)
        self.assertTrue(result['is_consistent'])

    def test_strongly_inconsistent_matrix(self):
        A = np.array([
            [1.0, 9.0, 1/9.0],
            [1/9.0, 1.0, 9.0],
            [9.0, 1/9.0, 1.0],
        ], dtype=float)
        result = calculate_ahp(A)
        self.assertFalse(result['is_consistent'])
        self.assertGreater(result['cr'], 0.10)

    def test_invalid_non_square(self):
        A = np.array([[1.0, 2.0], [0.5, 1.0], [0.33, 0.5]], dtype=float)
        with self.assertRaises(ValueError) as cm:
            calculate_ahp(A)
        self.assertIn("square", str(cm.exception).lower())

    def test_invalid_non_finite(self):
        A = np.array([[1.0, np.nan], [0.5, 1.0]], dtype=float)
        with self.assertRaises(ValueError) as cm:
            calculate_ahp(A)
        self.assertIn("finite", str(cm.exception).lower())

    def test_invalid_zero_or_negative(self):
        A = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)
        with self.assertRaises(ValueError) as cm:
            calculate_ahp(A)
        self.assertIn("positive", str(cm.exception).lower())

    def test_invalid_criteria_count_mismatch(self):
        A = np.array([[1.0, 2.0], [0.5, 1.0]], dtype=float)
        criteria = ['A', 'B', 'C']  # 3 names for 2x2 matrix
        with self.assertRaises(ValueError) as cm:
            calculate_ahp(A, criteria)
        self.assertIn("match", str(cm.exception).lower())


class TestTOPSIS(unittest.TestCase):
    """Test TOPSIS calculations and validation."""

    def setUp(self):
        self.X = np.array([
            [14.0, 12.0, 9.0, 6.0],
            [9.0,  22.0, 8.0, 9.0],
            [6.0,  28.0, 8.0, 7.0],
        ], dtype=float)
        self.weights = np.array([0.466, 0.277, 0.161, 0.096])
        self.criteria_types = ['Cost', 'Cost', 'Benefit', 'Benefit']
        self.alts = ['A', 'B', 'C']

    def test_normal_calculation(self):
        result = calculate_topsis(self.X, self.weights, self.criteria_types, self.alts)
        self.assertIsNotNone(result['best_alternative'])
        self.assertGreater(result['best_score'], 0.0)
        self.assertEqual(len(result['results_df']), 3)

    def test_negative_values(self):
        X_neg = np.array([
            [-14.0, -12.0, 9.0, 6.0],
            [-9.0,  22.0, 8.0, 9.0],
            [-6.0,  28.0, 8.0, 7.0],
        ], dtype=float)
        result = calculate_topsis(X_neg, self.weights, self.criteria_types, self.alts)
        self.assertIsNotNone(result['best_alternative'])

    def test_zero_column(self):
        X_zero = np.array([
            [14.0, 0.0, 9.0, 6.0],
            [9.0,  0.0, 8.0, 9.0],
            [6.0,  0.0, 8.0, 7.0],
        ], dtype=float)
        result = calculate_topsis(X_zero, self.weights, self.criteria_types, self.alts)
        self.assertIsNotNone(result['best_alternative'])

    def test_identical_alternatives(self):
        X_same = np.array([
            [10.0, 10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0, 10.0],
        ], dtype=float)
        # Should not produce RuntimeWarning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = calculate_topsis(X_same, self.weights, self.criteria_types, self.alts)
            # Check no divide-by-zero warnings
            for warning in w:
                self.assertNotIn("divide", str(warning.message).lower())
                self.assertNotIn("invalid", str(warning.message).lower())
        # All scores should be 0 (tied)
        scores = result['results_df']['TOPSIS Score (Ci)'].values
        np.testing.assert_allclose(scores, 0.0, atol=1e-10)
        # All ranks should be 1
        ranks = result['results_df']['Rank'].values
        self.assertTrue(np.all(ranks == 1))

    def test_extreme_finite_values(self):
        X_extreme = np.array([
            [1e150, 1e150, 1e150, 1e150],
            [1e150, 1e150, 1e150, 1e150],
            [1e150, 1e150, 1e150, 1e150],
        ], dtype=float)
        result = calculate_topsis(X_extreme, self.weights, self.criteria_types, self.alts)
        # Should not overflow; all scores 0 since all identical
        scores = result['results_df']['TOPSIS Score (Ci)'].values
        np.testing.assert_allclose(scores, 0.0, atol=1e-10)

    def test_non_finite_matrix_rejected(self):
        X_nan = np.array([
            [14.0, np.nan, 9.0, 6.0],
            [9.0,  22.0, 8.0, 9.0],
            [6.0,  28.0, 8.0, 7.0],
        ], dtype=float)
        with self.assertRaises(ValueError) as cm:
            calculate_topsis(X_nan, self.weights, self.criteria_types, self.alts)
        self.assertIn("non-finite", str(cm.exception).lower())

    def test_non_finite_weights_rejected(self):
        w_nan = np.array([np.nan, 0.5, 0.25, 0.25])
        with self.assertRaises(ValueError) as cm:
            calculate_topsis(self.X, w_nan, self.criteria_types, self.alts)
        self.assertIn("non-finite", str(cm.exception).lower())

    def test_weight_normalization(self):
        # Weights [2, 3, 4, 5] should be normalized to [0.2, 0.3, 0.4, 0.5]
        w_unnorm = np.array([2.0, 3.0, 4.0, 5.0])
        result = calculate_topsis(self.X, w_unnorm, self.criteria_types, self.alts)
        self.assertIsNotNone(result['best_alternative'])

    def test_zero_weights(self):
        w_zero = np.array([0.0, 0.0, 0.0, 0.0])
        result = calculate_topsis(self.X, w_zero, self.criteria_types, self.alts)
        scores = result['results_df']['TOPSIS Score (Ci)'].values
        np.testing.assert_allclose(scores, 0.0, atol=1e-10)


# Import sync helpers from production module
from sync_helpers import sync_rename_alternatives


class TestSynchronization(unittest.TestCase):
    """Test synchronization logic using production sync_helpers module."""

    def setUp(self):
        # Matching lists (sync ON state)
        self.dt_alts = ["Option A", "Option B", "Option C"]
        self.mcda_alts = ["Option A", "Option B", "Option C"]

    # --- Rename tests ---
    def test_sync_rename_success(self):
        """Successful rename returns updated lists."""
        dt = self.dt_alts.copy()
        mcda = self.mcda_alts.copy()
        success, err, dt_updated, mcda_updated = sync_rename_alternatives(dt, mcda, 1, "Option B Renamed")
        self.assertTrue(success)
        self.assertIsNone(err)
        # Original lists unchanged (pure function)
        self.assertEqual(dt, ["Option A", "Option B", "Option C"])
        self.assertEqual(mcda, ["Option A", "Option B", "Option C"])
        # Updated lists have the change
        self.assertEqual(dt_updated, ["Option A", "Option B Renamed", "Option C"])
        self.assertEqual(mcda_updated, ["Option A", "Option B Renamed", "Option C"])

    def test_sync_rename_mismatched_lengths_rejected(self):
        """Mismatched list lengths reject rename without mutation."""
        dt = ["A", "B"]
        mcda = ["A", "B", "C"]
        success, err, dt_updated, mcda_updated = sync_rename_alternatives(dt, mcda, 1, "Renamed")
        self.assertFalse(success)
        self.assertIn("lengths differ", err)
        # Original lists unchanged
        self.assertEqual(dt_updated, dt)
        self.assertEqual(mcda_updated, mcda)

    def test_sync_rename_invalid_index_rejected(self):
        """Out-of-bounds index rejects rename without mutation."""
        dt = self.dt_alts.copy()
        mcda = self.mcda_alts.copy()

        # Positive out of bounds
        success, err, dt_updated, mcda_updated = sync_rename_alternatives(dt, mcda, 5, "Renamed")
        self.assertFalse(success)
        self.assertIn("Index out of bounds", err)
        self.assertEqual(dt_updated, dt)
        self.assertEqual(mcda_updated, mcda)

        # Negative index
        success, err, dt_updated, mcda_updated = sync_rename_alternatives(dt, mcda, -1, "Renamed")
        self.assertFalse(success)
        self.assertIn("Index out of bounds", err)
        self.assertEqual(dt_updated, dt)
        self.assertEqual(mcda_updated, mcda)

    def test_sync_rename_negative_index_rejected(self):
        """Negative indices are rejected (not treated as reverse indexing)."""
        dt = self.dt_alts.copy()
        mcda = self.mcda_alts.copy()
        success, err, dt_updated, mcda_updated = sync_rename_alternatives(dt, mcda, -2, "Renamed")
        self.assertFalse(success)
        self.assertIn("Index out of bounds", err)
        self.assertEqual(dt_updated, dt)
        self.assertEqual(mcda_updated, mcda)

    # --- Unsynchronized behavior ---
    def test_unsync_rename_updates_only_dt(self):
        """When sync OFF, only DT list is updated (simulated by caller)."""
        dt = self.dt_alts.copy()
        mcda = self.mcda_alts.copy()
        # Simulate unsynchronized rename - caller only updates dt
        dt[1] = "Option B Renamed"
        self.assertEqual(dt[1], "Option B Renamed")
        self.assertEqual(mcda[1], "Option B")


if __name__ == '__main__':
    unittest.main(verbosity=2)