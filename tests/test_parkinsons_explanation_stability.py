import unittest

import numpy as np
import pandas as pd

from src.training.analyze_parkinsons_explanations import (
    FEATURE_FAMILIES,
    PERMUTATION_REPEATS,
    _coefficient_summary,
    _permutation_drops,
    _permuted_frame,
    _probabilities_match,
)


class _SignalEstimator:
    def predict_proba(self, features):
        probability = 1 / (1 + np.exp(-features["signal"].to_numpy(dtype=float)))
        return np.column_stack((1 - probability, probability))


class ParkinsonExplanationStabilityTests(unittest.TestCase):
    def test_feature_families_partition_all_22_predictors(self):
        names = [name for columns in FEATURE_FAMILIES.values() for name in columns]
        self.assertEqual(len(names), 22)
        self.assertEqual(len(names), len(set(names)))

    def test_joint_permutation_preserves_within_family_pairing_and_is_seeded(self):
        features = pd.DataFrame(
            {
                "first": np.arange(8, dtype=float),
                "second": np.arange(8, dtype=float) * 3,
                "other": np.arange(8, dtype=float) + 10,
            }
        )

        first = _permuted_frame(features, ("first", "second"), seed=37)
        second = _permuted_frame(features, ("first", "second"), seed=37)

        np.testing.assert_array_equal(first["second"].to_numpy(), first["first"].to_numpy() * 3)
        pd.testing.assert_frame_equal(first, second)
        np.testing.assert_array_equal(first["other"].to_numpy(), features["other"].to_numpy())

    def test_individual_permutation_repeats_are_deterministic(self):
        features = pd.DataFrame(
            {
                "signal": [-2.0, -1.0, 1.0, 2.0],
                "noise": [0.2, 0.1, 0.4, 0.3],
            }
        )
        target = pd.Series([0, 0, 1, 1])
        estimator = _SignalEstimator()

        first = _permutation_drops(estimator, features, target, ("signal",), seed=12)
        second = _permutation_drops(estimator, features, target, ("signal",), seed=12)

        self.assertEqual(len(first), PERMUTATION_REPEATS)
        self.assertEqual(first, second)
        self.assertGreater(float(np.mean(first)), 0)

    def test_probability_replay_allows_only_registered_float_tolerance(self):
        saved = np.asarray([0.25, 0.75])
        within_tolerance = np.asarray([0.25 + 1e-16, 0.75 - 1e-16])
        outside_tolerance = np.asarray([0.25 + 3e-16, 0.75])

        self.assertTrue(_probabilities_match(within_tolerance, saved))
        self.assertFalse(_probabilities_match(outside_tolerance, saved))
        self.assertFalse(_probabilities_match(saved[:1], saved))

    def test_coefficient_summary_reports_fold_sign_stability(self):
        summary = _coefficient_summary(
            [
                {"standardized_coefficients": {"stable": 1.0, "mixed": -2.0}},
                {"standardized_coefficients": {"stable": 0.5, "mixed": 1.0}},
                {"standardized_coefficients": {"stable": 2.0, "mixed": -1.0}},
            ]
        )

        self.assertEqual(summary["stable"]["majority_sign"], "positive")
        self.assertEqual(summary["stable"]["positive_fold_count"], 3)
        self.assertEqual(summary["mixed"]["majority_sign"], "negative")
        self.assertEqual(summary["mixed"]["negative_fold_count"], 2)


if __name__ == "__main__":
    unittest.main()
