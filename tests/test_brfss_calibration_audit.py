import unittest

from src.training.audit_brfss_calibration import (
    _numeric_lines,
    _validate_bins,
    _validate_confusion,
)


class BrfssCalibrationAuditTests(unittest.TestCase):
    def test_confusion_matrix_total_is_reconciled_without_scoring(self):
        self.assertEqual(_validate_confusion([[7, 2], [1, 4]], expected_total=14), 14)

    def test_unweighted_calibration_bins_reconcile_rows_and_weights(self):
        bins = [
            {
                "records": 2,
                "weight_sum": 2.0,
                "mean_predicted_probability": 0.1,
                "observed_positive_rate": 0.0,
            },
            {
                "records": 3,
                "weight_sum": 3.0,
                "mean_predicted_probability": 0.8,
                "observed_positive_rate": 1.0,
            },
        ]

        self.assertEqual(_validate_bins(bins, eligible_rows=5, weighted=False), 5.0)

    def test_calibration_bin_audit_rejects_bad_row_totals(self):
        bins = [
            {
                "records": 2,
                "weight_sum": 2.0,
                "mean_predicted_probability": 0.1,
                "observed_positive_rate": 0.0,
            }
        ]

        with self.assertRaisesRegex(ValueError, "do not sum to eligible N"):
            _validate_bins(bins, eligible_rows=3, weighted=False)

    def test_numeric_markdown_projection_ignores_narrative_differences(self):
        published = "Threshold was selected from validation.\n| AP | 0.3210 |"
        rendered = "Selection rule is unchanged.\n| AP | 0.3210 |"

        self.assertEqual(_numeric_lines(published), _numeric_lines(rendered))


if __name__ == "__main__":
    unittest.main()
