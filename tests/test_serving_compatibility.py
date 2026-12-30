"""Regression checks for the six trusted, currently selected serving artifacts."""

import json
import math
import unittest
from pathlib import Path

from src.inference.predict import _load_dataset_artifacts, run_prediction


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLES = ROOT / "data" / "external" / "inference_samples"
BRFSS_SAMPLE = {
    "_AGE80": 50, "PHYSHLTH": 0, "MENTHLTH": 0, "_BMI5": 26.0,
    "GENHLTH": 2, "EXERANY2": 1, "_SMOKER3": 4, "SEXVAR": 2,
    "EDUCA": 6, "INCOME3": 8, "EMPLOY1": 1, "_RACE": 1,
    "PERSDOC3": 1, "MEDCOST1": 2, "CHECKUP1": 1,
}
EXPECTED = {
    "diabetes": ("diabetes_sample.json", 1, None, [0.19782261633386133, 0.8021773836661387]),
    "heart": ("heart_sample.json", 4, None, [0.14246132278197718, 0.07701523702832348, 0.20069870608850554, 0.23676906955370397, 0.3430556645474898]),
    "kidney": ("kidney_sample.json", 0, None, [0.809715555739413, 0.19028444426058702]),
    "brfss_diabetes": (None, 0, 0.23353865235848908, [0.9656904596444326, 0.034309540355567415]),
    "brfss_heart": (None, 0, 0.19664839566370437, [0.9908386499111306, 0.009161350088869473]),
    "brfss_kidney": (None, 0, 0.11527058866416934, [0.9890368070619939, 0.010963192938006048]),
}


class ServingCompatibilityTest(unittest.TestCase):
    def test_trusted_models_match_recorded_predictions(self) -> None:
        for dataset, (sample_file, expected_class, threshold, probabilities) in EXPECTED.items():
            with self.subTest(dataset=dataset):
                sample = json.loads((SAMPLES / sample_file).read_text(encoding="utf-8")) if sample_file else BRFSS_SAMPLE
                artifacts = _load_dataset_artifacts(dataset, MODELS)
                self.assertEqual(list(artifacts.pipeline.feature_names_in_), artifacts.schema["feature_columns"])
                prediction = run_prediction(dataset, sample, models_dir=MODELS, data_dir=ROOT / "data" / "processed")["results"][0]
                self.assertEqual(prediction["predicted_class"], expected_class)
                self.assertEqual(prediction.get("decision_threshold"), threshold)
                self.assertEqual(set(prediction["class_probabilities"]), {str(i) for i in range(len(probabilities))})
                for index, expected in enumerate(probabilities):
                    self.assertTrue(math.isclose(prediction["class_probabilities"][str(index)], expected, rel_tol=1e-10, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
