"""Consistency checks between the playground feature catalogs and the saved research artifacts.

These tests read saved schemas, processed files, and inference source code. They never
train, write, or modify any research artifact.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.artifacts import ArtifactStore
from app.services.feature_specs import FeatureSpec
from app.services.legacy_features import KIDNEY_BINS, KIDNEY_STAGE_OPTIONS
from app.services.tasks import TASKS, load_sample_features
from app.services.validation import validate_features
from src.features.brfss_2024 import prepare_brfss_features
from src.inference.predict import CLASS_LABEL_MAPS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TASK_IDS = list(TASKS)
BRFSS_TASK_IDS = [task_id for task_id in TASK_IDS if task_id.startswith("brfss-")]


def _options(spec: FeatureSpec) -> dict[int, str]:
    return {option.value: option.label for option in spec.options}


@pytest.fixture(scope="module")
def store() -> ArtifactStore:
    return ArtifactStore()


def test_registry_contains_exactly_the_six_serving_tasks() -> None:
    assert TASK_IDS == [
        "legacy-diabetes",
        "legacy-heart",
        "legacy-kidney",
        "brfss-diabetes",
        "brfss-heart",
        "brfss-kidney",
    ]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_catalog_feature_order_matches_saved_schema(store: ArtifactStore, task_id: str) -> None:
    task = TASKS[task_id]
    schema = store.schema(task)
    assert list(task.features) == schema["feature_columns"]
    for name, spec in task.features.items():
        assert spec.name == name


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_excluded_columns_are_not_offered_as_inputs(store: ArtifactStore, task_id: str) -> None:
    task = TASKS[task_id]
    schema = store.schema(task)
    assert not set(schema.get("dropped_columns", [])) & set(task.features)
    assert schema["target_column"] not in task.features
    for forbidden in ("affected", "_LLCPWT", "LBXHGB", "_SURVEY_WEIGHT", "subject_id"):
        assert forbidden not in task.features


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_feature_belongs_to_a_declared_group(task_id: str) -> None:
    task = TASKS[task_id]
    group_ids = {group.id for group in task.groups}
    assert {spec.group for spec in task.features.values()} <= group_ids
    assert all(spec.label and spec.description for spec in task.features.values())


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_class_display_matches_inference_label_map(task_id: str) -> None:
    task = TASKS[task_id]
    assert set(task.class_display) == set(CLASS_LABEL_MAPS[task.dataset_name])


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_choice_options_are_unique_and_numeric_bounds_are_ordered(task_id: str) -> None:
    for spec in TASKS[task_id].features.values():
        if spec.kind == "choice":
            values = [option.value for option in spec.options]
            labels = [option.label for option in spec.options]
            assert values and len(values) == len(set(values)), spec.name
            assert len(labels) == len(set(labels)), spec.name
        elif spec.minimum is not None and spec.maximum is not None:
            assert spec.minimum < spec.maximum, spec.name


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_sample_is_complete_and_schema_valid(task_id: str) -> None:
    task = TASKS[task_id]
    assert task.samples
    for sample in task.samples:
        features = load_sample_features(task, sample, ROOT)
        assert set(features) == set(task.features)
        assert validate_features(task, features) == [], sample.id
        assert sample.origin in {"repository", "synthetic"}
        if sample.origin == "repository":
            assert sample.file


def test_repository_samples_match_the_files_used_by_the_cli() -> None:
    samples_dir = ROOT / "data" / "external" / "inference_samples"
    for task_id, file_name in (
        ("legacy-diabetes", "diabetes_sample.json"),
        ("legacy-heart", "heart_sample.json"),
        ("legacy-kidney", "kidney_sample.json"),
    ):
        task = TASKS[task_id]
        expected = json.loads((samples_dir / file_name).read_text(encoding="utf-8"))
        loaded = load_sample_features(task, task.samples[0], ROOT)
        assert loaded == expected


def test_synthetic_brfss_samples_are_labelled_synthetic() -> None:
    for task_id in BRFSS_TASK_IDS:
        assert {sample.origin for sample in TASKS[task_id].samples} == {"synthetic"}


# ----------------------------------------------------------- legacy code maps
def _paired_codes(token_file: str, encoded_file: str, column: str) -> dict[int, str]:
    """Recover the code -> token mapping by pairing the two processed files row by row."""
    tokens = pd.read_csv(PROCESSED / token_file, dtype=str, keep_default_na=False)
    encoded = pd.read_csv(PROCESSED / encoded_file)
    assert list(tokens.columns) == list(encoded.columns) and len(tokens) == len(encoded)
    mapping: dict[int, set[str]] = {}
    for token, code in zip(tokens[column], encoded[column]):
        if token == "" or pd.isna(code):
            continue
        mapping.setdefault(int(code), set()).add(token)
    assert all(len(found) == 1 for found in mapping.values()), f"{column}: code maps to several tokens"
    return {code: next(iter(found)) for code, found in mapping.items()}


@pytest.mark.parametrize("column", ["sex", "dataset", "cp", "fbs", "restecg", "exang", "slope", "thal"])
def test_heart_labels_match_processed_file_pairs(column: str) -> None:
    derived = _paired_codes(
        "heart_disease_uci_token_standardized.csv", "heart_disease_uci_encoded.csv", column
    )
    catalog = _options(TASKS["legacy-heart"].features[column])
    assert set(catalog) == set(derived)
    for code, token in derived.items():
        assert catalog[code].lower().startswith(token.lower()), (column, code, token, catalog[code])


def test_heart_vessel_count_uses_raw_values() -> None:
    tokens = pd.read_csv(PROCESSED / "heart_disease_uci_token_standardized.csv", dtype=str, keep_default_na=False)
    observed = {int(float(value)) for value in tokens["ca"] if value != ""}
    assert observed == set(_options(TASKS["legacy-heart"].features["ca"]))


@pytest.mark.parametrize("column", sorted(KIDNEY_BINS))
def test_kidney_bins_match_processed_file_pairs(column: str) -> None:
    derived = _paired_codes("ckd-dataset-v2_token_standardized.csv", "ckd-dataset-v2_encoded.csv", column)
    catalog_tokens = dict(KIDNEY_BINS[column])
    assert catalog_tokens == {code: token.replace("\u2265", ">=") for code, token in derived.items()}
    assert set(_options(TASKS["legacy-kidney"].features[column])) == set(derived)


def test_kidney_stage_and_binary_codes_match_processed_file_pairs() -> None:
    derived_stage = _paired_codes("ckd-dataset-v2_token_standardized.csv", "ckd-dataset-v2_encoded.csv", "stage")
    assert dict(KIDNEY_STAGE_OPTIONS) == derived_stage
    encoded = pd.read_csv(PROCESSED / "ckd-dataset-v2_encoded.csv")
    for name, spec in TASKS["legacy-kidney"].features.items():
        if spec.kind == "choice" and name not in KIDNEY_BINS and name != "stage":
            observed = {int(value) for value in encoded[name].dropna()}
            assert observed == set(_options(spec)), name


# ------------------------------------------------------------------ BRFSS
def _valid_brfss_codes() -> dict[str, set[int]]:
    """Evaluate the valid-code table that prepare_brfss_features applies to categorical inputs."""
    tree = ast.parse(inspect.getsource(prepare_brfss_features).lstrip())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "valid_category_codes" for target in node.targets
        ):
            expression = ast.Expression(node.value)
            return eval(compile(expression, "<valid_category_codes>", "eval"), {"range": range})  # noqa: S307
    raise AssertionError("valid_category_codes not found in prepare_brfss_features")


def test_brfss_choice_codes_match_feature_preparation() -> None:
    valid_codes = _valid_brfss_codes()
    task = TASKS["brfss-diabetes"]
    for name, spec in task.features.items():
        if spec.kind == "choice":
            assert set(_options(spec)) == valid_codes[name], name
    assert set(valid_codes) == {name for name, spec in task.features.items() if spec.kind == "choice"}


def test_brfss_numeric_bounds_match_feature_preparation() -> None:
    features = TASKS["brfss-diabetes"].features
    assert (features["_AGE80"].minimum, features["_AGE80"].maximum) == (18, 80)
    assert (features["PHYSHLTH"].minimum, features["PHYSHLTH"].maximum) == (0, 30)
    assert (features["MENTHLTH"].minimum, features["MENTHLTH"].maximum) == (0, 30)
    assert (features["_BMI5"].minimum, features["_BMI5"].maximum) == (10.0, 99.99)


def test_brfss_cohorts_share_one_feature_catalog() -> None:
    orders = {tuple(TASKS[task_id].features) for task_id in BRFSS_TASK_IDS}
    assert len(orders) == 1


@pytest.mark.parametrize("task_id", BRFSS_TASK_IDS)
def test_observed_brfss_values_fall_inside_the_catalog(task_id: str) -> None:
    task = TASKS[task_id]
    columns = [name for name in task.features if name not in {"PERSDOC3", "MEDCOST1", "CHECKUP1"}]
    frame = pd.read_csv(PROCESSED / f"{task.dataset_name}.csv", usecols=columns)
    for name in columns:
        spec = task.features[name]
        values = frame[name].dropna()
        if spec.kind == "choice":
            assert set(values.astype(int)) <= set(_options(spec)), name
        else:
            assert values.min() >= spec.minimum and values.max() <= spec.maximum, name
