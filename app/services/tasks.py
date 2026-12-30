"""Registry of the six serving tasks exposed by the research playground.

Only models that already have a configured serving artifact are listed. Public
benchmark candidates are intentionally absent: they are experimental and have no
approved serving contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.services.brfss_features import BRFSS_FEATURES, BRFSS_GROUPS
from app.services.feature_specs import FeatureGroup, FeatureSpec
from app.services.legacy_features import (
    DIABETES_FEATURES,
    DIABETES_GROUPS,
    HEART_FEATURES,
    HEART_GROUPS,
    KIDNEY_FEATURES,
    KIDNEY_GROUPS,
)

SampleOrigin = Literal["repository", "synthetic"]

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = Path("data") / "external" / "inference_samples"

DISCLAIMER = (
    "Research model output for demonstration only. Not a clinical diagnosis and not clinical decision support."
)

MODEL_FAMILY_LABELS = {
    "logistic_regression": "Logistic regression (baseline)",
    "hist_gradient_boosting_access_features_sigmoid_calibrated": (
        "Histogram gradient boosting, sigmoid-calibrated, with healthcare-access features"
    ),
}


@dataclass(frozen=True)
class FamilyDefinition:
    id: str
    label: str
    description: str


FAMILIES: dict[str, FamilyDefinition] = {
    "legacy": FamilyDefinition(
        id="legacy",
        label="Legacy benchmark datasets",
        description=(
            "Three separately prepared benchmark files (diabetes, heart disease, chronic kidney disease) "
            "with dataset-specific labels and encoded inputs."
        ),
    ),
    "brfss": FamilyDefinition(
        id="brfss",
        label="BRFSS 2024 self-reported cohorts",
        description=(
            "Three separate cohorts from the 2024 Behavioral Risk Factor Surveillance System, each with a "
            "self-reported prior-diagnosis target."
        ),
    ),
}


@dataclass(frozen=True)
class SampleSpec:
    id: str
    label: str
    origin: SampleOrigin
    description: str
    file: str | None = None
    index: int | None = None
    features: dict[str, int | float] | None = None


@dataclass(frozen=True)
class TaskDefinition:
    id: str
    dataset_name: str
    name: str
    family: str
    summary: str
    target_definition: str
    population_note: str
    input_semantics: str
    features: dict[str, FeatureSpec]
    groups: tuple[FeatureGroup, ...]
    samples: tuple[SampleSpec, ...]
    class_display: dict[int, str]
    limitations: tuple[str, ...]
    research_notes: tuple[str, ...]
    positive_class: int | None = None


_BRFSS_COMMON_LIMITATIONS = (
    "The target is a self-reported prior diagnosis in a cross-sectional survey. It is not a measure of future disease onset.",
    "Healthcare access and checkup variables (PERSDOC3, MEDCOST1, CHECKUP1) can reflect prior contact with care or a prior diagnosis.",
    "Probabilities come from a sigmoid-calibrated model fitted on training data only. Calibration is not clinical risk.",
    "Confidence intervals in the saved metrics use a respondent bootstrap and do not account for the full survey design.",
    "The 2023 evaluation of the frozen model is a historical cross-year check, not prospective validation.",
)
_BRFSS_RESEARCH_NOTES = (
    "Self-reported prior diagnosis in a 2024 survey cohort; not future disease onset.",
    "Healthcare access and checkup answers may act as proxies for prior diagnosis.",
)

_BRFSS_SAMPLES = (
    SampleSpec(
        id="synthetic-a",
        label="Synthetic profile A",
        origin="synthetic",
        description="Synthetic adult profile used in the repository serving tests. Not a real respondent.",
        features={
            "_AGE80": 50, "PHYSHLTH": 0, "MENTHLTH": 0, "_BMI5": 26.0, "GENHLTH": 2, "EXERANY2": 1,
            "_SMOKER3": 4, "SEXVAR": 2, "EDUCA": 6, "INCOME3": 8, "EMPLOY1": 1, "_RACE": 1,
            "PERSDOC3": 1, "MEDCOST1": 2, "CHECKUP1": 1,
        },
    ),
    SampleSpec(
        id="synthetic-b",
        label="Synthetic profile B",
        origin="synthetic",
        description="Synthetic older-adult profile created for this demonstration. Not a real respondent.",
        features={
            "_AGE80": 72, "PHYSHLTH": 15, "MENTHLTH": 5, "_BMI5": 34.5, "GENHLTH": 4, "EXERANY2": 2,
            "_SMOKER3": 3, "SEXVAR": 1, "EDUCA": 4, "INCOME3": 4, "EMPLOY1": 7, "_RACE": 1,
            "PERSDOC3": 1, "MEDCOST1": 1, "CHECKUP1": 1,
        },
    ),
)

TASKS: dict[str, TaskDefinition] = {
    "legacy-diabetes": TaskDefinition(
        id="legacy-diabetes",
        dataset_name="diabetes",
        name="Diabetes",
        family="legacy",
        summary="Binary classification of the Outcome label in the legacy diabetes training file.",
        target_definition=(
            "Outcome in the prepared legacy diabetes file: 0 = no diabetes label, 1 = diabetes label. "
            "A dataset-specific benchmark label."
        ),
        population_note="Population and collection details for this file are not established in the repository.",
        input_semantics=(
            "Eight numeric measurements as recorded in the training file. Units and the meaning of zero values are not verified."
        ),
        features=DIABETES_FEATURES,
        groups=DIABETES_GROUPS,
        samples=(
            SampleSpec(
                id="repository",
                label="Repository sample",
                origin="repository",
                description="Verified sample shipped with the repository inference examples.",
                file="diabetes_sample.json",
            ),
        ),
        class_display={0: "No diabetes label", 1: "Diabetes label"},
        limitations=(
            "The publisher, release, units, and meaning of zero values for this CSV are unresolved in the repository.",
            "The saved model is a logistic regression baseline fitted on one prepared file, not a validated screening tool.",
            "No probability-calibration analysis is recorded for this model, so probabilities are uncalibrated scores.",
            "Evaluation uses one held-out split of the same file and does not establish performance in other populations.",
        ),
        research_notes=("Dataset-specific benchmark label; units and zero-value semantics are unresolved.",),
    ),
    "legacy-heart": TaskDefinition(
        id="legacy-heart",
        dataset_name="heart",
        name="Heart disease",
        family="legacy",
        summary="Five-class classification of the num label in the legacy heart disease training file.",
        target_definition=(
            "num in the prepared legacy heart file: class 0 = no heart disease label, classes 1 to 4 = "
            "heart disease severity labels. A dataset-specific benchmark label."
        ),
        population_note=(
            "Records combine several contributing sites; the saved schema includes the site as a predictor."
        ),
        input_semantics=(
            "Numeric measurements are raw values; categorical fields use the label-encoded codes the model was trained on."
        ),
        features=HEART_FEATURES,
        groups=HEART_GROUPS,
        samples=(
            SampleSpec(
                id="repository",
                label="Repository sample",
                origin="repository",
                description="Verified sample shipped with the repository inference examples.",
                file="heart_sample.json",
            ),
            SampleSpec(
                id="repository-batch-2",
                label="Repository batch record 2",
                origin="repository",
                description="Second record from the repository heart batch example.",
                file="heart_batch.json",
                index=1,
            ),
        ),
        class_display={
            0: "No heart disease",
            1: "Heart disease severity 1",
            2: "Heart disease severity 2",
            3: "Heart disease severity 3",
            4: "Heart disease severity 4",
        },
        limitations=(
            "This is a baseline logistic regression with modest macro F1; interpret cautiously.",
            "Class 4 has very few examples, so minority-class results are unreliable.",
            "The contributing site is a predictor, so the model can learn site differences rather than physiology.",
            "Categorical codes were recovered by pairing processed files because the notebook does not store its encoders.",
            "No probability-calibration analysis is recorded for this model, so probabilities are uncalibrated scores.",
        ),
        research_notes=(
            "Five-class severity label with limited minority-class support; modest macro F1 baseline.",
        ),
    ),
    "legacy-kidney": TaskDefinition(
        id="legacy-kidney",
        dataset_name="kidney",
        name="Chronic kidney disease",
        family="legacy",
        summary="Binary classification of the class label in the legacy chronic kidney disease training file.",
        target_definition=(
            "class in the prepared legacy kidney file: 0 = ckd, 1 = notckd. A dataset-specific benchmark label."
        ),
        population_note=(
            "Small file (200 rows used of 202); the publisher, release, and construction of added fields are not established."
        ),
        input_semantics=(
            "Every input is a label-encoded or binned code. Binned measurements are encoded alphabetically, so code order is not value order."
        ),
        features=KIDNEY_FEATURES,
        groups=KIDNEY_GROUPS,
        samples=(
            SampleSpec(
                id="repository",
                label="Repository sample",
                origin="repository",
                description="Verified encoded sample shipped with the repository inference examples.",
                file="kidney_sample.json",
            ),
        ),
        class_display={0: "CKD", 1: "Not CKD"},
        limitations=(
            "Historical held-out scores are perfect on a very small test split. That is insufficient evidence of clinical reliability.",
            "The source version, license, and checksum are not pinned, and the construction of the added stage and grf fields is unresolved.",
            "The field affected, an exact inverse proxy for the target, is excluded from the saved schema.",
            "Inputs are label-encoded bins, so the model reads arbitrary code numbers as numeric values.",
            "Saved F1, precision, and recall refer to encoded class 1 (notckd).",
        ),
        research_notes=(
            "Perfect historical test scores on a small split are not evidence of clinical reliability.",
            "Inputs are binned, label-encoded codes; stage and grf definitions are unresolved.",
        ),
    ),
    "brfss-diabetes": TaskDefinition(
        id="brfss-diabetes",
        dataset_name="brfss_diabetes",
        name="Diabetes",
        family="brfss",
        summary="Self-reported diagnosed diabetes among 2024 BRFSS respondents.",
        target_definition=(
            "DIABETE4 mapped to a binary target: 1 = told they have diabetes (code 1), 0 = no diabetes (code 3). "
            "Pregnancy-only, prediabetes, don't know, and refused responses are excluded."
        ),
        population_note="2024 BRFSS survey respondents with a valid diabetes answer; a separate cohort from the other BRFSS tasks.",
        input_semantics=(
            "Prepared BRFSS values, not raw survey codes. Blank means missing and is imputed by the saved pipeline."
        ),
        features=BRFSS_FEATURES,
        groups=BRFSS_GROUPS,
        samples=_BRFSS_SAMPLES,
        class_display={0: "No self-reported diabetes", 1: "Self-reported diabetes"},
        limitations=_BRFSS_COMMON_LIMITATIONS,
        research_notes=_BRFSS_RESEARCH_NOTES,
        positive_class=1,
    ),
    "brfss-heart": TaskDefinition(
        id="brfss-heart",
        dataset_name="brfss_heart",
        name="Heart disease or heart attack",
        family="brfss",
        summary="Self-reported coronary heart disease or myocardial infarction among 2024 BRFSS respondents.",
        target_definition=(
            "_MICHD mapped to a binary target: 1 = reported ever having coronary heart disease or a myocardial "
            "infarction, 0 = did not report either."
        ),
        population_note="2024 BRFSS survey respondents; a separate cohort from the other BRFSS tasks.",
        input_semantics=(
            "Prepared BRFSS values, not raw survey codes. Blank means missing and is imputed by the saved pipeline."
        ),
        features=BRFSS_FEATURES,
        groups=BRFSS_GROUPS,
        samples=_BRFSS_SAMPLES,
        class_display={
            0: "No self-reported heart disease or heart attack",
            1: "Self-reported heart disease or heart attack",
        },
        limitations=_BRFSS_COMMON_LIMITATIONS,
        research_notes=_BRFSS_RESEARCH_NOTES,
        positive_class=1,
    ),
    "brfss-kidney": TaskDefinition(
        id="brfss-kidney",
        dataset_name="brfss_kidney",
        name="Kidney disease",
        family="brfss",
        summary="Self-reported kidney disease among 2024 BRFSS respondents.",
        target_definition=(
            "CHCKDNY2 mapped to a binary target: 1 = ever told they have kidney disease (not counting kidney "
            "stones, bladder infection, or incontinence), 0 = no. Don't know and refused responses are excluded."
        ),
        population_note="2024 BRFSS survey respondents with a valid kidney answer; a separate cohort from the other BRFSS tasks.",
        input_semantics=(
            "Prepared BRFSS values, not raw survey codes. Blank means missing and is imputed by the saved pipeline."
        ),
        features=BRFSS_FEATURES,
        groups=BRFSS_GROUPS,
        samples=_BRFSS_SAMPLES,
        class_display={0: "No self-reported kidney disease", 1: "Self-reported kidney disease"},
        limitations=_BRFSS_COMMON_LIMITATIONS,
        research_notes=_BRFSS_RESEARCH_NOTES,
        positive_class=1,
    ),
}


def get_task(task_id: str) -> TaskDefinition | None:
    return TASKS.get(task_id)


def load_sample_features(task: TaskDefinition, sample: SampleSpec, repo_root: Path = REPO_ROOT) -> dict[str, int | float]:
    if sample.features is not None:
        return dict(sample.features)
    if sample.file is None:
        raise ValueError(f"Sample '{sample.id}' has no data source.")
    payload = json.loads((repo_root / SAMPLES_DIR / sample.file).read_text(encoding="utf-8"))
    record = payload[sample.index or 0] if isinstance(payload, list) else payload
    return {name: record[name] for name in task.features}
