"""Pydantic request and response contracts for the playground API."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints

# ---------------------------------------------------------------- request
FeatureValue = StrictInt | Annotated[float, Field(strict=True, allow_inf_nan=False)] | None
FeatureName = Annotated[str, StringConstraints(min_length=1, max_length=80)]


class PredictRequest(BaseModel):
    """One record for one task. Values are numbers, or null for a missing value."""

    model_config = ConfigDict(extra="forbid")

    task_id: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    features: dict[FeatureName, FeatureValue] = Field(max_length=64)


# ------------------------------------------------------------------ errors
class FieldErrorOut(BaseModel):
    field: str | None
    code: str
    message: str


class ErrorBody(BaseModel):
    code: str
    message: str
    fields: list[FieldErrorOut] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody


# ------------------------------------------------------------------ health
class HealthTask(BaseModel):
    id: str
    available: bool
    reason: str | None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    api_version: str
    tasks: list[HealthTask]


# ------------------------------------------------------------------- tasks
class ClassEntry(BaseModel):
    class_id: int
    label: str
    display_label: str


class TaskSummary(BaseModel):
    id: str
    name: str
    full_name: str
    family: str
    family_label: str
    dataset_name: str
    summary: str
    target_definition: str
    population_note: str
    input_semantics: str
    feature_count: int
    classes: list[ClassEntry]
    model_family: str | None
    model_family_label: str | None
    uses_decision_threshold: bool
    caveats: list[str]
    available: bool
    unavailable_reason: str | None
    unavailable_message: str | None


class FamilySummary(BaseModel):
    id: str
    label: str
    description: str
    task_ids: list[str]


class TaskListResponse(BaseModel):
    families: list[FamilySummary]
    tasks: list[TaskSummary]
    disclaimer: str


# ------------------------------------------------------------------ schema
class OptionOut(BaseModel):
    value: int
    label: str


class ObservedStats(BaseModel):
    min: float
    max: float
    zero_count: int
    rows: int
    missing_count: int


class FeatureDefinition(BaseModel):
    position: int
    name: str
    label: str
    description: str
    group: str
    kind: Literal["number", "choice"]
    source: str
    unit: str | None
    unit_source: str | None
    options: list[OptionOut]
    minimum: float | None
    maximum: float | None
    step: float | None
    integer: bool
    enforce_bounds: bool
    value_note: str | None
    caution: str | None
    observed: ObservedStats | None


class FeatureGroupOut(BaseModel):
    id: str
    label: str
    description: str | None
    feature_names: list[str]


class SampleOut(BaseModel):
    id: str
    label: str
    origin: Literal["repository", "synthetic"]
    description: str
    source_file: str | None
    features: dict[str, int | float]


class ExcludedColumn(BaseModel):
    name: str
    reason: str | None


class SchemaResponse(BaseModel):
    task_id: str
    feature_count: int
    input_semantics: str
    blank_policy: str
    schema_sha256: str
    target_column: str | None
    excluded_columns: list[ExcludedColumn]
    groups: list[FeatureGroupOut]
    features: list[FeatureDefinition]
    samples: list[SampleOut]


# ---------------------------------------------------------------- metadata
class ClassDistributionEntry(ClassEntry):
    count: int
    share: float | None


class DatasetInfo(BaseModel):
    id: str
    family: str
    family_label: str
    target_definition: str
    population_note: str
    rows_total: int | None
    rows_used: int | None
    class_distribution: list[ClassDistributionEntry]


class ModelInfo(BaseModel):
    status: str
    status_note: str
    artifact_name: str
    artifact_sha256: str
    model_family: str | None
    model_family_label: str | None
    feature_count: int
    schema_sha256: str


class ThresholdAlternate(BaseModel):
    label: str
    threshold: float | None
    rule: str | None
    served: bool


class ThresholdPolicy(BaseModel):
    kind: Literal["validation_selected", "pipeline_default"]
    positive_class: int | None
    value: float | None
    rule: str | None
    default_threshold: float | None
    summary: str
    alternates: list[ThresholdAlternate]


class MetricEntry(BaseModel):
    key: str
    label: str
    value: float


class SupportEntry(BaseModel):
    class_id: int
    label: str
    count: int


class SplitEvaluation(BaseModel):
    split: Literal["validation", "test"]
    rows: int | None
    metrics: list[MetricEntry]
    confusion_matrix: list[list[int]] | None
    support: list[SupportEntry]


class ServingRule(BaseModel):
    id: str
    label: str
    threshold: float | None
    description: str | None


class AlternateEvaluation(BaseModel):
    id: str
    label: str
    threshold: float | None
    description: str | None
    splits: list[SplitEvaluation]


class Evaluation(BaseModel):
    task_type: str
    serving_rule: ServingRule
    metric_notes: list[str]
    splits: list[SplitEvaluation]
    alternates: list[AlternateEvaluation]


class CalibrationBrier(BaseModel):
    split: str
    uncalibrated: float | None
    calibrated: float | None


class Calibration(BaseModel):
    method: str | None
    cross_validation_folds: int | None
    fit_partition: str | None
    promoted: bool | None
    brier: list[CalibrationBrier]


class IntervalEntry(BaseModel):
    key: str
    label: str
    lower: float | None
    upper: float | None


class ConfidenceIntervals(BaseModel):
    method: str | None
    replicates: int | None
    confidence_level: float | None
    metrics: list[IntervalEntry]


class SubgroupEntry(BaseModel):
    id: str
    label: str
    rows: int | None
    positive_prevalence: float | None
    f1: float | None
    precision: float | None
    recall: float | None
    roc_auc: float | None
    pr_auc: float | None


class SubgroupGrouping(BaseModel):
    grouping: str
    label: str
    groups: list[SubgroupEntry]


class BestParam(BaseModel):
    name: str
    value: Any


class SplitRatios(BaseModel):
    train: float | None
    validation: float | None
    test: float | None


class LeakageGuard(BaseModel):
    enabled: bool | None
    checked_feature_count: int | None
    warning_flagged_features: list[str]
    hard_failures: list[str]


class TrainingInfo(BaseModel):
    rows_total: int | None
    rows_used: int | None
    random_state: int | None
    split_ratios: SplitRatios
    selection_metric: str | None
    selected_model: str | None
    selected_feature_group: str | None
    best_params: list[BestParam]
    input_sha256: str | None
    split_class_counts: dict[str, dict[str, int]] | None
    leakage_guard: LeakageGuard | None


class MetadataResponse(BaseModel):
    task_id: str
    task_name: str
    dataset: DatasetInfo
    model: ModelInfo
    threshold_policy: ThresholdPolicy
    evaluation: Evaluation | None
    calibration: Calibration | None
    calibration_note: str | None
    confidence_intervals: ConfidenceIntervals | None
    subgroups: list[SubgroupGrouping]
    training: TrainingInfo
    limitations: list[str]
    disclaimer: str


# -------------------------------------------------------------- prediction
class PredictionTask(BaseModel):
    id: str
    name: str
    full_name: str
    family: str
    family_label: str
    dataset_name: str
    target_definition: str


class PredictionOut(BaseModel):
    class_id: int
    label: str
    display_label: str


class ProbabilityOut(BaseModel):
    class_id: int
    label: str
    display_label: str
    probability: float


class ThresholdOut(BaseModel):
    value: float
    rule: str | None
    positive_class: int
    positive_probability: float
    meets_threshold: bool


class WarningOut(BaseModel):
    scope: Literal["input", "model"]
    severity: Literal["info", "warning"]
    code: str
    field: str | None
    message: str


class PredictionModel(BaseModel):
    artifact_name: str
    artifact_sha256: str
    pipeline_type: str
    model_family: str | None
    model_family_label: str | None
    feature_count: int
    schema_sha256: str


class EvaluationContext(BaseModel):
    split: str
    rows: int | None
    decision_rule: str
    metrics: list[MetricEntry]
    note: str


class PredictResponse(BaseModel):
    task: PredictionTask
    prediction: PredictionOut
    probabilities: list[ProbabilityOut]
    top_probability: float | None
    threshold: ThresholdOut | None
    interpretation: list[str]
    warnings: list[WarningOut]
    research_notes: list[str]
    disclaimer: str
    model: PredictionModel
    evaluation_context: EvaluationContext | None
