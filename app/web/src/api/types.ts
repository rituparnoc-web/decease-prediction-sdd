/**
 * Typed API contract. Mirrors app/api/schemas.py; the backend is the source of truth.
 */

export type TaskId = string;

export interface ApiFieldIssue {
  field: string | null;
  code: string;
  message: string;
}

export interface ClassEntry {
  class_id: number;
  label: string;
  display_label: string;
}

// ------------------------------------------------------------------ health
export interface HealthTask {
  id: TaskId;
  available: boolean;
  reason: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  api_version: string;
  tasks: HealthTask[];
}

// ------------------------------------------------------------------- tasks
export interface TaskSummary {
  id: TaskId;
  name: string;
  full_name: string;
  family: string;
  family_label: string;
  dataset_name: string;
  summary: string;
  target_definition: string;
  population_note: string;
  input_semantics: string;
  feature_count: number;
  classes: ClassEntry[];
  model_family: string | null;
  model_family_label: string | null;
  uses_decision_threshold: boolean;
  caveats: string[];
  available: boolean;
  unavailable_reason: string | null;
  unavailable_message: string | null;
}

export interface FamilySummary {
  id: string;
  label: string;
  description: string;
  task_ids: TaskId[];
}

export interface TaskListResponse {
  families: FamilySummary[];
  tasks: TaskSummary[];
  disclaimer: string;
}

// ------------------------------------------------------------------ schema
export interface FeatureOption {
  value: number;
  label: string;
}

export interface ObservedStats {
  min: number;
  max: number;
  zero_count: number;
  rows: number;
  missing_count: number;
}

export interface FeatureDefinition {
  position: number;
  name: string;
  label: string;
  description: string;
  group: string;
  kind: "number" | "choice";
  source: string;
  unit: string | null;
  unit_source: string | null;
  options: FeatureOption[];
  minimum: number | null;
  maximum: number | null;
  step: number | null;
  integer: boolean;
  enforce_bounds: boolean;
  value_note: string | null;
  caution: string | null;
  observed: ObservedStats | null;
}

export interface FeatureGroup {
  id: string;
  label: string;
  description: string | null;
  feature_names: string[];
}

export type FeatureValues = Record<string, number>;

export interface SampleInput {
  id: string;
  label: string;
  origin: "repository" | "synthetic";
  description: string;
  source_file: string | null;
  features: FeatureValues;
}

export interface ExcludedColumn {
  name: string;
  reason: string | null;
}

export interface SchemaResponse {
  task_id: TaskId;
  feature_count: number;
  input_semantics: string;
  blank_policy: string;
  schema_sha256: string;
  target_column: string | null;
  excluded_columns: ExcludedColumn[];
  groups: FeatureGroup[];
  features: FeatureDefinition[];
  samples: SampleInput[];
}

// ---------------------------------------------------------------- metadata
export interface ClassDistributionEntry extends ClassEntry {
  count: number;
  share: number | null;
}

export interface DatasetInfo {
  id: string;
  family: string;
  family_label: string;
  target_definition: string;
  population_note: string;
  rows_total: number | null;
  rows_used: number | null;
  class_distribution: ClassDistributionEntry[];
}

export interface ModelInfo {
  status: string;
  status_note: string;
  artifact_name: string;
  artifact_sha256: string;
  model_family: string | null;
  model_family_label: string | null;
  feature_count: number;
  schema_sha256: string;
}

export interface ThresholdAlternate {
  label: string;
  threshold: number | null;
  rule: string | null;
  served: boolean;
}

export interface ThresholdPolicy {
  kind: "validation_selected" | "pipeline_default";
  positive_class: number | null;
  value: number | null;
  rule: string | null;
  default_threshold: number | null;
  summary: string;
  alternates: ThresholdAlternate[];
}

export interface MetricEntry {
  key: string;
  label: string;
  value: number;
}

export interface SupportEntry {
  class_id: number;
  label: string;
  count: number;
}

export interface SplitEvaluation {
  split: "validation" | "test";
  rows: number | null;
  metrics: MetricEntry[];
  confusion_matrix: number[][] | null;
  support: SupportEntry[];
}

export interface ServingRule {
  id: string;
  label: string;
  threshold: number | null;
  description: string | null;
}

export interface AlternateEvaluation {
  id: string;
  label: string;
  threshold: number | null;
  description: string | null;
  splits: SplitEvaluation[];
}

export interface Evaluation {
  task_type: string;
  serving_rule: ServingRule;
  metric_notes: string[];
  splits: SplitEvaluation[];
  alternates: AlternateEvaluation[];
}

export interface CalibrationBrier {
  split: string;
  uncalibrated: number | null;
  calibrated: number | null;
}

export interface Calibration {
  method: string | null;
  cross_validation_folds: number | null;
  fit_partition: string | null;
  promoted: boolean | null;
  brier: CalibrationBrier[];
}

export interface IntervalEntry {
  key: string;
  label: string;
  lower: number | null;
  upper: number | null;
}

export interface ConfidenceIntervals {
  method: string | null;
  replicates: number | null;
  confidence_level: number | null;
  metrics: IntervalEntry[];
}

export interface SubgroupEntry {
  id: string;
  label: string;
  rows: number | null;
  positive_prevalence: number | null;
  f1: number | null;
  precision: number | null;
  recall: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
}

export interface SubgroupGrouping {
  grouping: string;
  label: string;
  groups: SubgroupEntry[];
}

export interface TrainingInfo {
  rows_total: number | null;
  rows_used: number | null;
  random_state: number | null;
  split_ratios: { train: number | null; validation: number | null; test: number | null };
  selection_metric: string | null;
  selected_model: string | null;
  selected_feature_group: string | null;
  best_params: { name: string; value: unknown }[];
  input_sha256: string | null;
  split_class_counts: Record<string, Record<string, number>> | null;
  leakage_guard: {
    enabled: boolean | null;
    checked_feature_count: number | null;
    warning_flagged_features: string[];
    hard_failures: string[];
  } | null;
}

export interface MetadataResponse {
  task_id: TaskId;
  task_name: string;
  dataset: DatasetInfo;
  model: ModelInfo;
  threshold_policy: ThresholdPolicy;
  evaluation: Evaluation | null;
  calibration: Calibration | null;
  calibration_note: string | null;
  confidence_intervals: ConfidenceIntervals | null;
  subgroups: SubgroupGrouping[];
  training: TrainingInfo;
  limitations: string[];
  disclaimer: string;
}

// -------------------------------------------------------------- prediction
export type FeatureInput = number | null;

export interface PredictRequest {
  task_id: TaskId;
  features: Record<string, FeatureInput>;
}

export interface PredictionTask {
  id: TaskId;
  name: string;
  full_name: string;
  family: string;
  family_label: string;
  dataset_name: string;
  target_definition: string;
}

export interface ProbabilityEntry extends ClassEntry {
  probability: number;
}

export interface ThresholdResult {
  value: number;
  rule: string | null;
  positive_class: number;
  positive_probability: number;
  meets_threshold: boolean;
}

export interface PredictionWarning {
  scope: "input" | "model";
  severity: "info" | "warning";
  code: string;
  field: string | null;
  message: string;
}

export interface PredictionModel {
  artifact_name: string;
  artifact_sha256: string;
  pipeline_type: string;
  model_family: string | null;
  model_family_label: string | null;
  feature_count: number;
  schema_sha256: string;
}

export interface EvaluationContext {
  split: string;
  rows: number | null;
  decision_rule: string;
  metrics: MetricEntry[];
  note: string;
}

export interface PredictResponse {
  task: PredictionTask;
  prediction: ClassEntry;
  probabilities: ProbabilityEntry[];
  top_probability: number | null;
  threshold: ThresholdResult | null;
  interpretation: string[];
  warnings: PredictionWarning[];
  research_notes: string[];
  disclaimer: string;
  model: PredictionModel;
  evaluation_context: EvaluationContext | null;
}
