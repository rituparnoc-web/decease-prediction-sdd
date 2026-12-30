import type { ReactNode } from "react";
import { describeApiError } from "../api/client";
import { useApi } from "../api/ApiContext";
import type { MetadataResponse, SchemaResponse, TaskListResponse } from "../api/types";
import { SplitBlock } from "../components/EvaluationParts";
import { TaskPicker } from "../components/TaskPicker";
import { Alert, Badge, Button, PageHeader, SkeletonBlock } from "../components/ui";
import { formatCount, formatMetric, formatNumber, formatPercent, shortHash, titleCase } from "../lib/format";
import { hrefFor, navigate } from "../lib/route";
import { useResource } from "../lib/useResource";

function Card({ title, id, children, note }: { title: string; id: string; children: ReactNode; note?: ReactNode }) {
  return (
    <section className="card info-card" aria-labelledby={id}>
      <h3 id={id} className="info-card__title">
        {title}
      </h3>
      {note ? <p className="info-card__note">{note}</p> : null}
      {children}
    </section>
  );
}

function Row({ label, children, title }: { label: string; children: ReactNode; title?: string }) {
  return (
    <div className="meta-row">
      <dt>{label}</dt>
      <dd title={title}>{children}</dd>
    </div>
  );
}

function Disclosure({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="disclosure">
      <summary>{title}</summary>
      <div className="disclosure__body">{children}</div>
    </details>
  );
}

export function ModelInformationPage({ catalog, taskId }: { catalog: TaskListResponse; taskId: string | null }) {
  const api = useApi();
  const activeId =
    catalog.tasks.find((task) => task.id === taskId)?.id ?? catalog.tasks.find((task) => task.available)?.id ?? null;

  const [metadata, reloadMetadata] = useResource<MetadataResponse>(activeId, () => api.getMetadata(activeId ?? ""));
  const [schema] = useResource<SchemaResponse>(activeId, () => api.getSchema(activeId ?? ""));

  return (
    <div className="container page">
      <PageHeader
        eyebrow="Model information"
        title="What each serving model is, and how it was evaluated"
        lede="Verified metadata read from the saved model artifacts and training outputs. Each task is documented on its own terms; results are not comparable across tasks."
      />

      <section className="card step-card" aria-labelledby="models-task">
        <h2 id="models-task" className="visually-hidden">
          Choose a task
        </h2>
        <TaskPicker
          name="model-task"
          legend="Task"
          compact
          families={catalog.families}
          tasks={catalog.tasks}
          selectedId={activeId}
          onSelect={(id) => navigate("models", id)}
        />
      </section>

      <Alert tone="info" title="Serving models only">
        Only the configured serving model for each task is shown and used for inference. Experimental candidates and
        public-benchmark comparison models are research outputs, not served, and are never selected by test score.
      </Alert>

      {metadata.status === "error" ? (
        <div className="card">
          <Alert
            tone="error"
            role="alert"
            title={describeApiError(metadata.error).title}
            actions={
              <Button type="button" variant="secondary" onClick={reloadMetadata}>
                Try again
              </Button>
            }
          >
            <p>{describeApiError(metadata.error).message}</p>
            <p className="alert__hint">{describeApiError(metadata.error).hint}</p>
          </Alert>
        </div>
      ) : null}

      {metadata.status === "loading" || metadata.status === "idle" ? (
        <div className="card">
          <SkeletonBlock lines={6} label="Loading model information" />
        </div>
      ) : null}

      {metadata.status === "success" ? (
        <MetadataView
          metadata={metadata.data}
          schema={schema.status === "success" ? schema.data : null}
          taskId={metadata.data.task_id}
        />
      ) : null}
    </div>
  );
}

function MetadataView({ metadata, schema, taskId }: { metadata: MetadataResponse; schema: SchemaResponse | null; taskId: string }) {
  const { dataset, model, threshold_policy: policy, evaluation, training } = metadata;
  return (
    <div className="model-view">
      <div className="model-view__head">
        <div>
          <p className="eyebrow">{dataset.family_label}</p>
          <h2 className="model-view__title">{metadata.task_name}</h2>
        </div>
        <a className="btn btn--primary" href={hrefFor("inference", taskId)}>
          Run this model
        </a>
      </div>

      <div className="card-grid card-grid--3">
        <Card title="Dataset and target" id="mi-dataset">
          <dl className="meta-list">
            <Row label="Dataset identifier">
              <code>{dataset.id}</code>
            </Row>
            <Row label="Target definition">{dataset.target_definition}</Row>
            <Row label="Population">{dataset.population_note}</Row>
            <Row label="Rows">
              {dataset.rows_used !== null ? formatCount(dataset.rows_used) : "n/a"}
              {dataset.rows_total !== null && dataset.rows_total !== dataset.rows_used
                ? ` used of ${formatCount(dataset.rows_total)}`
                : " in the prepared dataset"}
            </Row>
          </dl>
          <table className="data-table data-table--compact">
            <caption>Class distribution in the prepared dataset</caption>
            <thead>
              <tr>
                <th scope="col">Class</th>
                <th scope="col" className="num">
                  Rows
                </th>
                <th scope="col" className="num">
                  Share
                </th>
              </tr>
            </thead>
            <tbody>
              {dataset.class_distribution.map((entry) => (
                <tr key={entry.class_id}>
                  <th scope="row">
                    {entry.class_id} &middot; {entry.display_label}
                  </th>
                  <td className="num">{formatCount(entry.count)}</td>
                  <td className="num">{entry.share !== null ? formatPercent(entry.share) : "n/a"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card title="Serving model" id="mi-model" note={model.status_note}>
          <dl className="meta-list">
            <Row label="Status">
              <Badge tone="teal">Serving model</Badge>
            </Row>
            <Row label="Model family">{model.model_family_label ?? "Not recorded"}</Row>
            <Row label="Artifact">
              <code>{model.artifact_name}</code>
            </Row>
            <Row label="Artifact SHA-256" title={model.artifact_sha256}>
              <code>{shortHash(model.artifact_sha256, 16)}</code>
            </Row>
            <Row label="Input features">{model.feature_count}</Row>
            <Row label="Schema SHA-256" title={model.schema_sha256}>
              <code>{shortHash(model.schema_sha256, 16)}</code>
            </Row>
          </dl>
        </Card>

        <Card title="Decision rule and threshold" id="mi-threshold">
          <p className="info-card__lede">{policy.summary}</p>
          <dl className="meta-list">
            <Row label="Policy">
              {policy.kind === "validation_selected" ? "Validation-selected threshold" : "Saved pipeline default"}
            </Row>
            {policy.value !== null ? <Row label="Threshold">{policy.value.toFixed(4)}</Row> : null}
            {policy.positive_class !== null ? <Row label="Positive class">Class {policy.positive_class}</Row> : null}
            {policy.rule ? <Row label="Selection rule">{policy.rule}</Row> : null}
          </dl>
          {policy.alternates.length > 0 ? (
            <div className="subtle-box">
              <p className="subtle-box__title">Recorded alternates (not served)</p>
              <ul className="plain-list">
                {policy.alternates.map((alternate) => (
                  <li key={alternate.label}>
                    {alternate.label}
                    {alternate.threshold !== null ? `: ${alternate.threshold.toFixed(4)}` : ""}
                    {alternate.rule ? ` (${alternate.rule})` : ""}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </Card>
      </div>

      {evaluation ? (
        <Card
          title="Historical research evaluation"
          id="mi-evaluation"
          note="Metrics from the saved training outputs for this task only. They describe this dataset and split, not clinical performance, and they are not comparable with other tasks."
        >
          <p className="info-card__lede">{evaluation.serving_rule.label}</p>
          {evaluation.serving_rule.description ? (
            <p className="info-card__text">{evaluation.serving_rule.description}</p>
          ) : null}
          <ul className="plain-list">
            {evaluation.metric_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
          <div className="split-grid">
            {evaluation.splits.map((split) => (
              <SplitBlock key={split.split} split={split} />
            ))}
          </div>
          {evaluation.alternates.length > 0 ? (
            <Disclosure title="Alternate decision rules recorded in the training outputs (not served)">
              {evaluation.alternates.map((alternate) => (
                <div key={alternate.id} className="alternate">
                  <h4>
                    {alternate.label}
                    {alternate.threshold !== null ? ` \u00b7 threshold ${alternate.threshold.toFixed(4)}` : ""}
                  </h4>
                  {alternate.description ? <p>{alternate.description}</p> : null}
                  <div className="split-grid">
                    {alternate.splits.map((split) => (
                      <SplitBlock key={split.split} split={split} />
                    ))}
                  </div>
                </div>
              ))}
            </Disclosure>
          ) : null}
        </Card>
      ) : null}

      <div className="card-grid card-grid--2">
        <Card title="Calibration" id="mi-calibration">
          {metadata.calibration ? (
            <>
              <dl className="meta-list">
                <Row label="Method">{metadata.calibration.method ?? "n/a"}</Row>
                <Row label="Fitted on">{metadata.calibration.fit_partition ?? "n/a"}</Row>
                {metadata.calibration.cross_validation_folds !== null ? (
                  <Row label="Cross-validation folds">{metadata.calibration.cross_validation_folds}</Row>
                ) : null}
                <Row label="Promoted for serving">
                  {metadata.calibration.promoted === null ? "n/a" : metadata.calibration.promoted ? "Yes" : "No"}
                </Row>
              </dl>
              <table className="data-table data-table--compact">
                <caption>Brier score (lower is better)</caption>
                <thead>
                  <tr>
                    <th scope="col">Split</th>
                    <th scope="col" className="num">
                      Uncalibrated
                    </th>
                    <th scope="col" className="num">
                      Calibrated
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {metadata.calibration.brier.map((row) => (
                    <tr key={row.split}>
                      <th scope="row">{titleCase(row.split)}</th>
                      <td className="num">{row.uncalibrated !== null ? formatMetric(row.uncalibrated) : "n/a"}</td>
                      <td className="num">{row.calibrated !== null ? formatMetric(row.calibrated) : "n/a"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="info-card__text">{metadata.calibration_note ?? "No calibration analysis is recorded."}</p>
          )}
        </Card>

        <Card title="Training provenance" id="mi-training">
          <dl className="meta-list">
            <Row label="Random state">{training.random_state ?? "n/a"}</Row>
            <Row label="Split ratios">
              {[training.split_ratios.train, training.split_ratios.validation, training.split_ratios.test]
                .map((ratio) => (ratio === null ? "n/a" : formatNumber(ratio)))
                .join(" / ")}{" "}
              (train / validation / test)
            </Row>
            {training.selection_metric ? <Row label="Selection metric">{training.selection_metric}</Row> : null}
            {training.selected_model ? (
              <Row label="Selected model">
                <code>{training.selected_model}</code>
              </Row>
            ) : null}
            {training.selected_feature_group ? <Row label="Feature group">{training.selected_feature_group}</Row> : null}
            {training.best_params.length > 0 ? (
              <Row label="Hyperparameters">
                {training.best_params.map((param) => `${param.name} = ${String(param.value)}`).join(", ")}
              </Row>
            ) : null}
            {training.leakage_guard ? (
              <Row label="Target-proxy guard">
                {training.leakage_guard.enabled ? "Enabled" : "Not enabled"}
                {training.leakage_guard.checked_feature_count !== null
                  ? `, ${training.leakage_guard.checked_feature_count} features checked`
                  : ""}
                {training.leakage_guard.warning_flagged_features.length === 0 &&
                training.leakage_guard.hard_failures.length === 0
                  ? ", none flagged"
                  : ""}
              </Row>
            ) : null}
          </dl>
        </Card>
      </div>

      {metadata.confidence_intervals || metadata.subgroups.length > 0 ? (
        <Card title="Uncertainty and subgroup results" id="mi-uncertainty">
          {metadata.confidence_intervals ? (
            <Disclosure title="Bootstrap confidence intervals (test split)">
              <p className="info-card__text">
                {metadata.confidence_intervals.method ?? "Bootstrap"}
                {metadata.confidence_intervals.replicates !== null
                  ? `, ${metadata.confidence_intervals.replicates} replicates`
                  : ""}
                {metadata.confidence_intervals.confidence_level !== null
                  ? `, ${formatPercent(metadata.confidence_intervals.confidence_level, 0)} intervals`
                  : ""}
                .
              </p>
              <ul className="metric-chips">
                {metadata.confidence_intervals.metrics.map((metric) => (
                  <li key={metric.key}>
                    <span>{metric.label}</span>
                    <strong>
                      {metric.lower !== null ? formatMetric(metric.lower) : "n/a"} &ndash;{" "}
                      {metric.upper !== null ? formatMetric(metric.upper) : "n/a"}
                    </strong>
                  </li>
                ))}
              </ul>
            </Disclosure>
          ) : null}
          {metadata.subgroups.length > 0 ? (
            <Disclosure title="Subgroup results (test split)">
              {metadata.subgroups.map((grouping) => (
                <div
                  key={grouping.grouping}
                  className="table-scroll"
                  role="region"
                  tabIndex={0}
                  aria-label={`Subgroup results: ${grouping.label}`}
                >
                  <table className="data-table data-table--compact">
                    <caption>{grouping.label}</caption>
                    <thead>
                      <tr>
                        <th scope="col">Group</th>
                        <th scope="col" className="num">Rows</th>
                        <th scope="col" className="num">Prevalence</th>
                        <th scope="col" className="num">F1</th>
                        <th scope="col" className="num">Precision</th>
                        <th scope="col" className="num">Recall</th>
                        <th scope="col" className="num">ROC-AUC</th>
                        <th scope="col" className="num">PR-AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {grouping.groups.map((group) => (
                        <tr key={group.id}>
                          <th scope="row">{group.label}</th>
                          <td className="num">{formatCount(group.rows)}</td>
                          <td className="num">
                            {group.positive_prevalence !== null ? formatPercent(group.positive_prevalence) : "n/a"}
                          </td>
                          {[group.f1, group.precision, group.recall, group.roc_auc, group.pr_auc].map((value, index) => (
                            <td key={index} className="num">
                              {value !== null ? formatMetric(value) : "n/a"}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))}
            </Disclosure>
          ) : null}
        </Card>
      ) : null}

      <Card
        title="Input feature schema"
        id="mi-schema"
        note="Features in the exact order the saved model expects. Categorical inputs use the model's input codes."
      >
        {schema ? (
          <>
            <div className="table-scroll" role="region" tabIndex={0} aria-label="Model input features">
              <table className="data-table">
                <caption className="visually-hidden">Model input features in saved schema order</caption>
                <thead>
                  <tr>
                    <th scope="col" className="num">#</th>
                    <th scope="col">Feature</th>
                    <th scope="col">Meaning</th>
                    <th scope="col">Input</th>
                  </tr>
                </thead>
                <tbody>
                  {schema.features.map((feature) => (
                    <tr key={feature.name}>
                      <td className="num">{feature.position}</td>
                      <th scope="row">
                        <code>{feature.name}</code>
                      </th>
                      <td>{feature.label}</td>
                      <td>
                        {feature.kind === "choice"
                          ? `${feature.options.length} coded options`
                          : feature.unit
                            ? `Number, ${feature.unit}`
                            : "Number"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {schema.excluded_columns.length > 0 ? (
              <div className="subtle-box">
                <p className="subtle-box__title">Columns deliberately excluded from the model inputs</p>
                <ul className="plain-list">
                  {schema.excluded_columns.map((column) => (
                    <li key={column.name}>
                      <code>{column.name}</code>
                      {column.reason ? `: ${column.reason}` : ""}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </>
        ) : (
          <SkeletonBlock lines={3} label="Loading the feature schema" />
        )}
      </Card>

      <Card title="Known limitations" id="mi-limitations">
        <ul className="plain-list plain-list--spaced">
          {metadata.limitations.map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>
        <p className="info-card__disclaimer">{metadata.disclaimer}</p>
      </Card>
    </div>
  );
}
