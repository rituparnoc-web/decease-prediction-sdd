import type { ReactNode } from "react";
import type { PredictResponse } from "../api/types";
import { formatMetric, formatNumber, shortHash, shortModelLabel } from "../lib/format";
import { ProbabilityBars } from "./ProbabilityBars";
import { Badge } from "./ui";

function Section({ title, children, id }: { title: string; children: ReactNode; id?: string }) {
  return (
    <section className="result-section" aria-labelledby={id}>
      <h4 id={id} className="result-section__title">
        {title}
      </h4>
      {children}
    </section>
  );
}

function MetaRow({ label, value, title }: { label: string; value: ReactNode; title?: string }) {
  return (
    <div className="meta-row">
      <dt>{label}</dt>
      <dd title={title}>{value}</dd>
    </div>
  );
}

export function PredictionResult({ result, stale }: { result: PredictResponse; stale: boolean }) {
  const { prediction, task, threshold, model, evaluation_context: context } = result;
  const inputWarnings = result.warnings.filter((warning) => warning.scope === "input");
  const modelWarnings = result.warnings.filter((warning) => warning.scope === "model");

  return (
    <article className={`result${stale ? " result--stale" : ""}`} aria-labelledby="result-heading">
      <header className="result__head">
        <p className="eyebrow">Research model output</p>
        <h3 id="result-heading" tabIndex={-1} className="result__title">
          Model classification
        </h3>
        <p className="result__task">
          {task.name} <span aria-hidden="true">&middot;</span> {task.family_label}
        </p>
      </header>

      <div className="result__headline">
        <div className="result__class" aria-label={`Predicted class ${prediction.class_id}, ${prediction.display_label}`}>
          <span className="result__class-id">Class {prediction.class_id}</span>
          <span className="result__class-label">{prediction.display_label}</span>
        </div>
        <p className="result__caveat">
          Dataset-specific label from a research model. <strong>Not a clinical diagnosis.</strong>
        </p>
        <div className="result__chips">
          <Badge tone="teal">Encoded class {prediction.class_id}</Badge>
          {model.model_family_label ? (
            <Badge tone="blue" title={model.model_family_label}>
              {shortModelLabel(model.model_family_label)}
            </Badge>
          ) : null}
          {threshold ? <Badge tone="neutral">Threshold applied</Badge> : <Badge tone="neutral">Default decision rule</Badge>}
        </div>
      </div>

      <Section title="Estimated class probability" id="result-probabilities">
        <ProbabilityBars
          probabilities={result.probabilities}
          predictedClass={prediction.class_id}
          threshold={threshold}
        />
      </Section>

      <Section title="How to read this" id="result-interpretation">
        <ul className="plain-list">
          {result.interpretation.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </Section>

      {inputWarnings.length > 0 ? (
        <Section title="Input notices" id="result-input-warnings">
          <ul className="notice-list">
            {inputWarnings.map((warning, index) => (
              <li key={`${warning.code}-${warning.field ?? index}-${index}`}>
                <Badge tone={warning.severity === "warning" ? "amber" : "blue"}>
                  {warning.severity === "warning" ? "Warning" : "Notice"}
                </Badge>
                <span>{warning.message}</span>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      <Section title="Model limitations" id="result-limitations">
        <ul className="notice-list">
          {modelWarnings.map((warning) => (
            <li key={warning.message}>
              <Badge tone="amber">Warning</Badge>
              <span>{warning.message}</span>
            </li>
          ))}
          {result.research_notes.map((note) => (
            <li key={note}>
              <Badge tone="neutral">Note</Badge>
              <span>{note}</span>
            </li>
          ))}
        </ul>
      </Section>

      <details className="disclosure">
        <summary>Model and evaluation context</summary>
        <dl className="meta-list">
          <MetaRow label="Target definition" value={task.target_definition} />
          <MetaRow label="Model artifact" value={model.artifact_name} />
          <MetaRow label="Artifact SHA-256" value={<code>{shortHash(model.artifact_sha256, 16)}</code>} title={model.artifact_sha256} />
          <MetaRow label="Pipeline" value={model.pipeline_type} />
          <MetaRow label="Input features" value={`${model.feature_count} (saved schema order)`} />
          <MetaRow label="Schema SHA-256" value={<code>{shortHash(model.schema_sha256, 16)}</code>} title={model.schema_sha256} />
        </dl>
        {context ? (
          <div className="context">
            <p className="context__title">
              Historical evaluation on the {context.split} split
              {context.rows !== null ? ` (${formatNumber(context.rows)} rows)` : ""}
            </p>
            <p className="context__text">{context.decision_rule}</p>
            <ul className="metric-chips">
              {context.metrics.map((metric) => (
                <li key={metric.key}>
                  <span>{metric.label}</span>
                  <strong>{formatMetric(metric.value)}</strong>
                </li>
              ))}
            </ul>
            <p className="context__text">{context.note}</p>
          </div>
        ) : null}
      </details>

      <p className="result__disclaimer">{result.disclaimer}</p>
    </article>
  );
}
