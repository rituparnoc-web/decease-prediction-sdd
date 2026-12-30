import { forwardRef, type FormEvent } from "react";
import type { SchemaResponse } from "../api/types";
import { fieldId, countBlank, type FormErrors, type FormValues } from "../lib/formModel";
import { scrollBehavior } from "../lib/motion";
import { pluralize } from "../lib/format";
import { FeatureField } from "./FeatureFields";
import { Alert, Badge, Button } from "./ui";

interface DynamicFormProps {
  schema: SchemaResponse;
  values: FormValues;
  errors: FormErrors;
  submitting: boolean;
  sampleId: string;
  onSampleChange: (sampleId: string) => void;
  onChange: (name: string, value: string) => void;
  onLoadSample: () => void;
  onReset: () => void;
  onSubmit: () => void;
}

function focusField(name: string) {
  const element = document.getElementById(fieldId(name));
  element?.focus();
  element?.scrollIntoView({ block: "center", behavior: scrollBehavior() });
}

export const DynamicForm = forwardRef<HTMLDivElement, DynamicFormProps>(function DynamicForm(
  { schema, values, errors, submitting, sampleId, onSampleChange, onChange, onLoadSample, onReset, onSubmit },
  summaryRef,
) {
  const byName = new Map(schema.features.map((feature) => [feature.name, feature]));
  const errorNames = schema.features.map((feature) => feature.name).filter((name) => errors[name]);
  const blank = countBlank(schema, values);
  const selectedSample = schema.samples.find((sample) => sample.id === sampleId) ?? schema.samples[0];

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    onSubmit();
  };

  return (
    <form className="form-card card" onSubmit={handleSubmit} noValidate aria-label="Model inputs">
      <div className="form-toolbar">
        <div className="form-toolbar__samples">
          {schema.samples.length > 1 ? (
            <div className="form-toolbar__select">
              <label htmlFor="sample-select">Sample input</label>
              <div className="field__control field__control--select">
                <select id="sample-select" value={selectedSample?.id ?? ""} onChange={(event) => onSampleChange(event.target.value)}>
                  {schema.samples.map((sample) => (
                    <option key={sample.id} value={sample.id}>
                      {sample.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          ) : null}
          <div className="form-toolbar__buttons">
            <Button type="button" variant="secondary" onClick={onLoadSample} disabled={!selectedSample}>
              Load sample input
            </Button>
            <Button type="button" variant="ghost" onClick={onReset}>
              Reset
            </Button>
          </div>
        </div>
        {selectedSample ? (
          <p className="form-toolbar__note">
            <Badge tone={selectedSample.origin === "synthetic" ? "amber" : "teal"}>
              {selectedSample.origin === "synthetic" ? "Synthetic example" : "Repository sample"}
            </Badge>{" "}
            {selectedSample.description}
          </p>
        ) : null}
      </div>

      <div ref={summaryRef} tabIndex={-1} className="error-summary-anchor">
        {errorNames.length > 0 ? (
          <Alert tone="error" role="alert" title={`Please correct ${pluralize(errorNames.length, "input")} before running the model`}>
            <ul className="error-summary">
              {errorNames.map((name) => (
                <li key={name}>
                  <a
                    href={`#${fieldId(name)}`}
                    onClick={(event) => {
                      event.preventDefault();
                      focusField(name);
                    }}
                  >
                    {byName.get(name)?.label ?? name}
                  </a>
                  : {errors[name]}
                </li>
              ))}
            </ul>
          </Alert>
        ) : null}
      </div>

      {schema.groups.map((group) => (
        <fieldset key={group.id} className="field-group">
          <legend className="field-group__legend">{group.label}</legend>
          {group.description ? <p className="field-group__text">{group.description}</p> : null}
          <div className="field-grid">
            {group.feature_names.map((name) => {
              const feature = byName.get(name);
              if (!feature) return null;
              return (
                <FeatureField
                  key={name}
                  feature={feature}
                  value={values[name] ?? ""}
                  error={errors[name]}
                  onChange={onChange}
                />
              );
            })}
          </div>
        </fieldset>
      ))}

      <div className="form-actions">
        <p className="form-actions__note" aria-live="polite">
          {blank === 0
            ? "All inputs provided."
            : `${pluralize(blank, "blank input")} will be treated as missing and imputed by the saved model pipeline.`}
        </p>
        <Button type="submit" loading={submitting}>
          {submitting ? "Running model\u2026" : "Run research model"}
        </Button>
      </div>
    </form>
  );
});
