import type { ChangeEvent, ReactNode } from "react";
import type { FeatureDefinition } from "../api/types";
import { fieldId } from "../lib/formModel";
import { formatNumber, optionText } from "../lib/format";
import { InfoToggle } from "./ui";

interface FieldProps {
  feature: FeatureDefinition;
  value: string;
  error: string | undefined;
  onChange: (name: string, value: string) => void;
}

// Selects with option labels longer than this span the full row so the chosen label stays readable.
const LONG_OPTION_LENGTH = 30;

function rangeHint(feature: FeatureDefinition): string | null {
  const { minimum, maximum, observed } = feature;
  if (feature.enforce_bounds && minimum !== null && maximum !== null) {
    return `Allowed range ${formatNumber(minimum)} to ${formatNumber(maximum)}`;
  }
  if (observed) {
    return `Seen in the research data: ${formatNumber(observed.min)} to ${formatNumber(observed.max)}`;
  }
  return null;
}

function FieldFrame({
  feature,
  error,
  hint,
  wide = false,
  children,
}: {
  feature: FeatureDefinition;
  error: string | undefined;
  hint: string | null;
  wide?: boolean;
  children: (describedBy: string) => ReactNode;
}) {
  const id = fieldId(feature.name);
  const descriptionId = `${id}-description`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [descriptionId, hint ? hintId : null, error ? errorId : null].filter(Boolean).join(" ");
  const note = [feature.value_note, feature.caution].filter(Boolean).join(" ");
  const className = ["field", error ? "field--invalid" : "", wide ? "field--wide" : ""].filter(Boolean).join(" ");

  return (
    <div className={className} data-field={feature.name}>
      <div className="field__label-row">
        <label htmlFor={id} className="field__label">
          {feature.label}
        </label>
        <code className="field__name" title="Feature name in the saved schema">
          {feature.name}
        </code>
        {note ? <InfoToggle label={feature.label}>{note}</InfoToggle> : null}
      </div>
      <p id={descriptionId} className="field__description">
        {feature.description}
      </p>
      {children(describedBy)}
      {hint ? (
        <p id={hintId} className="field__hint">
          {hint}
        </p>
      ) : null}
      {error ? (
        <p id={errorId} className="field__error">
          <span aria-hidden="true">&#9888; </span>
          {error}
        </p>
      ) : null}
    </div>
  );
}

export function NumberField({ feature, value, error, onChange }: FieldProps) {
  const id = fieldId(feature.name);
  const hint = rangeHint(feature);
  return (
    <FieldFrame feature={feature} error={error} hint={hint}>
      {(describedBy) => (
        <div className="field__control">
          <input
            id={id}
            name={feature.name}
            type="text"
            inputMode={feature.integer ? "numeric" : "decimal"}
            autoComplete="off"
            spellCheck={false}
            value={value}
            placeholder="Leave blank if unknown"
            aria-invalid={error ? true : undefined}
            aria-describedby={describedBy}
            onChange={(event: ChangeEvent<HTMLInputElement>) => onChange(feature.name, event.target.value)}
          />
          {feature.unit ? <span className="field__unit">{feature.unit}</span> : null}
        </div>
      )}
    </FieldFrame>
  );
}

export function ChoiceField({ feature, value, error, onChange }: FieldProps) {
  const id = fieldId(feature.name);
  const selected = feature.options.find((option) => String(option.value) === value.trim());
  const hint = selected ? `Model input code: ${selected.value}` : "Model input code is shown once an option is chosen";
  const wide = feature.options.some((option) => option.label.length > LONG_OPTION_LENGTH);
  return (
    <FieldFrame feature={feature} error={error} hint={hint} wide={wide}>
      {(describedBy) => (
        <div className="field__control field__control--select">
          <select
            id={id}
            name={feature.name}
            value={selected ? String(selected.value) : ""}
            aria-invalid={error ? true : undefined}
            aria-describedby={describedBy}
            onChange={(event: ChangeEvent<HTMLSelectElement>) => onChange(feature.name, event.target.value)}
          >
            <option value="">Not provided (treated as missing)</option>
            {feature.options.map((option) => (
              <option key={option.value} value={String(option.value)}>
                {optionText(option.label, option.value)}
              </option>
            ))}
          </select>
        </div>
      )}
    </FieldFrame>
  );
}

export function FeatureField(props: FieldProps) {
  return props.feature.kind === "choice" ? <ChoiceField {...props} /> : <NumberField {...props} />;
}
