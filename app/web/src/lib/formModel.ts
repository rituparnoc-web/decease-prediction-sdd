import type { FeatureDefinition, FeatureInput, SampleInput, SchemaResponse } from "../api/types";
import { formatNumber } from "./format";

/** Raw text of every input, keyed by feature name. An empty string means "left blank". */
export type FormValues = Record<string, string>;
export type FormErrors = Record<string, string>;

const NUMBER_PATTERN = /^[+-]?(\d+(\.\d*)?|\.\d+)$/;

export function emptyValues(schema: SchemaResponse): FormValues {
  return Object.fromEntries(schema.features.map((feature) => [feature.name, ""]));
}

export function valuesFromSample(schema: SchemaResponse, sample: SampleInput): FormValues {
  const values = emptyValues(schema);
  for (const feature of schema.features) {
    const value = sample.features[feature.name];
    if (value !== undefined && value !== null) values[feature.name] = String(value);
  }
  return values;
}

export function isBlank(raw: string | undefined): boolean {
  return raw === undefined || raw.trim() === "";
}

export function countBlank(schema: SchemaResponse, values: FormValues): number {
  return schema.features.filter((feature) => isBlank(values[feature.name])).length;
}

/** Client-side mirror of the backend rules, so users get feedback before submitting. */
export function validateField(feature: FeatureDefinition, raw: string | undefined): string | null {
  if (isBlank(raw)) return null;
  const text = (raw ?? "").trim();
  if (!NUMBER_PATTERN.test(text)) return "Enter a number, or leave this value blank.";
  const value = Number(text);
  if (!Number.isFinite(value)) return "Enter a finite number.";

  if (feature.kind === "choice") {
    return feature.options.some((option) => option.value === value) ? null : "Choose one of the listed options.";
  }
  if (feature.integer && !Number.isInteger(value)) return "Enter a whole number.";
  if (feature.enforce_bounds) {
    const below = feature.minimum !== null && value < feature.minimum;
    const above = feature.maximum !== null && value > feature.maximum;
    if (below || above) {
      return `Enter a value between ${formatNumber(feature.minimum ?? value)} and ${formatNumber(
        feature.maximum ?? value,
      )}, or leave it blank.`;
    }
  }
  return null;
}

export function validateForm(schema: SchemaResponse, values: FormValues): FormErrors {
  const errors: FormErrors = {};
  for (const feature of schema.features) {
    const message = validateField(feature, values[feature.name]);
    if (message) errors[feature.name] = message;
  }
  return errors;
}

/** Features in the saved schema order; blank inputs are sent as null (missing). */
export function toRequestFeatures(schema: SchemaResponse, values: FormValues): Record<string, FeatureInput> {
  const features: Record<string, FeatureInput> = {};
  for (const feature of schema.features) {
    const raw = values[feature.name];
    features[feature.name] = isBlank(raw) ? null : Number((raw ?? "").trim());
  }
  return features;
}

export function fieldId(name: string): string {
  return `field-${name.replace(/[^A-Za-z0-9_-]+/g, "-")}`;
}
