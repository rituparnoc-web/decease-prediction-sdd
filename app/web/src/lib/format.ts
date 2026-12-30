/** Display formatting helpers. All formatting is presentation only; no values are altered. */

export function formatPercent(probability: number, digits = 1): string {
  return `${(probability * 100).toFixed(digits)}%`;
}

export function formatMetric(value: number): string {
  return value.toFixed(3);
}

export function formatCount(value: number | null | undefined): string {
  return value === null || value === undefined ? "n/a" : value.toLocaleString("en-US");
}

export function formatNumber(value: number): string {
  if (Number.isInteger(value)) return String(value);
  return String(Number(value.toPrecision(6)));
}

export function shortHash(hash: string, length = 12): string {
  return hash.length > length ? `${hash.slice(0, length)}\u2026` : hash;
}

/** Option text for a coded choice; the code is appended unless the label already states it. */
export function optionText(label: string, value: number | string): string {
  const clean = label.replace(/\s+/g, " ").trim();
  const states = new RegExp(`\\b(?:code|encoded)\\s+${String(value)}\\b`, "i");
  return states.test(clean) ? clean : `${clean} (${value})`;
}

/** Badge-sized model name: the family before any qualifiers ("Histogram gradient boosting, sigmoid-calibrated..."). */
export function shortModelLabel(label: string): string {
  return label.split(",")[0]?.trim() ?? label;
}

export function pluralize(count: number, singular: string, plural = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

export function titleCase(text: string): string {
  return text.replace(/[_-]+/g, " ").replace(/^\w/, (letter) => letter.toUpperCase());
}
