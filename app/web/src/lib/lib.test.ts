import { describe, expect, it } from "vitest";
import {
  countBlank,
  emptyValues,
  fieldId,
  toRequestFeatures,
  validateField,
  validateForm,
  valuesFromSample,
} from "./formModel";
import { formatPercent, optionText, shortHash, shortModelLabel } from "./format";
import { hrefFor, parseHash } from "./route";
import { fixtures } from "../test/helpers";

describe("route", () => {
  it("parses pages and task ids from the hash", () => {
    expect(parseHash("")).toEqual({ page: "overview", taskId: null });
    expect(parseHash("#/inference/brfss-diabetes")).toEqual({ page: "inference", taskId: "brfss-diabetes" });
    expect(parseHash("#/models/legacy-kidney")).toEqual({ page: "models", taskId: "legacy-kidney" });
    expect(parseHash("#/about/anything")).toEqual({ page: "about", taskId: null });
  });

  it("ignores unknown pages and malformed task ids", () => {
    expect(parseHash("#/nope")).toEqual({ page: "overview", taskId: null });
    expect(parseHash("#/inference/../../etc")).toEqual({ page: "inference", taskId: null });
    expect(parseHash("#/inference/<script>")).toEqual({ page: "inference", taskId: null });
  });

  it("round-trips through hrefFor", () => {
    expect(hrefFor("overview")).toBe("#/");
    expect(hrefFor("inference", "legacy-heart")).toBe("#/inference/legacy-heart");
    expect(hrefFor("models")).toBe("#/models");
    expect(parseHash(hrefFor("models", "brfss-kidney"))).toEqual({ page: "models", taskId: "brfss-kidney" });
  });
});

describe("format", () => {
  it("shortens model labels to the family name", () => {
    expect(shortModelLabel("Histogram gradient boosting, sigmoid-calibrated, with healthcare-access features")).toBe(
      "Histogram gradient boosting",
    );
    expect(shortModelLabel("Logistic regression (baseline)")).toBe("Logistic regression (baseline)");
  });

  it("appends the model code to an option only when the label does not state it", () => {
    expect(optionText("< 12  (code 8)", 8)).toBe("< 12 (code 8)");
    expect(optionText("Encoded 0", 0)).toBe("Encoded 0");
    expect(optionText("Female", 2)).toBe("Female (2)");
    expect(optionText("Age 8 to 12", 8)).toBe("Age 8 to 12 (8)");
  });

  it("formats probabilities and hashes for display only", () => {
    expect(formatPercent(0.5738)).toBe("57.4%");
    expect(formatPercent(0.23353865, 2)).toBe("23.35%");
    expect(shortHash("abcdef0123456789", 8)).toBe("abcdef01\u2026");
    expect(shortHash("abc", 8)).toBe("abc");
  });
});

describe("form model", () => {
  const schema = fixtures.schema("brfss-diabetes");
  const byName = (name: string) => schema.features.find((feature) => feature.name === name)!;

  it("starts blank and loads a sample in schema order", () => {
    const blank = emptyValues(schema);
    expect(Object.keys(blank)).toEqual(schema.features.map((feature) => feature.name));
    expect(countBlank(schema, blank)).toBe(schema.features.length);

    const sample = schema.samples[0]!;
    const values = valuesFromSample(schema, sample);
    expect(countBlank(schema, values)).toBe(0);
    expect(validateForm(schema, values)).toEqual({});
  });

  it("sends features in the saved schema order and blanks as null", () => {
    const values = valuesFromSample(schema, schema.samples[0]!);
    const reversed = Object.fromEntries(Object.entries(values).reverse());
    reversed[schema.features[2]!.name] = "  ";
    const features = toRequestFeatures(schema, reversed);
    expect(Object.keys(features)).toEqual(schema.features.map((feature) => feature.name));
    expect(features[schema.features[2]!.name]).toBeNull();
    expect(features[schema.features[0]!.name]).toBe(schema.samples[0]!.features[schema.features[0]!.name]);
  });

  it("treats blank as missing and rejects non-numeric text", () => {
    const age = byName("_AGE80");
    expect(validateField(age, "")).toBeNull();
    expect(validateField(age, "   ")).toBeNull();
    expect(validateField(age, "abc")).toMatch(/number/i);
    expect(validateField(age, "1e3")).toMatch(/number/i);
    expect(validateField(age, "NaN")).toMatch(/number/i);
  });

  it("enforces the verified BRFSS bounds and whole numbers", () => {
    const age = byName("_AGE80");
    expect(age.enforce_bounds).toBe(true);
    expect(validateField(age, "17")).toMatch(/between 18 and 80/);
    expect(validateField(age, "81")).toMatch(/between 18 and 80/);
    expect(validateField(age, "18")).toBeNull();
    expect(validateField(age, "80")).toBeNull();
    if (age.integer) expect(validateField(age, "40.5")).toMatch(/whole number/i);
  });

  it("only accepts listed options for coded choices", () => {
    const sex = schema.features.find((feature) => feature.kind === "choice")!;
    const valid = String(sex.options[0]!.value);
    expect(validateField(sex, valid)).toBeNull();
    expect(validateField(sex, "9999")).toMatch(/listed options/i);
  });

  it("builds stable DOM ids", () => {
    expect(fieldId("_AGE80")).toBe("field-_AGE80");
    expect(fieldId("a b.c")).toBe("field-a-b-c");
  });
});
