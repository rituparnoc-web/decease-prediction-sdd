import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { FeatureDefinition, SchemaResponse } from "./api/types";
import {
  TASK_IDS,
  createMockApi,
  errorResponse,
  fixtures,
  renderApp,
  type Handler,
  type MockApi,
} from "./test/helpers";

const NOT_PROVIDED = "Not provided (treated as missing)";

function control(schema: SchemaResponse, name: string): HTMLInputElement | HTMLSelectElement {
  const feature = schema.features.find((item) => item.name === name)!;
  return screen.getByRole(feature.kind === "choice" ? "combobox" : "textbox", { name: feature.label }) as
    | HTMLInputElement
    | HTMLSelectElement;
}

async function openTask(taskId: string, api: MockApi = createMockApi()) {
  const view = renderApp(`#/inference/${taskId}`, api);
  const form = await screen.findByRole("form", { name: "Model inputs" });
  return { ...view, form, schema: fixtures.schema(taskId), user: userEvent.setup() };
}

/** A handler that holds back POST /api/predict until released. */
function gatePredictions(): { handler: Handler; release: () => void } {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  return {
    release,
    handler: async (request) => {
      if (request.method === "POST") await gate;
      return undefined;
    },
  };
}

describe("task selection", () => {
  it("asks for a task first and lists all six, none selected", async () => {
    renderApp("#/inference");
    expect(await screen.findByRole("heading", { name: "Select a task to begin" })).toBeInTheDocument();
    const radios = within(screen.getByRole("group", { name: "Classification task" })).getAllByRole("radio");
    expect(radios).toHaveLength(6);
    expect(radios.every((radio) => !(radio as HTMLInputElement).checked)).toBe(true);
    expect(screen.queryByRole("form", { name: "Model inputs" })).not.toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Legacy benchmark datasets" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "BRFSS 2024 self-reported cohorts" })).toBeInTheDocument();
  });

  it("loads the task's own form when a task is chosen and keeps tasks separate", async () => {
    const user = userEvent.setup();
    const api = createMockApi();
    renderApp("#/inference", api);
    await screen.findByRole("heading", { name: "Select a task to begin" });

    const brfss = screen.getByRole("group", { name: "BRFSS 2024 self-reported cohorts" });
    await user.click(within(brfss).getByRole("radio", { name: /^Diabetes/ }));
    expect(window.location.hash).toBe("#/inference/brfss-diabetes");
    expect(await screen.findByRole("heading", { level: 2, name: "Diabetes" })).toBeInTheDocument();
    expect(await screen.findByRole("textbox", { name: "Age" })).toBeInTheDocument();
    expect(screen.getByText("Target definition").nextElementSibling).toHaveTextContent(/DIABETE4 mapped to a binary target/);
    expect(screen.getByText("Population").nextElementSibling).toHaveTextContent(/2024 BRFSS survey respondents/);

    const legacy = screen.getByRole("group", { name: "Legacy benchmark datasets" });
    await user.click(within(legacy).getByRole("radio", { name: /^Chronic kidney disease/ }));
    expect(await screen.findByRole("combobox", { name: "Specific gravity" })).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Age" })).not.toBeInTheDocument();
    expect(api.requests.filter((request) => request.url.endsWith("/schema")).map((request) => request.url)).toEqual([
      "/api/tasks/brfss-diabetes/schema",
      "/api/tasks/legacy-kidney/schema",
    ]);
  });

  it("warns about an unknown task address without crashing", async () => {
    renderApp("#/inference/not-a-task");
    expect(await screen.findByText("That task is not available")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Select a task to begin" })).toBeInTheDocument();
  });
});

describe.each(TASK_IDS)("schema-driven form: %s", (taskId) => {
  it("renders exactly the saved schema's features with labelled, typed controls", async () => {
    const { form, schema } = await openTask(taskId);
    const rendered = [...form.querySelectorAll<HTMLElement>("[data-field]")].map((node) => node.dataset.field);
    expect([...rendered].sort()).toEqual(schema.features.map((feature) => feature.name).sort());
    expect(rendered).toHaveLength(schema.feature_count);

    for (const feature of schema.features) {
      const element = control(schema, feature.name);
      expect(element.id).toBe(`field-${feature.name.replace(/[^A-Za-z0-9_-]+/g, "-")}`);
      expect(element.getAttribute("aria-describedby")).toContain(`${element.id}-description`);
      if (feature.kind === "choice") {
        const select = element as HTMLSelectElement;
        expect(select.tagName).toBe("SELECT");
        expect([...select.options].map((option) => option.value)).toEqual(
          ["", ...feature.options.map((option) => String(option.value))],
        );
        expect(select.options[0]!.text).toBe(NOT_PROVIDED);
        expect(select.value).toBe("");
      } else {
        expect(element.tagName).toBe("INPUT");
        expect(element).toHaveValue("");
        expect(element).toHaveAttribute("inputmode", feature.integer ? "numeric" : "decimal");
      }
    }
  });
});

describe("sample inputs", () => {
  it("loads a labelled sample into every field and resets to blank", async () => {
    const { schema, user } = await openTask("legacy-heart");
    expect(document.querySelector(".form-toolbar__note")).toHaveTextContent("Repository sample");
    expect(screen.getByText(/14 blank inputs/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    const sample = schema.samples[0]!;
    for (const feature of schema.features) {
      expect(control(schema, feature.name)).toHaveValue(String(sample.features[feature.name]));
    }
    expect(screen.getByText("All inputs provided.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Reset" }));
    for (const feature of schema.features) expect(control(schema, feature.name)).toHaveValue("");
    expect(screen.getByText(/14 blank inputs/)).toBeInTheDocument();
  });

  it("lets the presenter pick between several samples and labels synthetic ones", async () => {
    const { schema, user } = await openTask("brfss-diabetes");
    expect(screen.getByText("Synthetic example")).toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Sample input" }), "synthetic-b");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));

    const sample = schema.samples.find((item) => item.id === "synthetic-b")!;
    expect(control(schema, "_AGE80")).toHaveValue(String(sample.features["_AGE80"]));
    expect(control(schema, "GENHLTH")).toHaveValue(String(sample.features["GENHLTH"]));
  });

  it("does not bypass validation: edited sample values are still checked", async () => {
    const { schema, user } = await openTask("brfss-diabetes");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    const age = control(schema, "_AGE80");
    await user.clear(age);
    await user.type(age, "17");
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Please correct 1 input before running the model");
  });
});

describe("input validation", () => {
  it("summarises client-side errors, focuses the summary and blocks the request", async () => {
    const api = createMockApi();
    const { schema, user } = await openTask("brfss-diabetes", api);
    await user.type(control(schema, "_AGE80"), "17");
    await user.type(control(schema, "PHYSHLTH"), "abc");
    await user.click(screen.getByRole("button", { name: "Run research model" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Please correct 2 inputs before running the model");
    expect(within(alert).getByRole("link", { name: "Age" })).toBeInTheDocument();
    expect(alert).toHaveTextContent("Enter a value between 18 and 80, or leave it blank.");
    expect(alert).toHaveTextContent("Enter a number, or leave this value blank.");
    await waitFor(() => expect(document.querySelector(".error-summary-anchor")).toHaveFocus());
    expect(api.predictBodies()).toHaveLength(0);

    const age = control(schema, "_AGE80");
    expect(age).toHaveAttribute("aria-invalid", "true");
    expect(age.getAttribute("aria-describedby")).toContain("field-_AGE80-error");
    expect(document.getElementById("field-_AGE80-error")).toHaveTextContent("Enter a value between 18 and 80");
    expect(age.closest("[data-field]")).toHaveClass("field--invalid");
  });

  it("moves focus to the field from the summary link and clears the error on edit", async () => {
    const { schema, user } = await openTask("brfss-diabetes");
    await user.type(control(schema, "_AGE80"), "17");
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    const alert = await screen.findByRole("alert");

    await user.click(within(alert).getByRole("link", { name: "Age" }));
    expect(control(schema, "_AGE80")).toHaveFocus();

    await user.type(control(schema, "_AGE80"), "{Backspace}{Backspace}45");
    expect(control(schema, "_AGE80")).toHaveValue("45");
    expect(control(schema, "_AGE80")).not.toHaveAttribute("aria-invalid");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("explains the blank-input policy before submission", async () => {
    const { schema, user } = await openTask("brfss-diabetes");
    expect(screen.getByText("15 blank inputs will be treated as missing and imputed by the saved model pipeline.")).toBeInTheDocument();
    await user.type(control(schema, "_AGE80"), "40");
    expect(screen.getByText(/^14 blank inputs/)).toBeInTheDocument();
  });

  it("explains coded options and shows the model input code once chosen", async () => {
    const { schema, user } = await openTask("legacy-heart");
    const sex = control(schema, "sex") as HTMLSelectElement;
    const feature = schema.features.find((item) => item.name === "sex") as FeatureDefinition;
    expect(sex.closest("[data-field]")).toHaveTextContent("Model input code is shown once an option is chosen");
    await user.selectOptions(sex, String(feature.options[0]!.value));
    expect(sex.closest("[data-field]")).toHaveTextContent(`Model input code: ${feature.options[0]!.value}`);
    for (const option of [...sex.options].slice(1)) expect(option.text.length).toBeGreaterThan(2);
  });
});

describe("prediction submission", () => {
  it("posts features in saved schema order and renders the BRFSS result with its threshold", async () => {
    const api = createMockApi();
    const { schema, user } = await openTask("brfss-diabetes", api);
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));

    const heading = await screen.findByRole("heading", { name: "Model classification" });
    const bodies = api.predictBodies();
    expect(bodies).toHaveLength(1);
    expect(bodies[0]!.task_id).toBe("brfss-diabetes");
    expect(Object.keys(bodies[0]!.features)).toEqual(schema.features.map((feature) => feature.name));
    expect(bodies[0]!.features).toEqual(
      Object.fromEntries(schema.features.map((feature) => [feature.name, schema.samples[0]!.features[feature.name]])),
    );

    await waitFor(() => expect(heading).toHaveFocus());
    const result = screen.getByRole("article");
    expect(result).toHaveTextContent("Research model output");
    expect(result).toHaveTextContent("Class 0");
    expect(result).toHaveTextContent("No self-reported diabetes");
    expect(result).toHaveTextContent("Encoded class 0");
    expect(result).toHaveTextContent("Threshold applied");

    const bars = within(result).getByRole("list", { name: "Estimated class probability" });
    expect(within(bars).getAllByRole("listitem")).toHaveLength(2);
    expect(bars).toHaveTextContent("96.6%");
    expect(bars).toHaveTextContent("3.4%");
    expect(bars).toHaveTextContent("Predicted");
    expect(result).toHaveTextContent(
      "Decision threshold for Class 1: 23.35%. Class 1 probability is below it.",
    );
    expect(result).toHaveTextContent("Not a clinical diagnosis");
    expect(result).toHaveTextContent(fixtures.prediction("brfss-diabetes").disclaimer);
  });

  it("sends blank inputs as null and numbers as numbers", async () => {
    const api = createMockApi();
    const { schema, user } = await openTask("brfss-diabetes", api);
    await user.type(control(schema, "_AGE80"), " 52 ");
    await user.type(control(schema, "_BMI5"), "27.4");
    await user.selectOptions(control(schema, "GENHLTH"), "3");
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("heading", { name: "Model classification" });

    const features = api.predictBodies()[0]!.features;
    expect(features["_AGE80"]).toBe(52);
    expect(features["_BMI5"]).toBe(27.4);
    expect(features["GENHLTH"]).toBe(3);
    expect(features["PHYSHLTH"]).toBeNull();
    expect(Object.values(features).filter((value) => value === null)).toHaveLength(schema.feature_count - 3);
  });

  it("shows every class for the five-class legacy heart task, with the model limitation", async () => {
    const { user } = await openTask("legacy-heart");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    const result = await screen.findByRole("article");

    const bars = within(result).getByRole("list", { name: "Estimated class probability" });
    expect(within(bars).getAllByRole("listitem")).toHaveLength(5);
    expect(bars).toHaveTextContent("Heart disease severity 4");
    expect(result).toHaveTextContent("Default decision rule");
    expect(result).not.toHaveTextContent("Decision threshold for");
    const limitations = within(result).getByRole("heading", { name: "Model limitations" }).closest("section")!;
    expect(limitations).toHaveTextContent(/minority|support/i);
  });

  it("uses cautious wording and never labels a result as healthy, diseased or a risk score", async () => {
    const { user } = await openTask("legacy-kidney");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    const result = await screen.findByRole("article");
    expect(result).toHaveTextContent("Estimated class probability");
    expect(result).toHaveTextContent("Model classification");
    expect(result).not.toHaveTextContent(/\bhealthy\b|\bdiseased\b|risk score|your risk|probability of disease/i);
  });

  it("exposes model and evaluation context in a disclosure", async () => {
    const { user } = await openTask("brfss-diabetes");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    const result = await screen.findByRole("article");

    const summary = within(result).getByText("Model and evaluation context");
    const details = summary.closest("details")!;
    expect(details).not.toHaveAttribute("open");
    await user.click(summary);
    expect(details).toHaveAttribute("open");
    const context = fixtures.prediction("brfss-diabetes").evaluation_context!;
    expect(details).toHaveTextContent("Historical evaluation on the test split");
    expect(details).toHaveTextContent(context.metrics[0]!.label);
    expect(details).toHaveTextContent("selected_pipeline.joblib");
  });

  it("shows a loading state while the model runs and blocks a second submission", async () => {
    const { handler, release } = gatePredictions();
    const api = createMockApi(handler);
    const { user } = await openTask("brfss-diabetes", api);
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));

    const button = await screen.findByRole("button", { name: /Running model/ });
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute("aria-busy", "true");
    expect(screen.getByText("Running the saved research model\u2026")).toBeInTheDocument();
    expect(screen.getByText(/first BRFSS run loads the reference data/)).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Model output" })).toHaveAttribute("aria-busy", "true");

    release();
    expect(await screen.findByRole("heading", { name: "Model classification" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run research model" })).toBeEnabled();
    expect(api.predictBodies()).toHaveLength(1);
  });

  it("does not show the first-run note for legacy tasks", async () => {
    const { handler, release } = gatePredictions();
    const { user } = await openTask("legacy-diabetes", createMockApi(handler));
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("button", { name: /Running model/ });
    expect(screen.queryByText(/first BRFSS run/)).not.toBeInTheDocument();
    release();
    await screen.findByRole("heading", { name: "Model classification" });
  });

  it("marks a result as outdated once the inputs change, and clears it on reset", async () => {
    const { schema, user } = await openTask("legacy-diabetes");
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("heading", { name: "Model classification" });
    expect(screen.queryByText("Inputs changed since this result")).not.toBeInTheDocument();

    const glucose = screen.getByRole("textbox", { name: schema.features[1]!.label });
    await user.type(glucose, "1");
    expect(await screen.findByText("Inputs changed since this result")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Reset" }));
    expect(screen.getByRole("heading", { name: "No result yet" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Model classification" })).not.toBeInTheDocument();
  });
});

describe("server errors during prediction", () => {
  const sampleRun = async (api: MockApi, taskId = "brfss-diabetes") => {
    const view = await openTask(taskId, api);
    await view.user.click(screen.getByRole("button", { name: "Load sample input" }));
    await view.user.click(screen.getByRole("button", { name: "Run research model" }));
    return view;
  };

  it("maps server-side validation errors onto the matching fields", async () => {
    const api = createMockApi((request) =>
      request.method === "POST"
        ? errorResponse(422, "validation_error", "Some inputs are not valid.", [
            { field: "_BMI5", code: "out_of_range", message: "Body mass index must be between 10 and 99.99." },
            { field: "unknown_field", code: "unknown_feature", message: "Not part of the schema." },
          ])
        : undefined,
    );
    const { schema } = await sampleRun(api);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Please correct 1 input before running the model");
    expect(document.getElementById("field-_BMI5-error")).toHaveTextContent("Body mass index must be between 10 and 99.99.");
    expect(control(schema, "_BMI5")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("heading", { name: "No result yet" })).toBeInTheDocument();
  });

  it("explains a missing model artifact and allows a retry that succeeds", async () => {
    let failures = 1;
    const api = createMockApi((request) =>
      request.method === "POST" && failures-- > 0
        ? errorResponse(503, "missing_artifact", "The saved model for this task could not be found.")
        : undefined,
    );
    const { user } = await sampleRun(api);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Saved model not available");
    expect(alert).toHaveTextContent("The saved model for this task could not be found.");
    expect(alert).not.toHaveTextContent(/[A-Z]:\\|\/models\/|traceback/i);

    await user.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Model classification" })).toBeInTheDocument();
    expect(api.predictBodies()).toHaveLength(2);
  });

  it("explains an unreachable server while keeping the entered values", async () => {
    const api = createMockApi((request) => {
      if (request.method === "POST") throw new TypeError("Failed to fetch");
      return undefined;
    });
    const { schema } = await sampleRun(api);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Playground server unavailable");
    expect(control(schema, "_AGE80")).toHaveValue(String(schema.samples[0]!.features["_AGE80"]));
  });

  it("reports an unexpected server error without internal details", async () => {
    const api = createMockApi((request) =>
      request.method === "POST"
        ? errorResponse(500, "internal_error", "The server could not complete the request.")
        : undefined,
    );
    await sampleRun(api, "legacy-kidney");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Unexpected server error");
    expect(alert).toHaveTextContent("The server could not complete the request.");
  });

  it("offers a retry when the input form itself cannot be loaded", async () => {
    let failures = 1;
    const api = createMockApi((request) =>
      request.url.endsWith("/schema") && failures-- > 0
        ? errorResponse(503, "schema_mismatch", "The saved feature schema could not be verified.")
        : undefined,
    );
    renderApp("#/inference/brfss-kidney", api);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Model schema mismatch");

    await userEvent.setup().click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("form", { name: "Model inputs" })).toBeInTheDocument();
  });

  it("shows a loading skeleton while the form schema is requested", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const api = createMockApi(async (request) => {
      if (request.url.endsWith("/schema")) await gate;
      return undefined;
    });
    renderApp("#/inference/legacy-diabetes", api);
    expect(await screen.findByRole("status", { name: "Loading the input form for this task" })).toBeInTheDocument();
    release();
    expect(await screen.findByRole("form", { name: "Model inputs" })).toBeInTheDocument();
  });
});
