import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { createMockApi, errorResponse, fixtures, renderApp, TASK_IDS } from "../test/helpers";

describe("model information", () => {
  it("documents a threshold-based BRFSS serving model from saved metadata", async () => {
    renderApp("#/models/brfss-diabetes");
    const metadata = fixtures.metadata("brfss-diabetes");

    expect(
      await screen.findByRole("heading", { level: 2, name: "Diabetes (BRFSS 2024 self-reported cohorts)" }),
    ).toBeInTheDocument();
    expect(document.title).toBe("Model Information \u00b7 Disease Classification Research Playground");

    const dataset = screen.getByRole("region", { name: "Dataset and target" });
    expect(dataset).toHaveTextContent("brfss_diabetes");
    expect(dataset).toHaveTextContent("441,934");
    expect(within(dataset).getByRole("table", { name: "Class distribution in the prepared dataset" })).toBeInTheDocument();

    const model = screen.getByRole("region", { name: "Serving model" });
    expect(model).toHaveTextContent("selected_pipeline.joblib");
    expect(model).toHaveTextContent("Serving model");
    expect(model).toHaveTextContent(metadata.model.artifact_sha256.slice(0, 16));

    const rule = screen.getByRole("region", { name: "Decision rule and threshold" });
    expect(rule).toHaveTextContent("Validation-selected threshold");
    expect(rule).toHaveTextContent((metadata.threshold_policy.value as number).toFixed(4));

    const evaluation = screen.getByRole("region", { name: "Historical research evaluation" });
    expect(evaluation).toHaveTextContent(/not comparable with other tasks/i);
    expect(within(evaluation).getAllByRole("region", { name: "Confusion matrix, validation split" }).length).toBeGreaterThan(0);
    expect(within(evaluation).getAllByRole("region", { name: "Confusion matrix, test split" }).length).toBeGreaterThan(0);

    expect(screen.getByRole("region", { name: "Known limitations" })).toHaveTextContent("self-reported prior diagnosis");
    expect(screen.getByRole("link", { name: "Run this model" })).toHaveAttribute("href", "#/inference/brfss-diabetes");
  });

  it("lists the saved feature schema in saved order with keyboard-reachable scrolling", async () => {
    renderApp("#/models/brfss-heart");
    const schema = fixtures.schema("brfss-heart");
    const region = await screen.findByRole("region", { name: "Model input features" });
    expect(region).toHaveAttribute("tabindex", "0");

    const rows = within(region).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(schema.feature_count);
    expect(rows.map((row) => within(row).getAllByRole("cell")[0]!.textContent)).toEqual(
      schema.features.map((feature) => String(feature.position)),
    );
    expect(rows.map((row) => within(row).getByRole("rowheader").textContent)).toEqual(
      schema.features.map((feature) => feature.name),
    );
    expect(screen.getByRole("region", { name: "Input feature schema" })).toHaveTextContent(/excluded/i);
  });

  it("describes the five-class legacy heart distribution without a threshold", async () => {
    renderApp("#/models/legacy-heart");
    const dataset = await screen.findByRole("region", { name: "Dataset and target" });
    const table = within(dataset).getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(6);
    expect(table).toHaveTextContent("Heart disease severity 4");

    const rule = screen.getByRole("region", { name: "Decision rule and threshold" });
    expect(rule).toHaveTextContent("Saved pipeline default");
    expect(screen.getByRole("region", { name: "Calibration" })).toHaveTextContent(
      "No probability-calibration analysis is recorded for this model.",
    );
  });

  it("separates serving models from candidates and never ranks tasks against each other", async () => {
    renderApp("#/models/legacy-kidney");
    await screen.findByRole("heading", { level: 2, name: "Chronic kidney disease (Legacy benchmark datasets)" });
    expect(screen.getByText("Serving models only")).toBeInTheDocument();
    expect(document.body).toHaveTextContent(/experimental candidates .* are research outputs, not served/i);
    expect(document.body).not.toHaveTextContent(/leaderboard|best model|ranked|ranking/i);
    expect(screen.getByRole("region", { name: "Known limitations" })).toHaveTextContent(/clinical reliability/i);
  });

  it("falls back to the first available task and switches tasks with one request each", async () => {
    const user = userEvent.setup();
    const api = createMockApi();
    renderApp("#/models", api);
    expect(await screen.findByRole("heading", { level: 2, name: "Diabetes (Legacy benchmark datasets)" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Dataset and target" })).toHaveTextContent(
      fixtures.metadata("legacy-diabetes").dataset.id,
    );

    const brfss = screen.getByRole("group", { name: "BRFSS 2024 self-reported cohorts" });
    await user.click(within(brfss).getByRole("radio", { name: "Kidney disease" }));
    expect(window.location.hash).toBe("#/models/brfss-kidney");
    expect(await screen.findByRole("region", { name: "Dataset and target" })).toHaveTextContent("brfss_kidney");

    const metadataRequests = api.requests.filter((request) => request.url.endsWith("/metadata")).map((request) => request.url);
    expect(metadataRequests).toEqual(["/api/tasks/legacy-diabetes/metadata", "/api/tasks/brfss-kidney/metadata"]);
  });

  it("explains a metadata failure and retries", async () => {
    const user = userEvent.setup();
    let failures = 1;
    const api = createMockApi((request) =>
      request.url.endsWith("/metadata") && failures-- > 0
        ? errorResponse(503, "missing_artifact", "The saved model for this task could not be found.")
        : undefined,
    );
    renderApp("#/models/legacy-diabetes", api);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Saved model not available");
    await user.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("region", { name: "Serving model" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it.each(TASK_IDS)("renders complete metadata for %s", async (taskId) => {
    renderApp(`#/models/${taskId}`);
    for (const name of ["Dataset and target", "Serving model", "Decision rule and threshold", "Input feature schema", "Known limitations"]) {
      expect(await screen.findByRole("region", { name })).toBeInTheDocument();
    }
    expect(screen.getByRole("region", { name: "Model input features" })).toBeInTheDocument();
    expect(document.body).toHaveTextContent(fixtures.metadata(taskId).disclaimer);
  });
});
