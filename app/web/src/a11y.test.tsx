import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { TASK_IDS, axeViolations, createMockApi, errorResponse, renderApp } from "./test/helpers";

// axe-core runs in jsdom without layout, so colour contrast is excluded here and was checked from the design tokens.
describe("accessibility (axe-core)", () => {
  it("has no violations on the overview", async () => {
    const { container } = renderApp("#/");
    await screen.findByRole("heading", { level: 1, name: "Disease Classification Research Playground" });
    expect(await axeViolations(container)).toEqual([]);
  });

  it("has no violations on the about page", async () => {
    const { container } = renderApp("#/about");
    await screen.findByRole("heading", { name: "Research objective" });
    expect(await axeViolations(container)).toEqual([]);
  });

  it("has no violations on the empty inference page", async () => {
    const { container } = renderApp("#/inference");
    await screen.findByRole("heading", { name: "Select a task to begin" });
    expect(await axeViolations(container)).toEqual([]);
  });

  it.each(TASK_IDS)("has no violations on the %s form and model information", async (taskId) => {
    const form = renderApp(`#/inference/${taskId}`);
    await screen.findByRole("form", { name: "Model inputs" });
    expect(await axeViolations(form.container)).toEqual([]);
    form.unmount();

    const info = renderApp(`#/models/${taskId}`);
    await screen.findByRole("region", { name: "Known limitations" });
    expect(await axeViolations(info.container)).toEqual([]);
  });

  it("has no violations with validation errors and with a result shown", async () => {
    const user = userEvent.setup();
    const { container } = renderApp("#/inference/brfss-diabetes");
    await screen.findByRole("form", { name: "Model inputs" });

    await user.type(screen.getByRole("textbox", { name: "Age" }), "17");
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("alert");
    expect(await axeViolations(container)).toEqual([]);

    await user.click(screen.getByRole("button", { name: "Reset" }));
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("heading", { name: "Model classification" });
    expect(await axeViolations(container)).toEqual([]);
  });

  it("has no violations with the dark theme selected", async () => {
    const user = userEvent.setup();
    const { container } = renderApp("#/inference/brfss-diabetes");
    await screen.findByRole("form", { name: "Model inputs" });
    await user.click(screen.getByRole("radio", { name: "Dark" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(await axeViolations(container)).toEqual([]);
  });

  it("has no violations in the server-error states", async () => {
    const down = createMockApi(() => {
      throw new TypeError("Failed to fetch");
    });
    const unavailable = renderApp("#/", down);
    await screen.findByRole("alert");
    expect(await axeViolations(unavailable.container)).toEqual([]);
    unavailable.unmount();

    const user = userEvent.setup();
    const missing = renderApp(
      "#/inference/legacy-diabetes",
      createMockApi((request) =>
        request.method === "POST" ? errorResponse(503, "missing_artifact", "The saved model could not be found.") : undefined,
      ),
    );
    await screen.findByRole("form", { name: "Model inputs" });
    await user.click(screen.getByRole("button", { name: "Load sample input" }));
    await user.click(screen.getByRole("button", { name: "Run research model" }));
    await screen.findByRole("alert");
    expect(await axeViolations(missing.container)).toEqual([]);
  });
});

describe("keyboard behaviour", () => {
  it("runs a full demonstration using only the keyboard", async () => {
    const user = userEvent.setup();
    renderApp("#/inference/legacy-diabetes");
    await screen.findByRole("form", { name: "Model inputs" });

    const load = screen.getByRole("button", { name: "Load sample input" });
    load.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByText("All inputs provided.")).toBeInTheDocument();

    const run = screen.getByRole("button", { name: "Run research model" });
    run.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("heading", { name: "Model classification" })).toBeInTheDocument();
  });

  it("toggles a field note from the keyboard and exposes its state", async () => {
    const user = userEvent.setup();
    renderApp("#/inference/brfss-diabetes");
    await screen.findByRole("form", { name: "Model inputs" });
    const toggle = screen.getAllByRole("button", { name: /^Show note:/ })[0]!;
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    toggle.focus();
    await user.keyboard("{Enter}");
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveAccessibleName(/^Hide note:/);
    const panel = document.getElementById(toggle.getAttribute("aria-controls")!)!;
    expect(panel).toBeVisible();
  });
});
