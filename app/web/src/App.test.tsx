import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { TASK_IDS, createMockApi, errorResponse, fixtures, renderApp } from "./test/helpers";

describe("application shell and overview", () => {
  it("renders the dashboard with six tasks grouped by dataset family", async () => {
    renderApp("#/");

    expect(
      await screen.findByRole("heading", { level: 1, name: "Disease Classification Research Playground" }),
    ).toBeInTheDocument();
    expect(document.title).toBe("Disease Classification Research Playground");

    const tasks = await screen.findByRole("heading", { name: "Classification tasks" });
    const section = tasks.closest("section")!;
    expect(within(section).getByRole("heading", { name: "Legacy benchmark datasets" })).toBeInTheDocument();
    expect(within(section).getByRole("heading", { name: "BRFSS 2024 self-reported cohorts" })).toBeInTheDocument();
    expect(within(section).getAllByRole("link", { name: /^Run / })).toHaveLength(6);
    expect(within(section).getAllByRole("link", { name: /^Model information for / })).toHaveLength(6);

    const glance = screen.getByRole("complementary", { name: "At a glance" });
    expect(within(glance).getByText("Serving tasks").nextElementSibling).toHaveTextContent("6");
    expect(within(glance).getByText("Dataset families").nextElementSibling).toHaveTextContent("2");
  });

  it("shows the research-use limitations and no invented performance figures", async () => {
    renderApp("#/");
    const limits = (await screen.findByRole("heading", { name: "Read this first" })).closest("section")!;
    expect(limits).toHaveTextContent(/self-reported prior diagnoses/i);
    expect(limits).toHaveTextContent(/do not establish clinical reliability/i);
    expect(screen.getAllByText(/not a clinical/i).length).toBeGreaterThan(0);
    expect(screen.getByRole("note")).toHaveTextContent("Not a clinical diagnostic tool");
    expect(document.body).not.toHaveTextContent(/PR-AUC|accuracy|leaderboard/i);
  });

  it("offers four navigation items and marks the current page", async () => {
    renderApp("#/");
    await screen.findByRole("heading", { level: 1 });
    const nav = screen.getByRole("navigation", { name: "Primary" });
    expect(within(nav).getAllByRole("link").map((link) => link.textContent)).toEqual([
      "Overview",
      "Research Inference",
      "Model Information",
      "About the Research",
    ]);
    expect(within(nav).getByRole("link", { name: "Overview" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "About the Research" })).not.toHaveAttribute("aria-current");
  });

  it("moves between pages through the hash and focuses the new page", async () => {
    const user = userEvent.setup();
    renderApp("#/");
    await screen.findByRole("heading", { level: 1 });
    await user.click(screen.getByRole("link", { name: "About the Research" }));

    expect(await screen.findByRole("heading", { name: "Limitations to keep in mind" })).toBeInTheDocument();
    expect(window.location.hash).toBe("#/about");
    expect(document.title).toBe("About the Research \u00b7 Disease Classification Research Playground");
    expect(screen.getByRole("link", { name: "About the Research" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("main")).toHaveFocus();
  });

  it("provides a skip link that moves focus to the main content", async () => {
    const user = userEvent.setup();
    renderApp("#/");
    await screen.findByRole("heading", { level: 1 });
    await user.tab();
    const skip = screen.getByRole("link", { name: "Skip to main content" });
    expect(skip).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("main")).toHaveFocus();
  });

  it("starts research inference on the first available task", async () => {
    renderApp("#/");
    const start = await screen.findByRole("link", { name: "Start research inference" });
    expect(start).toHaveAttribute("href", "#/inference/legacy-diabetes");
  });
});

describe("loading and failure states", () => {
  it("shows a loading state while the task list is requested", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const api = createMockApi(async (request) => {
      if (request.url === "/api/tasks") await gate;
      return undefined;
    });
    renderApp("#/", api);

    expect(screen.getByText(/Connecting to the local playground server/)).toBeInTheDocument();
    expect(screen.getByRole("status", { name: "Loading the available tasks" })).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Primary" })).toBeInTheDocument();

    release();
    expect(await screen.findByRole("heading", { level: 1 })).toBeInTheDocument();
  });

  it("explains an unreachable server and recovers when it comes back", async () => {
    const user = userEvent.setup();
    let down = true;
    const api = createMockApi(() => {
      if (down) throw new TypeError("Failed to fetch");
      return undefined;
    });
    renderApp("#/", api);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Playground server unavailable");
    expect(alert).toHaveTextContent("python -m app.api");
    expect(alert).not.toHaveTextContent(/Failed to fetch/);
    expect(screen.getByRole("navigation", { name: "Primary" })).toBeInTheDocument();

    down = false;
    await user.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { level: 1 })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows an unexpected server error without internal details", async () => {
    const api = createMockApi((request) =>
      request.url === "/api/tasks" ? errorResponse(500, "internal_error", "The server could not complete the request.") : undefined,
    );
    renderApp("#/", api);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Unexpected server error");
    expect(alert).not.toHaveTextContent(/traceback|\.py|C:\\/i);
  });

  it("still serves the About page when the server is down", async () => {
    const api = createMockApi(() => {
      throw new TypeError("Failed to fetch");
    });
    renderApp("#/about", api);
    expect(await screen.findByRole("heading", { name: "Research objective" })).toBeInTheDocument();
    await waitFor(() => expect(api.fetchImpl).toHaveBeenCalled());
  });
});

describe("about page", () => {
  it("states the research distinctions and limitations", async () => {
    renderApp("#/about");
    const body = await screen.findByRole("heading", { name: "Limitations to keep in mind" });
    const section = body.closest("section")!;
    expect(section).toHaveTextContent(/No clinical validation/i);
    expect(section).toHaveTextContent(/five severity classes/i);
    expect(section).toHaveTextContent(/do not establish clinical reliability/i);
    expect(section).toHaveTextContent(/not prospective validation/i);
    expect(screen.getByRole("heading", { name: "Dataset-specific classification tasks" }).closest("section")).toHaveTextContent(
      /self-reported prior diagnoses/i,
    );
    expect(screen.getByRole("heading", { name: "Privacy and data handling" })).toBeInTheDocument();
  });
});

describe("recorded API fixtures", () => {
  it("cover all six serving tasks with consistent feature counts", () => {
    const tasks = fixtures.tasks();
    expect(tasks.tasks.map((task) => task.id)).toEqual([...TASK_IDS]);
    for (const task of tasks.tasks) {
      expect(fixtures.schema(task.id).features).toHaveLength(task.feature_count);
    }
  });
});
