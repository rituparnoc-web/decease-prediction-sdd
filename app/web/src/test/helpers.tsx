import { render } from "@testing-library/react";
import axe from "axe-core";
import { vi, type Mock } from "vitest";
import { createApiClient } from "../api/client";
import type {
  HealthResponse,
  MetadataResponse,
  PredictResponse,
  SchemaResponse,
  TaskListResponse,
} from "../api/types";
import { App } from "../App";

// Recorded responses of the real API; regenerate with scripts/export_playground_fixtures.py.
const files = import.meta.glob("./fixtures/*.json", { eager: true, import: "default" }) as Record<string, unknown>;

function load<T>(name: string): T {
  const value = files[`./fixtures/${name}.json`];
  if (value === undefined) throw new Error(`Missing test fixture: ${name}`);
  return JSON.parse(JSON.stringify(value)) as T;
}

export const TASK_IDS = [
  "legacy-diabetes",
  "legacy-heart",
  "legacy-kidney",
  "brfss-diabetes",
  "brfss-heart",
  "brfss-kidney",
] as const;

export const fixtures = {
  health: () => load<HealthResponse>("health"),
  tasks: () => load<TaskListResponse>("tasks"),
  schema: (taskId: string) => load<SchemaResponse>(`schema-${taskId}`),
  metadata: (taskId: string) => load<MetadataResponse>(`metadata-${taskId}`),
  prediction: (taskId: string) => load<PredictResponse>(`predict-${taskId}`),
};

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export function errorResponse(
  status: number,
  code: string,
  message: string,
  fields: { field: string | null; code: string; message: string }[] = [],
): Response {
  return jsonResponse({ error: { code, message, fields } }, status);
}

export interface RecordedRequest {
  url: string;
  method: string;
  body: unknown;
  signal: AbortSignal | null | undefined;
}

export type Handler = (request: RecordedRequest) => Response | undefined | Promise<Response | undefined>;

export interface MockApi {
  fetchImpl: Mock<typeof fetch>;
  requests: RecordedRequest[];
  predictBodies: () => { task_id: string; features: Record<string, number | null> }[];
}

/** A fetch stand-in serving the recorded fixtures. Earlier handlers win, so tests can override one route. */
export function createMockApi(...handlers: Handler[]): MockApi {
  const requests: RecordedRequest[] = [];
  const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const request: RecordedRequest = {
      url,
      method,
      body: typeof init?.body === "string" ? JSON.parse(init.body) : undefined,
      signal: init?.signal,
    };
    requests.push(request);

    for (const handler of handlers) {
      const response = await handler(request);
      if (response) return response;
    }

    if (method === "POST" && url === "/api/predict") {
      const taskId = (request.body as { task_id?: string } | undefined)?.task_id ?? "";
      return (TASK_IDS as readonly string[]).includes(taskId)
        ? jsonResponse(fixtures.prediction(taskId))
        : errorResponse(404, "unknown_task", "That task is not available.");
    }
    if (url === "/api/health") return jsonResponse(fixtures.health());
    if (url === "/api/tasks") return jsonResponse(fixtures.tasks());
    const match = /^\/api\/tasks\/([^/]+)\/(schema|metadata)$/.exec(url);
    if (match && (TASK_IDS as readonly string[]).includes(match[1]!)) {
      return jsonResponse(match[2] === "schema" ? fixtures.schema(match[1]!) : fixtures.metadata(match[1]!));
    }
    return errorResponse(404, "not_found", "No such resource.");
  });
  return {
    fetchImpl,
    requests,
    predictBodies: () =>
      requests
        .filter((request) => request.method === "POST" && request.url === "/api/predict")
        .map((request) => request.body as { task_id: string; features: Record<string, number | null> }),
  };
}

export function renderApp(hash = "#/", api: MockApi = createMockApi()) {
  window.location.hash = hash;
  const client = createApiClient({ fetchImpl: api.fetchImpl });
  return { api, ...render(<App client={client} />) };
}

/** Run axe on the rendered tree. Colour contrast needs real layout, so it is checked from design tokens instead. */
export async function axeViolations(container: Element): Promise<string[]> {
  const results = await axe.run(container, {
    rules: { "color-contrast": { enabled: false } },
  });
  return results.violations.map(
    (violation) => `${violation.id}: ${violation.help} (${violation.nodes.map((node) => node.target.join(" ")).join(" | ")})`,
  );
}
