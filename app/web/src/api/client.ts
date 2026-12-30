import type {
  ApiFieldIssue,
  FeatureInput,
  HealthResponse,
  MetadataResponse,
  PredictResponse,
  SchemaResponse,
  TaskId,
  TaskListResponse,
} from "./types";

export type ApiErrorKind = "server" | "network" | "timeout" | "malformed";

/** Error raised for every failed API call. Messages are safe to show to users. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly fields: ApiFieldIssue[];
  readonly kind: ApiErrorKind;

  constructor(
    message: string,
    options: { status?: number; code?: string; fields?: ApiFieldIssue[]; kind?: ApiErrorKind } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? 0;
    this.code = options.code ?? "unknown_error";
    this.fields = options.fields ?? [];
    this.kind = options.kind ?? "server";
  }
}

export interface ApiClient {
  getHealth(): Promise<HealthResponse>;
  getTasks(): Promise<TaskListResponse>;
  getSchema(taskId: TaskId): Promise<SchemaResponse>;
  getMetadata(taskId: TaskId): Promise<MetadataResponse>;
  predict(taskId: TaskId, features: Record<string, FeatureInput>, signal?: AbortSignal): Promise<PredictResponse>;
}

export interface ApiClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}

const DEFAULT_TIMEOUT_MS = 60_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseErrorBody(body: unknown): { code: string; message: string; fields: ApiFieldIssue[] } | null {
  if (!isRecord(body) || !isRecord(body.error)) return null;
  const { code, message, fields } = body.error;
  if (typeof code !== "string" || typeof message !== "string") return null;
  const issues = Array.isArray(fields)
    ? fields.filter(isRecord).map((item) => ({
        field: typeof item.field === "string" ? item.field : null,
        code: typeof item.code === "string" ? item.code : "invalid",
        message: typeof item.message === "string" ? item.message : "This value is not valid.",
      }))
    : [];
  return { code, message, fields: issues };
}

export function createApiClient(options: ApiClientOptions = {}): ApiClient {
  const baseUrl = options.baseUrl ?? "";
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const cache = new Map<string, Promise<unknown>>();

  async function send<T>(path: string, init: RequestInit = {}, external?: AbortSignal): Promise<T> {
    const doFetch = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    const controller = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
    const onExternalAbort = () => controller.abort();
    external?.addEventListener("abort", onExternalAbort);

    try {
      let response: Response;
      try {
        response = await doFetch(`${baseUrl}${path}`, {
          ...init,
          headers: { Accept: "application/json", ...(init.headers ?? {}) },
          signal: controller.signal,
          cache: "no-store",
          credentials: "omit",
        });
      } catch (error) {
        if (external?.aborted) throw error;
        if (timedOut) {
          throw new ApiError("The request took too long. The server may still be starting; try again in a moment.", {
            kind: "timeout",
            code: "timeout",
          });
        }
        throw new ApiError("The playground server could not be reached.", { kind: "network", code: "network_error" });
      }

      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        body = null;
      }

      if (!response.ok) {
        const parsed = parseErrorBody(body);
        throw new ApiError(parsed?.message ?? "The server returned an unexpected response.", {
          status: response.status,
          code: parsed?.code ?? "http_error",
          fields: parsed?.fields ?? [],
          kind: "server",
        });
      }
      if (body === null) {
        throw new ApiError("The server returned a response that could not be read.", {
          status: response.status,
          code: "malformed_response",
          kind: "malformed",
        });
      }
      return body as T;
    } finally {
      clearTimeout(timer);
      external?.removeEventListener("abort", onExternalAbort);
    }
  }

  /** Reference data (tasks, schemas, metadata) is cached for the session; failures are not cached. */
  function cached<T>(path: string): Promise<T> {
    const hit = cache.get(path);
    if (hit) return hit as Promise<T>;
    const pending = send<T>(path).catch((error: unknown) => {
      cache.delete(path);
      throw error;
    });
    cache.set(path, pending);
    return pending;
  }

  const segment = (taskId: TaskId) => encodeURIComponent(taskId);

  return {
    getHealth: () => send<HealthResponse>("/api/health"),
    getTasks: () => cached<TaskListResponse>("/api/tasks"),
    getSchema: (taskId) => cached<SchemaResponse>(`/api/tasks/${segment(taskId)}/schema`),
    getMetadata: (taskId) => cached<MetadataResponse>(`/api/tasks/${segment(taskId)}/metadata`),
    predict: (taskId, features, signal) =>
      send<PredictResponse>(
        "/api/predict",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ task_id: taskId, features }),
        },
        signal,
      ),
  };
}

/** Plain-language guidance shown with an error, so users always have a next step. */
export function describeApiError(error: unknown): { title: string; message: string; hint: string } {
  if (!(error instanceof ApiError)) {
    return {
      title: "Something went wrong",
      message: "An unexpected problem occurred in the interface.",
      hint: "Reload the page and try again.",
    };
  }
  switch (error.code) {
    case "network_error":
      return {
        title: "Playground server unavailable",
        message: error.message,
        hint: "Make sure the local server is running (python -m app.api), then try again.",
      };
    case "timeout":
      return {
        title: "The request timed out",
        message: error.message,
        hint: "Try again. The first BRFSS request loads reference data and can take a few seconds.",
      };
    case "missing_artifact":
      return {
        title: "Saved model not available",
        message: error.message,
        hint: "This task's serving artifact was not found. Check the models directory; no model is retrained or substituted.",
      };
    case "schema_mismatch":
      return {
        title: "Model schema mismatch",
        message: error.message,
        hint: "The saved feature schema disagrees with this form. Inference is blocked to avoid wrong feature order.",
      };
    case "validation_error":
      return {
        title: "Some inputs need attention",
        message: error.message,
        hint: "Review the highlighted fields and run the model again.",
      };
    case "unknown_task":
      return {
        title: "Unknown task",
        message: error.message,
        hint: "Choose one of the listed tasks.",
      };
    case "malformed_response":
      return {
        title: "Unreadable server response",
        message: error.message,
        hint: "Restart the local server and try again.",
      };
    default:
      return {
        title: error.status >= 500 || error.status === 0 ? "Unexpected server error" : "The request failed",
        message: error.message,
        hint: "Try again. If the problem continues, restart the local server.",
      };
  }
}
