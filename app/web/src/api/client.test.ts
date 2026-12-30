import { describe, expect, it, vi } from "vitest";
import { ApiError, createApiClient, describeApiError } from "./client";
import { createMockApi, errorResponse, fixtures, jsonResponse } from "../test/helpers";

describe("api client", () => {
  it("requests the documented endpoints without credentials or caching", async () => {
    const api = createMockApi();
    const client = createApiClient({ fetchImpl: api.fetchImpl });

    await client.getHealth();
    await client.getTasks();
    await client.getSchema("brfss-diabetes");
    await client.getMetadata("brfss-diabetes");

    expect(api.requests.map((request) => `${request.method} ${request.url}`)).toEqual([
      "GET /api/health",
      "GET /api/tasks",
      "GET /api/tasks/brfss-diabetes/schema",
      "GET /api/tasks/brfss-diabetes/metadata",
    ]);
    const init = api.fetchImpl.mock.calls[0]![1]!;
    expect(init.credentials).toBe("omit");
    expect(init.cache).toBe("no-store");
  });

  it("caches reference data but never predictions", async () => {
    const api = createMockApi();
    const client = createApiClient({ fetchImpl: api.fetchImpl });
    await client.getSchema("legacy-heart");
    await client.getSchema("legacy-heart");
    await client.getTasks();
    await client.getTasks();
    expect(api.requests).toHaveLength(2);

    const features = fixtures.schema("legacy-heart").samples[0]!.features;
    await client.predict("legacy-heart", features);
    await client.predict("legacy-heart", features);
    expect(api.predictBodies()).toHaveLength(2);
  });

  it("posts the task and features as JSON", async () => {
    const api = createMockApi();
    const client = createApiClient({ fetchImpl: api.fetchImpl });
    const response = await client.predict("legacy-diabetes", { Glucose: 120, Age: null });

    expect(api.predictBodies()).toEqual([{ task_id: "legacy-diabetes", features: { Glucose: 120, Age: null } }]);
    expect(api.fetchImpl.mock.calls[0]![1]!.headers).toMatchObject({ "Content-Type": "application/json" });
    expect(response.task.id).toBe("legacy-diabetes");
  });

  it("maps structured API errors including per-field issues", async () => {
    const api = createMockApi(() =>
      errorResponse(422, "validation_error", "Some inputs are not valid.", [
        { field: "_AGE80", code: "out_of_range", message: "Enter a value between 18 and 80." },
      ]),
    );
    const client = createApiClient({ fetchImpl: api.fetchImpl });
    const error = await client.predict("brfss-diabetes", {}).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 422, code: "validation_error", kind: "server" });
    expect((error as ApiError).fields).toEqual([
      { field: "_AGE80", code: "out_of_range", message: "Enter a value between 18 and 80." },
    ]);
  });

  it("does not cache failed reference requests", async () => {
    let calls = 0;
    const api = createMockApi(() => (++calls === 1 ? errorResponse(503, "missing_artifact", "Not available.") : undefined));
    const client = createApiClient({ fetchImpl: api.fetchImpl });
    await expect(client.getSchema("legacy-heart")).rejects.toMatchObject({ code: "missing_artifact", status: 503 });
    await expect(client.getSchema("legacy-heart")).resolves.toMatchObject({ task_id: "legacy-heart" });
  });

  it("reports an unreachable server as a network error", async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Failed to fetch"));
    const error = await createApiClient({ fetchImpl }).getHealth().catch((caught: unknown) => caught);
    expect(error).toMatchObject({ kind: "network", code: "network_error", status: 0 });
    expect((error as ApiError).message).not.toMatch(/Failed to fetch/);
  });

  it("reports a stalled request as a timeout", async () => {
    const fetchImpl = vi.fn<typeof fetch>(
      (_input, init) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
        }),
    );
    const error = await createApiClient({ fetchImpl, timeoutMs: 20 }).getHealth().catch((caught: unknown) => caught);
    expect(error).toMatchObject({ kind: "timeout", code: "timeout" });
  });

  it("lets callers cancel a prediction without reporting an error", async () => {
    const controller = new AbortController();
    const fetchImpl = vi.fn<typeof fetch>(
      (_input, init) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
        }),
    );
    const pending = createApiClient({ fetchImpl }).predict("legacy-heart", {}, controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });

  it("flags unreadable and non-JSON responses without leaking their content", async () => {
    const empty = createApiClient({ fetchImpl: async () => new Response("<html>stack trace</html>", { status: 200 }) });
    await expect(empty.getHealth()).rejects.toMatchObject({ code: "malformed_response", kind: "malformed" });

    const failing = createApiClient({ fetchImpl: async () => new Response("Traceback ...", { status: 500 }) });
    const error = (await failing.getHealth().catch((caught: unknown) => caught)) as ApiError;
    expect(error).toMatchObject({ status: 500, code: "http_error" });
    expect(error.message).not.toMatch(/Traceback/);
  });

  it("encodes task ids placed in the URL path", async () => {
    const api = createMockApi(() => jsonResponse({}));
    await createApiClient({ fetchImpl: api.fetchImpl }).getSchema("a/b?c");
    expect(api.requests[0]!.url).toBe("/api/tasks/a%2Fb%3Fc/schema");
  });
});

describe("describeApiError", () => {
  it("gives every known failure a title and a recovery hint", () => {
    const cases: [string, string][] = [
      ["network_error", "Playground server unavailable"],
      ["timeout", "The request timed out"],
      ["missing_artifact", "Saved model not available"],
      ["schema_mismatch", "Model schema mismatch"],
      ["validation_error", "Some inputs need attention"],
      ["unknown_task", "Unknown task"],
      ["malformed_response", "Unreadable server response"],
    ];
    for (const [code, title] of cases) {
      const info = describeApiError(new ApiError("Server message.", { code, status: 400 }));
      expect(info.title).toBe(title);
      expect(info.message).toBe("Server message.");
      expect(info.hint.length).toBeGreaterThan(10);
    }
  });

  it("describes unexpected failures generically", () => {
    expect(describeApiError(new ApiError("Boom", { code: "internal_error", status: 500 })).title).toBe(
      "Unexpected server error",
    );
    expect(describeApiError(new Error("Secret detail")).message).not.toMatch(/Secret detail/);
  });
});
