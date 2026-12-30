import { ApiError, describeApiError } from "../api/client";
import type { PredictResponse } from "../api/types";
import { PredictionResult } from "./PredictionResult";
import { Alert, Button, EmptyState, SkeletonBlock } from "./ui";

export type ResultState =
  | { status: "idle" }
  | { status: "loading"; slowFirstRun: boolean }
  | { status: "success"; data: PredictResponse; stale: boolean }
  | { status: "error"; error: unknown };

function ResultIcon() {
  return (
    <svg viewBox="0 0 48 48" width="44" height="44" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <rect x="7" y="9" width="34" height="30" rx="5" />
      <path d="M14 31v-6M21 31V19M28 31v-9M35 31V15" />
    </svg>
  );
}

export function ResultPanel({ state, onRetry }: { state: ResultState; onRetry: () => void }) {
  return (
    <section
      className="result-panel card"
      aria-labelledby="result-panel-title"
      aria-busy={state.status === "loading"}
      tabIndex={0}
    >
      <h2 id="result-panel-title" className="visually-hidden">
        Model output
      </h2>
      <div aria-live="polite" className="result-panel__live">
        {state.status === "idle" ? (
          <EmptyState title="No result yet" icon={<ResultIcon />}>
            <p>
              Fill in the inputs or use <strong>Load sample input</strong>, then choose <strong>Run research model</strong>. The
              model classification and estimated class probabilities appear here.
            </p>
          </EmptyState>
        ) : null}

        {state.status === "loading" ? (
          <div className="result-loading">
            <p className="result-loading__title">Running the saved research model&hellip;</p>
            <SkeletonBlock lines={4} label="Running the saved research model" />
            {state.slowFirstRun ? (
              <p className="result-loading__note">
                The first BRFSS run loads the reference data and can take a few seconds.
              </p>
            ) : null}
          </div>
        ) : null}

        {state.status === "error" ? <ResultError error={state.error} onRetry={onRetry} /> : null}

        {state.status === "success" ? (
          <>
            {state.stale ? (
              <Alert tone="info" role="status" title="Inputs changed since this result">
                The result below was produced with earlier values. Run the model again to update it.
              </Alert>
            ) : null}
            <PredictionResult result={state.data} stale={state.stale} />
          </>
        ) : null}
      </div>
    </section>
  );
}

function ResultError({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  const info = describeApiError(error);
  const retryable = !(error instanceof ApiError) || error.code !== "validation_error";
  return (
    <Alert
      tone="error"
      role="alert"
      title={info.title}
      actions={
        retryable ? (
          <Button type="button" variant="secondary" onClick={onRetry}>
            Try again
          </Button>
        ) : null
      }
    >
      <p>{info.message}</p>
      <p className="alert__hint">{info.hint}</p>
    </Alert>
  );
}
