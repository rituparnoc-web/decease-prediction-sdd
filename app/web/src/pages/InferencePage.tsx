import { useEffect, useRef, useState } from "react";
import { ApiError, describeApiError } from "../api/client";
import { useApi } from "../api/ApiContext";
import type { SchemaResponse, TaskListResponse, TaskSummary } from "../api/types";
import { DynamicForm } from "../components/DynamicForm";
import { ResultPanel, type ResultState } from "../components/ResultPanel";
import { TaskPicker } from "../components/TaskPicker";
import { Alert, Badge, Button, EmptyState, PageHeader, SkeletonBlock } from "../components/ui";
import {
  emptyValues,
  toRequestFeatures,
  validateForm,
  valuesFromSample,
  type FormErrors,
  type FormValues,
} from "../lib/formModel";
import { hrefFor, navigate } from "../lib/route";
import { scrollBehavior } from "../lib/motion";
import { shortModelLabel } from "../lib/format";
import { useResource } from "../lib/useResource";

interface InferencePageProps {
  catalog: TaskListResponse;
  taskId: string | null;
}

export function InferencePage({ catalog, taskId }: InferencePageProps) {
  const task = catalog.tasks.find((item) => item.id === taskId) ?? null;
  const unknownTask = taskId !== null && task === null;

  return (
    <div className="container page">
      <PageHeader
        eyebrow="Research inference"
        title="Run a saved research model"
        lede="Choose a classification task, enter or load an example input, and see the model's classification with its estimated class probabilities."
      />

      <section className="card step-card" aria-labelledby="step-task">
        <div className="step-card__head">
          <span className="step-card__num" aria-hidden="true">
            1
          </span>
          <div>
            <h2 id="step-task" className="step-card__title">
              Choose a classification task
            </h2>
            <p className="step-card__text">
              Each task has its own dataset, target definition and input features. They are separate models and are not
              interchangeable.
            </p>
          </div>
        </div>
        {unknownTask ? (
          <Alert tone="warning" role="status" title="That task is not available">
            The address refers to a task that is not served. Choose one of the tasks below.
          </Alert>
        ) : null}
        <TaskPicker
          name="inference-task"
          legend="Classification task"
          families={catalog.families}
          tasks={catalog.tasks}
          selectedId={task?.id ?? null}
          onSelect={(id) => navigate("inference", id)}
        />
      </section>

      {task ? (
        <Workbench key={task.id} task={task} />
      ) : (
        <section className="card" aria-label="Inputs and result">
          <EmptyState title="Select a task to begin">
            <p>The input form is generated from the saved feature schema of the task you choose.</p>
          </EmptyState>
        </section>
      )}
    </div>
  );
}

function TaskContext({ task }: { task: TaskSummary }) {
  return (
    <section className="card task-context" aria-labelledby="task-context-title">
      <div className="task-context__head">
        <div>
          <p className="eyebrow">{task.family_label}</p>
          <h2 id="task-context-title" className="task-context__title">
            {task.name}
          </h2>
        </div>
        <div className="task-context__badges">
          <Badge tone="neutral">{task.feature_count} inputs</Badge>
          {task.model_family_label ? (
            <Badge tone="blue" title={task.model_family_label}>
              {shortModelLabel(task.model_family_label)}
            </Badge>
          ) : null}
          <a className="text-link" href={hrefFor("models", task.id)}>
            Model information &rarr;
          </a>
        </div>
      </div>
      <dl className="definition-grid">
        <div>
          <dt>Target definition</dt>
          <dd>{task.target_definition}</dd>
        </div>
        <div>
          <dt>Population</dt>
          <dd>{task.population_note}</dd>
        </div>
        <div>
          <dt>Input values</dt>
          <dd>{task.input_semantics}</dd>
        </div>
      </dl>
      {task.caveats.length > 0 ? (
        <ul className="caveat-list">
          {task.caveats.map((caveat) => (
            <li key={caveat}>{caveat}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

function Workbench({ task }: { task: TaskSummary }) {
  const api = useApi();
  const [schemaState, reloadSchema] = useResource<SchemaResponse>(task.id, () => api.getSchema(task.id));

  return (
    <>
      <div className="step-label">
        <span className="step-card__num" aria-hidden="true">
          2
        </span>
        <h2 className="step-label__title">Provide inputs and run the model</h2>
      </div>
      <TaskContext task={task} />
      {schemaState.status === "success" ? (
        <WorkbenchBody task={task} schema={schemaState.data} />
      ) : schemaState.status === "error" ? (
        <div className="card">
          <Alert
            tone="error"
            role="alert"
            title={describeApiError(schemaState.error).title}
            actions={
              <Button type="button" variant="secondary" onClick={reloadSchema}>
                Try again
              </Button>
            }
          >
            <p>{describeApiError(schemaState.error).message}</p>
            <p className="alert__hint">{describeApiError(schemaState.error).hint}</p>
          </Alert>
        </div>
      ) : (
        <div className="card form-loading">
          <SkeletonBlock lines={5} label="Loading the input form for this task" />
        </div>
      )}
    </>
  );
}

function WorkbenchBody({ task, schema }: { task: TaskSummary; schema: SchemaResponse }) {
  const api = useApi();
  const [values, setValues] = useState<FormValues>(() => emptyValues(schema));
  const [errors, setErrors] = useState<FormErrors>({});
  const [sampleId, setSampleId] = useState(schema.samples[0]?.id ?? "");
  const [result, setResult] = useState<ResultState>({ status: "idle" });
  const [submittedWith, setSubmittedWith] = useState<string | null>(null);
  const summaryRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => () => controllerRef.current?.abort(), []);

  const stale = result.status === "success" && submittedWith !== null && submittedWith !== JSON.stringify(values);
  const shownResult: ResultState = result.status === "success" ? { ...result, stale } : result;

  const focusSummary = () => {
    requestAnimationFrame(() => {
      summaryRef.current?.focus();
      summaryRef.current?.scrollIntoView({ block: "center", behavior: scrollBehavior() });
    });
  };

  const focusResult = () => {
    requestAnimationFrame(() => {
      panelRef.current?.querySelector<HTMLElement>(".result-panel")?.scrollTo({ top: 0 });
      panelRef.current?.querySelector<HTMLElement>("#result-heading")?.focus({ preventScroll: true });
      if (window.matchMedia?.("(max-width: 1099px)").matches) {
        panelRef.current?.scrollIntoView({ block: "start", behavior: scrollBehavior() });
      }
    });
  };

  const handleChange = (name: string, value: string) => {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => {
      if (!(name in current)) return current;
      const { [name]: _removed, ...rest } = current;
      return rest;
    });
  };

  const handleLoadSample = () => {
    const sample = schema.samples.find((item) => item.id === sampleId) ?? schema.samples[0];
    if (!sample) return;
    setValues(valuesFromSample(schema, sample));
    setErrors({});
  };

  const handleReset = () => {
    controllerRef.current?.abort();
    setValues(emptyValues(schema));
    setErrors({});
    setResult({ status: "idle" });
    setSubmittedWith(null);
  };

  const handleSubmit = async () => {
    const found = validateForm(schema, values);
    if (Object.keys(found).length > 0) {
      setErrors(found);
      focusSummary();
      return;
    }
    setErrors({});
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const snapshot = JSON.stringify(values);
    setResult({ status: "loading", slowFirstRun: task.family === "brfss" });
    try {
      const data = await api.predict(task.id, toRequestFeatures(schema, values), controller.signal);
      if (controller.signal.aborted) return;
      setSubmittedWith(snapshot);
      setResult({ status: "success", data, stale: false });
      focusResult();
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && error.code === "validation_error" && error.fields.length > 0) {
        const known = new Set(schema.features.map((feature) => feature.name));
        const mapped: FormErrors = {};
        for (const issue of error.fields) {
          if (issue.field && known.has(issue.field)) mapped[issue.field] = issue.message;
        }
        if (Object.keys(mapped).length > 0) {
          setErrors(mapped);
          setResult({ status: "idle" });
          focusSummary();
          return;
        }
      }
      setResult({ status: "error", error });
      focusResult();
    }
  };

  return (
    <div className="workbench">
      <div className="workbench__form">
        <DynamicForm
          ref={summaryRef}
          schema={schema}
          values={values}
          errors={errors}
          submitting={result.status === "loading"}
          sampleId={sampleId}
          onSampleChange={setSampleId}
          onChange={handleChange}
          onLoadSample={handleLoadSample}
          onReset={handleReset}
          onSubmit={handleSubmit}
        />
      </div>
      <aside className="workbench__result" ref={panelRef} aria-label="Model result">
        <div className="step-label step-label--result">
          <span className="step-card__num" aria-hidden="true">
            3
          </span>
          <h2 className="step-label__title">Read the model output</h2>
        </div>
        <ResultPanel state={shownResult} onRetry={handleSubmit} />
      </aside>
    </div>
  );
}
