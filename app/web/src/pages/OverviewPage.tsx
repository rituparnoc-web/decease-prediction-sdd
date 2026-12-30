import type { TaskListResponse } from "../api/types";
import { Badge, ButtonLink } from "../components/ui";
import { shortModelLabel } from "../lib/format";
import { hrefFor } from "../lib/route";

const STEPS = [
  { title: "Choose a task", text: "Pick one of the six dataset-specific classification tasks." },
  { title: "Provide inputs", text: "Enter values or load a labelled sample. The form follows the saved feature schema." },
  { title: "Run the saved model", text: "The existing inference pipeline runs locally and applies the saved decision rule." },
  { title: "Read the output", text: "See the model classification, estimated class probabilities, warnings and context." },
];

export function OverviewPage({ catalog }: { catalog: TaskListResponse }) {
  const available = catalog.tasks.filter((task) => task.available);
  const modelFamilies = new Set(catalog.tasks.map((task) => task.model_family_label).filter(Boolean));
  const firstTask = available[0] ?? catalog.tasks[0];
  const byId = new Map(catalog.tasks.map((task) => [task.id, task]));

  return (
    <>
      <section className="hero" aria-labelledby="hero-title">
        <div className="container hero__inner">
          <div className="hero__copy">
            <p className="eyebrow eyebrow--light">Research inference demonstration</p>
            <h1 id="hero-title" className="hero__title">
              Disease Classification Research Playground
            </h1>
            <p className="hero__lede">
              An interactive window into the trained models of this research project. Select a classification task,
              supply an input, and inspect what the saved model outputs, with its limits made explicit.
            </p>
            <div className="hero__actions">
              <ButtonLink href={hrefFor("inference", firstTask?.id)} variant="onDark">
                Start research inference
              </ButtonLink>
              <a className="hero__link" href={hrefFor("about")}>
                Read the research context &rarr;
              </a>
            </div>
            <p className="hero__fine">
              Research use only. Outputs are not clinical diagnoses and the models are not clinically validated.
            </p>
          </div>

          <aside className="glance" aria-label="At a glance">
            <p className="glance__title">At a glance</p>
            <dl className="glance__grid">
              <div>
                <dt>Serving tasks</dt>
                <dd>{available.length}</dd>
              </div>
              <div>
                <dt>Dataset families</dt>
                <dd>{catalog.families.length}</dd>
              </div>
              <div>
                <dt>Model families</dt>
                <dd>{modelFamilies.size}</dd>
              </div>
              <div>
                <dt>Data handling</dt>
                <dd className="glance__text">Local, in memory</dd>
              </div>
            </dl>
            <p className="glance__note">Counts come from the running server. No performance figures are shown here.</p>
          </aside>
        </div>
      </section>

      <div className="container page page--overview">
        <section aria-labelledby="how-title" className="section">
          <h2 id="how-title" className="section__title">
            How the playground works
          </h2>
          <ol className="steps">
            {STEPS.map((step, index) => (
              <li key={step.title} className="steps__item">
                <span className="steps__num" aria-hidden="true">
                  {index + 1}
                </span>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="tasks-title" className="section">
          <div className="section__head">
            <h2 id="tasks-title" className="section__title">
              Classification tasks
            </h2>
            <p className="section__lede">
              Two separate groups of datasets. Tasks differ in population, target definition and input features, so they
              are documented and used one at a time.
            </p>
          </div>
          {catalog.families.map((family) => (
            <div key={family.id} className="family-block">
              <div className="family-block__head">
                <h3>{family.label}</h3>
                <p>{family.description}</p>
              </div>
              <ul className="task-grid">
                {family.task_ids.map((id) => {
                  const task = byId.get(id);
                  if (!task) return null;
                  return (
                    <li key={task.id} className="task-card card card--interactive">
                      <h4 className="task-card__title">{task.name}</h4>
                      <p className="task-card__summary">{task.summary}</p>
                      <div className="task-card__badges">
                        <Badge tone="neutral">{task.feature_count} inputs</Badge>
                        {task.model_family_label ? (
                          <Badge tone="blue" title={task.model_family_label}>
                            {shortModelLabel(task.model_family_label)}
                          </Badge>
                        ) : null}
                        {task.classes.length > 2 ? <Badge tone="neutral">{task.classes.length} classes</Badge> : null}
                        {!task.available ? <Badge tone="amber">Unavailable</Badge> : null}
                      </div>
                      <div className="task-card__links">
                        <a className="text-link" href={hrefFor("inference", task.id)} aria-label={`Run ${task.name}`}>
                          Run model
                        </a>
                        <a className="text-link text-link--quiet" href={hrefFor("models", task.id)} aria-label={`Model information for ${task.name}`}>
                          Model information
                        </a>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </section>

        <section aria-labelledby="limits-title" className="section limits">
          <h2 id="limits-title" className="section__title">
            Read this first
          </h2>
          <ul className="limits__grid">
            <li>
              <strong>Not a clinical tool.</strong> Outputs are research model classifications, not diagnoses, risk
              assessments or medical advice.
            </li>
            <li>
              <strong>BRFSS tasks</strong> classify <em>self-reported prior diagnoses</em> from a 2024 survey. They do not
              predict future disease onset.
            </li>
            <li>
              <strong>Legacy tasks</strong> are dataset-specific benchmark classifications. Very high benchmark scores,
              such as for kidney disease, do not establish clinical reliability.
            </li>
            <li>
              <strong>Experimental candidates</strong> and public-benchmark models are research outputs. They are not
              served here.
            </li>
          </ul>
          <p className="limits__more">
            <a className="text-link" href={hrefFor("about")}>
              Full research context and limitations &rarr;
            </a>
          </p>
        </section>
      </div>
    </>
  );
}
