import type { ReactNode } from "react";
import { PageHeader } from "../components/ui";
import { hrefFor } from "../lib/route";

function Block({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section className="prose-block card" aria-labelledby={id}>
      <h2 id={id} className="prose-block__title">
        {title}
      </h2>
      {children}
    </section>
  );
}

export function AboutPage() {
  return (
    <div className="container page">
      <PageHeader
        eyebrow="About the research"
        title="Context, method and limits"
        lede="What this project studies, what the playground shows, and what it cannot tell you."
      />

      <div className="prose-grid">
        <Block id="about-objective" title="Research objective">
          <p>
            This is a research and educational project on supervised classification for health-related tabular
            datasets. It examines how carefully prepared data, leakage-aware evaluation and model comparison affect what
            a model can credibly report. The playground exists to make the saved models inspectable, not to deliver
            health advice.
          </p>
        </Block>

        <Block id="about-tasks" title="Dataset-specific classification tasks">
          <p>
            Six tasks come from two unrelated groups of data. They differ in population, schema and target definition
            and are never combined.
          </p>
          <ul className="plain-list plain-list--spaced">
            <li>
              <strong>BRFSS 2024 cohorts</strong> (diabetes, heart disease or heart attack, kidney disease) classify{" "}
              <em>self-reported prior diagnoses</em> from a cross-sectional survey. They do not predict future disease
              onset, and access and checkup variables can reflect earlier contact with care.
            </li>
            <li>
              <strong>Legacy benchmark datasets</strong> (diabetes, heart disease, chronic kidney disease) carry
              dataset-specific benchmark labels. The upstream provenance of these particular files is not fully
              established in the project documentation.
            </li>
          </ul>
        </Block>

        <Block id="about-comparison" title="Why models were compared">
          <p>
            Several model families were trained and compared per task to see whether more flexible models help beyond a
            logistic baseline. Selection used validation data only; held-out test results are reported separately and
            were not used to choose models or thresholds. A leading comparison result is an experimental candidate. It
            is not automatically served and is not available in this application.
          </p>
        </Block>

        <Block id="about-preprocessing" title="The role of preprocessing">
          <p>
            Each saved model is a pipeline that bundles preprocessing with the classifier, fitted on training data
            only. The input form is generated from the saved feature schema so values reach the model in the order and
            coding it was trained with. Blank inputs are passed as missing values and handled by the pipeline&apos;s
            imputer, with a notice in the result.
          </p>
        </Block>

        <Block id="about-inference" title="What inference means here">
          <p>
            Running inference means giving a saved model one input record and reading its output. The playground shows
            the predicted class and the <em>estimated class probability</em>. For BRFSS tasks, the class decision uses a
            probability threshold chosen on validation data, which can be below 0.5. Probabilities are model scores,
            not clinical risk.
          </p>
        </Block>

        <Block id="about-limits" title="Limitations to keep in mind">
          <ul className="plain-list plain-list--spaced">
            <li>No clinical validation, and not clinical decision support.</li>
            <li>
              The legacy kidney benchmark has historically produced very high scores; such results do not establish
              clinical reliability and warrant scrutiny for data quality and leakage.
            </li>
            <li>
              The legacy heart task has five severity classes and limited support for the smallest class, so
              minority-class results are unreliable.
            </li>
            <li>
              BRFSS confidence intervals use a respondent bootstrap and do not account for the full complex survey
              design.
            </li>
            <li>
              A historical evaluation of the frozen BRFSS models on 2023 data is a cross-year transportability check,
              not prospective validation.
            </li>
            <li>
              Public-benchmark candidates (for example liver, Parkinson&apos;s voice, breast diagnostic, anemia) are
              research comparisons and are not served here.
            </li>
          </ul>
        </Block>

        <Block id="about-privacy" title="Privacy and data handling">
          <p>
            The server runs on your own machine. Submitted values are processed in memory to produce a prediction and
            are not stored or logged. There is no account, database or cloud service.
          </p>
        </Block>
      </div>

      <p className="page__cta">
        <a className="btn btn--primary" href={hrefFor("inference")}>
          Try the models
        </a>
        <a className="btn btn--secondary" href={hrefFor("models")}>
          Inspect model information
        </a>
      </p>
    </div>
  );
}
