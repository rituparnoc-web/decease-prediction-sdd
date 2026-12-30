import type { SplitEvaluation } from "../api/types";
import { formatCount, formatMetric } from "../lib/format";

/** Confusion matrix as a real table: rows are true classes, columns are predicted classes. */
export function ConfusionMatrix({ split }: { split: SplitEvaluation }) {
  const matrix = split.confusion_matrix;
  if (!matrix) return null;
  const largest = Math.max(1, ...matrix.flat());
  const ids = split.support.map((entry) => entry.class_id);
  const caption = `Confusion matrix, ${split.split} split. Rows are the true class; columns are the predicted class.`;
  return (
    <div className="matrix-block">
      <p className="matrix-caption" aria-hidden="true">
        {caption}
      </p>
      <div className="table-scroll" role="region" tabIndex={0} aria-label={`Confusion matrix, ${split.split} split`}>
        <table className="matrix">
          <caption className="visually-hidden">{caption}</caption>
          <thead>
            <tr>
              <td className="matrix__corner" />
              {ids.map((id) => (
                <th key={id} scope="col">
                  Pred. {id}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rowIndex) => (
              <tr key={ids[rowIndex] ?? rowIndex}>
                <th scope="row">True {ids[rowIndex] ?? rowIndex}</th>
                {row.map((count, columnIndex) => {
                  const diagonal = rowIndex === columnIndex;
                  const strength = Math.round((count / largest) * 100);
                  return (
                    <td
                      key={columnIndex}
                      className={diagonal ? "matrix__cell matrix__cell--diagonal" : "matrix__cell"}
                      style={{ ["--strength" as string]: `${strength}%` }}
                    >
                      {formatCount(count)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function SplitBlock({ split }: { split: SplitEvaluation }) {
  return (
    <section className="split-block" aria-label={`${split.split} split`}>
      <header className="split-block__head">
        <h4>
          {split.split === "validation" ? "Validation split" : "Held-out test split"}
          {split.rows !== null ? <span> &middot; {formatCount(split.rows)} rows</span> : null}
        </h4>
        <p>
          {split.split === "validation"
            ? "Used to select the model and threshold."
            : "Reported for context only; not used for selection."}
        </p>
      </header>
      <ul className="metric-chips">
        {split.metrics.map((metric) => (
          <li key={metric.key}>
            <span>{metric.label}</span>
            <strong>{formatMetric(metric.value)}</strong>
          </li>
        ))}
      </ul>
      <ConfusionMatrix split={split} />
      {split.support.length > 0 ? (
        <p className="split-block__support">
          Class support:{" "}
          {split.support.map((entry, index) => (
            <span key={entry.class_id}>
              {index > 0 ? "; " : ""}
              {entry.class_id} ({entry.label}) {formatCount(entry.count)}
            </span>
          ))}
        </p>
      ) : null}
    </section>
  );
}
