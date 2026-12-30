import type { ProbabilityEntry, ThresholdResult } from "../api/types";
import { formatPercent } from "../lib/format";

interface ProbabilityBarsProps {
  probabilities: ProbabilityEntry[];
  predictedClass: number;
  threshold: ThresholdResult | null;
}

/**
 * Class probabilities as labelled bars. Every value is also written as text, and the predicted
 * class and the threshold marker carry text labels, so nothing depends on colour alone.
 */
export function ProbabilityBars({ probabilities, predictedClass, threshold }: ProbabilityBarsProps) {
  const ordered = [...probabilities].sort((a, b) => a.class_id - b.class_id);
  return (
    <div className="prob">
      <ul className="prob__list" aria-label="Estimated class probability">
        {ordered.map((entry) => {
          const predicted = entry.class_id === predictedClass;
          const showMarker = threshold !== null && threshold.positive_class === entry.class_id;
          return (
            <li key={entry.class_id} className={`prob__row${predicted ? " prob__row--predicted" : ""}`}>
              <div className="prob__head">
                <span className="prob__label">
                  <span className="prob__class">Class {entry.class_id}</span>
                  <span className="prob__name">{entry.display_label}</span>
                </span>
                <span className="prob__value">
                  {predicted ? <span className="prob__tag">Predicted</span> : null}
                  <strong>{formatPercent(entry.probability)}</strong>
                </span>
              </div>
              <div className="prob__track" aria-hidden="true">
                <div className="prob__fill" style={{ width: `${Math.max(entry.probability * 100, 0.6)}%` }} />
                {showMarker && threshold ? (
                  <div className="prob__threshold" style={{ left: `${threshold.value * 100}%` }}>
                    <span />
                  </div>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
      {threshold ? (
        <p className="prob__legend">
          <span className="prob__legend-mark" aria-hidden="true" />
          Decision threshold for Class {threshold.positive_class}: {formatPercent(threshold.value, 2)}.{" "}
          {threshold.meets_threshold
            ? `Class ${threshold.positive_class} probability meets or exceeds it.`
            : `Class ${threshold.positive_class} probability is below it.`}
        </p>
      ) : null}
    </div>
  );
}
