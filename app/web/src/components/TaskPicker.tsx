import type { FamilySummary, TaskSummary } from "../api/types";
import { shortModelLabel } from "../lib/format";
import { Badge } from "./ui";

interface TaskPickerProps {
  families: FamilySummary[];
  tasks: TaskSummary[];
  selectedId: string | null;
  onSelect: (taskId: string) => void;
  legend: string;
  name: string;
  compact?: boolean;
}

export function TaskPicker({ families, tasks, selectedId, onSelect, legend, name, compact = false }: TaskPickerProps) {
  const byId = new Map(tasks.map((task) => [task.id, task]));
  return (
    <fieldset className={`task-picker${compact ? " task-picker--compact" : ""}`}>
      <legend className="task-picker__legend">{legend}</legend>
      {families.map((family) => (
        <div key={family.id} className="task-family" role="group" aria-labelledby={`family-${name}-${family.id}`}>
          <div className="task-family__head">
            <h3 id={`family-${name}-${family.id}`} className="task-family__title">
              {family.label}
            </h3>
            {compact ? null : <p className="task-family__text">{family.description}</p>}
          </div>
          <div className="task-family__options">
            {family.task_ids.map((taskId) => {
              const task = byId.get(taskId);
              if (!task) return null;
              const checked = task.id === selectedId;
              const optionId = `task-${name}-${task.id}`;
              return (
                <div key={task.id} className="task-option">
                  <input
                    type="radio"
                    id={optionId}
                    name={name}
                    value={task.id}
                    checked={checked}
                    disabled={!task.available}
                    onChange={() => onSelect(task.id)}
                  />
                  <label htmlFor={optionId} className="task-option__card">
                    <span className="task-option__name">{task.name}</span>
                    {compact ? null : <span className="task-option__summary">{task.summary}</span>}
                    {compact ? null : (
                      <span className="task-option__meta">
                        <Badge tone="neutral">{task.feature_count} inputs</Badge>
                        {task.model_family_label ? (
                          <Badge tone="blue" title={task.model_family_label}>
                            {shortModelLabel(task.model_family_label)}
                          </Badge>
                        ) : null}
                        {task.classes.length > 2 ? <Badge tone="neutral">{task.classes.length} classes</Badge> : null}
                        {!task.available ? <Badge tone="amber">Unavailable</Badge> : null}
                      </span>
                    )}
                    {!task.available && task.unavailable_message ? (
                      <span className="task-option__summary">{task.unavailable_message}</span>
                    ) : null}
                  </label>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </fieldset>
  );
}
