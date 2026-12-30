import { useId } from "react";
import { THEME_OPTIONS, type ThemePreference } from "../lib/theme";
import { useTheme } from "../lib/useTheme";

function ThemeIcon({ kind }: { kind: ThemePreference }) {
  return (
    <svg
      className="theme-switch__icon"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {kind === "system" ? (
        <>
          <rect x="2.5" y="3.5" width="15" height="10" rx="1.8" />
          <path d="M7 17h6M10 13.5V17" />
        </>
      ) : kind === "light" ? (
        <>
          <circle cx="10" cy="10" r="3.2" />
          <path d="M10 2.5v1.6M10 15.9v1.6M2.5 10h1.6M15.9 10h1.6M4.7 4.7l1.1 1.1M14.2 14.2l1.1 1.1M15.3 4.7l-1.1 1.1M5.8 14.2l-1.1 1.1" />
        </>
      ) : (
        <path d="M16.5 11.6A6.6 6.6 0 0 1 8.4 3.5a6.6 6.6 0 1 0 8.1 8.1z" />
      )}
    </svg>
  );
}

/** A segmented control of native radio buttons: arrow keys move between options and the choice is announced. */
export function ThemeSwitch() {
  const name = useId();
  const { preference, setPreference } = useTheme();

  return (
    <fieldset className="theme-switch">
      <legend className="visually-hidden">Color theme</legend>
      {THEME_OPTIONS.map((option) => (
        <label key={option.value} className="theme-switch__option" title={option.hint}>
          <input
            type="radio"
            name={name}
            value={option.value}
            checked={preference === option.value}
            onChange={() => setPreference(option.value)}
          />
          <span className="theme-switch__face">
            <ThemeIcon kind={option.value} />
            <span className="theme-switch__text">{option.label}</span>
          </span>
        </label>
      ))}
    </fieldset>
  );
}
