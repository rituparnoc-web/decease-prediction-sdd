import { useId, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

type Tone = "neutral" | "teal" | "blue" | "amber" | "red";

export function Button({
  variant = "primary",
  loading = false,
  children,
  className = "",
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "ghost"; loading?: boolean }) {
  return (
    <button
      {...rest}
      className={`btn btn--${variant} ${className}`.trim()}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
    >
      {loading ? <Spinner /> : null}
      {children}
    </button>
  );
}

export function ButtonLink({
  href,
  variant = "primary",
  children,
  className = "",
}: {
  href: string;
  variant?: "primary" | "secondary" | "ghost" | "onDark";
  children: ReactNode;
  className?: string;
}) {
  return (
    <a href={href} className={`btn btn--${variant} ${className}`.trim()}>
      {children}
    </a>
  );
}

export function Badge({ tone = "neutral", children, title }: { tone?: Tone; children: ReactNode; title?: string }) {
  return (
    <span className={`badge badge--${tone}`} title={title}>
      {children}
    </span>
  );
}

export function Spinner() {
  return <span className="spinner" aria-hidden="true" />;
}

export function Alert({
  tone,
  title,
  children,
  actions,
  role,
  id,
}: {
  tone: "info" | "warning" | "error" | "success";
  title?: string;
  children?: ReactNode;
  actions?: ReactNode;
  role?: "alert" | "status";
  id?: string;
}) {
  const marker = { info: "i", warning: "!", error: "\u00d7", success: "\u2713" }[tone];
  return (
    <div className={`alert alert--${tone}`} role={role} id={id}>
      <span className="alert__icon" aria-hidden="true">
        {marker}
      </span>
      <div className="alert__body">
        {title ? <p className="alert__title">{title}</p> : null}
        {children ? <div className="alert__text">{children}</div> : null}
        {actions ? <div className="alert__actions">{actions}</div> : null}
      </div>
    </div>
  );
}

/** Small disclosure button for supplementary notes: accessible without relying on hover. */
export function InfoToggle({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  return (
    <span className="info-toggle">
      <button
        type="button"
        className="info-toggle__button"
        aria-expanded={open}
        aria-controls={panelId}
        aria-label={`${open ? "Hide" : "Show"} note: ${label}`}
        onClick={() => setOpen((value) => !value)}
      >
        <span aria-hidden="true">i</span>
      </button>
      <span id={panelId} className="info-toggle__panel" hidden={!open}>
        {children}
      </span>
    </span>
  );
}

export function PageHeader({
  eyebrow,
  title,
  lede,
  children,
}: {
  eyebrow: string;
  title: string;
  lede?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <header className="page-header">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="page-header__title">{title}</h1>
      {lede ? <p className="page-header__lede">{lede}</p> : null}
      {children}
    </header>
  );
}

export function SkeletonBlock({ lines = 3, label }: { lines?: number; label: string }) {
  return (
    <div className="skeleton" role="status" aria-live="polite" aria-label={label}>
      {Array.from({ length: lines }, (_, index) => (
        <span key={index} className="skeleton__line" style={{ width: `${92 - index * 13}%` }} />
      ))}
    </div>
  );
}

export function EmptyState({ title, children, icon }: { title: string; children: ReactNode; icon?: ReactNode }) {
  return (
    <div className="empty-state">
      {icon ? (
        <div className="empty-state__icon" aria-hidden="true">
          {icon}
        </div>
      ) : null}
      <h3 className="empty-state__title">{title}</h3>
      <div className="empty-state__text">{children}</div>
    </div>
  );
}
