import { useEffect, useRef, type ReactNode } from "react";
import { NAV_ITEMS, hrefFor, type Route } from "../lib/route";
import { ThemeSwitch } from "./ThemeSwitch";

export const APP_TITLE = "Disease Classification Research Playground";

function BrandMark() {
  return (
    <svg className="brand__mark" viewBox="0 0 40 40" role="img" aria-label="Research Playground logo" focusable="false">
      <rect width="40" height="40" rx="11" fill="url(#brand-gradient)" />
      <defs>
        <linearGradient id="brand-gradient" x1="4" y1="2" x2="36" y2="38" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#1d4f91" />
          <stop offset="1" stopColor="#0f766e" />
        </linearGradient>
      </defs>
      <g stroke="#d9efec" strokeWidth="1.8" strokeLinecap="round" fill="none">
        <path d="M11 24.5 19 14l10 4.5L30 28" />
        <path d="M19 14 17 29" opacity=".55" />
      </g>
      <g fill="#ffffff">
        <circle cx="11" cy="24.5" r="3" />
        <circle cx="19" cy="14" r="3.4" />
        <circle cx="29" cy="18.5" r="3" />
        <circle cx="30" cy="28" r="2.4" />
        <circle cx="17" cy="29" r="2.4" opacity=".8" />
      </g>
    </svg>
  );
}

export function AppShell({
  route,
  selectedTaskId,
  children,
}: {
  route: Route;
  selectedTaskId: string | null;
  children: ReactNode;
}) {
  const mainRef = useRef<HTMLElement>(null);
  const firstRender = useRef(true);
  const current = NAV_ITEMS.find((item) => item.page === route.page) ?? NAV_ITEMS[0]!;

  useEffect(() => {
    document.title = route.page === "overview" ? APP_TITLE : `${current.title} \u00b7 ${APP_TITLE}`;
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    // Move focus to the new page so keyboard and screen-reader users start at its top.
    mainRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [route.page, current.title]);

  return (
    <div className="app">
      <a className="skip-link" href="#main" onClick={(event) => { event.preventDefault(); mainRef.current?.focus(); }}>
        Skip to main content
      </a>
      <div className="topbar" role="note">
        <span className="topbar__dot" aria-hidden="true" />
        Research prototype &middot; Not a clinical diagnostic tool &middot; Runs locally, entered values are not stored
      </div>
      <header className="site-header">
        <div className="container site-header__inner">
          <a className="brand" href={hrefFor("overview")} aria-label={`${APP_TITLE} home`}>
            <BrandMark />
            <span className="brand__text">
              <strong>Research Playground</strong>
              <span>Disease Classification</span>
            </span>
          </a>
          <nav aria-label="Primary" className="site-nav">
            <ul>
              {NAV_ITEMS.map((item) => (
                <li key={item.page}>
                  <a
                    href={hrefFor(item.page, item.page === "inference" || item.page === "models" ? selectedTaskId : null)}
                    aria-current={item.page === route.page ? "page" : undefined}
                  >
                    {item.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
          <ThemeSwitch />
        </div>
      </header>

      <main id="main" ref={mainRef} tabIndex={-1} className="main">
        {children}
      </main>

      <footer className="site-footer">
        <div className="container site-footer__inner">
          <p>
            <strong>Research use only.</strong> Model outputs are dataset-specific classifications from saved research
            models. They are not a clinical diagnosis, risk assessment, or medical advice.
          </p>
          <p>
            Submitted values are processed in memory by the local server and are not stored or logged. Only configured
            serving models are available; experimental candidates are not exposed.
          </p>
        </div>
      </footer>
    </div>
  );
}
