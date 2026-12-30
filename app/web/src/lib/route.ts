import { useEffect, useState } from "react";

export type Page = "overview" | "inference" | "models" | "about";

export interface Route {
  page: Page;
  taskId: string | null;
}

export const NAV_ITEMS: { page: Page; label: string; title: string }[] = [
  { page: "overview", label: "Overview", title: "Overview" },
  { page: "inference", label: "Research Inference", title: "Research Inference" },
  { page: "models", label: "Model Information", title: "Model Information" },
  { page: "about", label: "About the Research", title: "About the Research" },
];

const TASK_ID_PATTERN = /^[a-z0-9-]{1,64}$/;

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [segment, taskId] = parts;
  const safeTask = taskId && TASK_ID_PATTERN.test(taskId) ? taskId : null;
  switch (segment) {
    case "inference":
      return { page: "inference", taskId: safeTask };
    case "models":
      return { page: "models", taskId: safeTask };
    case "about":
      return { page: "about", taskId: null };
    default:
      return { page: "overview", taskId: null };
  }
}

export function hrefFor(page: Page, taskId?: string | null): string {
  if (page === "overview") return "#/";
  return taskId ? `#/${page}/${taskId}` : `#/${page}`;
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    onChange();
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export function navigate(page: Page, taskId?: string | null): void {
  window.location.hash = hrefFor(page, taskId);
}
