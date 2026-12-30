import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// jsdom does not implement layout or scrolling APIs that the interface calls after navigation and submit.
window.scrollTo = () => undefined;
Element.prototype.scrollTo = () => undefined;
Element.prototype.scrollIntoView = () => undefined;
window.matchMedia ??= ((query: string) => ({
  matches: false,
  media: query,
  onchange: null,
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  addListener: () => undefined,
  removeListener: () => undefined,
  dispatchEvent: () => false,
})) as typeof window.matchMedia;
const defaultMatchMedia = window.matchMedia;

afterEach(() => {
  cleanup();
  window.location.hash = "";
  window.localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
  window.matchMedia = defaultMatchMedia;
});
