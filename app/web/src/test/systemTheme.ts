import { DARK_SCHEME_QUERY } from "../lib/theme";

type SchemeListener = (event: MediaQueryListEvent) => void;

/** Replaces window.matchMedia so a test can choose, and later change, the operating-system colour scheme. */
export function mockSystemTheme(dark: boolean): { set: (dark: boolean) => void } {
  const listeners = new Set<SchemeListener>();
  let current = dark;
  window.matchMedia = ((query: string) => ({
    get matches() {
      return query === DARK_SCHEME_QUERY ? current : false;
    },
    media: query,
    onchange: null,
    addEventListener: (_type: string, listener: SchemeListener) => {
      listeners.add(listener);
    },
    removeEventListener: (_type: string, listener: SchemeListener) => {
      listeners.delete(listener);
    },
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;

  return {
    set(next) {
      current = next;
      listeners.forEach((listener) => listener({ matches: next, media: DARK_SCHEME_QUERY } as MediaQueryListEvent));
    },
  };
}
