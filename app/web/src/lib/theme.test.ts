import { describe, expect, it, vi } from "vitest";
import initScript from "../../public/theme-init.js?raw";
import { mockSystemTheme } from "../test/systemTheme";
import {
  THEME_STORAGE_KEY,
  applyTheme,
  parsePreference,
  readStoredPreference,
  resolveTheme,
  storePreference,
  systemPrefersDark,
} from "./theme";

describe("parsePreference", () => {
  it.each([
    ["light", "light"],
    ["dark", "dark"],
    ["system", "system"],
    ["Dark", "system"],
    ["", "system"],
    ["sepia", "system"],
    [null, "system"],
    [undefined, "system"],
    [1, "system"],
  ])("maps %j to %s", (value, expected) => {
    expect(parsePreference(value)).toBe(expected);
  });
});

describe("resolveTheme", () => {
  it("follows the system only when the preference is system", () => {
    expect(resolveTheme("system", false)).toBe("light");
    expect(resolveTheme("system", true)).toBe("dark");
    expect(resolveTheme("light", true)).toBe("light");
    expect(resolveTheme("dark", false)).toBe("dark");
  });
});

describe("stored preference", () => {
  it("round-trips an explicit choice", () => {
    storePreference("dark");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(readStoredPreference()).toBe("dark");
    storePreference("light");
    expect(readStoredPreference()).toBe("light");
  });

  it("removes the entry for system so the default leaves nothing behind", () => {
    storePreference("dark");
    storePreference("system");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBeNull();
    expect(readStoredPreference()).toBe("system");
  });

  it("ignores a corrupted entry", () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "{not a theme}");
    expect(readStoredPreference()).toBe("system");
  });

  it("survives blocked storage without throwing", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    expect(readStoredPreference()).toBe("system");
    expect(() => storePreference("dark")).not.toThrow();
    expect(() => storePreference("system")).not.toThrow();
  });
});

describe("systemPrefersDark and applyTheme", () => {
  it("reads the colour-scheme media query and tolerates its absence", () => {
    mockSystemTheme(true);
    expect(systemPrefersDark()).toBe(true);
    window.matchMedia = undefined as never;
    expect(systemPrefersDark()).toBe(false);
  });

  it("sets the data-theme attribute on the root element", () => {
    applyTheme("dark");
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    applyTheme("light");
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
  });
});

// The pre-paint script is a separate same-origin file (the CSP forbids inline scripts), so it must agree with the library.
describe("pre-paint script (public/theme-init.js)", () => {
  function runInitScript(): string | null {
    document.documentElement.removeAttribute("data-theme");
    new Function(initScript)();
    return document.documentElement.getAttribute("data-theme");
  }

  const stored = [null, "light", "dark", "system", "sepia"] as const;

  it.each(stored.flatMap((value) => [true, false].map((dark) => [value, dark] as const)))(
    "agrees with the library for stored %j and a system preference for dark of %s",
    (value, dark) => {
      mockSystemTheme(dark);
      if (value !== null) window.localStorage.setItem(THEME_STORAGE_KEY, value);
      expect(runInitScript()).toBe(resolveTheme(readStoredPreference(), systemPrefersDark()));
    },
  );

  it("uses the stored choice over the system preference", () => {
    mockSystemTheme(true);
    window.localStorage.setItem(THEME_STORAGE_KEY, "light");
    expect(runInitScript()).toBe("light");
  });

  it("falls back to the system preference when storage is blocked", () => {
    mockSystemTheme(true);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    expect(runInitScript()).toBe("dark");
  });

  it("falls back to light when matchMedia is unavailable", () => {
    window.matchMedia = undefined as never;
    expect(runInitScript()).toBe("light");
  });
});
