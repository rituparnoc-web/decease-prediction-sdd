import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { THEME_STORAGE_KEY } from "../lib/theme";
import { mockSystemTheme } from "../test/systemTheme";
import { renderApp } from "../test/helpers";
import { ThemeSwitch } from "./ThemeSwitch";

const root = () => document.documentElement;
const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;

describe("ThemeSwitch", () => {
  it("is a labelled group of three options that starts on System", () => {
    render(<ThemeSwitch />);
    const group = screen.getByRole("group", { name: "Color theme" });
    expect(group).toBeInTheDocument();
    expect(screen.getAllByRole("radio").map((item) => (item as HTMLInputElement).value)).toEqual([
      "system",
      "light",
      "dark",
    ]);
    expect(radio("System")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "light");
  });

  it("applies and stores an explicit choice, and System clears the stored value", async () => {
    const user = userEvent.setup();
    render(<ThemeSwitch />);

    await user.click(radio("Dark"));
    expect(radio("Dark")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "dark");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");

    await user.click(radio("Light"));
    expect(root()).toHaveAttribute("data-theme", "light");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");

    await user.click(radio("System"));
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBeNull();
  });

  it("restores a stored choice on load", () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    render(<ThemeSwitch />);
    expect(radio("Dark")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "dark");
  });

  it("ignores a corrupted stored value", () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "sepia");
    render(<ThemeSwitch />);
    expect(radio("System")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "light");
  });

  it("follows the operating system on System, live, and ignores it after an explicit choice", async () => {
    const user = userEvent.setup();
    const system = mockSystemTheme(true);
    render(<ThemeSwitch />);
    expect(root()).toHaveAttribute("data-theme", "dark");

    act(() => system.set(false));
    expect(root()).toHaveAttribute("data-theme", "light");

    await user.click(radio("Dark"));
    act(() => system.set(false));
    expect(root()).toHaveAttribute("data-theme", "dark");
    act(() => system.set(true));
    expect(root()).toHaveAttribute("data-theme", "dark");

    await user.click(radio("System"));
    expect(root()).toHaveAttribute("data-theme", "dark");
    act(() => system.set(false));
    expect(root()).toHaveAttribute("data-theme", "light");
  });

  it("can be operated with the keyboard", async () => {
    const user = userEvent.setup();
    render(<ThemeSwitch />);
    radio("System").focus();
    await user.keyboard("{ArrowRight}");
    expect(radio("Light")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "light");
    await user.keyboard("{ArrowRight}");
    expect(radio("Dark")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "dark");
    expect(radio("Dark")).toHaveFocus();
  });

  it("stays on the chosen theme for the page view when storage is blocked", async () => {
    const user = userEvent.setup();
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    render(<ThemeSwitch />);
    await user.click(radio("Dark"));
    expect(radio("Dark")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "dark");
  });

  it("follows a change made in another tab", () => {
    render(<ThemeSwitch />);
    act(() => {
      window.dispatchEvent(new StorageEvent("storage", { key: THEME_STORAGE_KEY, newValue: "dark" }));
    });
    expect(radio("Dark")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "dark");

    act(() => {
      window.dispatchEvent(new StorageEvent("storage", { key: THEME_STORAGE_KEY, newValue: null }));
    });
    expect(radio("System")).toBeChecked();
    expect(root()).toHaveAttribute("data-theme", "light");
  });

  it("ignores storage changes to other keys", () => {
    render(<ThemeSwitch />);
    act(() => {
      window.dispatchEvent(new StorageEvent("storage", { key: "something-else", newValue: "dark" }));
    });
    expect(radio("System")).toBeChecked();
  });
});

describe("theme switch in the application header", () => {
  it("sits after the primary navigation and does not disturb the task picker", async () => {
    renderApp("#/inference");
    await screen.findByRole("heading", { name: "Select a task to begin" });
    const nav = screen.getByRole("navigation", { name: "Primary" });
    const group = screen.getByRole("group", { name: "Color theme" });
    expect(group.closest("header")).toHaveClass("site-header");
    expect(nav.compareDocumentPosition(group) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByRole("note")).toHaveTextContent("Not a clinical diagnostic tool");
  });

  it("keeps the choice when moving between pages", async () => {
    const user = userEvent.setup();
    renderApp("#/about");
    await user.click(radio("Dark"));
    await user.click(screen.getByRole("link", { name: "Overview" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Disease Classification Research Playground" })).toBeInTheDocument();
    expect(root()).toHaveAttribute("data-theme", "dark");
    expect(radio("Dark")).toBeChecked();
  });
});
