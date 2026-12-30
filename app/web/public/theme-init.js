/*
 * Applies the saved colour theme before the first paint, so a reload never flashes the wrong theme.
 * It is a same-origin file because the Content-Security-Policy does not allow inline scripts.
 * The rules mirror src/lib/theme.ts and are checked against it in src/lib/theme.test.ts.
 */
(function () {
  var theme = "light";
  var stored = null;
  try {
    stored = window.localStorage.getItem("playground.theme");
  } catch (error) {
    // Storage can be blocked; fall back to the system preference.
  }
  if (stored === "light" || stored === "dark") {
    theme = stored;
  } else {
    try {
      if (window.matchMedia("(prefers-color-scheme: dark)").matches) theme = "dark";
    } catch (error) {
      // matchMedia is unavailable; keep the light theme.
    }
  }
  document.documentElement.setAttribute("data-theme", theme);
})();
