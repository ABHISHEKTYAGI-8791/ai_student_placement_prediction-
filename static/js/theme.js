/* PlacementAI theme selector: 7 fixed themes, applied via a data-theme attribute on <html>
   and remembered in localStorage. No server round-trip, no new libraries. */
window.PA_THEME = (function () {
  "use strict";
  var STORAGE_KEY = "placementai-theme";
  var DEFAULT_THEME = "ocean-blue";
  var VALID = ["ocean-blue", "purple", "emerald-green", "sunset-orange", "rose-pink", "midnight-dark", "cyan"];

  function current() {
    try {
      var t = localStorage.getItem(STORAGE_KEY);
      return VALID.indexOf(t) !== -1 ? t : DEFAULT_THEME;
    } catch (e) { return DEFAULT_THEME; }
  }

  function syncButtons(active) {
    document.querySelectorAll("[data-theme-option]").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-theme-option") === active);
    });
  }

  function apply(id) {
    var theme = VALID.indexOf(id) !== -1 ? id : DEFAULT_THEME;
    if (theme === current()) return;
    document.documentElement.setAttribute("data-theme", theme);   // instant for all non-chart UI
    try { localStorage.setItem(STORAGE_KEY, theme); } catch (e) { /* ignore (private browsing, etc.) */ }
    syncButtons(theme);
    // Chart.js bakes colors into each chart at creation time, so any charts on this page need a
    // quick reload to redraw in the new theme (everything else already updated instantly above).
    if (document.querySelector("canvas")) {
      setTimeout(function () { location.reload(); }, 120);
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    syncButtons(current());
    document.querySelectorAll("[data-theme-option]").forEach(function (btn) {
      btn.addEventListener("click", function () { apply(btn.getAttribute("data-theme-option")); });
    });

    // Navbar "Theme Color" popover: toggle on click, close on outside click / Escape / selection.
    var picker = document.getElementById("themePicker"), btn = document.getElementById("themePickerBtn");
    if (picker && btn) {
      var close = function () { picker.classList.remove("open"); btn.setAttribute("aria-expanded", "false"); };
      btn.addEventListener("click", function (e) {
        e.stopPropagation();
        var willOpen = !picker.classList.contains("open");
        picker.classList.toggle("open", willOpen);
        btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
      });
      picker.querySelectorAll("[data-theme-option]").forEach(function (chip) {
        chip.addEventListener("click", close);
      });
      document.addEventListener("click", function (e) {
        if (!picker.contains(e.target)) close();
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") close();
      });
    }
  });

  return { apply: apply, current: current, THEMES: VALID };
})();
