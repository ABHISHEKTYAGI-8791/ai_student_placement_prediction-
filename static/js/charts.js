/* Chart.js helpers. Every chart goes through PA.make() so a missing Chart.js shows a clear message instead of a blank box. */
window.PA = (function () {
  "use strict";
  function themeColors() {
    // Reads the active theme's CSS variables so chart colors match the selected theme.
    var s = getComputedStyle(document.documentElement);
    function v(name, fallback) { var val = s.getPropertyValue(name).trim(); return val || fallback; }
    return { primary: v("--primary", "#4f46e5"), accent: v("--accent", "#06b6d4"),
             success: v("--success", "#16a34a"), warning: v("--warning", "#d97706"), danger: v("--danger", "#dc2626"),
             slate: v("--muted", "#94a3b8"), light: v("--border", "#e2e8f0"), violet: "#8b5cf6", pink: "#ec4899" };
  }
  var C = themeColors();
  var registry = {};

  function ready() { return typeof window.Chart !== "undefined"; }

  function fallback(id, msg) {
    var canvas = document.getElementById(id);
    if (!canvas || !canvas.parentNode) return;
    var box = document.createElement("div");
    box.className = "chart-fallback";
    box.textContent = msg || "The chart library (Chart.js) could not be loaded. Connect to the internet once, or see the README to install it locally.";
    canvas.parentNode.replaceChild(box, canvas);
  }

  if (ready()) {
    Chart.defaults.font.family = '"Segoe UI", Inter, system-ui, sans-serif';
    Chart.defaults.color = C.slate;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.maintainAspectRatio = false;
    Chart.defaults.responsive = true;
  }

  function make(id, config) {
    var canvas = document.getElementById(id);
    if (!canvas) return null;
    if (!ready()) { fallback(id); return null; }
    if (registry[id]) registry[id].destroy();
    registry[id] = new Chart(canvas.getContext("2d"), config);
    return registry[id];
  }

  function bar(id, labels, datasets, opts) {
    opts = opts || {};
    return make(id, {
      type: "bar",
      data: { labels: labels, datasets: datasets.map(function (d) { return Object.assign({ borderRadius: 6, maxBarThickness: 46 }, d); }) },
      options: {
        indexAxis: opts.horizontal ? "y" : "x",
        plugins: { legend: { display: datasets.length > 1 || !!opts.legend, position: "bottom" } },
        scales: {
          x: { stacked: !!opts.stacked, grid: { display: false }, max: opts.horizontal ? opts.max : undefined, beginAtZero: true },
          y: { stacked: !!opts.stacked, beginAtZero: true, max: opts.horizontal ? undefined : opts.max, grid: { color: C.light } }
        }
      }
    });
  }

  function line(id, labels, datasets, opts) {
    opts = opts || {};
    return make(id, {
      type: "line",
      data: { labels: labels, datasets: datasets.map(function (d) {
        return Object.assign({ tension: 0.35, borderWidth: 3, pointRadius: 4, pointBackgroundColor: "#fff", pointBorderWidth: 2, spanGaps: true }, d); }) },
      options: {
        plugins: { legend: { display: datasets.length > 1, position: "bottom" } },
        scales: { x: { grid: { display: false } }, y: { min: opts.min, max: opts.max, grid: { color: C.light } } }
      }
    });
  }

  function radar(id, labels, datasets, max) {
    return make(id, {
      type: "radar",
      data: { labels: labels, datasets: datasets },
      options: {
        plugins: { legend: { position: "bottom" } },
        scales: { r: { min: 0, max: max || 10, ticks: { stepSize: 2, backdropColor: "transparent" }, grid: { color: C.light }, angleLines: { color: C.light } } }
      }
    });
  }

  function doughnut(id, labels, values, colors) {
    return make(id, {
      type: "doughnut",
      data: { labels: labels, datasets: [{ data: values, backgroundColor: colors, borderWidth: 2, borderColor: "#fff" }] },
      options: { cutout: "65%", plugins: { legend: { position: "bottom" } } }
    });
  }

  // Percentage gauge: a doughnut with the value written in the middle
  function gauge(id, value, color) {
    var v = Math.max(0, Math.min(100, Number(value) || 0));
    var centre = {
      id: "centre",
      afterDraw: function (chart) {
        var a = chart.chartArea, ctx = chart.ctx;
        ctx.save(); ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillStyle = "#0f172a"; ctx.font = "700 30px 'Segoe UI', sans-serif";
        ctx.fillText(v.toFixed(1) + "%", (a.left + a.right) / 2, (a.top + a.bottom) / 2 - 6);
        ctx.fillStyle = "#64748b"; ctx.font = "12px 'Segoe UI', sans-serif";
        ctx.fillText("estimated", (a.left + a.right) / 2, (a.top + a.bottom) / 2 + 16);
        ctx.restore();
      }
    };
    return make(id, {
      type: "doughnut",
      data: { labels: ["Placement probability", "Remaining"], datasets: [{ data: [v, 100 - v], backgroundColor: [color || C.primary, C.light], borderWidth: 0 }] },
      options: { cutout: "76%", plugins: { legend: { display: false }, tooltip: { enabled: false } } },
      plugins: [centre]
    });
  }

  function colorForProbability(p) { return p >= 70 ? C.success : (p >= 40 ? C.warning : C.danger); }

  // Turn any chart canvas that is still empty into a friendly message (no data)
  function emptyNote(id, msg) { fallback(id, msg); }

  return { C: C, make: make, bar: bar, line: line, radar: radar, doughnut: doughnut, gauge: gauge,
           colorForProbability: colorForProbability, emptyNote: emptyNote, ready: ready,
           data: function (id) { var el = document.getElementById(id); return el ? JSON.parse(el.textContent) : null; } };
})();
