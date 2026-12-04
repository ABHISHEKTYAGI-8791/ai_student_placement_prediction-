/* PlacementAI - small UI behaviours (no framework). */
(function () {
  "use strict";

  // Mobile sidebar
  var btn = document.getElementById("menuBtn"), backdrop = document.getElementById("sidebarBackdrop");
  if (btn) btn.addEventListener("click", function () { document.body.classList.toggle("sidebar-open"); });
  if (backdrop) backdrop.addEventListener("click", function () { document.body.classList.remove("sidebar-open"); });

  // Dismissible alerts (+ auto-hide success messages)
  document.querySelectorAll(".alert").forEach(function (alertEl) {
    var close = alertEl.querySelector(".alert-close");
    if (close) close.addEventListener("click", function () { alertEl.remove(); });
    if (alertEl.classList.contains("alert-success")) setTimeout(function () { alertEl.remove(); }, 7000);
  });

  // Confirm dialogs:  <form data-confirm="Are you sure?">
  document.querySelectorAll("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (!window.confirm(form.getAttribute("data-confirm"))) e.preventDefault();
    });
  });

  // Loading state on submit:  <form data-loading="Training...">
  document.querySelectorAll("form[data-loading]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (e.defaultPrevented) return;
      var submit = form.querySelector("button[type=submit]");
      if (!submit) return;
      submit.dataset.original = submit.innerHTML;
      submit.innerHTML = form.getAttribute("data-loading");
      setTimeout(function () { submit.classList.add("loading"); }, 0);
    });
  });
  window.addEventListener("pageshow", function () {   // restore buttons after the Back button
    document.querySelectorAll("button.loading").forEach(function (b) {
      b.classList.remove("loading"); if (b.dataset.original) b.innerHTML = b.dataset.original;
    });
  });

  // Show / hide password
  document.querySelectorAll("[data-toggle-password]").forEach(function (t) {
    t.addEventListener("click", function () {
      var input = document.getElementById(t.getAttribute("data-toggle-password"));
      if (!input) return;
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      t.textContent = show ? "Hide" : "Show";
    });
  });

  // Fill the demo credentials:  <button data-fill-email="..." data-fill-password="...">
  document.querySelectorAll("[data-fill-email]").forEach(function (b) {
    b.addEventListener("click", function () {
      document.getElementById("email").value = b.getAttribute("data-fill-email");
      document.getElementById("password").value = b.getAttribute("data-fill-password");
    });
  });

  // Print button
  document.querySelectorAll("[data-print]").forEach(function (b) {
    b.addEventListener("click", function () { window.print(); });
  });

  // Simple tab groups:  <div data-tabs="targetId"> <button class="tab" data-tab="x">
  document.querySelectorAll("[data-tabs]").forEach(function (group) {
    group.querySelectorAll(".tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        group.querySelectorAll(".tab").forEach(function (t) { t.classList.remove("active"); });
        tab.classList.add("active");
        group.dispatchEvent(new CustomEvent("tabchange", { detail: tab.getAttribute("data-tab") }));
      });
    });
  });
})();
