// Runs in <head> before the page paints, so a saved light/dark choice is
// applied without a flash. The toggle button itself lives in nav.js.
(function () {
  var root = document.documentElement;
  root.classList.add("js");
  try {
    var saved = localStorage.getItem("theme");
    if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);
  } catch (e) {
    /* storage can be blocked; fall back to the system setting */
  }
})();
