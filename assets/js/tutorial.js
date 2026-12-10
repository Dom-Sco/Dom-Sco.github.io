// Shared behaviour for tutorial and article pages (body.article).
// highlight.js is loaded from the CDN on each page; this colours every
// <pre><code class="language-..."> block once the page has been parsed, then
// adds a copy button, a reading-progress bar, a read-time estimate and an
// "On this page" list when the article has enough headings.
(function () {
  "use strict";

  // Drop the blank lines the pages leave at the start and end of each snippet.
  document.querySelectorAll("pre > code").forEach(function (code) {
    code.textContent = code.textContent.replace(/^\s*\n/, "").replace(/\s+$/, "");
  });

  if (window.hljs) {
    hljs.highlightAll();
  }

  var body = document.body;
  if (!body || !body.classList.contains("article")) return;

  // ---------- Code blocks: label + copy button ----------

  document.querySelectorAll("pre > code").forEach(function (code) {
    var pre = code.parentElement;
    var langClass = Array.prototype.find.call(code.classList, function (c) {
      return c.indexOf("language-") === 0;
    });
    var label = langClass ? langClass.slice(9) : "code";

    var bar = document.createElement("div");
    bar.className = "code-bar";
    var name = document.createElement("span");
    name.textContent = label;
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "code-copy";
    btn.textContent = "Copy";
    btn.addEventListener("click", function () {
      var text = code.textContent;
      var done = function () {
        btn.textContent = "Copied!";
        setTimeout(function () { btn.textContent = "Copy"; }, 1600);
      };
      // Older browsers and some embedded views block the Clipboard API.
      var fallback = function () {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        var ok = false;
        try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
        document.body.removeChild(ta);
        if (ok) done(); else btn.textContent = "Press Ctrl+C";
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else {
        fallback();
      }
    });
    bar.appendChild(name);
    bar.appendChild(btn);
    pre.insertBefore(bar, code);
  });

  // ---------- Read time ----------

  var h1 = document.querySelector("body.article > h1");
  if (h1) {
    var words = (body.innerText || "").split(/\s+/).length;
    var minutes = Math.max(1, Math.round(words / 220));
    var meta = document.createElement("p");
    meta.className = "meta";
    meta.textContent = "About " + minutes + " min read";
    h1.insertAdjacentElement("afterend", meta);
  }

  // ---------- "On this page" ----------

  var heads = Array.prototype.filter.call(
    document.querySelectorAll("body.article h2, body.article h3"),
    function (h) { return !h.closest(".download-section"); }
  );
  if (heads.length >= 3 && h1) {
    var used = {};
    var items = heads.map(function (h) {
      if (!h.id) {
        var base = h.textContent.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "section";
        var id = base, n = 2;
        while (used[id] || document.getElementById(id)) id = base + "-" + n++;
        h.id = id;
      }
      used[h.id] = true;
      return '<li class="' + (h.tagName === "H3" ? "sub" : "") + '"><a href="#' + h.id + '">' +
        h.textContent.replace(/[&<>]/g, "") + "</a></li>";
    });
    var toc = document.createElement("details");
    toc.className = "toc";
    toc.open = true;
    toc.innerHTML = "<summary>On this page</summary><ol>" + items.join("") + "</ol>";
    (document.querySelector(".meta") || h1).insertAdjacentElement("afterend", toc);
  }

  // ---------- Reading progress ----------

  var bar2 = document.createElement("div");
  bar2.className = "read-progress";
  bar2.setAttribute("aria-hidden", "true");
  document.body.appendChild(bar2);

  var ticking = false;
  function update() {
    var doc = document.documentElement;
    var max = doc.scrollHeight - doc.clientHeight;
    var p = max > 0 ? Math.min(1, Math.max(0, doc.scrollTop / max)) : 0;
    bar2.style.transform = "scaleX(" + p + ")";
    ticking = false;
  }
  window.addEventListener("scroll", function () {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(update);
    }
  }, { passive: true });
  window.addEventListener("resize", update);
  update();
})();
