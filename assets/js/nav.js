// Site-wide navigation: top bar, breadcrumbs and a slide-out menu listing
// every tutorial. Loaded with <script defer> on every page.
//
// To add a tutorial, add it to SITE below (in reading order) and to
// tutorialhub.html. Previous/Next buttons at the bottom of each page are
// plain HTML, generated from this same order by tools/build_pager.py, so they
// work without JavaScript.
(function () {
  "use strict";

  var SITE = {
    topics: [
      {
        id: "regression",
        title: "Regression",
        pages: [
          { path: "Regression/regressionanalysis.html", title: "Regression Analysis" },
          { path: "Regression/linearregression.html", title: "Linear Regression" },
          { path: "Regression/polynomialregression.html", title: "Polynomial Regression" },
          { path: "Regression/elasticnet.html", title: "Elastic Net" }
        ]
      },
      {
        id: "classification",
        title: "Classification",
        pages: [
          { path: "Classification/classification.html", title: "Classification" },
          { path: "Classification/logisticregression.html", title: "Logistic Regression" },
          { path: "Classification/softmaxregression.html", title: "Softmax Regression" },
          { path: "Classification/LDA.html", title: "Linear Discriminant Analysis" },
          { path: "Classification/QDA.html", title: "Quadratic Discriminant Analysis" },
          { path: "Classification/SVM.html", title: "Support Vector Machines" },
          { path: "Classification/naivebayes.html", title: "Naive Bayes" },
          { path: "Classification/Perceptron.html", title: "Perceptron" },
          { path: "Classification/tree.html", title: "Trees and Random Forests" }
        ]
      },
      {
        id: "other-basic-methods",
        title: "Other Basic ML Methods",
        pages: [
          { path: "OtherBasicMLMethods/kmeans.html", title: "K-Means Clustering" },
          { title: "K-Nearest Neighbors", soon: true }
        ]
      },
      {
        id: "neural-networks",
        title: "Neural Networks",
        pages: [
          { title: "Intro to Neural Networks", soon: true },
          { title: "YOLO: Real-Time Object Detection", soon: true }
        ]
      },
      {
        id: "reinforcement-learning",
        title: "Reinforcement Learning",
        pages: [
          { path: "ReinforcementLearning/MCTS.html", title: "Monte Carlo Tree Search" },
          { path: "ReinforcementLearning/alphazero.html", title: "AlphaZero" }
        ]
      },
      {
        id: "further-methods",
        title: "Further Methods",
        pages: [
          { path: "OtherML/bayes.html", title: "Bayesian Inference with Pyro" }
        ]
      }
    ],
    posts: [
      { path: "OtherPosts/SkillSprout.html", title: "SkillSprout" },
      {
        path: "OtherPosts/groupactionsandminimumofconvexfunctions.html",
        title: "Group Actions and Minimums of Convex Functions"
      }
    ],
    hub: "tutorialhub.html",
    postsIndex: "otherposts.html",
    tutoring: "Paid Help.html",
    github: "https://github.com/Dom-Sco"
  };

  // ---------- Where are we? ----------

  var script = document.currentScript || document.querySelector('script[src$="assets/js/nav.js"]');
  if (!script) return;
  var rootUrl = new URL("../../", script.src); // site root, from assets/js/nav.js
  var here = decodeURIComponent(location.pathname);
  var rel = here.slice(decodeURIComponent(rootUrl.pathname).length);
  if (rel === "" || rel.slice(-1) === "/") rel += "index.html";
  if (!/\.[a-z0-9]+$/i.test(rel)) rel += ".html"; // GitHub Pages serves /page for page.html

  function href(path) {
    return rootUrl.pathname + path.split("/").map(encodeURIComponent).join("/");
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  var current = null; // {kind: 'tutorial'|'post', topic, page}
  SITE.topics.forEach(function (t) {
    t.pages.forEach(function (p) {
      if (p.path === rel) current = { kind: "tutorial", topic: t, page: p };
    });
  });
  SITE.posts.forEach(function (p) {
    if (p.path === rel) current = { kind: "post", page: p };
  });

  // ---------- Top bar ----------

  function link(path, label, extra) {
    var isHere = path === rel || (extra && extra.also && extra.also(rel));
    return '<a href="' + href(path) + '"' + (isHere ? ' aria-current="page"' : "") + ">" + label + "</a>";
  }

  var tutorialsActive = function (r) { return current && current.kind === "tutorial"; };
  var postsActive = function (r) { return current && current.kind === "post"; };

  var bar = document.createElement("header");
  bar.className = "sn-bar";
  bar.innerHTML =
    '<button type="button" class="sn-menu-btn" aria-controls="sn-drawer" aria-expanded="false">' +
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">' +
    '<path d="M4 6h16M4 12h16M4 18h16"/></svg><span>Menu</span></button>' +
    '<a class="sn-brand" href="' + href("index.html") + '"><span class="sn-logo" aria-hidden="true"></span>Dominic Scocchera</a>' +
    '<nav class="sn-links" aria-label="Main">' +
    link("index.html", "Home") +
    link(SITE.hub, "Tutorials", { also: tutorialsActive }) +
    link(SITE.postsIndex, "Other Posts", { also: postsActive }) +
    '<a href="' + SITE.github + '" target="_blank" rel="noopener noreferrer">GitHub</a>' +
    "</nav>" +
    '<button type="button" class="sn-theme" aria-label="Toggle dark mode" title="Toggle dark mode">' +
    '<svg class="sn-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>' +
    '<svg class="sn-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>' +
    "</button>";

  // ---------- Slide-out menu ----------

  var topicsHtml = SITE.topics
    .map(function (t) {
      var open = current && current.topic === t ? " open" : "";
      var items = t.pages
        .map(function (p) {
          if (p.soon) {
            return '<li><span class="sn-soon">' + esc(p.title) + "<em>soon</em></span></li>";
          }
          var cur = p.path === rel ? ' aria-current="page"' : "";
          return '<li><a href="' + href(p.path) + '"' + cur + ">" + esc(p.title) + "</a></li>";
        })
        .join("");
      return "<details" + open + "><summary>" + esc(t.title) + "</summary><ul>" + items + "</ul></details>";
    })
    .join("");

  var postsHtml = SITE.posts
    .map(function (p) {
      var cur = p.path === rel ? ' aria-current="page"' : "";
      return '<a href="' + href(p.path) + '"' + cur + ">" + esc(p.title) + "</a>";
    })
    .join("");

  function plain(path, label) {
    return '<a href="' + href(path) + '"' + (path === rel ? ' aria-current="page"' : "") + ">" + label + "</a>";
  }

  var overlay = document.createElement("div");
  overlay.className = "sn-overlay";

  var drawer = document.createElement("aside");
  drawer.className = "sn-drawer";
  drawer.id = "sn-drawer";
  drawer.setAttribute("aria-label", "Site menu");
  drawer.innerHTML =
    '<div class="sn-drawer-head"><span>Dominic Scocchera</span>' +
    '<button type="button" class="sn-close" aria-label="Close menu">&times;</button></div>' +
    '<div class="sn-drawer-body">' +
    plain("index.html", "Home") +
    "<h2>Tutorials</h2>" +
    plain(SITE.hub, "All tutorials") +
    topicsHtml +
    "<h2>Other Posts</h2>" +
    plain(SITE.postsIndex, "All posts") +
    postsHtml +
    "<h2>More</h2>" +
    plain(SITE.tutoring, "Tutoring") +
    '<a href="' + SITE.github + '" target="_blank" rel="noopener noreferrer">GitHub</a>' +
    "</div>";

  // ---------- Breadcrumbs ----------

  function crumbs() {
    var trail = [];
    var home = [href("index.html"), "Home"];
    if (rel === "index.html") return null;
    if (current && current.kind === "tutorial") {
      trail = [
        home,
        [href(SITE.hub), "Tutorials"],
        [href(SITE.hub) + "#" + current.topic.id, current.topic.title],
        [null, current.page.title]
      ];
    } else if (current && current.kind === "post") {
      trail = [home, [href(SITE.postsIndex), "Other Posts"], [null, current.page.title]];
    } else if (rel === SITE.hub) {
      trail = [home, [null, "Tutorials"]];
    } else if (rel === SITE.postsIndex) {
      trail = [home, [null, "Other Posts"]];
    } else if (rel === SITE.tutoring) {
      trail = [home, [null, "Tutoring"]];
    } else {
      return null; // unknown page: top bar only
    }
    var nav = document.createElement("nav");
    nav.className = "sn-crumbs";
    nav.setAttribute("aria-label", "Breadcrumb");
    nav.innerHTML =
      "<ol>" +
      trail
        .map(function (c) {
          return c[0]
            ? '<li><a href="' + c[0] + '">' + esc(c[1]) + "</a></li>"
            : '<li aria-current="page">' + esc(c[1]) + "</li>";
        })
        .join("") +
      "</ol>";
    return nav;
  }

  // ---------- Open / close ----------

  var root = document.documentElement;
  var menuBtn = null;

  function setOpen(open) {
    root.classList.toggle("sn-open", open);
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      drawer.querySelector(".sn-close").focus();
    } else {
      menuBtn.focus();
    }
  }

  function init() {
    root.classList.add("sn-on");
    document.body.insertBefore(bar, document.body.firstChild);
    document.body.appendChild(overlay);
    document.body.appendChild(drawer);

    var c = crumbs();
    if (c) bar.insertAdjacentElement("afterend", c);

    // Topic colour for article accents (see tutorial.css)
    if (current && current.topic) {
      root.style.setProperty("--c", "var(--c-" + current.topic.id + ")");
    }

    bar.querySelector(".sn-theme").addEventListener("click", function () {
      var dark =
        root.getAttribute("data-theme") === "dark" ||
        (!root.getAttribute("data-theme") && window.matchMedia("(prefers-color-scheme: dark)").matches);
      var next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) { /* ignore */ }
    });

    menuBtn = bar.querySelector(".sn-menu-btn");
    menuBtn.addEventListener("click", function () { setOpen(true); });
    drawer.querySelector(".sn-close").addEventListener("click", function () { setOpen(false); });
    overlay.addEventListener("click", function () { setOpen(false); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && root.classList.contains("sn-open")) setOpen(false);
    });
    drawer.addEventListener("click", function (e) {
      var a = e.target.closest && e.target.closest("a");
      // same-page anchors should close the menu; real navigation does it anyway
      if (a && a.getAttribute("href").charAt(0) === "#") setOpen(false);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
