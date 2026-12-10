// Behaviour shared by the landing pages (home, tutorial hub, posts, tutoring):
//  - fade/slide-in of .reveal elements as they scroll into view
//  - live search on the tutorial hub
(function () {
  "use strict";

  // ---------- Reveal on scroll ----------
  var items = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && items.length) {
    var io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
    );
    items.forEach(function (el) { io.observe(el); });
  } else {
    items.forEach(function (el) { el.classList.add("in"); });
  }

  // ---------- Hub search ----------
  var input = document.getElementById("hub-search");
  if (!input) return;

  var topics = Array.prototype.slice.call(document.querySelectorAll(".topic"));
  var empty = document.getElementById("hub-empty");

  function filter() {
    var q = input.value.trim().toLowerCase();
    var shown = 0;
    topics.forEach(function (topic) {
      var any = false;
      topic.querySelectorAll(".card").forEach(function (card) {
        var hit = !q || card.textContent.toLowerCase().indexOf(q) !== -1;
        card.hidden = !hit;
        if (hit) any = true;
      });
      topic.hidden = !any;
      if (any) shown++;
    });
    if (empty) empty.hidden = shown !== 0;
  }

  input.addEventListener("input", filter);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Escape") { input.value = ""; filter(); }
  });
})();
