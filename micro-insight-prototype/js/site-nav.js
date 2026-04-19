(function () {
  document.querySelectorAll(".nav").forEach(function (nav) {
    var toggle = nav.querySelector(".nav-menu-toggle");
    var collapse = nav.querySelector(".nav-collapse");
    if (!toggle || !collapse) return;

    function setOpen(open) {
      nav.setAttribute("data-open", open ? "true" : "false");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    }

    toggle.addEventListener("click", function () {
      var open = nav.getAttribute("data-open") === "true";
      setOpen(!open);
    });

    collapse.querySelectorAll("a").forEach(function (a) {
      a.addEventListener("click", function () {
        setOpen(false);
      });
    });
  });
})();
