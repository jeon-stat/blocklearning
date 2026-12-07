// 사용 설명서(guide.html): 명령 복사 단추, 목차에서 지금 읽는 곳 표시
(function () {
  "use strict";
  document.querySelectorAll("pre > code").forEach(function (code) {
    var pre = code.parentNode, b = document.createElement("button");
    b.className = "copy";
    b.type = "button";
    b.textContent = "복사";
    b.onclick = function () {
      var done = function () { b.textContent = "복사됨"; setTimeout(function () { b.textContent = "복사"; }, 1500); };
      if (navigator.clipboard) navigator.clipboard.writeText(code.textContent).then(done, function () {});
    };
    pre.classList.add("has-copy");
    pre.appendChild(b);
  });
  var links = Array.prototype.slice.call(document.querySelectorAll("nav.toc a"));
  var secs = Array.prototype.slice.call(document.querySelectorAll("main section[id]"));
  if (!links.length || !secs.length) return;
  // 지금 읽는 절 = 화면 위쪽 1/3 지점을 지난 마지막 절 (맨 아래까지 내리면 마지막 절)
  var ticking = false;
  function mark() {
    ticking = false;
    var line = window.innerHeight / 3, cur = null;
    secs.forEach(function (s) { if (s.getBoundingClientRect().top <= line) cur = s; });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) cur = secs[secs.length - 1];
    var id = cur ? cur.id : "";
    links.forEach(function (a) { a.classList.toggle("on", a.getAttribute("href") === "#" + id); });
  }
  function ask() { if (!ticking) { ticking = true; window.requestAnimationFrame(mark); } }
  window.addEventListener("scroll", ask, { passive: true });
  window.addEventListener("resize", ask);
  mark();
})();
