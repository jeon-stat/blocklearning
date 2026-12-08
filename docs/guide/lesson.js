// 수업 자료(lesson.html)의 의견 창: 적은 것을 운영자의 구글 스프레드시트로 보낸다 (구글 Apps Script 웹 앱, docs/feedback-apps-script.gs).
// 보내는 것은 가르치는 곳·의견·(적었으면) 이메일·이 페이지 주소뿐이다. 보낼 곳이 정해지기 전에는 의견 칸을 보이지 않는다.
(function () {
  "use strict";
  var ENDPOINT = "https://script.google.com/macros/s/AKfycbyRgS93w3GUmw6NEri4n-HF8zRyx8leV9ba0mcmnPrX8bFbeDYtVPmjrG5Chna392habA/exec";                                      // Apps Script 웹 앱 주소 (https://script.google.com/macros/s/…/exec)
  var form = document.getElementById("feedback-form");
  if (!form || !/^https:\/\/script\.google\.com\/macros\/s\/[\w-]+\/exec$/.test(ENDPOINT)) return;
  document.getElementById("feedback").hidden = false;
  Array.prototype.forEach.call(document.querySelectorAll('[href="#feedback"]'), function (a) {
    a.hidden = false;
    if (a.parentNode.tagName === "LI") a.parentNode.hidden = false;
  });
  var status = document.getElementById("fb-status");
  var button = form.querySelector('button[type="submit"]');
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var msg = form.message.value.trim();
    if (!msg) { status.textContent = "의견을 적어 주세요"; form.message.focus(); return; }
    if (form.contact.value && !form.contact.checkValidity()) { status.textContent = "이메일 모양이 아닙니다"; form.contact.focus(); return; }
    button.disabled = true;
    status.textContent = "보내는 중…";
    var body = JSON.stringify({
      page: location.pathname, level: form.level.value, message: msg.slice(0, 2000),
      contact: form.contact.value.trim().slice(0, 200), website: form.website.value,
    });
    // Apps Script는 다른 주소로 넘겨 답하므로 답을 읽지 않는 방식(no-cors)으로 보낸다: 네트워크가 끊긴 경우만 실패로 안다.
    fetch(ENDPOINT, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: body })
      .then(function () {
        form.reset();
        status.textContent = "보냈습니다. 고맙습니다.";
      }, function () {
        status.textContent = "보내지 못했습니다. 인터넷 연결을 확인하고 다시 눌러 주세요.";
      })
      .then(function () { button.disabled = false; });
  });
})();
