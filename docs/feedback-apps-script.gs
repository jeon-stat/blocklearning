// 수업 자료(lesson.html) 의견 창 → 구글 스프레드시트
// 쓰는 법: 의견을 받을 스프레드시트에서 [확장 프로그램 → Apps Script]를 열고 이 코드를 붙여 넣은 뒤
// [배포 → 새 배포 → 웹 앱], '다음 사용자 인증 정보로 실행: 나', '액세스 권한: 모든 사용자'로 배포한다.
// 나온 웹 앱 주소(https://script.google.com/macros/s/…/exec)를 docs/guide/lesson.js의 ENDPOINT에 넣는다.

var SHEET = "의견";
var MAX_PER_MINUTE = 20;                       // 한꺼번에 몰려 들어오는 글(스팸) 막기

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    var d = JSON.parse((e && e.postData && e.postData.contents) || "{}");
    if (d.website) return reply("ok");          // 사람에게는 보이지 않는 칸을 채웠으면 자동 프로그램: 저장하지 않음
    var message = clip(d.message, 2000);
    if (!message) return reply("empty");
    var cache = CacheService.getScriptCache();
    var n = Number(cache.get("n") || 0);
    if (n >= MAX_PER_MINUTE) return reply("busy");
    cache.put("n", String(n + 1), 60);
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var sh = ss.getSheetByName(SHEET) || ss.insertSheet(SHEET);
    if (sh.getLastRow() === 0) sh.appendRow(["받은 때", "페이지", "가르치는 곳", "의견", "답장 이메일"]);
    sh.appendRow([new Date(), clip(d.page, 100), clip(d.level, 20), message, clip(d.contact, 200)]);
    return reply("ok");
  } catch (err) {
    return reply("error");
  } finally {
    lock.releaseLock();
  }
}

// 글자 수를 자르고, =·+·-·@로 시작하면 앞에 '를 붙여 시트가 수식으로 읽지 않게 함
function clip(v, n) {
  var s = String(v == null ? "" : v).trim().slice(0, n);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

function reply(s) {
  return ContentService.createTextOutput(s).setMimeType(ContentService.MimeType.TEXT);
}
