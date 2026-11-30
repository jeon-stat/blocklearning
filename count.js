// 방문 수 세기 (GoatCounter, 쿠키 없음): 웹 사이트 주소에서만, 페이지 경로·제목·들어온 곳(다른 사이트 주소)·화면 크기만 보낸다.
// 다른 회사 스크립트를 불러오지 않고 이 코드가 작은 이미지 한 장을 요청할 뿐이라, 화면의 데이터·프로젝트는 읽지도 보내지도 않는다.
(() => {
  if (location.hostname !== "blocklearning.co.kr") return;              // 내 PC 미리보기·설치형은 세지 않음
  const ref = document.referrer && !document.referrer.startsWith(location.origin) ? document.referrer : "";
  const q = new URLSearchParams({
    p: location.pathname,                                               // 주소 뒤의 ?·# (작업 번호 등)은 보내지 않음
    t: document.title,
    r: ref,
    s: `${screen.width},${screen.height},${window.devicePixelRatio || 1}`,
    rnd: Math.random().toString(36).slice(2),
  });
  new Image().src = "https://blocklearning.goatcounter.com/count?" + q;
})();
