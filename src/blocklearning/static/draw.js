// BlockLearning 그림판: ⑤ [그려서 추론]의 획을 모델 입력 크기의 흑백 그림으로 (전처리는 여기 한 곳).
// 순서 (Quick, Draw! 낙서 그림을 만든 규칙과 같게):
//   1) 정규화: 잉크 둘레 상자의 왼쪽 위를 0, 긴 변을 255로 (가로세로 비율 유지)
//   2) 놓기: 256 상자를 (256 + 2·pad + line) 정사각형 한가운데 두고 (짧은 변 쪽도 가운데로) 그림 한 변 칸 수로 줄임
//   3) 둥근 선 긋기: 굵기 line (256 단위, 끝·꺾임은 둥글게, 점 하나면 동그라미)
//   4) 한 칸을 SS×SS 점으로 나눠 덮인 비율 = 0~1 (회색 그대로, 이진화하지 않음)
// 데이터셋마다 다른 값은 PRESET: line·pad = 256 단위, ink = 잉크의 값 (1: 검은 바탕에 흰 선, 0: 흰 바탕에 검은 선).
// 그림은 PGM(P5) 바이트로 Python에 넘김 (predict.read_new의 images, 웹·설치형이 같은 코드로 읽음). 브라우저 밖으로 보내지 않음.
(function () {
"use strict";
const SS = 8;
const PRESET = {
  default: { line: 16, pad: 16, ink: 0 },          // 모르는 그림 데이터: 흰 바탕에 검은 선
  doodles: { line: 16, pad: 16, ink: 1 },          // 낙서 20종 (28×28, Quick, Draw! numpy_bitmap과 같은 규칙)
  digits: { line: 48, pad: 0, ink: 1 },            // 손글씨 숫자 (32×32 0·1 비트맵, 숫자가 칸을 채움)
};
function preset(example) { return Object.assign({}, PRESET.default, PRESET[example] || {}); }

function bbox(strokes) {                                  // 모든 점의 둘레 [x0, y0, x1, y1] (점이 없으면 null)
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) for (const [x, y] of s) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return x0 === Infinity ? null : [x0, y0, x1, y1];
}

// 획들 ([[x, y], …]의 목록, 화면 좌표) → 덮인 비율 (H×W, 0~1, 행 우선). 가로세로가 다르면 짧은 쪽 칸 수로 그리고 가운데
function coverage(strokes, H, W, opts) {
  const o = Object.assign({}, PRESET.default, opts || {}), b = bbox(strokes || []);
  const out = new Float32Array(H * W);
  if (!b) return out;
  const span = Math.max(b[2] - b[0], b[3] - b[1]), k = span > 0 ? 255 / span : 0;     // 1) 점 하나만이면 가운데 점
  const tot = 2 * o.pad + o.line, side = Math.min(H, W), sc = side / (256 + tot);      // 2) 256 단위 → 출력 칸
  const ox = (256 - (b[2] - b[0]) * k) / 2 + tot / 2, oy = (256 - (b[3] - b[1]) * k) / 2 + tot / 2;
  const dx = (W - side) / 2, dy = (H - side) / 2, r = o.line * sc / 2, r2 = r * r;
  const map = ([x, y]) => [((x - b[0]) * k + ox) * sc + dx, ((y - b[1]) * k + oy) * sc + dy];
  const GW = W * SS, GH = H * SS, hit = new Uint8Array(GW * GH);
  for (const s of strokes) {                                                          // 3) 선분까지 거리 ≤ 반지름
    if (!s.length) continue;
    const pts = s.map(map);
    for (let i = 0; i < Math.max(1, pts.length - 1); i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[Math.min(i + 1, pts.length - 1)];
      const ex = bx - ax, ey = by - ay, L2 = ex * ex + ey * ey;
      const gx0 = Math.max(0, Math.floor((Math.min(ax, bx) - r) * SS)), gx1 = Math.min(GW - 1, Math.ceil((Math.max(ax, bx) + r) * SS));
      const gy0 = Math.max(0, Math.floor((Math.min(ay, by) - r) * SS)), gy1 = Math.min(GH - 1, Math.ceil((Math.max(ay, by) + r) * SS));
      for (let gy = gy0; gy <= gy1; gy++) {
        const py = (gy + 0.5) / SS;
        for (let gx = gx0; gx <= gx1; gx++) {
          const px = (gx + 0.5) / SS;
          const t = L2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * ex + (py - ay) * ey) / L2)) : 0;
          const qx = px - (ax + t * ex), qy = py - (ay + t * ey);
          if (qx * qx + qy * qy <= r2) hit[gy * GW + gx] = 1;
        }
      }
    }
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {                           // 4) SS×SS 평균
    let n = 0;
    for (let sy = 0; sy < SS; sy++) for (let sx = 0; sx < SS; sx++) n += hit[(y * SS + sy) * GW + x * SS + sx];
    out[y * W + x] = n / (SS * SS);
  }
  return out;
}

// 획들 → 모델에 넣을 그림 값 (H×W, 0~1, 학습 데이터의 흑백 방향). 획이 없으면 null
function pixels(strokes, H, W, opts) {
  const o = Object.assign({}, PRESET.default, opts || {});
  if (!bbox(strokes || [])) return null;
  const c = coverage(strokes, H, W, o);
  return o.ink ? c : c.map((v) => 1 - v);
}

function pgm(values, H, W) {                             // 0~1 값 → 흑백 PGM(P5) 바이트 (Pillow가 읽음)
  const head = `P5\n${W} ${H}\n255\n`, out = new Uint8Array(head.length + H * W);
  for (let i = 0; i < head.length; i++) out[i] = head.charCodeAt(i);
  for (let i = 0; i < H * W; i++) out[head.length + i] = Math.max(0, Math.min(255, Math.round(values[i] * 255)));
  return out;
}
function b64(bytes) {
  if (typeof Buffer !== "undefined" && typeof btoa === "undefined") return Buffer.from(bytes).toString("base64");
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
// 획들 → predict의 images 한 칸 {name, data(base64 PGM)} (획이 없으면 null)
function image(strokes, H, W, opts, name = "그림") {
  const v = pixels(strokes, H, W, opts);
  return v ? { name, data: b64(pgm(v, H, W)) } : null;
}

const API = { PRESET, preset, bbox, coverage, pixels, pgm, b64, image };
if (typeof module !== "undefined") module.exports = API;
if (typeof document === "undefined") return;             // node: 화면 없음

// 그림판: canvas 위에 마우스·손가락(Pointer Events)으로 그림. 획을 시작할 때 on.start(), 마칠 때마다 on.end(획들)
function pad(canvas, on) {
  const R = 560;                                          // 그리는 해상도 (화면 크기는 CSS)
  canvas.width = canvas.height = R;
  const ctx = canvas.getContext("2d");
  let strokes = [], cur = null, who = null;
  const at = (e) => { const b = canvas.getBoundingClientRect(); return [(e.clientX - b.left) * R / b.width, (e.clientY - b.top) * R / b.height]; };
  const line = () => { ctx.lineWidth = R * 0.05; ctx.lineCap = ctx.lineJoin = "round"; ctx.strokeStyle = ctx.fillStyle = "#111"; };
  function paint(s, from = 0) {
    line();
    if (s.length === 1) { ctx.beginPath(); ctx.arc(s[0][0], s[0][1], ctx.lineWidth / 2, 0, Math.PI * 2); ctx.fill(); return; }
    ctx.beginPath();
    ctx.moveTo(s[Math.max(0, from - 1)][0], s[Math.max(0, from - 1)][1]);
    for (let i = Math.max(1, from); i < s.length; i++) ctx.lineTo(s[i][0], s[i][1]);
    ctx.stroke();
  }
  function clear() { strokes = []; cur = null; who = null; ctx.clearRect(0, 0, R, R); }
  // 폰: CSS touch-action만으로는 손가락 끌기가 화면 스크롤로 넘어가 획이 끊기는 브라우저가 있음 (스크롤되는 칸 안의 그림판) → 터치 기본 동작을 직접 막음
  const stop = (e) => { if (e.cancelable) e.preventDefault(); };
  for (const t of ["touchstart", "touchmove"]) canvas.addEventListener(t, stop, { passive: false });
  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (cur && e.isPrimary && e.pointerId !== who) finish();   // 지난 획의 끝(pointerup)을 놓쳤으면 그 획을 마치고 새로 (안 그러면 다음 획이 모두 막힘)
    if (cur) return;
    e.preventDefault();
    try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* 놓쳐도 그림은 그려짐 */ }
    who = e.pointerId;
    cur = [at(e)];
    strokes.push(cur);
    paint(cur);
    if (on.start) on.start();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!cur || e.pointerId !== who) return;
    e.preventDefault();
    const n = cur.length;
    const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    for (const ev of (evs.length ? evs : [e])) cur.push(at(ev));
    paint(cur, n);
  });
  function finish() { cur = null; who = null; on.end(strokes); }
  const end = (e) => { if (cur && e.pointerId === who) finish(); };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("lostpointercapture", end);
  return { clear, strokes: () => strokes };
}
window.DLDraw = Object.assign({ pad }, API);
})();
