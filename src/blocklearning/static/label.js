// BlockLearning 데이터 준비(라벨링 작업실): 격자(카드) + 옆 크게 보기 + 단축키 + 규칙·가져오기·내보내기. 계산·저장은 서버(/api/label/*).
// 소리 작업(audio_folder): 브라우저가 소리 파일을 읽어(audio.js decode) 자르고(split) 8 kHz 토막으로 서버에 넣음, 녹음(R)·듣기(Space).
// 웹 버전(GitHub Pages)에서는 같은 요청을 브라우저 안(web.js → Pyodide)에서 처리하고, 작업 목록·저장은 labels.js가 맡는다.
(function () {
"use strict";

// ------------------------------------------------------------ 순수 함수 (node 시험)
function rangeSelect(names, anchor, target) {          // 목록에서 anchor..target (순서 무관). 기준이 없으면 target만
  const a = names.indexOf(anchor), b = names.indexOf(target);
  if (b < 0) return [];
  if (a < 0) return [target];
  return names.slice(Math.min(a, b), Math.max(a, b) + 1);
}
function keyAction(e) {                                 // 키 → 동작. 입력칸에 쓰는 중이면 null
  const tag = ((e.target && e.target.tagName) || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return null;
  const k = e.key, ctrl = e.ctrlKey || e.metaKey;
  if (ctrl && (k === "z" || k === "Z")) return { type: e.shiftKey ? "redo" : "undo" };
  if (ctrl && (k === "y" || k === "Y")) return { type: "redo" };
  if (ctrl && (k === "a" || k === "A")) return { type: "all" };
  if (ctrl) return null;
  if (/^[1-9]$/.test(k)) return { type: "label", index: Number(k) - 1 };
  if (k === "0" || k === "Delete") return { type: "clear" };
  if (k === "Enter") return { type: "confirm" };
  if (k === "ArrowRight" || k === "j" || k === "J") return { type: "next" };
  if (k === "ArrowLeft" || k === "k" || k === "K") return { type: "prev" };
  if (k === "Escape") return { type: "esc" };
  if (k === "c" || k === "C") return { type: "copy_prev" };
  return null;
}
function nextAfter(before, after, cur) {             // 붙인 뒤 다음 샘플: 목록에서 빠졌어도 같은 자리의 다음 것
  const i = before.indexOf(cur);
  if (!after.length || i < 0) return null;
  if (after.includes(cur)) { const j = after.indexOf(cur); return j + 1 < after.length ? after[j + 1] : null; }
  return after[Math.min(i, after.length - 1)];
}
function pxToRows(f0, f1, a, b, nv, nrows) {           // 끈 가로 비율(0–1) → 원래 행 [시작, 끝)
  const lo = Math.min(f0, f1), hi = Math.max(f0, f1), k = nrows / nv;
  const s = Math.round(a + lo * (b - a)), e = Math.round(a + hi * (b - a)) + 1;
  const start = Math.max(0, Math.round(s * k)), end = Math.min(nrows, Math.max(Math.round(e * k), Math.round(s * k) + 1));
  return [start, end];
}
function isDrag(x0, y0, x1, y1) {                       // 몇 픽셀 이상 움직였을 때만 끌기 (눌렀다 떼기·두 번 누르기는 아님)
  return Math.abs(x1 - x0) + Math.abs(y1 - y0) >= 6;
}
function normBox(x0, y0, x1, y1) {                     // 끈 두 점(0–1) → [x, y, w, h] (그림 안으로 자름, 너무 작으면 null)
  const c = (v) => Math.min(1, Math.max(0, v));
  const x = c(Math.min(x0, x1)), y = c(Math.min(y0, y1)), w = c(Math.max(x0, x1)) - x, h = c(Math.max(y0, y1)) - y;
  return w < 0.005 || h < 0.005 ? null : [+x.toFixed(5), +y.toFixed(5), +w.toFixed(5), +h.toFixed(5)];
}
// 도형 (그림 크기에 대한 0–1 비율): 상자 [x, y, w, h, k] · 다각형 ["poly", [[x, y], …], k] · 점 ["pt", x, y, k]
// · 원 ["circle", 가운데 x, 가운데 y, 반지름, k] (반지름은 그림 너비 비율 → 세로 반지름 = r × 너비/높이, 늘 진짜 원)
const shapeKind = (s) => (s[0] === "poly" || s[0] === "pt" || s[0] === "circle" ? s[0] : "box");
const clamp01 = (v) => Math.min(1, Math.max(0, v));
function circleR(cx, cy, qx, qy, aspect = 1) {          // 가운데→마우스 거리 (너비 비율). aspect = 너비/높이
  return Math.min(1, Math.hypot(qx - cx, (qy - cy) / aspect));
}
function moveShape(s, dx, dy) {                         // 통째로 옮기기 (그림 밖으로 나가지 않게)
  const k = shapeKind(s);
  if (k === "poly") {
    const xs = s[1].map((p) => p[0]), ys = s[1].map((p) => p[1]);
    const mx = Math.min(1 - Math.max(...xs), Math.max(-Math.min(...xs), dx)), my = Math.min(1 - Math.max(...ys), Math.max(-Math.min(...ys), dy));
    return ["poly", s[1].map(([x, y]) => [x + mx, y + my]), s[2]];
  }
  if (k === "pt") return ["pt", clamp01(s[1] + dx), clamp01(s[2] + dy), s[3]];
  if (k === "circle") return ["circle", clamp01(s[1] + dx), clamp01(s[2] + dy), s[3], s[4]];
  const [x, y, w, h, c] = s;
  return [Math.min(1 - w, Math.max(0, x + dx)), Math.min(1 - h, Math.max(0, y + dy)), w, h, c];
}
function closePoly(pts, eps = 1e-3) {                   // 그리던 다각형 닫기: 붙어 있는 같은 점은 하나로, 3개 이상일 때만
  const out = [];
  for (const p of pts) if (!out.length || Math.hypot(p[0] - out[out.length - 1][0], p[1] - out[out.length - 1][1]) > eps) out.push(p);
  if (out.length > 1 && Math.hypot(out[0][0] - out[out.length - 1][0], out[0][1] - out[out.length - 1][1]) <= eps) out.pop();
  return out.length >= 3 ? out : null;
}
function swipeDir(dx, dy) {                             // 손가락으로 민 거리 → 다음(1)·이전(-1)·아님(0): 옆으로 60px 넘게, 세로보다 확실히 많이
  return Math.abs(dx) >= 60 && Math.abs(dx) > 1.5 * Math.abs(dy) ? (dx < 0 ? 1 : -1) : 0;
}
function pinchView(v0, f0, f1, k, n, minW = 8) {          // 차트 두 손가락: 시작 보기 [a, b], 시작·지금 가운데(가로 비율 0–1), 벌린 배율 k → 새 보기
  const w0 = v0[1] - v0[0], w = Math.min(n, Math.max(Math.min(minW, n), w0 / k));
  const at = v0[0] + f0 * w0;                            // 처음 두 손가락 가운데 아래 있던 자리가 지금 가운데 아래에
  const a = Math.min(Math.max(0, at - f1 * w), n - w);
  return [a, a + w];
}
function pinchZoom(z0, c0, c1, k, W, H, kMax = 8) {       // 그림 두 손가락: 시작 {k, x, y}, 시작·지금 가운데(칸 안 px), 벌린 배율 → 새 {k, x, y} (1배면 null)
  const nk = Math.min(kMax, Math.max(1, z0.k * k));
  if (nk <= 1.02) return null;
  const px = (c0[0] - z0.x) / z0.k, py = (c0[1] - z0.y) / z0.k;   // 처음 가운데 아래의 그림 자리
  const cl = (v, size) => Math.min(0, Math.max(size - size * nk, v));   // 그림이 칸 밖으로 빠져 빈 곳이 보이지 않게
  return { k: nk, x: cl(c1[0] - px * nk, W), y: cl(c1[1] - py * nk, H) };
}
function progressText(c) {
  return `전체 ${c.total} · 정답 ${c.labeled} (사람 ${c.manual} · 규칙 ${c.rule} · 가져옴 ${c.import}` +
    (c.model ? ` · 모델 ${c.model}` : "") + `) · ` +
    `확인 안 함 ${c.unconfirmed} · 정답 없음 ${c.unlabeled}` + (c.error ? ` · 읽기 오류 ${c.error}` : "");
}
const API = { rangeSelect, keyAction, progressText, nextAfter, pxToRows, normBox, isDrag, shapeKind, moveShape, closePoly, circleR, swipeDir, pinchView, pinchZoom };
if (typeof module !== "undefined") module.exports = API;
if (typeof document === "undefined") return;           // node: 화면 없음

// ------------------------------------------------------------ 공통
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const WEB = !!window.DLS_WEB;
// 손가락 기기 (폰·태블릿): 손가락 동작은 pointerType이 mouse가 아닐 때만 갈라짐 — 마우스·키보드 동작은 그대로
const COARSE = () => !!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);
const PHONE = () => innerWidth <= 640;
const LONG_MS = 500, SLOP = 8;
const buzz = () => { if (navigator.vibrate && (!navigator.userActivation || navigator.userActivation.hasBeenActive)) navigator.vibrate(10); };
let lastTouch = false;                                   // 마지막으로 누른 것이 손가락인지 (손가락 두 번 누르기가 dblclick으로 오는 것을 거름)
document.addEventListener("pointerdown", (e) => { lastTouch = e.pointerType !== "mouse"; }, true);
function longPress(el, sel, fire) {                     // el 안의 sel을 손가락으로 길게 누르면 fire(그 요소), 그 뒤 click은 버림
  let t = null, x0 = 0, y0 = 0, hit = null;
  const clear = () => { clearTimeout(t); t = null; };
  el.addEventListener("pointerdown", (e) => {
    hit = null;
    clear();
    if (e.pointerType === "mouse") return;
    const target = e.target.closest(sel);
    if (!target || !el.contains(target)) return;
    x0 = e.clientX; y0 = e.clientY;
    t = setTimeout(() => { t = null; hit = target; buzz(); fire(target); }, LONG_MS);
  });
  el.addEventListener("pointermove", (e) => { if (t && Math.hypot(e.clientX - x0, e.clientY - y0) > SLOP) clear(); });
  for (const ev of ["pointerup", "pointercancel"]) el.addEventListener(ev, clear);
  el.addEventListener("click", (e) => { if (hit) { hit = null; e.stopImmediatePropagation(); e.preventDefault(); } }, true);
  el.addEventListener("contextmenu", (e) => { if (lastTouch && e.target.closest(sel)) e.preventDefault(); });   // Android 길게 누르기 메뉴
}
const TOUCH = (id) => ({ move: "pointermove", up: "pointerup", cancel: "pointercancel", id });   // 끌기 이벤트 이름 (손가락: 그 손가락만)
const MOUSE = { move: "mousemove", up: "mouseup", cancel: null, id: null };
function follow(ev, mv, up) {                            // 끄는 동안 document에서 받기 → 그만두는 함수
  const own = (f) => (x) => { if (ev.id === null || x.pointerId === ev.id) f(x); };
  const m = own(mv), u = own((x) => { off(); up(x); }), c = own(() => { off(); up(null); });
  const off = () => { document.removeEventListener(ev.move, m); document.removeEventListener(ev.up, u); if (ev.cancel) document.removeEventListener(ev.cancel, c); };
  document.addEventListener(ev.move, m);
  document.addEventListener(ev.up, u);
  if (ev.cancel) document.addEventListener(ev.cancel, c);
  return off;
}
const pathOf = (id) => (($(id).dataset.path || $(id).value) || "").trim();   // 웹: 칸에는 고른 이름, 실제 위치는 data-path
async function api(path, body) {
  if (WEB) return window.DLS_WEB.api(path, body || {});
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({ error: { message: `응답을 읽을 수 없음 (${r.status})` } }));
  if (!r.ok) throw j.error || { message: `오류 ${r.status}` };
  return j;
}
const L = (op, body) => api("/api/label/" + op, body);
function showMessage(msg, hint = "", detail = "", ok = false) {
  $("message").hidden = false;
  $("message").classList.toggle("ok", ok);
  $("msg-text").textContent = msg;
  $("msg-hint").textContent = hint ? "→ " + hint : "";
  $("msg-detail-box").hidden = !detail;
  $("msg-detail").textContent = detail || "";
}
const showError = (e) => showMessage(e.message || String(e), e.hint || "", e.detail || "");
$("msg-close").onclick = () => ($("message").hidden = true);
const fmt = (v) => (typeof v === "number" ? Number(v.toPrecision(4)) : v);
function spark(vals, w, h, color = "#111") {
  if (!vals || !vals.length) return `<svg width="${w}" height="${h}"></svg>`;
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const pts = vals.map((v, i) => `${(2 + (i / Math.max(1, vals.length - 1)) * (w - 4)).toFixed(1)},${(2 + (h - 4) - ((v - lo) / (hi - lo)) * (h - 4)).toFixed(1)}`);
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" preserveAspectRatio="none"><polyline fill="none" stroke="${color}" stroke-width="1.2" points="${pts.join(" ")}"/></svg>`;
}

// ------------------------------------------------------------ 상태
const S = { state: null, items: [], total: 0, page: 0, pages: 1, sel: new Set(), anchor: null, cur: null, detail: null, view: null };
const colorOf = (label) => {                          // 색은 서버가 #rrggbb로 검사하지만 화면에서도 한 번 더
  const c = ((S.state && S.state.classes.find((k) => k.name === label)) || {}).color;
  return /^#[0-9a-fA-F]{6}$/.test(c || "") ? c : "#9aa3af";
};
const BY_NAME = { manual: "사람", rule: "규칙", import: "가져옴", model: "모델 제안" };
function filterBody() {
  return { filter: { label: $("lab-f-label").value || "all", by: $("lab-f-by").value || null,
    unconfirmed: $("lab-f-unconfirmed").checked, error: $("lab-f-error").checked,
    cluster: $("lab-f-cluster").value === "" ? null : Number($("lab-f-cluster").value),
    who: $("lab-f-who").value || null, conflict: $("lab-f-conflict").checked },
    sort: { key: $("lab-sort").value, desc: $("lab-desc").checked }, page: S.page, size: 60 };
}

// 요약값 이름 (데이터 종류마다 다름: 시계열·그림은 고정, 표는 열 이름 그대로)
const STAT_LABEL = { max: "최대", min: "최소", mean: "평균", std: "표준편차", range: "범위 (최대 − 최소)", length: "길이",
  first: "처음 값", last: "마지막 값", argmax_frac: "최대 위치 (0–1)", width: "너비 (픽셀)", height: "높이 (픽셀)",
  seconds: "길이 (초)", peak_db: "가장 큰 소리 (dB)", rms_db: "평균 소리 크기 (dB)", quiet: "조용한 비율" };
const statLabel = (k) => {
  const i = k.lastIndexOf("·");
  return i > 0 && STAT_LABEL[k.slice(i + 1)] ? `${k.slice(0, i)} ${STAT_LABEL[k.slice(i + 1)]}` : STAT_LABEL[k] || k;
};
const isNum = () => S.state && S.state.schema === "number";
const isSeg = () => S.state && S.state.schema === "segments";
const isBox = () => S.state && S.state.schema === "boxes";
const isRegion = () => isSeg() || isBox();
function segStrip(segs, n, w, h) {                       // 카드·차트 아래 구간 띠
  if (!segs || !segs.length || !n) return "";
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="lab-strip">` +
    segs.map(([a, b, c]) => `<rect x="${(Number(a) / n) * w}" y="0" width="${Math.max(1, ((Number(b) - Number(a)) / n) * w)}" height="${h}" fill="${colorOf(c)}"><title>${esc(c)} ${segText(a, b)}</title></rect>`).join("") + `</svg>`;
}
const kindOf = () => (S.state ? S.state.source.kind : $("lab-kind").value);
function svgGray(vals, n, px) {                          // 그림 썸네일 (n×n 흑백 0–1)
  if (!vals || vals.length !== n * n) return "";
  let s = `<svg viewBox="0 0 ${n} ${n}" width="${px}" height="${px}" shape-rendering="crispEdges" class="lab-img">`;
  for (let i = 0; i < n * n; i++) { const g = Math.round(255 * Math.min(1, Math.max(0, vals[i]))); s += `<rect x="${i % n}" y="${Math.floor(i / n)}" width="1" height="1" fill="rgb(${g},${g},${g})"/>`; }
  return s + "</svg>";
}
function bars(vals, w, h) {                              // 표 썸네일: 열마다 표준화한 값 막대
  if (!vals || !vals.length) return `<svg width="${w}" height="${h}"></svg>`;
  const bw = (w - 4) / vals.length, mid = h / 2;
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">` + vals.map((v, i) => {
    const hh = Math.min(mid - 2, Math.abs(v) * (mid - 2) / 3);
    return `<rect x="${(2 + i * bw).toFixed(1)}" y="${(v >= 0 ? mid - hh : mid).toFixed(1)}" width="${Math.max(1, bw - 1).toFixed(1)}" height="${Math.max(0.5, hh).toFixed(1)}" fill="#8f8f8a"/>`;
  }).join("") + `<line x1="0" x2="${w}" y1="${mid}" y2="${mid}" stroke="#e3e6eb"/></svg>`;
}
function sparks(ts, w, h, color) {                      // 여러 열: 위아래로 작은 선
  const bh = h / ts.length;
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" preserveAspectRatio="none">` + ts.map((vals, ci) => {
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
    const pts = vals.map((v, i) => `${(2 + (i / Math.max(1, vals.length - 1)) * (w - 4)).toFixed(1)},${(ci * bh + 1 + (bh - 2) - ((v - lo) / (hi - lo)) * (bh - 2)).toFixed(1)}`);
    const col = ci === 0 ? color : ["#0ea5e9", "#f97316", "#10b981", "#e11d48", "#a855f7", "#64748b", "#ca8a04"][(ci - 1) % 7];
    return `<polyline fill="none" stroke="${col}" stroke-width="1.1" points="${pts.join(" ")}"/>`;
  }).join("") + `</svg>`;
}
// ------------------------------------------------------------ 소리: 스펙트로그램·파형 그림과 듣기 단추 (그리기·재생은 audio.js)
const isAudioJob = () => !!(S.state && S.state.source.kind === "audio_folder");
const isPhotoJob = () => !!(S.state && S.state.source.kind === "image_folder" && S.state.source.photos);   // 그림 없이 시작해 찍어 넣는 작업
const RATE = 8000, TH = 16, TW = 32;                      // 토막 표본화율 · 카드 썸네일 (멜 16칸 × 시간 32칸) = Python audio.SR·THUMB_*
const clipKey = (n) => "lab/" + n;
const cssLen = (v) => (typeof v === "number" ? v + "px" : v);
const specPic = (vals, H, W, w, h, key) => `<span class="spec"${key ? ` data-snd="${esc(key)}"` : ""} style="width:${cssLen(w)};height:${cssLen(h)}">` +
  `<img src="${DLAudio.specURL(vals, H, W)}" alt=""><i class="playhead"></i></span>`;
const wavePic = (env, h, key, color) => `<span class="spec wave" data-snd="${esc(key)}" style="width:100%;height:${h}px"><img src="${DLAudio.waveURL(env, h, color)}" alt=""><i class="playhead"></i></span>`;
const sndBtn = (key, small) => `<button type="button" class="snd${small ? " sm" : ""}" data-snd="${esc(key)}" aria-label="듣기">${DLAudio.ICON.spk}</button>`;
function specAxes(d, h, key) {                           // 크게 보기: 왼쪽 주파수 눈금(멜 눈금 위치)·아래 시간 눈금
  const [H, W] = d.spec_shape, mel = (f) => 2595 * Math.log10(1 + f / 700), m0 = mel(d.fmin), m1 = mel(d.fmax);
  const fq = [8000, 4000, 2000, 1000, 0].filter((f) => f <= d.fmax).map((f) =>
    `<span style="top:${(100 * (1 - Math.max(0, mel(f) - m0) / (m1 - m0))).toFixed(1)}%">${f ? f / 1000 + "k" : "0 Hz"}</span>`).join("");
  const t = (v) => Number(v.toFixed(2));
  return `<div class="spec-ax lab-spec"><div class="fq" style="height:${h}px">${fq}</div>${specPic(d.spec, H, W, "100%", h, key)}` +
    `<div class="tm"><span>0</span><span>${t(d.seconds / 2)}</span><span>${t(d.seconds)}초</span></div></div>`;
}
if (window.DLAudio) DLAudio.loader = (key) => L("clip", { name: key.replace(/^lab\//, "") });
function thumbOf(it, w, h, color) {
  const k = kindOf();
  if (k === "audio_folder") return specPic(it.thumb, TH, TW, "100%", h);
  if (k === "image_folder") return svgGray(it.thumb, 24, h);
  if (k === "table") return bars(it.thumb, w, h);
  if (it.thumbs && it.thumbs.length > 1) return sparks(it.thumbs, w, h, color);
  return spark(it.thumb, w, h, color);
}
const segText = (a, b) => `${Number(a) + 1}–${Number(b)}`;   // 구간 [a, b) (0부터) → 보이는 행 a+1–b (1부터)
const labelText = (v) => (typeof v === "number" ? String(fmt(v)) : String(v));

// ------------------------------------------------------------ 처음 화면
(function prefill() {                                   // studio에서 ?folder=&column= 으로 넘어옴
  const q = new URLSearchParams(location.search);
  if (q.get("folder")) { $("lab-folder").value = q.get("folder"); scan(q.get("column")); }
})();
function defaultWorkFile(folder) {
  const f = folder.replace(/[\\/]+$/, "");
  return f + "_labels.dllabel";                       // 데이터 폴더 옆
}
function kindChanged() {
  const k = $("lab-kind").value, au = k === "audio_folder";
  $("lab-folder").placeholder = { series_folder: "C:\\data\\사이클 (샘플마다 CSV 하나)", image_folder: "C:\\data\\사진 (그림 폴더)", table: "C:\\data\\공정.csv (한 행 = 샘플)",
    long_table: "C:\\data\\센서.csv (한 행 = 한 시점, 샘플 번호 열)" }[k] || "";
  $("lab-path-row").hidden = au;                          // 소리: 경로 대신 브라우저가 고르고 읽음 (설치형도 같음 — mp3는 브라우저가 읽음)
  $("lab-audio-src").hidden = !au;
  $("lab-purpose").closest("label").hidden = au;
  if (au) { $("lab-purpose").value = "general"; $("lab-schema").value = "class"; }
  $("lab-schema").disabled = au;
  $("lab-column-box").hidden = k !== "series_folder" && k !== "long_table";
  $("lab-group-box").hidden = k !== "long_table";
  $("lab-extra-box").hidden = true;
  $("lab-idcol-box").hidden = k !== "table";
  $("lab-classes-box").hidden = $("lab-schema").value === "number";
  $("lab-cut-box").hidden = $("lab-cut-len-box").hidden = true;
  $("lab-scan-info").hidden = false;
  AU.start = null;
  PH.start = false;
  $("lab-photo-start").hidden = !(k === "image_folder" && COARSE());
  $("lab-new-box").hidden = true;
}

// ------------------------------------------------------------ 소리 넣기: 고르기 → 읽기(8 kHz 모노) → 자르기 → 서버에 토막으로 (처음 화면·소리 더하기 같음)
const AUDIO_EXT = /\.(wav|mp3|m4a|ogg|oga|opus|flac|aac|webm)$/i;
const AU = { start: null, add: null };
const MIC_ERR = { NotAllowedError: ["마이크 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 마이크를 허용하세요"],
  SecurityError: ["마이크 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 마이크를 허용하세요"],
  NotFoundError: ["마이크를 찾지 못했습니다", "마이크를 꽂고 다시 누르세요"],
  NoMediaDevices: ["이 주소에서는 브라우저가 마이크를 열지 않습니다", "localhost나 https 주소로 여세요"] };
async function pickAudioFiles(dir) {
  const zip = dir && WEB && window.DLS_WEB.noDir();
  const files = await new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    if (zip) inp.accept = ".zip,application/zip,application/x-zip-compressed";
    else {
      inp.multiple = true;
      if (dir) inp.webkitdirectory = true; else inp.accept = "audio/*,.wav,.mp3,.m4a,.ogg";
    }
    inp.onchange = () => resolve(Array.from(inp.files || []));
    inp.click();
  });
  if (!zip || !files.length) return files;
  try { return (await window.DLS_WEB.unzipFiles(files[0], { only: AUDIO_EXT })).map((x) => x.file); }
  catch (e) { showError(e); return []; }
}
const SPLIT_NAMES = new Set(["train", "training", "test", "testing", "val", "valid", "validation", "dev", "eval", "학습", "훈련", "시험", "검증", "테스트"]);
function classesFromPaths(items) {                      // 처음 정답 = 클래스 폴더 (Python data.class_folders와 같은 규칙): 고른 폴더 아래 경로로
  let depth = 0;                                          // ① 껍데기 폴더 하나뿐이면 그 안으로 (압축을 풀면 생기는 data/data/…)
  for (let k = 0; k < 3; k++) {
    const heads = new Set(items.map((x) => (x.rel.length > depth + 1 ? x.rel[depth] : "")));
    const name = [...heads][0];
    if (heads.size === 1 && name && !SPLIT_NAMES.has(name.toLowerCase()) && items.some((x) => x.rel.length > depth + 2)) depth++;
    else break;
  }
  const firsts = new Set(items.filter((x) => x.rel.length > depth + 1).map((x) => x.rel[depth].toLowerCase()));
  const split = firsts.size && [...firsts].every((n) => SPLIT_NAMES.has(n));   // ② train·test 나눔 폴더: 그 안의 클래스 폴더끼리 합침
  for (const x of items) {
    const i = depth + (split ? 1 : 0);
    x.sub = x.rel.length > i + 1 ? x.rel[i] : null;      // 클래스 폴더 안의 더 깊은 폴더는 그 클래스
    delete x.rel;
  }
}
async function readAudio(files, info, bar) {             // → {items: [{stem, sub, pcm}], bad, exts, root, subs, labels}
  const list = files.filter((f) => AUDIO_EXT.test(f.name) && !f.name.startsWith("."));
  const items = [], bad = [], exts = {};
  let root = "";
  bar.hidden = false;
  try {
    for (let i = 0; i < list.length; i++) {
      const f = list[i], rel = f.webkitRelativePath || f.name, parts = rel.split("/");
      if (parts.length > 1) root = parts[0];
      info.textContent = `읽는 중 ${i + 1}/${list.length}`;
      bar.firstElementChild.style.width = `${((100 * (i + 1)) / list.length).toFixed(1)}%`;
      try {
        const d = await DLAudio.decode(f, RATE);
        const ext = f.name.split(".").pop().toLowerCase();
        exts[ext] = (exts[ext] || 0) + 1;
        items.push({ stem: f.name.replace(/\.[^.]+$/, ""), rel: parts.slice(1), sub: null, pcm: d.pcm });
      } catch (e) { bad.push(rel); }
    }
  } finally { bar.hidden = true; }
  classesFromPaths(items);
  const subs = [...new Set(items.map((x) => x.sub).filter(Boolean))];
  if (!root && items.length) root = items[0].stem + (items.length > 1 ? ` 외 ${items.length - 1}개` : "");
  if (bad.length) showMessage(`읽지 못한 파일 ${bad.length}개`, "Chrome이나 Edge에서 열어 보세요", bad.join("\n"));
  if (!items.length) { info.textContent = ""; if (!bad.length) showMessage("소리 파일이 없습니다", "wav·mp3·m4a·ogg 파일이 든 폴더를 고르세요"); return null; }
  return { items, bad, exts, root, subs, labels: subs.length >= 2 };
}
const secsOf = (src) => src.items.map((x) => x.pcm.length / RATE).sort((a, b) => a - b);
function audioInfo(src, mode, secs) {                    // 사실만: 파일 수(형식별) · 길이 · 하위 폴더 · → 샘플 수
  const L = secsOf(src), med = L.length % 2 ? L[(L.length - 1) / 2] : (L[L.length / 2 - 1] + L[L.length / 2]) / 2, f1 = (v) => v.toFixed(1);
  const n = src.items.reduce((s, x) => s + DLAudio.ranges(x.pcm, RATE, mode, secs).length, 0);
  return `파일 <b>${src.items.length}</b>개 (${Object.entries(src.exts).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")}) · ` +
    `길이 <b>${f1(L[0])}–${f1(L[L.length - 1])}초</b> (중앙값 ${f1(med)}초)` +
    (src.subs.length ? ` · 하위 폴더 ${src.subs.length}개 (${src.subs.map(esc).join(", ")})` : "") +
    (src.bad.length ? ` · 읽지 못한 파일 ${src.bad.length}개` : "") + ` · <b>→ 샘플 ${n.toLocaleString("ko-KR")}개</b>`;
}
function defaultCut(src, secs) { const L = secsOf(src); return L[Math.floor((L.length - 1) / 2)] <= 2 * secs ? "whole" : "quiet"; }
function tooLong(src) {
  if (secsOf(src).reduce((a, b) => a + b, 0) <= 3600) return false;
  showMessage("한 번에 60분까지 넣을 수 있습니다", "폴더를 나눠 [+ 소리 더하기]로 더 넣으세요");
  return true;
}
async function addAudio(src, mode, secs, onStep) {       // 파일마다 자르고 base64로 묶어 서버에 (한 번에 3MB 안팎) → 마지막 상태 + 더한 수
  let batch = [], size = 0, st = null, n = 0;
  const flush = async () => {
    if (!batch.length) return;
    st = await L("add_audio", { clips: batch });
    n += st.added.length;
    batch = []; size = 0;
  };
  const seen = new Set();
  for (let i = 0; i < src.items.length; i++) {
    const it = src.items[i];
    let orig = mode === "whole" ? null : (it.sub ? it.sub + "/" : "") + it.stem;     // 자른 토막: 원본도 함께 (크게 보기에서 자리 옮기기)
    if (orig && seen.has(orig)) orig += `_${i}`;             // train·test에 같은 이름이 있어도 원본끼리 섞이지 않게
    if (orig) seen.add(orig);
    DLAudio.ranges(it.pcm, RATE, mode, secs).forEach(([s, e], k) => {
      const pcm = DLAudio.b64(DLAudio.take(it.pcm, s, e - s));
      const c = { name: (it.sub ? it.sub + "/" : "") + (mode === "whole" ? it.stem : `${it.stem}_${String(k + 1).padStart(3, "0")}`) + ".wav",
        rate: RATE, pcm, label: src.labels ? it.sub : null };
      if (orig) Object.assign(c, { orig, start: s }, k ? {} : { orig_pcm: DLAudio.b64(it.pcm), orig_rate: RATE });
      batch.push(c);
      size += pcm.length + (orig && !k ? c.orig_pcm.length : 0);
    });
    if (size > 3e6) await flush();
    onStep(i + 1, src.items.length);
  }
  await flush();
  return st && Object.assign(st, { n_added: n });
}
function startAudioInfo() {
  if (AU.start) $("lab-scan-info").innerHTML = audioInfo(AU.start, $("lab-cut").value, Number($("lab-cut-len").value));
}
async function pickStartAudio(dir) {
  const files = await pickAudioFiles(dir);
  if (!files.length) return;
  AU.start = null;
  $("lab-new-box").hidden = false;
  $("lab-scan-info").hidden = false;
  $("lab-cut-box").hidden = $("lab-cut-len-box").hidden = true;
  const src = await readAudio(files, $("lab-scan-info"), $("lab-new-bar"));
  if (!src) { $("lab-new-box").hidden = true; return; }
  AU.start = src;
  $("lab-folder").value = src.root;                       // 작업 이름 (웹 보관함 이름·설치형 기본 작업 파일 이름)
  if (src.labels) $("lab-classes-input").value = src.subs.slice(0, 9).join(", ");
  $("lab-cut").value = defaultCut(src, Number($("lab-cut-len").value));
  $("lab-cut-box").hidden = $("lab-cut-len-box").hidden = false;
  startAudioInfo();
}
$("lab-audio-dir").onclick = () => pickStartAudio(true);
$("lab-audio-files").onclick = () => pickStartAudio(false);
$("lab-audio-rec").onclick = () => {                     // 녹음으로 시작: 파일 없이 길이·클래스만
  AU.start = null;
  $("lab-folder").value = "녹음";
  $("lab-new-box").hidden = false;
  $("lab-scan-info").hidden = true;
  $("lab-cut-box").hidden = true;
  $("lab-cut-len-box").hidden = false;
};
const PH = { start: false };                              // 사진으로 시작: 그림 없이 클래스만으로 만들고 [● 찍기]로 넣음
$("lab-photo-start").onclick = () => {
  PH.start = true;
  $("lab-folder").value = "사진";                          // 작업 이름 (웹 보관함 이름·설치형 기본 작업 파일 이름)
  delete $("lab-folder").dataset.path;
  $("lab-file").value = "";
  $("lab-new-box").hidden = false;
  $("lab-scan-info").hidden = true;
};
$("lab-cut").onchange = startAudioInfo;
$("lab-cut-len").onchange = startAudioInfo;
async function newAudioJob(classes) {
  const src = AU.start, secs = Number($("lab-cut-len").value), mode = $("lab-cut").value, b = $("lab-new"), bar = $("lab-new-bar"), label = b.textContent;
  if (src && tooLong(src)) return;
  let st;
  b.disabled = true;
  try {
    st = await L("new", { kind: "audio_folder", schema: "class", classes, seconds: secs, file: $("lab-file").value.trim(), name: $("lab-folder").value.trim() || "소리" });
  } catch (e) { b.disabled = false; return showError(e); }
  let err = null;
  if (src) {
    bar.hidden = false;
    try {
      st = (await addAudio(src, mode, secs, (i, n) => { b.textContent = `바꾸는 중 ${i}/${n}`; bar.firstElementChild.style.width = `${((100 * i) / n).toFixed(1)}%`; })) || st;
    } catch (e) { err = e; }
    bar.hidden = true;
  }
  b.disabled = false;
  b.textContent = label;
  AU.start = null;
  start(st.counts ? st : await L("state", {}));
  if (err) showError(err);
}
$("lab-kind").onchange = kindChanged;
$("lab-schema").onchange = () => { $("lab-classes-box").hidden = $("lab-schema").value === "number"; };
$("lab-purpose").onchange = () => {                       // 이상 탐지: 클래스는 정상·이상 (더 넣을 수도 있음)
  if ($("lab-purpose").value === "anomaly") { $("lab-classes-input").value = "정상, 이상"; if ($("lab-schema").value === "number") $("lab-schema").value = "class"; }
};
async function scan(column) {
  PH.start = false;
  $("lab-scan-info").hidden = false;
  const path = pathOf("lab-folder");
  if (!path) return showMessage(WEB ? "데이터를 먼저 고르세요" : "경로를 넣으세요", WEB ? "[데이터 고르기]로 폴더(또는 표 CSV)를 고르세요" : "데이터 폴더(또는 표 CSV)의 전체 경로");
  if ($("lab-kind").value === "long_table") return scanLong(path, column);
  if ($("lab-kind").value !== "series_folder") {         // 그림·표는 만들 때 읽음 (살펴보기는 작업 파일 경로만 채움)
    $("lab-new-box").hidden = false;
    $("lab-scan-info").textContent = $("lab-kind").value === "table" ? "표 CSV: 숫자 열이 요약값이 됩니다" : "그림 폴더: 하위 폴더가 2개 이상이면 그 이름을 처음 정답으로 가져옵니다";
    if (!$("lab-file").value) $("lab-file").value = defaultWorkFile(path.replace(/\.csv$/i, ""));
    return;
  }
  try {
    const s = await api("/api/data/scan_folder", { path });
    $("lab-new-box").hidden = false;
    const [lo, med, hi] = s.lengths;
    $("lab-scan-info").innerHTML = `CSV <b>${s.n_files}</b>개 · 길이 <b>${lo}–${hi}</b> (중앙값 ${med})` +
      (s.classes ? ` · 하위 폴더 정답 (${s.classes.map(esc).join(", ")}): 처음 정답으로 가져옴 (확인 안 함)` : "") +
      (s.skipped.length ? `<div class="muted">${s.skipped.map(esc).join(" · ")}</div>` : "");
    $("lab-column").innerHTML = s.columns.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    $("lab-column").value = column && s.columns.includes(column) ? column : s.default_column;
    $("lab-extra-cols").innerHTML = s.columns.map((c) => `<label class="check"><input type="checkbox" value="${esc(c)}"> ${esc(c)}</label>`).join("");
    $("lab-extra-box").hidden = s.columns.length < 2;
    extraSync();
    if (s.classes) $("lab-classes-input").value = s.classes.join(", ");
    if (!$("lab-file").value) $("lab-file").value = defaultWorkFile(path);
  } catch (e) { showError(e); }
}
$("lab-scan").onclick = () => scan();
async function scanLong(path, column) {                 // 세로로 긴 표: 열을 읽어 샘플 번호 열·값 열을 짐작 (studio ② 역할 표와 같은 짐작)
  try {
    const r = await api("/api/data/columns", { path });
    const cols = r.columns.map((c) => c.name), skip = new Set(r.group_skip || []);
    const nums = r.columns.filter((c, j) => c.kind === "number" && j !== r.group && !skip.has(j)).map((c) => c.name);
    if (r.group === null || r.group === undefined) showMessage("샘플 번호로 보이는 열을 찾지 못함", "샘플 번호 열을 직접 고르세요 (같은 번호의 행이 이어져 있어야 합니다)");
    $("lab-new-box").hidden = false;
    $("lab-scan-info").innerHTML = `표 <b>${r.n_rows}</b>행 · 열 ${cols.length}개` + (r.sheet ? ` · 시트 '${esc(r.sheet)}'` : "");
    $("lab-group").innerHTML = cols.map((c, j) => `<option value="${esc(c)}"${j === r.group ? " selected" : ""}>${esc(c)}</option>`).join("");
    $("lab-column").innerHTML = nums.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    if (column && nums.includes(column)) $("lab-column").value = column;
    $("lab-extra-cols").innerHTML = nums.map((c) => `<label class="check"><input type="checkbox" value="${esc(c)}"> ${esc(c)}</label>`).join("");
    $("lab-extra-box").hidden = nums.length < 2;
    extraSync();
    if (!$("lab-file").value) $("lab-file").value = defaultWorkFile(path.replace(/\.(csv|tsv|txt|xlsx|xlsm)$/i, ""));
  } catch (e) { showError(e); }
}
function extraSync() {                                  // 기준 열은 '함께 볼 열'에서 뺌, 7개까지
  const main = $("lab-column").value, boxes = [...document.querySelectorAll("#lab-extra-cols input")];
  boxes.forEach((b) => { if (b.value === main) b.checked = false; b.disabled = b.value === main; });
  const on = boxes.filter((b) => b.checked).length;
  boxes.forEach((b) => { if (!b.checked && b.value !== main) b.disabled = on >= 7; });
}
$("lab-column").onchange = extraSync;
$("lab-extra-cols").onchange = extraSync;
$("lab-folder").oninput = () => { PH.start = false; $("lab-new-box").hidden = true; $("lab-file").value = ""; delete $("lab-folder").dataset.path; };
$("lab-new").onclick = async () => {
  const classes = $("lab-classes-input").value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
  if ($("lab-kind").value === "audio_folder") return newAudioJob(classes);
  if ($("lab-kind").value === "image_folder" && PH.start) {
    try {
      start(await L("new", { kind: "image_folder", schema: $("lab-schema").value, classes, purpose: $("lab-purpose").value,
        file: $("lab-file").value.trim(), name: $("lab-folder").value.trim() || "사진" }));
    } catch (e) { showError(e); }
    return;
  }
  try {
    const k = $("lab-kind").value, series = k === "series_folder" || k === "long_table";
    const columns = series ? [...document.querySelectorAll("#lab-extra-cols input:checked")].map((b) => b.value) : [];
    const st = await L("new", { path: pathOf("lab-folder"), column: $("lab-column").value, columns, classes, file: $("lab-file").value.trim(),
      kind: k, schema: $("lab-schema").value, id_col: (k === "long_table" ? $("lab-group").value : $("lab-idcol").value.trim()) || null,
      purpose: $("lab-purpose").value });
    start(st);
  } catch (e) { showError(e); }
};
$("lab-open").onclick = async () => {
  const file = $("lab-open-file").value.trim().replace(/^["']|["']$/g, "");
  if (/\.dltable$/i.test(file) && window.DLTable) return window.DLTable.openFile(file);   // 표 다듬기 레시피
  try { start(await L("open", { file })); } catch (e) { showError(e); }
};
function start(st) {
  let saved = "";
  try { saved = localStorage.getItem("dlstudio-labeler") || ""; } catch (e) { /* 없음 */ }
  if (!st.who && saved) setWho(saved);                    // 이 브라우저에서 쓰던 작업자 이름
  if (window.DLTable) { window.DLTable.hide(); window.DLTable.forget(); }
  $("lab-start").hidden = true;
  $("lab-work").hidden = false;
  $("lab-switch").hidden = false;
  S.page = 0; S.sel.clear(); S.cur = null;
  $("lab-detail").innerHTML = `<p class="muted">왼쪽 카드를 누르면 여기에 크게 보입니다.</p>`;   // 앞 작업의 크게 보기를 지움
  if (window.DLAudio) { DLAudio.stop(); DLAudio.clear("lab/"); }   // 다른 작업의 같은 이름 토막을 듣지 않게
  setState(st);
  if (st.missing) showMessage(`작업 파일에 정답이 있지만 폴더에서 사라진 샘플 ${st.missing}개`, "그 정답은 작업 파일에 남아 있고 내보내기에서는 빠집니다");
  loadItems().then(() => { if (PHONE() && !S.cur) openFirst(); });
}
function openFirst() {                                   // 폰: 크게 보기가 비지 않게 첫 '정답 없음' 샘플 (없으면 첫 샘플)
  const it = S.items.find((x) => (x.label === null || x.label === undefined) && !(x.segments || []).length && !(x.boxes || []).length) || S.items[0];
  if (!it) return;
  S.cur = it.name; S.sel = new Set([it.name]); S.anchor = it.name;
  renderGrid();
  loadDetail(it.name);
}

// ------------------------------------------------------------ 상태 표시 (진행 막대, 클래스)
function setState(st) {
  S.state = st;
  const c = st.counts;
  const pct = (n) => (c.total ? (100 * n) / c.total : 0);
  $("lab-progress").innerHTML = `<div class="lab-bar"><span style="width:${pct(c.labeled - c.unconfirmed)}%" class="done"></span>` +
    `<span style="width:${pct(c.unconfirmed)}%" class="unconf"></span></div><div class="lab-bar-text">${esc(progressText(c))}</div>`;
  const base = st.source.path.split(/[\\/]/).pop();      // 설치형 소리 작업의 토막 폴더 '<작업 이름>_소리' → 작업 이름 (웹과 같게)
  $("lab-title").textContent = (st.source.kind === "audio_folder" ? base.replace(/_소리$/, "") : base) + (st.source.kind === "series_folder" || st.source.kind === "long_table" ? ` · 기준 열 ${st.source.column}` + ((st.source.columns || []).length > 1 ? ` (+${st.source.columns.length - 1}개 함께)` : "") : "") +
    (st.schema === "number" ? " · 숫자 정답" : "");
  $("lab-numbar").hidden = st.schema !== "number";
  $("lab-who-show").textContent = st.who ? `작업자: ${st.who}` : "작업자 이름 없음";
  if (st.assigned != null) $("lab-title").textContent += ` · 맡은 샘플 ${st.assigned}개`;
  const kw = $("lab-f-who").value;
  $("lab-f-who").innerHTML = `<option value="">전부</option>` + (st.labelers || []).map((w) => `<option value="${esc(w)}">${esc(w)}</option>`).join("");
  $("lab-f-who").value = (st.labelers || []).includes(kw) ? kw : "";
  $("lab-rule-label-box").hidden = st.schema === "number";
  $("lab-rule-num-box").hidden = st.schema !== "number";
  $("lab-suggest").hidden = st.schema !== "class";
  $("lab-deep").hidden = st.schema !== "class";
  $("lab-normal-cand").hidden = st.purpose !== "anomaly";
  $("lab-export-normal").hidden = st.purpose !== "anomaly" || st.schema !== "class";
  $("lab-tool-rule").hidden = st.schema === "segments" || st.schema === "boxes";
  $("lab-tool-import").hidden = st.schema === "segments";
  const boxes = st.schema === "boxes";                    // 도형 작업: 정답 표 대신 YOLO 폴더·COCO JSON에서 도형 가져오기
  $("lab-tool-import").textContent = boxes ? "도형 가져오기" : "정답 표 가져오기";
  $("lab-import-table").hidden = boxes;
  $("lab-import-det").hidden = !boxes;
  $("lab-import-title").innerHTML = boxes ? `도형 가져오기 <span class="muted">YOLO 폴더(labels/, classes.txt) 또는 COCO JSON. 가져온 도형은 '확인 안 함'으로 들어갑니다</span>`
    : `정답 표 가져오기 <span class="muted">첫 열 = 파일 이름, 둘째 열 = 정답. 가져온 정답은 '확인 안 함'으로 들어갑니다</span>`;
  $("lab-export-det").hidden = st.schema !== "boxes";
  if (st.schema === "boxes") {
    if (!$("lab-yolo-dir").value) $("lab-yolo-dir").value = st.file.replace(/\.dllabel$/, "") + "_yolo";
    if (!$("lab-coco-file").value) $("lab-coco-file").value = st.file.replace(/\.dllabel$/, "") + "_coco.json";
    if (S.brush === undefined) S.brush = 0;
  }
  $("lab-tool-column").hidden = st.schema !== "segments";
  if (st.schema === "segments" && S.brush === undefined) S.brush = st.classes.length ? 0 : null;
  const sk = $("lab-sort").value;                       // 정렬: 이름, (모델), (정답 값), 요약값들
  $("lab-sort").innerHTML = `<option value="name">이름</option>` + (st.schema === "class" ? `<option value="uncertainty">헷갈리는 것부터 (모델)</option>` : `<option value="label">정답 값</option>`) +
    st.stat_names.map((k) => `<option value="${esc(k)}">${esc(statLabel(k))}</option>`).join("");
  $("lab-sort").value = [...$("lab-sort").options].some((o) => o.value === sk) ? sk : "name";
  $("lab-undo").disabled = !st.can_undo;
  $("lab-redo").disabled = !st.can_redo;
  $("lab-classes").hidden = st.schema === "number";
  $("lab-classes").innerHTML = st.classes.map((k, i) => `<button class="lab-chip" data-i="${i}" style="--c:${colorOf(k.name)}" title="단축키 ${i + 1}">` +
    `<span class="key">${i + 1}</span>${esc(k.name)} <span class="n">${k.count}</span></button>`).join("") +
    (st.classes.length < 9 ? `<button id="lab-class-add" class="lab-chip add">+ 클래스</button>` : "");
  const keep = $("lab-f-label").value;
  $("lab-f-label").innerHTML = `<option value="all">전부</option><option value="none">정답 없음</option><option value="any">정답 있음</option>` +
    st.classes.map((k) => `<option value="cls:${esc(k.name)}">${esc(k.name)}</option>`).join("");
  $("lab-f-label").value = [...$("lab-f-label").options].some((o) => o.value === keep) ? keep : "all";
  const rl = $("lab-rule-label").value;
  $("lab-rule-label").innerHTML = st.classes.map((k) => `<option value="${esc(k.name)}">${esc(k.name)}</option>`).join("");
  if (rl) $("lab-rule-label").value = rl;
  if (!$("lab-export-file").value) $("lab-export-file").value = st.file.replace(/\.dllabel$/, "") + "_정답.csv";
  const au = st.source.kind === "audio_folder";          // 소리 작업 1단계: 녹음·소리 더하기·클래스 폴더 내보내기만 (규칙·묶기·제안·나눠 하기는 나중)
  $("lab-tool-cluster").hidden = $("lab-tool-team").hidden = au;
  for (const id of ["lab-f-cluster", "lab-f-who", "lab-f-conflict"]) $(id).closest("label").hidden = au;   // 묶기·나눠 하기가 없으니 그 거르기도
  $("lab-who-show").hidden = au;
  if (au) { $("lab-f-cluster").value = ""; $("lab-f-conflict").checked = false; }   // 숨긴 거르기가 앞 작업 값으로 걸리지 않게
  if (au) for (const id of ["lab-tool-rule", "lab-suggest", "lab-deep", "lab-tool-import", "lab-normal-cand", "lab-export-normal", "lab-tool-column"]) $(id).hidden = true;
  for (const id of ["lab-rec-class-box", "lab-rec", "lab-rec-meter", "lab-add-audio", "lab-export-audio"]) $(id).hidden = !au;
  $("lab-export-note").hidden = au;
  const ph = !!st.source.photos;                          // 사진 작업: 찍기·사진 더하기
  for (const id of ["lab-cam", "lab-add-photo", "lab-photo-class-box"]) $(id).hidden = !ph;
  if (ph) {
    const pc = $("lab-photo-class"), keepP = pc.value, hadP = pc.options.length;
    pc.innerHTML = st.classes.map((k) => `<option value="${esc(k.name)}">${esc(k.name)}</option>`).join("") + `<option value="">정답 없음</option>`;
    pc.value = hadP && [...pc.options].some((o) => o.value === keepP) ? keepP : st.classes.length ? st.classes[0].name : "";
    if (CAM.box) camChips();
  }                      // 소리는 클래스 폴더 묶음이 본 내보내기 (studio 소리 폴더에는 정답 표 칸이 없음)
  if (!WEB) $("lab-export-go").textContent = au ? "정답 표 CSV로 저장" : "내보내기";   // 설명 글을 숨기므로 단추 이름으로 (웹은 labels.js가 정함)
  if (!au) { $("lab-add").hidden = true; return; }
  $("lab-title").textContent += ` · ${st.source.seconds}초`;
  const rc = $("lab-rec-class"), had = rc.options.length, keepC = rc.value;
  rc.innerHTML = st.classes.map((k) => `<option value="${esc(k.name)}">${esc(k.name)}</option>`).join("") + `<option value="">정답 없음</option>`;
  rc.value = had && [...rc.options].some((o) => o.value === keepC) ? keepC : st.classes.length ? st.classes[0].name : "";
  if (!$("lab-wav-dir").value) $("lab-wav-dir").value = st.file.replace(/\.dllabel$/, "") + "_wav";
}
$("lab-classes").onclick = async (e) => {
  if (e.target.closest("#lab-class-add")) {
    const name = prompt("새 클래스 이름");
    if (name) try { setState(await L("classes", { op: "add", name })); } catch (err) { showError(err); }
    return;
  }
  const b = e.target.closest(".lab-chip[data-i]");
  if (!b) return;
  if (isRegion()) { S.brush = Number(b.dataset.i); if (S.detail) renderDetail(); return; }   // 구간·상자: 붓 고르기
  applyLabel(Number(b.dataset.i));
};
async function renameClass(b) {
  const old = S.state.classes[Number(b.dataset.i)].name, nw = prompt(`'${old}'의 새 이름 (붙은 정답도 함께 바뀜)`, old);
  if (nw && nw !== old) try { setState(await L("classes", { op: "rename", name: old, new: nw })); loadItems(); } catch (err) { showError(err); }
}
$("lab-classes").ondblclick = (e) => {
  const b = e.target.closest(".lab-chip[data-i]");
  if (b) renameClass(b);
};
longPress($("lab-classes"), ".lab-chip[data-i]", renameClass);

// ------------------------------------------------------------ 격자
async function loadItems(find) {                          // find: 그 샘플이 있는 쪽으로 (방금 녹음한 토막)
  try {
    const r = await L("items", Object.assign(filterBody(), typeof find === "string" ? { find } : {}));
    Object.assign(S, { items: r.items, total: r.total, page: r.page, pages: r.pages });
    const shown = new Set(r.items.map((x) => x.name));       // 안 보이는 샘플은 고른 것에서 뺌 (숫자키가 숨은 샘플에 붙지 않게)
    S.sel = new Set([...S.sel].filter((n) => shown.has(n)));
    if (S.anchor && !shown.has(S.anchor)) S.anchor = null;
    renderGrid();
  } catch (e) { showError(e); }
}
function renderGrid() {
  if (window.DLAudio) DLAudio.stop();                     // 다시 그리면 재생 표시가 사라지므로 멈춤 (카드를 옮겨 감·쪽 넘김)
  const au = isAudioJob();
  $("lab-grid").innerHTML = S.items.length ? S.items.map((it) => {
    const has = (it.label !== null && it.label !== undefined) || (it.segments && it.segments.length > 0) || (it.boxes && it.boxes.length > 0);
    const chip = isBox() ? (has ? `<span class="lab-tag${it.confirmed ? "" : " unconf"}" style="--c:#4b5563">도형 ${it.boxes.length}</span>` : `<span class="lab-tag none">도형 없음</span>`) : isSeg() ? (has ? `<span class="lab-tag${it.confirmed ? "" : " unconf"}" style="--c:#4b5563">구간 ${it.segments.length}</span>` : `<span class="lab-tag none">구간 없음</span>`) : has ? `<span class="lab-tag${it.confirmed ? "" : " unconf"}" style="--c:${isNum() ? "#111" : colorOf(it.label)}">${esc(labelText(it.label))}</span>` : `<span class="lab-tag none">정답 없음</span>`;
    return `<div class="lab-card${au ? " audio" : ""}${S.sel.has(it.name) ? " sel" : ""}${S.cur === it.name ? " cur" : ""}${it.error ? " bad" : ""}" data-n="${esc(it.name)}">` +
      `<div class="lab-name" title="${esc(it.name)}">${esc(it.name)}</div>` + (au && !it.error ? sndBtn(clipKey(it.name), true) : "") +
      (it.error ? `<div class="lab-err">${esc(it.error)}</div>` : `<div class="lab-thumb">${thumbOf(it, 150, 46, has && !isNum() && !isSeg() ? colorOf(it.label) : "#6b7280")}</div>`) +
      (isSeg() && it.stats ? segStrip(it.segments, it.stats.length, 150, 6) : "") +
      `<div class="lab-meta">${chip}${it.p != null ? `<span class="lab-p" title="모델 확신도">${Math.round(it.p * 100)}%</span>` : ""}` +
      `${it.note ? `<span class="lab-note" title="${esc(it.note)}">✎</span>` : ""}${it.conflict ? `<span class="lab-conf" title="다른 작업자와 정답이 다름">⚠</span>` : ""}</div></div>`;
  }).join("") : `<p class="muted">이 조건에 맞는 샘플이 없습니다.</p>`;
  $("lab-page").textContent = `${S.total}개 · ${S.page + 1} / ${S.pages} 쪽` + (S.sel.size > 1 ? ` · ${S.sel.size}개 고름` : "");
  if (S.sel.size > 1 && COARSE()) {                       // 손가락: 여러 개 고른 것 모두 풀기 (Esc 대신)
    $("lab-page").insertAdjacentHTML("beforeend", ` <button id="lab-sel-clear" class="x" aria-label="모두 풀기">✕</button>`);
    $("lab-sel-clear").onclick = () => { S.sel = new Set(S.cur && names().includes(S.cur) ? [S.cur] : []); S.multi = false; renderGrid(); };
  }
  if (!S.sel.size) S.multi = false;
}
function toggleSel(n) {
  S.sel.has(n) ? S.sel.delete(n) : S.sel.add(n);
  S.anchor = n;
  if (!S.sel.size) S.multi = false;
  renderGrid();
}
longPress($("lab-grid"), ".lab-card", (c) => { S.multi = true; toggleSel(c.dataset.n); });
const names = () => S.items.map((x) => x.name);
$("lab-grid").onclick = (e) => {
  const c = e.target.closest(".lab-card");
  if (!c || e.target.closest(".snd")) return;              // 스피커는 듣기만 (audio.js가 처리)
  const n = c.dataset.n;
  if (S.multi && !e.shiftKey && !e.ctrlKey && !e.metaKey) return toggleSel(n);   // 손가락으로 여러 개 고르는 중
  if (e.shiftKey && S.anchor) { S.sel = new Set(rangeSelect(names(), S.anchor, n)); }
  else if (e.ctrlKey || e.metaKey) { S.sel.has(n) ? S.sel.delete(n) : S.sel.add(n); S.anchor = n; }
  else { S.sel = new Set([n]); S.anchor = n; }
  S.cur = n;
  renderGrid();
  loadDetail(n).then(() => {                               // 좁은 화면: 크게 보기가 격자 아래에 있으니 그리로
    if (innerWidth <= 900 && !e.ctrlKey && !e.metaKey && !e.shiftKey) $("lab-detail").scrollIntoView({ behavior: "smooth", block: "start" });
  });
};
for (const id of ["lab-f-label", "lab-f-by", "lab-f-unconfirmed", "lab-f-error", "lab-sort", "lab-desc", "lab-f-who", "lab-f-conflict"]) $(id).onchange = () => { S.page = 0; loadItems(); };
$("lab-prev-page").onclick = () => { if (S.page > 0) { S.page--; loadItems(); } };
(() => {                                                 // 크게 보기를 손가락으로 왼쪽·오른쪽 밀기 = 다음·이전 (클래스·숫자 작업 — 도형·구간은 밀기가 그리기)
  let sw = null;
  const box = $("lab-detail");
  box.addEventListener("pointerdown", (e) => {
    sw = null;
    if (e.pointerType === "mouse" || !e.isPrimary || isRegion() || !S.detail) return;
    const el = e.target.closest(".lab-bigimg, #lab-big, .lab-spec, .lab-wave, .lab-row");
    if (!el || (el.id === "lab-big" && S.view[1] - S.view[0] < S.detail.values.length - 1.5)) return;   // 확대한 차트는 끌어서 옮김
    sw = { x: e.clientX, y: e.clientY, id: e.pointerId };
  });
  box.addEventListener("pointerup", (e) => {
    if (!sw || e.pointerId !== sw.id) return;
    const d = swipeDir(e.clientX - sw.x, e.clientY - sw.y);
    sw = null;
    if (d) move(d);
  });
  box.addEventListener("pointercancel", () => { sw = null; });
  document.addEventListener("pointerdown", (e) => { if (!e.isPrimary) sw = null; }, true);   // 두 손가락 = 확대
})();
$("lab-next-page").onclick = () => { if (S.page < S.pages - 1) { S.page++; loadItems(); } };

// ------------------------------------------------------------ 크게 보기 (휠 확대, 끌어서 이동, 두 번 클릭 원래대로)
async function loadDetail(n) {
  try {
    S.detail = await L("item", { name: n });
    S.boxes = JSON.parse(JSON.stringify(S.detail.boxes || []));
    S.boxSel = null;
    S.polyDraft = null;
    S.view = [0, Math.max(1, S.detail.values.length - 1)];
    if (S.detail.audio && $("lab-rec-class").options.length) $("lab-rec-class").value = S.detail.label || "";   // 녹음할 클래스 = 고른 카드의 클래스
    renderDetail();
  } catch (e) { showError(e); }
}
const SHAPE_NAME = { box: "상자", poly: "다각형", pt: "점", circle: "원" };
const aspect = () => (S.detail && S.detail.width && S.detail.height ? S.detail.width / S.detail.height : 1);   // 너비/높이
function dotR(px = 6) {                                  // 화면에서 px 크기 원 → viewBox(1000×1000, 늘려 그림) 반지름 [rx, ry]
  const svg = $("lab-boxsvg"), r = svg ? svg.getBoundingClientRect() : null;
  return r && r.width ? [(px * 1000) / r.width, (px * 1000) / r.height] : [px * 2, px * 2];
}
function boxOverlay() {                                  // 그림 위 도형 (0–1 비율을 viewBox 1000으로)
  const [rx, ry] = dotR(6), [hx, hy] = dotR(4), [gx, gy] = dotR(COARSE() ? 22 : 12), V = (v) => (v * 1000).toFixed(1);
  const hit = (attr, x, y, title) => `<ellipse ${attr} cx="${V(x)}" cy="${V(y)}" rx="${gx}" ry="${gy}" class="shape-hit"><title>${title}</title></ellipse>`;   // 누르는 범위는 넓게
  const label = (x, y, k, c) => `<text x="${V(x) * 1 + 6}" y="${V(y) * 1 + 28}" font-size="26" fill="${c}" class="shape-text">${esc(k)}</text>`;
  let s = (S.boxes || []).map((sh, i) => {
    const kind = shapeKind(sh), k = sh[sh.length - 1], c = colorOf(k), sel = S.boxSel === i;
    if (kind === "poly") {
      const pts = sh[1];
      return `<g class="shape${sel ? " sel" : ""}"><polygon data-i="${i}" points="${pts.map(([x, y]) => `${V(x)},${V(y)}`).join(" ")}" fill="${c}" fill-opacity="${sel ? 0.28 : 0.14}" stroke="${c}" stroke-width="${sel ? 3 : 2}" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>` +
        label(pts[0][0], pts[0][1], k, c) +
        (sel ? pts.map((p, j) => {                             // 변 가운데 ◦ (끌면 꼭짓점 추가) + 꼭짓점 (끌어 옮기기, Alt+누르기 지우기)
          const q = pts[(j + 1) % pts.length];
          const mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;
          return `<ellipse cx="${V(mx)}" cy="${V(my)}" rx="${hx}" ry="${hy}" class="shape-mid" fill="${c}"/>` + hit(`data-mid="${j}"`, mx, my, "끌면 꼭짓점 추가");
        }).join("") + pts.map(([x, y], j) => `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${rx}" ry="${ry}" class="shape-vertex" stroke="${c}"/>` +
          hit(`data-v="${j}"`, x, y, "끌어 옮기기 · Alt+누르기 지우기")).join("") : "") + `</g>`;
    }
    if (kind === "circle") {                                // 원: 가운데 + 테두리 오른쪽 ● 로 반지름
      const [, x, y, r] = sh, ry = r * aspect();
      return `<g class="shape${sel ? " sel" : ""}"><ellipse data-i="${i}" cx="${V(x)}" cy="${V(y)}" rx="${V(r)}" ry="${V(ry)}" fill="${c}" fill-opacity="${sel ? 0.25 : 0.12}" stroke="${c}" stroke-width="${sel ? 3 : 2}" vector-effect="non-scaling-stroke"/>` +
        label(x - r * 0.72, y - ry * 0.72, k, c) +
        (sel ? `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${hx}" ry="${hy}" fill="${c}" style="pointer-events:none"/>` +
          `<ellipse cx="${V(Math.min(1, x + r))}" cy="${V(y)}" rx="${rx}" ry="${ry}" class="shape-vertex" stroke="${c}"/>` +
          hit(`data-h="r"`, Math.min(1, x + r), y, "끌어 반지름 바꾸기").replace("shape-hit", "shape-hit shape-radius") : "") + `</g>`;
    }
    if (kind === "pt") {
      const [, x, y] = sh;
      return `<g class="shape${sel ? " sel" : ""}">${sel ? `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${rx * 2}" ry="${ry * 2}" fill="none" stroke="${c}" stroke-width="2" vector-effect="non-scaling-stroke"/>` : ""}` +
        `<ellipse data-i="${i}" cx="${V(x)}" cy="${V(y)}" rx="${rx}" ry="${ry}" fill="${c}" stroke="#fff" stroke-width="2" vector-effect="non-scaling-stroke" class="shape-point"/>` +
        `<text x="${V(x) * 1 + rx + 6}" y="${V(y) * 1 + 9}" font-size="26" fill="${c}" class="shape-text">${esc(k)}</text></g>`;
    }
    const [x, y, w, h] = sh;
    return `<g class="shape${sel ? " sel" : ""}"><rect data-i="${i}" x="${V(x)}" y="${V(y)}" width="${V(w)}" height="${V(h)}" fill="${c}" fill-opacity="${sel ? 0.25 : 0.12}" stroke="${c}" stroke-width="${sel ? 3 : 2}" vector-effect="non-scaling-stroke"/>` +
      label(x, y, k, c) +
      (sel ? `<rect x="${(x + w) * 1000 - 14}" y="${(y + h) * 1000 - 14}" width="28" height="28" fill="#fff" stroke="${c}" stroke-width="2" vector-effect="non-scaling-stroke" class="shape-handle-look"/>` +
        hit(`data-h="br"`, x + w, y + h, "끌어 크기 바꾸기").replace("shape-hit", "shape-hit shape-handle") : "") + `</g>`;
  }).join("");
  if (S.circleDraft) {                                     // 그리는 중인 원: 점선 + 가운데 점
    const [x, y, r] = S.circleDraft, c = brushColor();
    s += `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${V(r)}" ry="${V(r * aspect())}" fill="${c}" fill-opacity=".08" stroke="${c}" stroke-dasharray="6 4" stroke-width="2" vector-effect="non-scaling-stroke" style="pointer-events:none"/>` +
      `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${hx}" ry="${hy}" fill="${c}" style="pointer-events:none"/>`;
  }
  if (S.boxDraft) s += `<rect x="${V(S.boxDraft[0])}" y="${V(S.boxDraft[1])}" width="${V(S.boxDraft[2])}" height="${V(S.boxDraft[3])}" fill="none" stroke="#1f5fd1" stroke-dasharray="6 4" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
  if (S.polyDraft && S.polyDraft.length) {                  // 그리는 중인 다각형: 찍은 점 + 마우스까지 고무줄 + 첫 점 (누르면 닫힘)
    const c = brushColor(), pts = S.polyDraft.concat(S.polyHover ? [S.polyHover] : []);
    s += `<polyline points="${pts.map(([x, y]) => `${V(x)},${V(y)}`).join(" ")}" fill="${c}" fill-opacity=".08" stroke="${c}" stroke-width="2" stroke-dasharray="6 4" vector-effect="non-scaling-stroke" style="pointer-events:none"/>` +
      S.polyDraft.map(([x, y], j) => `<ellipse cx="${V(x)}" cy="${V(y)}" rx="${j === 0 ? rx * 1.5 : hx}" ry="${j === 0 ? ry * 1.5 : hy}" fill="${j === 0 ? "#fff" : c}" stroke="${c}" stroke-width="2" vector-effect="non-scaling-stroke" style="pointer-events:none"/>` +
        (j === 0 && S.polyDraft.length >= 3 ? hit(`data-first="1"`, x, y, "눌러서 닫기").replace("shape-hit", "shape-hit draft-first") : "")).join("");
  }
  return s;
}
function brushColor() { const k = S.state.classes[S.brush == null ? 0 : S.brush]; return k ? colorOf(k.name) : "#1f5fd1"; }
function shapeTools() {
  const t = S.tool || "box";
  return `<div class="shape-tools" role="toolbar" aria-label="도형 도구">` +
    [["box", "상자", "B", '<rect x="4" y="6" width="16" height="12" rx="1.5"/>'], ["poly", "다각형", "P", '<path d="M12 3l8 6-3 11H7L4 9z"/>'],
      ["circle", "원", "R", '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="1.4" fill="currentColor"/>'],
      ["pt", "점", "O", '<circle cx="12" cy="12" r="3.2" fill="currentColor"/><circle cx="12" cy="12" r="7.5"/>']]
      .map(([id, name, key, d]) => `<button data-tool="${id}" class="tool${t === id ? " on" : ""}" title="${name} (${key})"><svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round">${d}</svg>${name}<kbd>${key}</kbd></button>`).join("") +
    (COARSE() ? (S.polyDraft ? `<button data-act="close" class="tool"${S.polyDraft.length < 3 ? " disabled" : ""}>닫기</button><button data-act="undo-pt" class="tool">점 지우기</button>` : "") +
      `<button data-act="copy-prev" class="tool">이전 그대로</button>` : "") + `</div>`;
}
const imgSrc = (name) => (WEB ? `data-lname="${esc(name)}"` : `src="/api/label/file?name=${encodeURIComponent(name)}"`);
function fillImages() {                                  // 웹: 그림 원본을 브라우저 안에서 읽어 넣음
  if (!WEB) return;
  document.querySelectorAll("img[data-lname]").forEach((im) => {
    window.DLS_WEB.labelFileUrl(im.dataset.lname).then((u) => { im.src = u; }).catch(() => {});
  });
}
// 자른 토막: 원본 파형 위에 이 토막의 자리 (창). 원본을 누르면 그 자리를 가운데로, ◀ ▶는 0.1초씩 옮겨 다시 자름
const secTxt = (n, r) => (n / r).toFixed(2) + "초";
function cutView(d) {
  const c = d.cut;
  if (!c) return "";
  const L = Math.max(1, c.total), left = (100 * Math.max(0, c.start)) / L, w = (100 * Math.min(c.len, L)) / L;
  return `<div class="lab-cut"><div class="lab-cut-head"><span class="muted">원본 ${secTxt(c.total, c.rate)} 중 ${secTxt(c.start, c.rate)}부터</span>` +
    `<button data-cut="-0.1">◀ 0.1초</button><button data-cut="0.1">0.1초 ▶</button></div>` +
    `<div class="lab-cut-map" id="lab-cut-map"><img src="${DLAudio.waveURL(c.env, 36, "#6b6b66")}" alt=""><i style="left:${left.toFixed(2)}%;width:${w.toFixed(2)}%"></i></div></div>`;
}
async function moveCut(d, start) {
  try {
    await L("move_clip", { name: d.name, start: Math.round(start) });
    DLAudio.clear(clipKey(d.name));
    await loadItems();
    await loadDetailKeepView(d.name);
  } catch (err) { showError(err); }
}
function bigView() {                                     // 데이터 종류마다 크게 보기
  const d = S.detail;
  if (d.audio) {                                          // 소리: 파형(정답 색) + 스펙트로그램 (누른 곳부터 재생, 빨간 세로선이 함께 지나감)
    const key = clipKey(d.name);
    return `<div class="lab-wave">${sndBtn(key)}${wavePic(d.env, 46, key, d.label ? colorOf(d.label) : "#111")}</div>` + specAxes(d, 140, key) + cutView(d);
  }
  if (d.image && isBox()) return shapeTools() + `<div class="lab-boxwrap tool-${S.tool || "box"}"><img class="lab-boximg${(d.width || 0) < 256 ? " px" : ""}" ${imgSrc(d.name)} alt="${esc(d.name)}" draggable="false">` +
    `<svg id="lab-boxsvg" viewBox="0 0 1000 1000" preserveAspectRatio="none">${boxOverlay()}</svg></div>` +
    `<div class="muted">${d.width}×${d.height} 픽셀</div>`;
  if (d.image) return `<img class="lab-bigimg${(d.width || 0) < 256 ? " px" : ""}" ${imgSrc(d.name)} alt="${esc(d.name)}">` +
    `<div class="muted">${d.width}×${d.height} 픽셀</div>`;
  if (d.row) return `<div class="kv lab-row">` + Object.entries(d.row).map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>`).join("") +
    `</div>` + (d.row_no && d.name !== `행 ${d.row_no}` ? `<div class="muted">행 ${esc(d.row_no)}</div>` : "");   // ID 열로 이름을 정했을 때만 (데이터 행 1부터)
  return bigChart();
}
const CH_COLORS = ["#1f5fd1", "#0ea5e9", "#f97316", "#10b981", "#e11d48", "#a855f7", "#64748b", "#ca8a04"];
function bigChart() {                                     // 크게 보기: 열이 여럿이면 위아래로 (가로축·확대·칠하기는 함께)
  const d = S.detail, v = d.values, W = 400, P = 30;
  if (!v.length) return `<p class="err">${esc(d.error || "값이 없음")}</p>`;
  const chans = d.channels && d.channels.length > 1 ? d.channels : [{ name: "", values: v }];
  const nC = chans.length, gap = 6, bandH = nC === 1 ? 194 : Math.max(56, Math.min(110, Math.floor(440 / nC)));
  const top = 6, bottom = top + nC * bandH + (nC - 1) * gap, H = bottom + 20;
  const [a, b] = S.view;
  const x = (i) => P + ((i - a) / Math.max(1e-9, b - a)) * (W - P - 6);
  const scale = d.n / Math.max(1, v.length);              // 줄였으면 원래 행 번호로
  let s = `<svg id="lab-big" viewBox="0 0 ${W} ${H}" width="100%" class="lab-big">`;
  chans.forEach((ch, ci) => {
    const t0 = top + ci * (bandH + gap), part = ch.values.slice(Math.floor(a), Math.ceil(b) + 1);
    let lo = Math.min(...part), hi = Math.max(...part);
    if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
    const y = (t) => t0 + bandH - ((t - lo) / (hi - lo)) * bandH;
    const col = ci === 0 ? (d.label && !isSeg() ? colorOf(d.label) : CH_COLORS[0]) : CH_COLORS[ci % CH_COLORS.length];
    s += `<rect x="${P}" y="${t0}" width="${W - P - 6}" height="${bandH}" fill="#fbfbfc" stroke="#e3e6eb"/>` +
      `<polyline fill="none" stroke="${col}" stroke-width="1.4" points="${part.map((t, k) => `${x(Math.floor(a) + k).toFixed(1)},${y(t).toFixed(1)}`).join(" ")}"/>` +
      `<text x="${P - 4}" y="${t0 + 8}" font-size="10" text-anchor="end" fill="#6b7280">${fmt(hi)}</text>` +
      `<text x="${P - 4}" y="${t0 + bandH}" font-size="10" text-anchor="end" fill="#6b7280">${fmt(lo)}</text>` +
      (nC > 1 ? `<text x="${P + 6}" y="${t0 + 12}" font-size="10.5" font-weight="600" fill="${col}">${esc(ch.name)}${ci === 0 ? " (기준)" : ""}</text>` : "");
  });
  if (isSeg()) s += (d.segments || []).map(([s0, s1, c]) => {   // 구간 띠 (원래 행 → 보이는 값 위치), 모든 열에 걸침
    const xa = Math.max(P, x(s0 / scale)), xb = Math.min(W - 6, x(s1 / scale));
    return xb > xa ? `<rect x="${xa.toFixed(1)}" y="${top}" width="${(xb - xa).toFixed(1)}" height="${bottom - top}" fill="${colorOf(c)}" fill-opacity=".18"/>` +
      `<rect x="${xa.toFixed(1)}" y="${bottom - 4}" width="${(xb - xa).toFixed(1)}" height="5" fill="${colorOf(c)}"/>` : "";
  }).join("");
  if (S.paintSel) s += `<rect x="${Math.min(S.paintSel[0], S.paintSel[1])}" y="${top}" width="${Math.abs(S.paintSel[1] - S.paintSel[0])}" height="${bottom - top}" fill="${S.brush == null ? "#999" : colorOf(S.state.classes[S.brush].name)}" fill-opacity=".35"/>`;
  return s + `<text x="${P}" y="${H - 6}" font-size="10" fill="#6b7280">행 ${Math.round(a * scale) + 1}</text><text x="${W - 6}" y="${H - 6}" font-size="10" text-anchor="end" fill="#6b7280">${Math.round(b * scale) + 1}</text></svg>`;
}
function renderDetail() {
  const d = S.detail;
  if (!d) return;
  const st = d.stats && !d.row ? Object.entries(d.stats).map(([k, v]) => `<div class="k">${esc(statLabel(k))}</div><div class="v">${fmt(v)}</div>`).join("") : "";
  const has = (d.label !== null && d.label !== undefined) || (d.segments && d.segments.length > 0);
  const btns = S.state.classes.map((k, i) => `<button class="lab-chip${d.label === k.name ? " on" : ""}" data-i="${i}" style="--c:${colorOf(k.name)}"><span class="key">${i + 1}</span>${esc(k.name)}</button>`).join("");
  $("lab-detail").innerHTML = `<div class="row lab-dhead"><button id="lab-d-prev">◀</button><b class="lab-dname">${esc(d.name)}</b><button id="lab-d-next">▶</button></div>` +
    bigView() +
    (isBox() ? `<div class="lab-dlabels"><span class="muted">${S.boxSel != null ? "고른 도형의 클래스:" : "그릴 클래스:"}</span>${S.state.classes.map((k, i) => {
        const on = S.boxSel != null && S.boxes[S.boxSel] ? S.boxes[S.boxSel][S.boxes[S.boxSel].length - 1] === k.name : S.brush === i;
        return `<button class="lab-chip${on ? " on" : ""}" data-brush="${i}" style="--c:${colorOf(k.name)}"><span class="key">${i + 1}</span>${esc(k.name)}</button>`;
      }).join("")}</div>` +
      `<div class="shape-list">${(S.boxes || []).map((sh, i) => `<button class="shape-item${S.boxSel === i ? " sel" : ""}" data-shape="${i}" style="--c:${colorOf(sh[sh.length - 1])}">` +
        `<span class="dot"></span>${i + 1}. ${esc(sh[sh.length - 1])}<span class="muted">${SHAPE_NAME[shapeKind(sh)]}${shapeKind(sh) === "poly" ? ` · 꼭짓점 ${sh[1].length}` : shapeKind(sh) === "circle" && d.width ? ` · 반지름 ${Math.round(sh[3] * d.width)}px` : ""}</span>` +
        `<span class="x" data-del-shape="${i}" title="지우기" aria-label="지우기">×</span></button>`).join("") || '<span class="muted">도형 없음 — 위에서 도구를 고르고 그림 위에 그리세요</span>'}</div>`
    : isSeg() ? `<div class="lab-dlabels"><span class="muted">붓:</span>${S.state.classes.map((k, i) => `<button class="lab-chip${S.brush === i ? " on" : ""}" data-brush="${i}" style="--c:${colorOf(k.name)}"><span class="key">${i + 1}</span>${esc(k.name)}</button>`).join("")}` +
      `<button class="lab-chip${S.brush == null ? " on" : ""}" data-brush="">0 지우개</button>` + (has && !d.confirmed ? `<button id="lab-d-confirm" class="lab-chip">Enter 확인</button>` : "") + `</div>` +
      `<div class="lab-seglist">${(d.segments || []).map(([a, b, c]) => `<span class="lab-tag" style="--c:${colorOf(c)}">${esc(c)} ${segText(a, b)}</span>`).join(" ") || '<span class="muted">구간 없음</span>'}</div>`
    : isNum() ? `<div class="row lab-dlabels"><input id="lab-d-num" type="number" step="any" inputmode="decimal" enterkeyhint="next" value="${has ? esc(d.label) : ""}" placeholder="숫자 정답">` +
      `<button id="lab-d-num-go" class="primary">넣기 (Enter)</button><button id="lab-d-clear" class="lab-chip">지우기</button>` +
      (has && !d.confirmed ? `<button id="lab-d-confirm" class="lab-chip">확인</button>` : "") + `</div>`
      : `<div class="lab-dlabels">${btns}<button id="lab-d-clear" class="lab-chip">0 지우기</button>` +
      (has && !d.confirmed ? `<button id="lab-d-confirm" class="lab-chip">Enter 확인</button>` : "") + `</div>`) +
    `<div class="muted">정답: ${isBox() ? ((S.boxes || []).length ? `도형 ${S.boxes.length}개` : "도형 없음") : isSeg() ? ((d.segments || []).length ? `구간 ${d.segments.length}개 (${BY_NAME[d.by] || "-"}${d.confirmed ? ", 확인됨" : ", 확인 안 함"})` : "구간 없음")
      : has ? `${esc(labelText(d.label))} (${BY_NAME[d.by] || "-"}${d.confirmed ? ", 확인됨" : ", 확인 안 함"})` : "없음"}</div>` +
    (d.audio || isPhotoJob() ? `<div class="row"><button id="lab-d-del" class="lab-del">${d.audio ? "이 소리 지우기" : "이 사진 지우기"}</button></div>` : "") +
    (d.conflict ? `<div class="lab-conflict">⚠ 충돌: ${esc(d.conflict.who || "다른 작업자")}의 정답은 <b>${esc(conflictText(d.conflict))}</b>` +
      `<div class="row"><button id="lab-res-mine">내 것 유지</button><button id="lab-res-theirs">그쪽 것으로</button></div></div>` : "") +
    (d.who ? `<div class="muted">작업자: ${esc(d.who)}</div>` : "") +
    `<label class="lab-notefld">메모 <textarea id="lab-d-note" rows="2">${esc(d.note || "")}</textarea></label>` +
    `<label class="check"><input id="lab-auto" type="checkbox"${S.autoNext !== false ? " checked" : ""}> 붙이면 다음 샘플로</label>` +
    `<div class="kv lab-stats">${st}</div>`;
  $("lab-d-prev").onclick = () => move(-1);
  $("lab-d-next").onclick = () => move(1);
  if ($("lab-d-clear")) $("lab-d-clear").onclick = () => clearLabel();
  if ($("lab-d-del")) $("lab-d-del").onclick = async () => {        // 작업에서만 뺌 (Ctrl+Z로 되살림, 확인 창 없음)
    try { await after(await L("remove", { names: [d.name] }), true); } catch (err) { showError(err); }
  };
  if (d.cut) {
    $("lab-detail").querySelectorAll("[data-cut]").forEach((b) => (b.onclick = () => moveCut(d, d.cut.start + Number(b.dataset.cut) * d.cut.rate)));
    $("lab-cut-map").onclick = (e) => {
      const r = $("lab-cut-map").getBoundingClientRect();
      moveCut(d, ((e.clientX - r.left) / r.width) * d.cut.total - d.cut.len / 2);
    };
  }
  if ($("lab-res-mine")) $("lab-res-mine").onclick = () => resolveConflict(d.name, "mine");
  if ($("lab-res-theirs")) $("lab-res-theirs").onclick = () => resolveConflict(d.name, "theirs");
  $("lab-detail").querySelectorAll("[data-brush]").forEach((b) => (b.onclick = () => {
    const i = b.dataset.brush === "" ? null : Number(b.dataset.brush);
    if (isBox() && S.boxSel != null && S.boxes[S.boxSel] && i != null) {        // 고른 도형이 있으면 그 도형의 클래스를 바꿈
      const sh = S.boxes[S.boxSel];
      sh[sh.length - 1] = S.state.classes[i].name;
      S.brush = i;
      return saveBoxes().then(renderDetail);
    }
    S.brush = i;
    renderDetail();
  }));
  $("lab-detail").querySelectorAll("[data-tool]").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
  $("lab-detail").querySelectorAll(".shape-tools [data-act]").forEach((b) => (b.onclick = () => {   // 손가락: 키 대신 단추 (Enter·Backspace·C)
    if (b.dataset.act === "close") finishPoly();
    else if (b.dataset.act === "undo-pt" && S.polyDraft) dropLastVertex();
    else if (b.dataset.act === "copy-prev") copyPrevShapes();
  }));
  $("lab-detail").querySelectorAll("[data-shape]").forEach((b) => (b.onclick = (e) => {
    const i = Number(b.dataset.shape);
    if (e.target.closest("[data-del-shape]")) { S.boxes.splice(i, 1); S.boxSel = null; return saveBoxes().then(renderDetail); }
    S.boxSel = S.boxSel === i ? null : i;
    renderDetail();
  }));
  if ($("lab-d-confirm")) $("lab-d-confirm").onclick = () => confirmSel();
  $("lab-detail").querySelectorAll(".lab-dlabels .lab-chip[data-i]").forEach((b) => (b.onclick = () => applyLabel(Number(b.dataset.i), [d.name])));
  $("lab-d-note").onchange = async (e) => { try { setState(await L("note", { name: d.name, text: e.target.value })); loadItems(); } catch (err) { showError(err); } };
  $("lab-auto").onchange = (e) => (S.autoNext = e.target.checked);
  if ($("lab-d-num")) {
    const go = async () => {
      const v = $("lab-d-num").value;
      if (v === "") return;
      try { await after(await L("set", { names: [d.name], label: Number(v) }), true); } catch (err) { showError(err); }
    };
    $("lab-d-num-go").onclick = go;
    $("lab-d-num").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); go(); } };
    $("lab-d-num").focus();
  }
  bindChart();
  bindBoxes();
  fillImages();
}
function redrawBoxes() { const s = $("lab-boxsvg"); if (s) s.innerHTML = boxOverlay(); }
async function saveBoxes() {
  try { setState(await L("set_boxes", { name: S.detail.name, boxes: S.boxes })); await loadItems(); }
  catch (e) { showError(e); await loadDetail(S.detail.name); }
}
function setTool(t) {
  S.tool = t;
  S.polyDraft = null; S.polyHover = null;
  if (S.detail) renderDetail();
}
function finishPoly() {                                   // 그리던 다각형 닫기 → 저장
  const pts = S.polyDraft && closePoly(S.polyDraft);
  S.polyDraft = null; S.polyHover = null;
  if (!pts) { showMessage("다각형은 꼭짓점이 3개 이상이어야 합니다", "점을 더 찍은 뒤 닫으세요"); return renderDetail(); }
  const k = S.state.classes[S.brush == null ? 0 : S.brush];
  if (!k) return showMessage("그릴 클래스가 없습니다", "클래스를 먼저 더하세요");
  S.boxes = (S.boxes || []).concat([["poly", pts, k.name]]);
  S.boxSel = S.boxes.length - 1;
  saveBoxes().then(renderDetail);
}
function bindBoxes() {                                   // 도형 그리기·고르기·옮기기·크기·꼭짓점 (상자·다각형·원·점)
  const svg = $("lab-boxsvg");
  if (!svg) return;
  applyImgZoom();
  const pt = (e) => { const r = svg.getBoundingClientRect(); return [clamp01((e.clientX - r.left) / r.width), clamp01((e.clientY - r.top) / r.height)]; };
  svg.onmousemove = (e) => { if (S.polyDraft) { S.polyHover = pt(e); redrawBoxes(); } };
  svg.onmouseleave = () => { if (S.polyDraft) { S.polyHover = null; redrawBoxes(); } };
  svg.ondblclick = (e) => { if (S.polyDraft && !lastTouch) { e.preventDefault(); finishPoly(); } };
  svg.onmousedown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    shapeDown(e, pt, MOUSE);
  };
  svg.onpointerdown = (e) => {                            // 손가락: 한 손가락 = 마우스와 같은 그리기, 두 손가락 = 그림 확대·이동 (그리던 것은 취소)
    if (e.pointerType === "mouse") return;
    e.preventDefault();
    try { svg.setPointerCapture(e.pointerId); } catch (err) { /* 없어도 됨 */ }
    BZ.pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (BZ.pts.size === 1) BZ.cancel = shapeDown(e, pt, TOUCH(e.pointerId)) || null;
    else if (BZ.pts.size === 2) { if (BZ.cancel) BZ.cancel(); BZ.cancel = null; startImgPinch(); }
  };
}
// 도형 하나 누르기·끌기 (마우스·손가락 같음). 손가락만 다른 것: 다각형 꼭짓점·점은 뗀 자리에 (대고 끌어 맞춤), 꼭짓점 길게 누르기 = 지우기,
// 빈 곳 두 번 누르기 = 그림 확대 원래대로. → 그만두는 함수 (두 번째 손가락이 닿으면 하던 것을 되돌림)
function shapeDown(e, pt, ev) {
  const touch = ev !== MOUSE, tool = () => S.tool || "box";
  const [px, py] = pt(e), t = e.target.dataset;
  const brush = () => S.state.classes[S.brush == null ? 0 : S.brush];
  if (S.polyDraft) {                                    // 다각형 그리는 중: 첫 점 = 닫기, 아니면 꼭짓점 추가
    if (!touch) {
      if (t.first && S.polyDraft.length >= 3) return finishPoly();
      S.polyDraft.push([px, py]);
      return redrawBoxes();
    }
    const first = !!t.first && S.polyDraft.length >= 3;
    S.polyHover = [px, py];                               // 손가락: 대고 있는 동안 고무줄, 떼면 그 자리에 꼭짓점
    redrawBoxes();
    let moved = false;
    return follow(ev, (m) => {
      moved = moved || Math.hypot(m.clientX - e.clientX, m.clientY - e.clientY) > SLOP;
      S.polyHover = pt(m);
      redrawBoxes();
    }, (u) => {
      S.polyHover = null;
      if (!u || !S.polyDraft) return redrawBoxes();
      if (first && !moved) return finishPoly();
      if (!moved && S.polyDraft.length === 1 && doubleTap(u)) { S.polyDraft = null; S.imgZoom = null; return renderDetail(); }
      S.polyDraft.push(pt(u));
      renderDetail();
    });
  }
  let mode = null, orig = null, j = null, lp = null, off = () => {};
  const sel = S.boxSel != null ? S.boxes[S.boxSel] : null;
  const before = sel ? JSON.parse(JSON.stringify(sel)) : null;   // 두 번째 손가락이 닿으면 되돌릴 모양
  if (t.v !== undefined && sel && shapeKind(sel) === "poly") {
    j = Number(t.v);
    if (e.altKey) {                                     // Alt+꼭짓점: 지우기 (3개는 남김)
      if (sel[1].length <= 3) return showMessage("다각형은 꼭짓점이 3개 이상이어야 합니다");
      sel[1].splice(j, 1);
      return saveBoxes().then(renderDetail);
    }
    mode = "vertex";
    if (touch) lp = setTimeout(() => {                   // 손가락: 꼭짓점 길게 누르기 = 지우기 (3개는 남김)
      lp = "fired";
      off();
      buzz();
      if (sel[1].length <= 3) return showMessage("다각형은 꼭짓점이 3개 이상이어야 합니다");
      sel[1].splice(j, 1);
      saveBoxes().then(renderDetail);
    }, LONG_MS);
  } else if (t.mid !== undefined && sel && shapeKind(sel) === "poly") {   // 변 가운데: 꼭짓점을 넣고 바로 끌기
    j = Number(t.mid) + 1;
    sel[1].splice(j, 0, [px, py]);
    mode = "vertex";
  } else if (t.h && sel) { mode = "resize"; orig = JSON.parse(JSON.stringify(sel)); }
  else if (t.i !== undefined) { S.boxSel = Number(t.i); mode = "move"; orig = JSON.parse(JSON.stringify(S.boxes[S.boxSel])); }
  else if (touch && (tool() === "poly" || tool() === "pt")) mode = "tap";   // 손가락: 뗀 자리에 첫 꼭짓점·점
  else if (tool() === "poly") { S.boxSel = null; S.polyDraft = [[px, py]]; S.polyHover = null; return renderDetail(); }
  else if (tool() === "circle") { S.boxSel = null; mode = "circle"; }
  else if (tool() === "pt") {
    const k = brush();
    if (!k) return showMessage("그릴 클래스가 없습니다", "클래스를 먼저 더하세요");
    S.boxes = (S.boxes || []).concat([["pt", px, py, k.name]]);
    S.boxSel = S.boxes.length - 1;
    return saveBoxes().then(renderDetail);
  } else { S.boxSel = null; mode = "draw"; }
  const selAt = S.boxSel, back = orig || before;
  redrawBoxes();
  let moved = false;
  const mv = (m) => {
    const [qx, qy] = pt(m);
    moved = moved || (touch ? Math.hypot(m.clientX - e.clientX, m.clientY - e.clientY) > SLOP : isDrag(e.clientX, e.clientY, m.clientX, m.clientY));
    if (!moved) return;
    if (lp && lp !== "fired") { clearTimeout(lp); lp = null; }
    if (mode === "tap") return;
    if (mode === "draw") S.boxDraft = normBox(px, py, qx, qy) || [Math.min(px, qx), Math.min(py, qy), 0, 0];
    else if (mode === "circle") S.circleDraft = [px, py, circleR(px, py, qx, qy, aspect())];
    else if (mode === "move") S.boxes[S.boxSel] = moveShape(orig, qx - px, qy - py);
    else if (mode === "vertex") S.boxes[S.boxSel][1][j] = [qx, qy];
    else if (shapeKind(orig) === "circle") {               // 원 반지름: 가운데에서 마우스까지
      const r = circleR(orig[1], orig[2], qx, qy, aspect());
      if (r >= 0.005) S.boxes[S.boxSel] = ["circle", orig[1], orig[2], r, orig[4]];
    } else {
      const [x, y, , , k] = orig, nb = normBox(x, y, qx, qy);
      if (nb) S.boxes[S.boxSel] = [...nb, k];
    }
    redrawBoxes();
  };
  const up = async (u) => {
    if (lp && lp !== "fired") clearTimeout(lp);
    if (!u) {                                             // 취소 (두 번째 손가락·브라우저가 가져감): 하던 것을 되돌림
      S.boxDraft = null; S.circleDraft = null;
      if (selAt != null && S.boxes[selAt] && back) S.boxes[selAt] = back;
      return redrawBoxes();
    }
    if (mode === "tap") {
      const [qx, qy] = pt(u), last = doubleTap(u);
      if (last) { if (last.undo) await last.undo(); S.imgZoom = null; return renderDetail(); }
      if (tool() === "poly") { S.boxSel = null; S.polyDraft = [[qx, qy]]; S.polyHover = null; return renderDetail(); }
      const k = brush();
      if (!k) return showMessage("그릴 클래스가 없습니다", "클래스를 먼저 더하세요");
      const add = ["pt", qx, qy, k.name];
      S.boxes = (S.boxes || []).concat([add]);
      S.boxSel = S.boxes.length - 1;
      BZ.tap.undo = () => undoShape(add);
      return saveBoxes().then(renderDetail);
    }
    if (mode === "draw") {
      const [qx, qy] = pt(u), nb = moved ? normBox(px, py, qx, qy) : null;
      S.boxDraft = null;
      const k = brush();
      if (nb && k) { S.boxes = (S.boxes || []).concat([[...nb, k.name]]); S.boxSel = S.boxes.length - 1; await saveBoxes(); }
      else if (touch && !moved && doubleTap(u)) S.imgZoom = null;   // 손가락: 빈 곳 두 번 누르기 = 확대 원래대로
      renderDetail();
    } else if (mode === "circle") {
      const [qx, qy] = pt(u), r = moved ? circleR(px, py, qx, qy, aspect()) : 0;
      S.circleDraft = null;
      const k = brush();
      if (!k) showMessage("그릴 클래스가 없습니다", "클래스를 먼저 더하세요");
      else if (r >= 0.005) { S.boxes = (S.boxes || []).concat([["circle", +px.toFixed(5), +py.toFixed(5), +r.toFixed(5), k.name]]); S.boxSel = S.boxes.length - 1; await saveBoxes(); }
      else if (touch && !moved && doubleTap(u)) S.imgZoom = null;
      renderDetail();
    } else if (moved || mode === "vertex") { await saveBoxes(); renderDetail(); }
    else {                                                // 도형 위 두 번 누르기도 확대 원래대로 (앞 누름이 찍은 점은 거둠)
      const last = touch && doubleTap(u);
      if (last) { if (last.undo) await last.undo(); S.imgZoom = null; }
      renderDetail();
    }
  };
  off = follow(ev, mv, up);
  return () => { off(); up(null); };
}
// 그림 칸 확대·이동 (손가락 두 개): 그림과 도형 칸을 함께 옮김 — 도형 자리(pt)는 화면 위치로 재므로 그대로 맞음
const BZ = { pts: new Map(), cancel: null, pinch: null, tap: null };
function applyImgZoom() {
  const w = document.querySelector(".lab-boxwrap");
  if (!w) return;
  const z = S.imgZoom, tf = z ? `translate(${z.x}px, ${z.y}px) scale(${z.k})` : "";
  w.classList.toggle("zoomed", !!z);
  for (const el of w.querySelectorAll(".lab-boximg, #lab-boxsvg")) { el.style.transformOrigin = "0 0"; el.style.transform = tf; }
}
function startImgPinch() {
  const w = document.querySelector(".lab-boxwrap");
  if (!w) return;
  const [a, b] = [...BZ.pts.values()], r = w.getBoundingClientRect();
  BZ.pinch = { z0: S.imgZoom || { k: 1, x: 0, y: 0 }, d0: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])), c0: [(a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top] };
}
function doubleTap(u) {                                  // 손가락 두 번 누르기 (300ms·20px 안) → 앞 누름 {undo: 그 누름이 만든 것 거두기} 또는 false
  const now = Date.now(), last = BZ.tap;
  BZ.tap = { t: now, x: u.clientX, y: u.clientY, undo: null };
  if (last && now - last.t < 300 && Math.hypot(u.clientX - last.x, u.clientY - last.y) < 20) { BZ.tap = null; return last; }
  return false;
}
async function undoShape(shape) {                        // 방금 더한 도형 하나를 거둠 (두 번 누르기의 첫 누름이 찍은 점)
  const i = (S.boxes || []).indexOf(shape);
  if (i < 0) return;
  S.boxes.splice(i, 1);
  S.boxSel = null;
  await saveBoxes();
}
document.addEventListener("pointermove", (e) => {
  if (!BZ.pts.has(e.pointerId)) return;
  BZ.pts.set(e.pointerId, [e.clientX, e.clientY]);
  const w = document.querySelector(".lab-boxwrap");
  if (!BZ.pinch || BZ.pts.size < 2 || !w) return;
  const [a, b] = [...BZ.pts.values()], r = w.getBoundingClientRect(), p = BZ.pinch;
  S.imgZoom = pinchZoom(p.z0, p.c0, [(a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top], Math.hypot(a[0] - b[0], a[1] - b[1]) / p.d0, r.width, r.height);
  applyImgZoom();
});
for (const name of ["pointerup", "pointercancel"]) document.addEventListener(name, (e) => {
  if (!BZ.pts.delete(e.pointerId)) return;
  if (BZ.pts.size < 2) BZ.pinch = null;
  if (!BZ.pts.size) BZ.cancel = null;
});
function copyPrevShapes() {                              // 이전 그림의 도형 그대로 (키 C · 손가락은 [이전 그대로])
  const ns = names(), i = ns.indexOf(S.detail.name);
  if (i > 0) L("item", { name: ns[i - 1] }).then(async (prev) => {
    if (!(prev.boxes || []).length) return showMessage("이전 그림에 도형이 없습니다");
    S.boxes = JSON.parse(JSON.stringify(prev.boxes)); await saveBoxes(); renderDetail();
  }).catch(showError);
}
function dropLastVertex() {                              // 그리는 다각형의 마지막 꼭짓점 지우기 (Backspace · 손가락은 [점 지우기])
  S.polyDraft.pop();
  if (!S.polyDraft.length) S.polyDraft = null;
  renderDetail();
}
document.addEventListener("keydown", (e) => {            // 도형 작업 단축키: B 상자 · P 다각형 · R 원 · O 점 · Backspace 마지막 꼭짓점 지우기
  if ($("lab-work").hidden || !isBox() || !S.detail) return;
  const tag = ((e.target && e.target.tagName) || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase(), tools = { b: "box", p: "poly", r: "circle", o: "pt" };
  if (tools[k]) { e.preventDefault(); setTool(tools[k]); }
  else if (e.key === "Backspace" && S.polyDraft) {
    e.preventDefault();
    dropLastVertex();
  }
});
function redrawChart() {                                 // 차트만 바꿈 (메모·체크 상자는 그대로)
  const old = $("lab-big");
  if (!old) return;
  old.outerHTML = bigChart();
  bindChart();
}
function bindChart() {
  const svg = $("lab-big"), d = S.detail;
  if (!svg || !d) return;
  const n = d.values.length - 1;
  svg.onwheel = (e) => {
    e.preventDefault();
    const r = svg.getBoundingClientRect(), f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const [a, b] = S.view, mid = a + f * (b - a), k = e.deltaY < 0 ? 0.7 : 1 / 0.7;
    const na = mid - (mid - a) * k, nb = mid + (b - mid) * k;
    if (nb - na < 8) return;
    S.view = [Math.max(0, na), Math.min(n, nb)];
    redrawChart();
  };
  svg.onmousedown = (e) => {
    e.preventDefault();                                  // 끄는 동안 글자가 선택되지 않게
    if (isSeg() && !e.shiftKey) return paintDrag(e, svg, MOUSE);
    panDrag(e, svg, MOUSE);
  };
  svg.onpointerdown = (e) => {
    if (e.pointerType === "mouse") return;
    e.preventDefault();
    CT.pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (CT.pts.size === 1) CT.cancel = isSeg() ? paintDrag(e, svg, TOUCH(e.pointerId)) : panDrag(e, svg, TOUCH(e.pointerId));
    else if (CT.pts.size === 2) {
      if (CT.cancel) CT.cancel();
      CT.cancel = null;
      const [a, b] = [...CT.pts.values()], r = svg.getBoundingClientRect();
      CT.pinch = { v0: S.view.slice(), d0: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])), f0: ((a[0] + b[0]) / 2 - r.left) / r.width };
    }
  };
  svg.ondblclick = () => { S.view = [0, Math.max(1, n)]; redrawChart(); };
}
function panDrag(e, svg, ev) {                           // 차트 끌어 옮기기 → 그만두는 함수
  const n = S.detail.values.length - 1, r = svg.getBoundingClientRect(), x0 = e.clientX, v0 = S.view.slice();
  return follow(ev, (m) => {
    const dx = ((m.clientX - x0) / r.width) * (v0[1] - v0[0]), w = v0[1] - v0[0];
    const a = Math.min(Math.max(0, v0[0] - dx), n - w);
    S.view = [a, a + w];
    redrawChart();
  }, (u) => {
    if (ev !== MOUSE && u && !isDrag(x0, e.clientY, u.clientX, u.clientY) && chartTap(u)) { S.view = [0, Math.max(1, n)]; redrawChart(); }
  });
}
const CT = { pts: new Map(), cancel: null, pinch: null, tap: null };   // 차트 손가락
function chartTap(u) {                                   // 손가락 두 번 누르기 (300ms·20px 안) = 원래대로
  const now = Date.now(), last = CT.tap;
  CT.tap = { t: now, x: u.clientX, y: u.clientY };
  if (last && now - last.t < 300 && Math.hypot(u.clientX - last.x, u.clientY - last.y) < 20) { CT.tap = null; return true; }
  return false;
}
document.addEventListener("pointermove", (e) => {
  if (!CT.pts.has(e.pointerId)) return;
  CT.pts.set(e.pointerId, [e.clientX, e.clientY]);
  const svg = $("lab-big");
  if (!CT.pinch || CT.pts.size < 2 || !svg || !S.detail) return;
  const [a, b] = [...CT.pts.values()], r = svg.getBoundingClientRect(), p = CT.pinch;
  const k = Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])) / p.d0;
  S.view = pinchView(p.v0, p.f0, ((a[0] + b[0]) / 2 - r.left) / r.width, k, Math.max(1, S.detail.values.length - 1));
  redrawChart();
});
for (const name of ["pointerup", "pointercancel"]) document.addEventListener(name, (e) => {
  if (!CT.pts.delete(e.pointerId)) return;
  if (CT.pts.size < 2) CT.pinch = null;
  if (!CT.pts.size) CT.cancel = null;
});
function paintDrag(e, svg, ev) {                         // 구간 칠하기: 끈 범위를 붓 클래스로 (0 = 지우개) → 그만두는 함수
  const r = svg.getBoundingClientRect(), W = 400, P = 30;
  const toSvg = (cx) => Math.min(W - 6, Math.max(P, ((cx - r.left) / r.width) * W));
  const frac = (sx) => (sx - P) / (W - P - 6);
  const x0 = toSvg(e.clientX), cx0 = e.clientX, cy0 = e.clientY;
  S.paintSel = [x0, x0];
  const mv = (m) => { S.paintSel = [x0, toSvg(m.clientX)]; redrawChart(); };
  const up = async (u) => {
    const d = S.detail;
    S.paintSel = null;
    if (!u) { redrawChart(); return; }                     // 취소 (두 번째 손가락)
    const x1 = toSvg(u.clientX);
    if (!isDrag(cx0, cy0, u.clientX, u.clientY)) {          // 누르기만 했으면 칠하지 않음 (손가락 두 번 누르기 = 원래대로)
      if (ev !== MOUSE && chartTap(u)) S.view = [0, Math.max(1, d.values.length - 1)];
      redrawChart();
      return;
    }
    const [start, end] = pxToRows(frac(x0), frac(x1), S.view[0], S.view[1], d.values.length, d.n);
    const cls = S.brush == null ? null : S.state.classes[S.brush] && S.state.classes[S.brush].name;
    if (S.brush != null && !cls) return showMessage("붓으로 쓸 클래스가 없습니다", "클래스를 더하거나 '열에서 가져오기'를 쓰세요");
    try { setState(await L("paint", { name: d.name, start, end, cls })); await loadItems(); await loadDetailKeepView(d.name); }
    catch (err) { showError(err); redrawChart(); }
  };
  const off = follow(ev, mv, up);
  return () => { off(); up(null); };
}
async function loadDetailKeepView(n) {                   // 칠한 뒤: 확대 상태 그대로 다시 그림
  const view = S.view;
  S.detail = await L("item", { name: n });
  S.view = view;
  renderDetail();
}
function conflictText(c) {
  if (c.segments) return `구간 ${c.segments.length}개`;
  if (c.boxes) return `도형 ${c.boxes.length}개`;
  return labelText(c.label);
}
async function resolveConflict(name, take) {
  try { await after(await L("resolve", { name, take }), true); } catch (e) { showError(e); }
}
function move(dir) {                                     // 크게 보기 이전·다음 (페이지를 넘어가면 다음 쪽)
  const ns = names(), i = ns.indexOf(S.cur);
  if (i + dir >= 0 && i + dir < ns.length) {
    S.cur = ns[i + dir]; S.sel = new Set([S.cur]); S.anchor = S.cur;
    renderGrid(); loadDetail(S.cur);
  } else if (dir > 0 && S.page < S.pages - 1) { S.page++; loadItems().then(() => { if (S.items[0]) { S.cur = S.items[0].name; S.sel = new Set([S.cur]); renderGrid(); loadDetail(S.cur); } }); }
  else if (dir < 0 && S.page > 0) { S.page--; loadItems().then(() => { const last = S.items[S.items.length - 1]; if (last) { S.cur = last.name; S.sel = new Set([S.cur]); renderGrid(); loadDetail(S.cur); } }); }
}

// ------------------------------------------------------------ 붙이기·지우기·확인·되돌리기
const targets = (given) => given || (S.sel.size ? [...S.sel] : S.cur ? [S.cur] : []);
async function after(st, moveNext) {
  setState(st);
  const cur = S.cur, before = names(), single = S.sel.size <= 1;
  await loadItems();
  const now = names();
  if (moveNext && S.autoNext !== false && single && cur) {
    const nx = nextAfter(before, now, cur);
    if (nx) { S.cur = nx; S.sel = new Set([nx]); S.anchor = nx; renderGrid(); loadDetail(nx); return; }
    if (!now.includes(cur) && S.page < S.pages - 1) { move(1); return; }
  }
  if (S.cur && now.includes(S.cur)) loadDetail(S.cur);
  else if (S.cur) { S.cur = null; S.detail = null; $("lab-detail").innerHTML = `<p class="muted">이 조건의 샘플을 다 봤습니다.</p>`; }
}
$("lab-num-all-go").onclick = async () => {
  const ns = targets(), v = $("lab-num-all").value;
  if (!ns.length || v === "") return showMessage("샘플을 고르고 숫자를 넣으세요");
  try { await after(await L("set", { names: ns, label: Number(v) }), false); } catch (e) { showError(e); }
};
async function applyLabel(i, given) {
  if (isNum()) return;                                   // 숫자 정답은 숫자키로 붙이지 않음 (입력 칸)
  const ns = targets(given), k = S.state.classes[i];
  if (!k) return;
  if (!ns.length) return showMessage("샘플을 먼저 고르세요", "카드를 누르거나 Shift·Ctrl+클릭으로 여러 개");
  try { await after(await L("set", { names: ns, label: k.name }), true); } catch (e) { showError(e); }
}
async function clearLabel() {
  const ns = targets();
  if (ns.length) try { await after(await L("set", { names: ns, label: null }), false); } catch (e) { showError(e); }
}
async function confirmSel() {
  const ns = targets();
  if (ns.length) try { await after(await L("confirm", { names: ns }), true); } catch (e) { showError(e); }
}
async function undoRedo(op) {
  try { const st = await L(op, {}); if (!st.changed) showMessage(op === "undo" ? "더 되돌릴 것이 없습니다" : "다시 할 것이 없습니다"); await after(st, false); }
  catch (e) { showError(e); }
}
const twOn = () => window.DLTable && window.DLTable.active();   // 표 다듬기 화면: 되돌리기는 그쪽 (단계 목록)
$("lab-undo").onclick = () => (twOn() ? window.DLTable.undo() : undoRedo("undo"));
$("lab-redo").onclick = () => (twOn() ? window.DLTable.redo() : undoRedo("redo"));
document.addEventListener("keydown", (e) => {
  if ($("lab-work").hidden) return;
  const a = keyAction(e);
  if (!a) return;
  e.preventDefault();
  if (isBox()) {                                         // 도형 작업: 숫자키 = (고른 도형의) 클래스, Delete = 도형 지우기, Enter = 다각형 닫기
    if (a.type === "label" && a.index < S.state.classes.length) {
      if (S.boxSel != null && S.boxes[S.boxSel]) { const sh = S.boxes[S.boxSel]; sh[sh.length - 1] = S.state.classes[a.index].name; S.brush = a.index; saveBoxes().then(renderDetail); }
      else { S.brush = a.index; if (S.detail) renderDetail(); }
      return;
    }
    if (a.type === "clear" && S.boxSel != null) { S.boxes.splice(S.boxSel, 1); S.boxSel = null; saveBoxes().then(renderDetail); return; }
    if (a.type === "esc") { S.boxSel = null; S.polyDraft = null; S.polyHover = null; if (S.detail) renderDetail(); return; }
    if (a.type === "confirm" && S.polyDraft) return finishPoly();
    if (a.type === "copy_prev" && S.detail) { copyPrevShapes(); return; }
    if (a.type === "label" || a.type === "clear" || a.type === "confirm") return;
  }
  if (a.type === "copy_prev") return;
  if (isSeg() && (a.type === "label" || a.type === "clear")) {   // 구간 작업: 숫자키 = 붓 고르기
    S.brush = a.type === "clear" ? null : (a.index < S.state.classes.length ? a.index : S.brush);
    if (S.detail) renderDetail();
    return;
  }
  if (a.type === "label") applyLabel(a.index);
  else if (a.type === "clear") clearLabel();
  else if (a.type === "confirm") confirmSel();
  else if (a.type === "next") move(1);
  else if (a.type === "prev") move(-1);
  else if (a.type === "undo" || a.type === "redo") undoRedo(a.type);
  else if (a.type === "all") { S.sel = new Set(names()); renderGrid(); }
  else if (a.type === "esc") { S.sel.clear(); renderGrid(); }
});

// ------------------------------------------------------------ 도구: 규칙·가져오기·내보내기·학습 데이터로 쓰기
function togglePanel(id) { for (const p of ["lab-rule", "lab-import", "lab-export", "lab-cluster", "lab-column-panel", "lab-team", "lab-add"]) $(p).hidden = p === id ? !$(p).hidden : true; }

// ------------------------------------------------------------ 소리 작업: 녹음(R) · 듣기(Space) · 소리 더하기 · 클래스 폴더로 내보내기
function recIdle() {
  const b = $("lab-rec");
  b.disabled = false; b.classList.remove("on"); b.style.removeProperty("--p");
  b.innerHTML = "● 녹음 <kbd>R</kbd>";
  $("lab-rec-meter").classList.remove("on");
  $("lab-rec-meter").firstElementChild.style.width = "0";
}
async function recordClip() {                            // 작업 길이 + 0.5초 녹음 → 가장 큰 구간으로 맞춰 고른 클래스로 (사람·확인됨)
  if (!isAudioJob()) return;
  if (S.recJob) return S.recJob.stop();                    // ■ 멈추기
  const b = $("lab-rec");
  b.disabled = true;                                       // 마이크를 여는 동안은 글자를 그대로 (단추 폭이 바뀌지 않게)
  let rec = null;
  try {
    S.recJob = DLAudio.record((S.state.source.seconds || 1) + 0.5, {
      onStart: () => { b.disabled = false; b.classList.add("on"); b.textContent = "■ 멈추기"; $("lab-rec-meter").classList.add("on"); },
      onLevel: (m) => ($("lab-rec-meter").firstElementChild.style.width = `${Math.min(100, Math.round(Math.sqrt(m) * 100))}%`),
      onProgress: (f) => b.style.setProperty("--p", `${(f * 100).toFixed(1)}%`),
    });
    rec = await S.recJob;
  } catch (e) {
    const m = MIC_ERR[e && e.name];
    S.recJob = null;
    recIdle();
    return m ? showMessage(m[0], m[1]) : showError(e);
  }
  S.recJob = null;
  recIdle();
  if (!rec) return;
  if (!(DLAudio.peakDb(rec.pcm) >= -40)) return showMessage("소리가 거의 녹음되지 않았습니다", "마이크 음량과 장치를 확인하세요");
  const cls = $("lab-rec-class").value;
  try {
    const st = await L("add_audio", { clips: [{ name: (cls ? cls + "/" : "") + "rec.wav", number: true, fit: true, rate: rec.rate,
      pcm: DLAudio.b64(rec.pcm), label: cls || null, by: "manual" }] });
    setState(st);
    const n = st.added[0];
    S.cur = n; S.sel = new Set([n]); S.anchor = n;
    await loadItems(n);
    const card = $("lab-grid").querySelector(`.lab-card[data-n="${CSS.escape(n)}"]`);
    if (card) card.scrollIntoView({ block: "nearest" });
    loadDetail(n);
  } catch (e) { showError(e); }
}
$("lab-rec").onclick = recordClip;
document.addEventListener("keydown", (e) => {            // 소리 작업 단축키: R 녹음(다시 누르면 멈춤) · Space 듣기/멈춤
  if ($("lab-work").hidden || !isAudioJob() || e.repeat) return;
  const tag = ((e.target && e.target.tagName) || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); recordClip(); }
  else if (e.key === " " && S.cur) { e.preventDefault(); DLAudio.play(clipKey(S.cur), DLAudio.loader).catch(() => {}); }
});
$("lab-add-audio").onclick = () => togglePanel("lab-add");
async function pickAddAudio(dir) {
  const files = await pickAudioFiles(dir);
  if (!files.length) return;
  AU.add = null;
  $("lab-add-go").disabled = true;
  const src = await readAudio(files, $("lab-add-info"), $("lab-add-bar"));
  if (!src) return;
  AU.add = src;
  $("lab-add-cut").value = defaultCut(src, S.state.source.seconds);
  addInfo();
  $("lab-add-go").disabled = false;
}
function addInfo() { if (AU.add) $("lab-add-info").innerHTML = audioInfo(AU.add, $("lab-add-cut").value, S.state.source.seconds); }
$("lab-add-dir").onclick = () => pickAddAudio(true);
$("lab-add-files").onclick = () => pickAddAudio(false);
$("lab-add-cut").onchange = addInfo;
$("lab-add-go").onclick = async () => {
  const src = AU.add, b = $("lab-add-go"), bar = $("lab-add-bar");
  if (!src || tooLong(src)) return;
  b.disabled = true;
  bar.hidden = false;
  try {
    const st = await addAudio(src, $("lab-add-cut").value, S.state.source.seconds, (i, n) => {
      b.textContent = `바꾸는 중 ${i}/${n}`; bar.firstElementChild.style.width = `${((100 * i) / n).toFixed(1)}%`; });
    AU.add = null;
    $("lab-add-info").textContent = "";
    if (st) { showMessage(`소리 ${st.n_added}개를 더했음`, "", "", true); await after(st, false); }
  } catch (e) { showError(e); b.disabled = false; }
  finally { bar.hidden = true; b.textContent = "더하기"; }
};
$("lab-wav-go").onclick = async () => {
  try {
    const r = await L("export_wavs", { folder: $("lab-wav-dir").value.trim(), confirmed_only: $("lab-confirmed-only").checked });
    showMessage(`소리 ${r.files}개를 클래스 폴더로 저장했음: ${r.folder}`, "", "", true);
  } catch (e) { showError(e); }
};
$("lab-tool-column").onclick = async () => {
  togglePanel("lab-column-panel");
  try { const r = await L("columns", {}); $("lab-col-select").innerHTML = r.columns.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join(""); }
  catch (e) { showError(e); }
};
$("lab-col-go").onclick = async () => {
  try {
    const st = await L("import_column", { column: $("lab-col-select").value });
    showMessage(`${st.samples}개 샘플에 구간을 가져왔음` + (st.new_classes.length ? ` · 새 클래스 ${st.new_classes.join(", ")}` : "") +
      (st.kept_manual ? ` · 사람이 칠한 ${st.kept_manual}개는 그대로` : ""), "가져온 구간은 '확인 안 함'으로 걸러 보며 확인하세요", "", true);
    if (S.brush == null && st.classes.length) S.brush = 0;
    await after(st, false);
  } catch (e) { showError(e); }
};
$("lab-tool-cluster").onclick = () => togglePanel("lab-cluster");
$("lab-tool-team").onclick = () => { togglePanel("lab-team"); $("lab-who").value = (S.state && S.state.who) || ""; };
async function setWho(name) {
  try {
    const st = await L("who", { name });
    try { localStorage.setItem("dlstudio-labeler", name); } catch (e) { /* 저장 안 돼도 됨 */ }
    if (st.counts) setState(st);
  } catch (e) { showError(e); }
}
$("lab-who-go").onclick = () => setWho($("lab-who").value.trim());
$("lab-split-go").onclick = async () => {
  try { const r = await L("split", { n: Number($("lab-split-n").value) || 2 }); showMessage(`작업을 ${r.files.length}개로 나눴음`, r.files.join("  ·  "), "", true); }
  catch (e) { showError(e); }
};
$("lab-merge-go").onclick = async () => {
  try {
    const st = await L("merge", { file: pathOf("lab-merge-file") });
    showMessage(`합쳤음: 새로 ${st.added}개 · 같음 ${st.agreed}개 · 충돌 ${st.conflicts}개` + (st.agreement != null ? ` (일치율 ${Math.round(st.agreement * 100)}%)` : ""),
      st.conflicts ? "'충돌만'으로 걸러 보며 하나씩 정하세요 (내 것 유지 / 그쪽 것으로 / 숫자키로 새로)" : "", "", true);
    await after(st, false);
  } catch (e) { showError(e); }
};
$("lab-normal-cand").onclick = async () => {
  try {
    const r = await L("normal_candidates", { k: 4 });
    $("lab-f-label").value = "all"; S.page = 0;           // 후보 묶음(가장 큰 묶음 = 0번)만 걸러 보기
    $("lab-f-cluster").innerHTML = `<option value="">전부</option><option value="0">정상 후보 (${r.count})</option>`;
    $("lab-f-cluster").value = "0";
    await loadItems();
    S.sel = new Set(r.names.filter((n) => names().includes(n)));
    renderGrid();
    showMessage(`정상 후보 ${r.count}개 (가장 큰 묶음)` + (S.sel.size < r.count ? ` · 이 쪽에 보이는 ${S.sel.size}개를 골랐음` : " · 모두 골랐음"),
      "훑어보고 맞으면 1(정상)을 누르세요. 다르게 생긴 것은 Ctrl+클릭으로 빼세요", "", true);
  } catch (e) { showError(e); }
};
$("lab-export-normal").onclick = async () => {
  const file = $("lab-export-file").value.trim().replace(/_정답\.csv$/, "") + "_정상목록.csv";
  try { const r = await L("export_normals", { file, confirmed_only: $("lab-confirmed-only").checked }); showMessage(`정상 ${r.rows}개 목록을 내보냈음: ${file}`, "정상만으로 학습하는 이상 탐지(오토인코더) 과제에 씁니다 (studio 과제는 준비 중)", "", true); }
  catch (e) { showError(e); }
};
$("lab-cluster-go").onclick = async () => {
  try {
    const r = await L("cluster", { k: Number($("lab-cluster-k").value) || 6 });
    $("lab-f-cluster").innerHTML = `<option value="">전부</option>` + r.groups.map((g) => `<option value="${g.id}">묶음 ${g.id + 1} (${g.size})</option>`).join("");
    $("lab-cluster-groups").innerHTML = r.groups.map((g) => `<div class="lab-group" data-id="${g.id}">` +
      `<div class="lab-name">묶음 ${g.id + 1} · ${g.size}개</div><div class="lab-thumb">${thumbOf({ thumb: g.thumb }, 150, 40, "#111")}</div>` +
      `<div class="lab-gl">${Object.entries(g.labels).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")}</div>` +
      `<div class="row"><button data-a="show">보기</button><button data-a="pick">전부 고르기</button></div></div>`).join("");
  } catch (e) { showError(e); }
};
$("lab-cluster-groups").onclick = async (e) => {
  const b = e.target.closest("button[data-a]"), g = e.target.closest(".lab-group");
  if (!b || !g) return;
  $("lab-f-cluster").value = g.dataset.id;
  S.page = 0;
  if (b.dataset.a === "pick") {                          // 이 묶음 전부 고르기 (여러 쪽이면 한 쪽에 다 보이도록 크게)
    const r = await L("items", Object.assign(filterBody(), { size: 2000 }));
    await loadItems();
    S.sel = new Set(r.items.map((x) => x.name));
    renderGrid();
    showMessage(`묶음 ${Number(g.dataset.id) + 1}의 ${S.sel.size}개를 골랐음`, "숫자키로 한꺼번에 정답을 붙이세요", "", true);
  } else loadItems();
};
$("lab-suggest").onclick = async () => {
  try {
    const st = await L("suggest", {});
    showMessage(`모델이 ${st.applied}개에 정답을 제안했음 (학습 ${st.trained_on}개` + (st.acc != null ? `, 예상 정확도 ${Math.round(st.acc * 100)}%` : ", 정답이 10개 미만이라 예상 정확도는 모름") + `)`,
      "정렬을 '헷갈리는 것부터'로 두고 확인하세요 (Enter 확인, 숫자키로 고치기)", "", true);
    $("lab-sort").value = "uncertainty";
    await after(st, false);
  } catch (e) { showError(e); }
};
$("lab-deep").onclick = async () => {                    // 딥러닝 제안: 대표 모델을 학습해 정답 없는 샘플에
  const b = $("lab-deep");
  b.disabled = true;
  try {
    showMessage("딥러닝 모델을 학습하는 중… (수십 초 걸릴 수 있음)", "", "", true);
    const st = await L("deep_suggest", { onProgress: (t) => showMessage(t, "", "", true) });
    showMessage(`${st.model}이(가) ${st.applied}개에 정답을 제안했음 (학습 ${st.trained_on}개` +
      (st.acc != null ? `, 떼어 둔 정답으로 잰 정확도 ${Math.round(st.acc * 100)}%` : "") + `)`,
      "정렬을 '헷갈리는 것부터'로 두고 확인하세요 (Enter 확인, 숫자키로 고치기)", "", true);
    $("lab-sort").value = "uncertainty";
    await after(st, false);
  } catch (e) { showError(e); } finally { b.disabled = false; }
};
$("lab-tool-rule").onclick = () => { togglePanel("lab-rule"); if (!$("lab-conds").children.length) addCond(); };
$("lab-tool-import").onclick = () => togglePanel("lab-import");
$("lab-tool-export").onclick = () => togglePanel("lab-export");
function addCond() {
  const div = document.createElement("div");
  div.className = "row lab-cond";
  div.innerHTML = `<select class="c-stat">${S.state.stat_names.map((k) => `<option value="${esc(k)}">${esc(statLabel(k))}</option>`).join("")}</select>` +
    `<select class="c-op"><option value=">">&gt;</option><option value=">=">≥</option><option value="<">&lt;</option><option value="<=">≤</option><option value="==">=</option></select>` +
    `<input class="c-val" type="number" step="any" placeholder="값"><button class="c-del">빼기</button>`;
  div.querySelector(".c-del").onclick = () => div.remove();
  $("lab-conds").appendChild(div);
}
$("lab-cond-add").onclick = addCond;
function conds() {
  return [...document.querySelectorAll(".lab-cond")].map((d) => ({ stat: d.querySelector(".c-stat").value, op: d.querySelector(".c-op").value,
    value: d.querySelector(".c-val").value === "" ? null : Number(d.querySelector(".c-val").value) }));
}
$("lab-rule-preview").onclick = async () => {
  try {
    const r = await L("rule_preview", { conds: conds(), overwrite: $("lab-rule-overwrite").checked,
      label: isNum() ? ($("lab-rule-num").value === "" ? null : Number($("lab-rule-num").value)) : $("lab-rule-label").value });
    $("lab-rule-result").textContent = `${r.count}개가 해당` + (r.names.length ? ` (예: ${r.names.slice(0, 5).join(", ")}${r.count > 5 ? " …" : ""})` : "");
  } catch (e) { showError(e); }
};
$("lab-rule-apply").onclick = async () => {
  try {
    const lab = isNum() ? Number($("lab-rule-num").value) : $("lab-rule-label").value;
    if (isNum() && $("lab-rule-num").value === "") return showMessage("붙일 숫자를 넣으세요");
    const st = await L("rule_apply", { conds: conds(), label: lab, overwrite: $("lab-rule-overwrite").checked });
    $("lab-rule-result").textContent = `${st.changed}개에 '${lab}'을(를) 붙였음 (확인 안 함으로)`;
    await after(st, false);
  } catch (e) { showError(e); }
};
$("lab-import-go").onclick = async () => {
  try {
    const st = await L("import", { label_file: pathOf("lab-import-file") });
    showMessage(`${st.applied}개를 가져왔음` + (st.unknown ? ` · 표에만 있고 폴더에 없는 이름 ${st.unknown}개는 건너뜀` : "") +
      (st.kept_manual ? ` · 사람이 붙인 정답 ${st.kept_manual}개는 그대로 둠` : ""), "가져온 정답은 '확인 안 함'으로 걸러 보며 확인하세요", "", true);
    await after(st, false);
  } catch (e) { showError(e); }
};
async function importBoxes(inputId) {
  try {
    const st = await L("import_boxes", { path: pathOf(inputId) });
    showMessage(`그림 ${st.applied}장에 도형 ${st.shapes}개를 가져왔음` + (st.new_classes.length ? ` · 새 클래스 ${st.new_classes.join(", ")}` : "") +
      (st.unknown ? ` · 폴더에 없는 그림 ${st.unknown}장은 건너뜀` : "") + (st.kept_manual ? ` · 사람이 그린 그림 ${st.kept_manual}장은 그대로 둠` : ""),
      "가져온 도형은 '확인 안 함'으로 걸러 보며 확인하세요", "", true);
    await after(st, false);
  } catch (e) { showError(e); }
}
$("lab-boxes-yolo-go").onclick = () => importBoxes("lab-boxes-yolo");
$("lab-boxes-coco-go").onclick = () => importBoxes("lab-boxes-coco");
$("lab-yolo-go").onclick = async () => {
  try { const r = await L("export_yolo", { folder: $("lab-yolo-dir").value.trim(), confirmed_only: $("lab-confirmed-only").checked }); showMessage(`YOLO로 도형 ${r.boxes}개를 내보냈음 (점은 COCO로): ${$("lab-yolo-dir").value.trim()}`, "", "", true); }
  catch (e) { showError(e); }
};
$("lab-coco-go").onclick = async () => {
  try { const r = await L("export_coco", { file: $("lab-coco-file").value.trim(), confirmed_only: $("lab-confirmed-only").checked }); showMessage(`COCO로 내보냈음: ${r.file}`, "", "", true); }
  catch (e) { showError(e); }
};
$("lab-export-go").onclick = async () => {
  try {
    const r = await L("export", { file: $("lab-export-file").value.trim(), confirmed_only: $("lab-confirmed-only").checked });
    showMessage(`정답 ${r.rows}개를 내보냈음: ${$("lab-export-file").value.trim()}`, "", "", true);
  } catch (e) { showError(e); }
};
$("lab-use").onclick = () => {                           // 웹과 같게: 앱을 새 탭으로 열어 새 프로젝트로 불러옴 (작업 이름·과제는 앱이 정함)
  if (!S.state) return;
  window.open("/?label=" + encodeURIComponent(S.state.file) + ($("lab-confirmed-only").checked ? "&confirmed=1" : ""), "_blank");
  showMessage("BlockLearning을 새 탭에서 열어 이 정답으로 학습 데이터를 불러옵니다", "데이터 준비는 이 탭에서 계속할 수 있습니다", "", true);
};

// ------------------------------------------------------------ 사진 작업: 카메라로 클래스마다 찍기 (● 찍기) · 사진첩에서 더하기 (+ 사진 더하기)
// 찍은 사진은 긴 변 1024px JPEG로 줄여(photo.js) 작업에 넣음 (사람·확인됨). 사진은 이 브라우저(설치형은 이 PC) 밖으로 보내지 않음
const CAM_ERR = { NotAllowedError: ["카메라 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 카메라를 허용하세요"],
  SecurityError: ["카메라 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 카메라를 허용하세요"],
  NotFoundError: ["카메라를 찾지 못했습니다", "[+ 사진 더하기]로 사진첩에서 고르세요"],
  NotReadableError: ["다른 앱이 카메라를 쓰고 있습니다", "그 앱을 닫고 다시 누르세요"],
  OverconstrainedError: ["카메라를 찾지 못했습니다", "[+ 사진 더하기]로 사진첩에서 고르세요"] };
const CAM = { box: null, stream: null, facing: "environment", queue: Promise.resolve(), n: 0 };
const photoClass = () => $("lab-photo-class").value || null;
async function addPhotos(blobs, cls, onStep) {            // 사진들 → 작업 (한 번에 3MB 안팎씩) → 마지막 상태
  let batch = [], size = 0, st = null;
  const flush = async () => {
    if (!batch.length) return;
    st = await L("add_images", { images: batch });
    batch = []; size = 0;
  };
  for (let i = 0; i < blobs.length; i++) {
    const b64 = await DLPhoto.b64(blobs[i]);
    batch.push({ name: (cls ? cls + "/" : "") + "photo.jpg", number: true, label: cls, by: "manual", b64 });
    size += b64.length;
    if (size > 3e6) await flush();
    if (onStep) onStep(i + 1, blobs.length);
  }
  await flush();
  return st;
}
async function afterPhotos(st) {                          // 넣은 뒤: 상태·격자, 마지막 사진을 크게
  setState(st);
  const n = st.added[st.added.length - 1];
  S.cur = n; S.sel = new Set([n]); S.anchor = n;
  await loadItems(n);
  loadDetail(n);
}
function camChips() {                                     // 카메라 아래 클래스 칩 (지금 고른 것 = 검정 바탕, 개수)
  const cls = photoClass();
  CAM.box.querySelector(".cam-chips").innerHTML = S.state.classes.map((k) =>
    `<button class="lab-chip${k.name === cls ? " on" : ""}" data-c="${esc(k.name)}" style="--c:${colorOf(k.name)}">${esc(k.name)} <span class="n">${k.count}</span></button>`).join("");
}
function stopStream() {
  if (CAM.stream) CAM.stream.getTracks().forEach((t) => t.stop());
  CAM.stream = null;
}
async function startStream() {
  stopStream();
  CAM.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: CAM.facing }, width: { ideal: 1280 } }, audio: false });
  const v = CAM.box.querySelector("video");
  v.srcObject = CAM.stream;
  try { await v.play(); } catch (e) { /* 자동 재생: muted라 보통 됨 */ }
}
function closeCamera() {
  stopStream();
  if (CAM.box) { CAM.box.remove(); CAM.box = null; }
  document.body.classList.remove("cam-open");
  CAM.queue.then(async () => {                           // 찍은 것이 있으면: 격자를 새로, 마지막 사진을 크게
    if (!CAM.n) return;
    CAM.n = 0;
    const n = S.cur;
    S.sel = new Set(n ? [n] : []); S.anchor = n;
    await loadItems(n || undefined);
    if (n) loadDetail(n);
  });
}
async function shootOnce() {                              // 카메라를 열 수 없는 브라우저: 기본 카메라 앱으로 한 장
  const files = await DLPhoto.pickPhotos({ camera: true });
  if (!files.length) return;
  try { await afterPhotos(await addPhotos([await DLPhoto.shrink(files[0])], photoClass())); } catch (e) { showError(e); }
}
async function openCamera() {
  if (!window.DLPhoto) return;
  if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) return shootOnce();
  const box = document.createElement("div");
  box.className = "cam";
  box.innerHTML = `<video playsinline muted autoplay></video><i class="cam-flash"></i>` +
    `<div class="cam-top"><button class="x" data-cam="close" aria-label="닫기">✕</button><button data-cam="flip" aria-label="앞뒤 카메라">⟲</button></div>` +
    `<div class="cam-bottom"><div class="cam-chips"></div><button class="cam-shot" data-cam="shot" aria-label="찍기"></button></div>`;
  CAM.box = box;
  document.body.append(box);
  document.body.classList.add("cam-open");
  camChips();
  box.onclick = async (e) => {
    const chip = e.target.closest("[data-c]"), b = e.target.closest("[data-cam]");
    if (chip) { $("lab-photo-class").value = chip.dataset.c; return camChips(); }
    if (!b) return;
    if (b.dataset.cam === "close") return closeCamera();
    if (b.dataset.cam === "flip") {
      CAM.facing = CAM.facing === "environment" ? "user" : "environment";
      try { await startStream(); } catch (err) { closeCamera(); const m = CAM_ERR[err && err.name]; return m ? showMessage(m[0], m[1]) : showError(err); }
      return;
    }
    const v = box.querySelector("video");                 // 찍기: 지금 화면 한 장 → 줄여서 넣음 (넣는 동안에도 계속 찍을 수 있게 차례로)
    if (!v.videoWidth) return;
    const flash = box.querySelector(".cam-flash"), cls = photoClass();    // 클래스는 누른 순간의 것
    flash.classList.remove("on"); void flash.offsetWidth; flash.classList.add("on");
    let blob;
    try { blob = await DLPhoto.shrink(v); } catch (err) { return showError(err); }
    CAM.queue = CAM.queue.then(async () => {
      try {
        const st = await addPhotos([blob], cls);
        CAM.n++;
        setState(st);
        S.cur = st.added[0];
      } catch (err) { showError(err); }
    });
  };
  try { await startStream(); }
  catch (e) { closeCamera(); const m = CAM_ERR[e && e.name]; return m ? showMessage(m[0], m[1]) : showError(e); }
}
$("lab-cam").onclick = openCamera;
$("lab-add-photo").onclick = async () => {               // 사진첩에서 여러 장 → 넣을 클래스로
  if (!window.DLPhoto) return;
  const files = await DLPhoto.pickPhotos(), b = $("lab-add-photo"), label = b.textContent;
  if (!files.length) return;
  b.disabled = true;
  try {
    const blobs = [];
    for (let i = 0; i < files.length; i++) {
      b.textContent = `읽는 중 ${i + 1}/${files.length}`;
      blobs.push(await DLPhoto.shrink(files[i]));
    }
    await afterPhotos(await addPhotos(blobs, photoClass(), (i, n) => { b.textContent = `넣는 중 ${i}/${n}`; }));
  } catch (e) { showError(e); }
  finally { b.disabled = false; b.textContent = label; }
};

// 시작 화면 ↔ 지금 작업 (열린 작업은 새 작업을 만들거나 다른 파일을 열 때까지 그대로)
function showStart() {
  const tw = window.DLTable && window.DLTable.last();      // 마지막에 본 것이 표 다듬기면 그리로 돌아감
  if (window.DLTable) window.DLTable.hide();
  $("lab-work").hidden = true;
  $("lab-start").hidden = false;
  $("lab-switch").hidden = true;
  $("lab-back-box").hidden = !S.state && !tw;
  if (tw) $("lab-back-name").textContent = window.DLTable.name();
  else if (S.state) $("lab-back-name").textContent = S.state.file || "";
}
$("lab-switch").onclick = showStart;
const topBar = document.querySelector("header.lab-top");     // 폰: [새 작업 · 다른 작업 열기]·[BlockLearning 열기]는 [더 보기] 안 (그 자리에서 펼침)
function labMenu(open) { topBar.classList.toggle("menu-open", open); $("lab-menu-btn").setAttribute("aria-expanded", String(open)); }
$("lab-menu-btn").onclick = () => labMenu(!topBar.classList.contains("menu-open"));
topBar.querySelectorAll(".lab-menu-item").forEach((el) => el.addEventListener("click", () => labMenu(false)));
window.DLLabel = { start, showStart, setState, after, loadItems, showMessage, showError, scan, state: () => S.state };
$("lab-back").onclick = () => { if (window.DLTable && window.DLTable.last()) window.DLTable.show(); else if (S.state) start(S.state); };

// 새로 고쳐도 서버에 남은 작업을 이어서 (studio에서 ?folder= 로 넘어왔으면 시작 화면에 머묾)
(async () => {
  if (WEB) return;                                       // 웹: 작업 목록에서 고름 (labels.js)
  let st = null;
  try { st = await L("state", {}); } catch (e) { return; /* 작업 없음: 처음 화면 */ }
  if (new URLSearchParams(location.search).get("folder")) { S.state = st; showStart(); return; }
  start(st);
})();
})();
