// BlockLearning 데이터 준비의 표 다듬기: 원본 CSV·엑셀은 그대로 두고 단계(레시피)를 쌓아 새 CSV를 만든다.
// 계산은 tablework.py (설치형: 서버 /api/table/*, 웹: 같은 요청을 Pyodide가). 저장: 설치형은 결과 CSV + .dltable, 웹은 이 브라우저 보관함.
(function () {
"use strict";

// ------------------------------------------------------------ 순수 함수 (node 시험)
const KINDS = [["drop_cols", "열 빼기"], ["rename", "이름 바꾸기"], ["fill", "빈 칸 처리"], ["replace", "값 바꾸기"], ["filter", "행 거르기"], ["sort", "정렬"]];
const KIND = Object.fromEntries(KINDS);
const HOW = { prev: "앞 값", next: "뒤 값", interp: "보간", value: "정한 값", drop_rows: "행 빼기" };
const CMP = { "=": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥", empty: "빈 칸", not_empty: "빈 칸 아님" };
const PAGE = 50;
const STATE_COLORS = ["#4d7c0f", "#1f5fd1", "#14b8a6", "#f97316", "#e11d48", "#a855f7", "#22c55e", "#eab308", "#0ea5e9", "#78716c"];   // app.js SEG_COLORS (②·④의 구간 분할 색과 같음)
const LINE_COLORS = ["#1f5fd1", "#0ea5e9", "#f97316", "#10b981", "#e11d48", "#a855f7", "#64748b", "#ca8a04"];             // label.js CH_COLORS
const NONE_COLOR = "#e3e6eb";                              // 빈 상태 (app.js SEG_NONE: 구간 분할의 정답 없는 시점과 같은 색)
const num = (x) => Number(x || 0).toLocaleString("en-US");
const blank = (v) => (v === "" || v === null || v === undefined ? "(빈 칸)" : String(v));
const colsOf = (s) => (Array.isArray(s.cols) ? s.cols : typeof s.col === "string" ? [s.col] : []);
const pairsOf = (s) => (Array.isArray(s.pairs) ? s.pairs : (Array.isArray(s.from) ? s.from : [s.from]).filter((v) => v !== undefined).map((v) => [String(v), String(s.to ?? "")]));

function stepSummary(s) {                                // 단계 목록의 한 줄 요약 (mono)
  const c = colsOf(s);
  if (s.op === "drop_cols") return c.length > 1 ? `${c[0]} 외 ${c.length - 1}` : c[0] || "";
  if (s.op === "rename") return `${s.col} → ${s.to}`;
  if (s.op === "fill") return [c.join("·"), (HOW[s.how] || "") + (s.how === "value" ? ` ${s.value}` : ""), s.per_sample !== false ? "샘플 안" : ""].filter(Boolean).join(" · ");
  if (s.op === "replace") return `${c.join("·")} · ` + pairsOf(s).map(([a, b]) => `${blank(a)}→${blank(b)}`).join(", ");
  if (s.op === "filter") {
    const v = s.cmp === "empty" || s.cmp === "not_empty" ? CMP[s.cmp] : `${CMP[s.cmp] || s.cmp} ${s.value ?? ""}`;
    return `${s.col} ${v} ${s.keep === false ? "빼기" : "남기기"}`;
  }
  if (s.op === "sort") return (s.by || []).map((b) => `${b.col} ${b.desc ? "↓" : "↑"}`).join(" · ");
  return "";
}
function stepDelta(rep, prev) {                          // 단계가 바꾼 양 (목록 오른쪽): −1열 · −1,200행 · 빈 −1,440 · 바뀜 6
  if (!rep || rep.error) return rep && rep.error ? "!" : "";
  const out = [];
  if (prev && prev.n_cols > rep.n_cols) out.push(`−${num(prev.n_cols - rep.n_cols)}열`);
  if (rep.dropped) out.push(`−${num(rep.dropped)}행`);
  if (rep.op === "fill" && rep.changed) out.push(`빈 −${num(rep.changed)}`);
  if (rep.op === "replace" && rep.changed) out.push(`바뀜 ${num(rep.changed)}`);
  return out.join(" ");
}
function followName(name, steps) {                       // 열 이름이 단계들을 거친 뒤 (tablework._follow와 같음, 빼면 null)
  for (const s of steps) {
    if (name === null || name === undefined) return null;
    if (s.op === "rename" && s.col === name) name = String(s.to || "").trim() || name;
    else if (s.op === "drop_cols" && colsOf(s).includes(name)) return null;
  }
  return name ?? null;
}
function originName(name, steps) {                       // 단계 뒤의 열 이름 → 원본 표의 이름 (이름 바꾸기를 거꾸로)
  for (let i = steps.length - 1; i >= 0; i--) if (steps[i].op === "rename" && steps[i].to === name) name = steps[i].col;
  return name;
}
function followRename(steps, from, to) {                 // 이름 바꾸기를 고침: 뒤 단계에서 from을 쓰던 곳을 to로 (그 이름이 다시 생기면 멈춤)
  if (!from || !to || from === to) return steps;
  const sw = (c) => (c === from ? to : c);
  const out = [];
  let live = true;
  for (const s0 of steps) {
    if (!live) { out.push(s0); continue; }
    if (s0.op === "rename" && s0.to === from && s0.col !== from) { live = false; out.push(s0); continue; }
    const s = Object.assign({}, s0);
    if (Array.isArray(s.cols)) s.cols = s.cols.map(sw);
    if (typeof s.col === "string") s.col = sw(s.col);
    if (Array.isArray(s.by)) s.by = s.by.map((b) => Object.assign({}, b, { col: sw(b.col) }));
    out.push(s);
    if (s0.op === "rename" && s0.col === from) live = false;
  }
  return out;
}
function defaultStep(op, col, cols, group) {             // 새 단계의 처음 값. cols = 그 자리의 열 [{name, kind, empty}], col = 고른 열
  const names = cols.map((c) => c.name);
  const pick = col && names.includes(col) ? col : null;
  const most = cols.filter((c) => c.empty > 0).sort((a, b) => b.empty - a.empty)[0];
  const first = names.find((n) => n !== group) || names[0] || "";
  if (op === "drop_cols") return { op, cols: [pick && pick !== group ? pick : first] };
  if (op === "rename") return { op, col: pick || first, to: pick || first };
  if (op === "fill") return { op, cols: [pick || (most ? most.name : first)], how: "prev", per_sample: !!group };
  if (op === "replace") return { op, cols: [pick || first], pairs: [["", ""]] };
  if (op === "filter") return { op, col: pick || (most ? most.name : first), cmp: "not_empty", keep: true };
  return { op: "sort", by: [{ col: pick || group || first, desc: false }] };
}
function moveStep(steps, i, d) {                         // i번 단계(1부터)를 d칸 → 새 목록과 새 번호 (못 가면 null)
  const j = i + d;
  if (i < 1 || j < 1 || i > steps.length || j > steps.length) return null;
  const out = steps.slice();
  const [s] = out.splice(i - 1, 1);
  out.splice(j - 1, 0, s);
  return { steps: out, at: j };
}
function stateOrder(values) {                            // 상태 값 → 색 순서 = segment.load_segment_csv의 클래스 순서 (숫자 먼저 크기 순, 다음 글자 순, 빈 칸 빼고)
  const vs = Array.from(new Set(values.filter((v) => v !== "" && v !== null && v !== undefined).map(String)));
  const n = (v) => (v.trim() !== "" && isFinite(Number(v)) ? Number(v) : null);
  return vs.sort((a, b) => {
    const x = n(a), y = n(b);
    if ((x === null) !== (y === null)) return x === null ? 1 : -1;
    if (x !== null && x !== y) return x - y;
    return a < b ? -1 : a > b ? 1 : 0;
  });
}
function sizeText(r0, c0, r, c) { return `${num(r0)}×${num(c0)} → ${num(r)}×${num(c)}`; }

const API = { KINDS, stepSummary, stepDelta, followName, originName, followRename, defaultStep, moveStep, stateOrder, sizeText, pairsOf };
if (typeof module !== "undefined") module.exports = API;
if (typeof document === "undefined") return;             // node: 화면 없음

// ------------------------------------------------------------ 공통
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const WEB = !!window.DLS_WEB;
const W = () => window.DLS_WEB;
const LB = () => window.DLLabel;
const PHONE = () => innerWidth <= 640;
async function TA(op, body) {
  const path = "/api/table/" + op;
  if (WEB) return W().api(path, body || {});
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({ error: { message: `응답을 읽을 수 없음 (${r.status})` } }));
  if (!r.ok) throw j.error || { message: `오류 ${r.status}` };
  return j;
}
const err = (e) => LB().showError(e);
const clone = (o) => JSON.parse(JSON.stringify(o));
const hhmm = () => new Date().toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit", hour12: false });

// 상태: v = 서버의 마지막 view, recipe = 화면이 고치는 레시피, k = 고른 단계 (0 = 원본)
const T = { v: null, recipe: null, k: 0, start: 0, key: null, mode: "sample", hist: [], fut: [], tag: "", tagAt: 0,
  dirty: false, savedAt: "", rec: null, srcName: "", srcBytes: null, needData: false, shown: false, last: false, open: false,
  sel: null, series: null, stateVals: null, showCols: null, hl: null, fold: false, seq: 0, timer: null, profiles: {}, base: null };

// ------------------------------------------------------------ 열기
function show() {
  if (!T.open) return;
  document.body.classList.add("tw");
  $("lab-start").hidden = true;
  $("lab-work").hidden = true;
  $("tw-work").hidden = false;
  $("lab-switch").hidden = false;
  T.shown = T.last = true;
  render();
}
function hide() {
  if (!T.shown) return;
  T.shown = false;
  document.body.classList.remove("tw");
  $("tw-work").hidden = true;
  const size = $("tw-size");
  if (size) size.remove();
  if (WEB) {                                             // 머리의 이름·저장 상태: 정답 붙이기 작업 것으로
    const cur = window.DLLabels && window.DLLabels.current();
    if ($("lab-job-name")) $("lab-job-name").textContent = cur ? cur.name : "";
    if ($("lab-save")) { $("lab-save").textContent = ""; $("lab-save").classList.remove("bad"); }
  } else if ($("tw-job")) $("tw-job").hidden = true;
  $("lab-undo").disabled = $("lab-redo").disabled = true;
}
function opened(v, opts = {}) {                          // 새로 연 작업
  T.v = v;
  T.recipe = clone(v.recipe);
  T.k = opts.k !== undefined ? Math.min(opts.k, v.done) : v.done;
  T.start = 0; T.key = null; T.mode = "sample"; T.hist = []; T.fut = []; T.dirty = false; T.sel = null; T.fold = false;
  T.series = null; T.stateVals = null; T.showCols = null; T.hl = null; T.profiles = {};
  T.savedAt = v.saved ? "저장됨" : "";
  T.savedKey = v.saved ? recipeKey(v.recipe) : null;
  T.open = true;
  if (!WEB) $("tw-out").value = v.out || "";
  if (T.k !== v.k) return refresh(true).then(show);
  show();
  afterView();
}
async function openPath(path, opts = {}) {
  try {
    const v = await TA("open", { path, name: opts.name || null, recipe: opts.recipe || null, sheet: opts.sheet || null, n: PAGE });
    hide();
    opened(v, opts);
  } catch (e) { err(e); }
}
async function openFile(file) {                          // 설치형: 레시피 파일 (.dltable)
  try {
    const v = await TA("load", { file, n: PAGE });
    opened(v);
  } catch (e) {
    err(e);
    if (/원본 표를 찾을 수 없음/.test(e.message || "")) {   // 원본을 다시 고르기: 시작 화면의 경로 칸으로
      const b = document.createElement("button");
      b.textContent = "원본 다시 고르기";
      b.onclick = () => { $("message").hidden = true; LB().showStart(); $("tw-path").focus(); };
      $("msg-hint").append(" ", b);
    }
  }
}
async function pickWeb(files) {                          // 웹: 고른·끌어 놓은 표 파일 하나
  const f = files && files[0];
  if (!f) return;
  if (!/\.(csv|tsv|txt|xlsx|xlsm|xls)$/i.test(f.name)) return LB().showMessage(`표 파일이 아님: ${f.name}`, "CSV나 엑셀(.xlsx) 파일을 고르세요");
  if (await unsaved()) return;
  const bytes = new Uint8Array(await f.arrayBuffer());
  await W().ready;
  const path = W().tableFile(f.name, bytes);
  T.rec = null; T.srcName = f.name; T.srcBytes = bytes; T.needData = true;
  await openPath(path, { name: f.name });
}
async function unsaved() {                               // 저장 안 한 바뀜이 있는 다른 표 다듬기 작업을 덮을 때
  return T.open && T.dirty && !confirm(`'${T.v.name}'의 저장 안 한 단계가 사라집니다. 계속할까요?`);
}
async function openRecord(item, rec) {                   // 웹: '내 작업'의 표 다듬기 카드
  if (await unsaved()) return;
  try {
    if (!rec || !rec.work || !rec.data) throw { message: "저장된 내용이 없는 작업", hint: "지우고 새로 만드세요" };
    const recipe = JSON.parse(rec.work);
    const name = (item.meta && item.meta.file) || "table.csv";
    await W().ready;
    const path = W().tableFile(name, rec.data);
    T.rec = { id: item.id, name: item.name }; T.srcName = name; T.srcBytes = rec.data; T.needData = false;
    await openPath(path, { name, recipe, sheet: recipe.sheet });
    if ($("lab-job-name")) $("lab-job-name").textContent = item.name;
  } catch (e) { err(e); }
}

// ------------------------------------------------------------ 계산 (레시피를 바꾸면 300ms 뒤, 구조가 바뀌면 바로)
function remember(tag) {                                 // 되돌리기 자리 (같은 칸에 이어 쓰는 동안은 하나로)
  const now = Date.now();
  if (!(tag && tag === T.tag && now - T.tagAt < 1200)) {
    T.hist.push({ recipe: JSON.stringify(T.recipe), k: T.k });
    if (T.hist.length > 200) T.hist.shift();
    T.fut = [];
  }
  T.tag = tag || ""; T.tagAt = now;
  T.dirty = true;
}
function compute(now) {
  clearTimeout(T.timer);
  status();
  if (now) refresh(true);
  else T.timer = setTimeout(() => refresh(true), 300);
}
async function refresh(set) {                            // set: 레시피를 보내 다시 계산, 아니면 고른 단계·쪽만
  const seq = ++T.seq;
  const slow = setTimeout(() => { $("tw-busy").hidden = false; document.querySelector(".tw-right").classList.add("busy"); }, 300);
  try {
    const body = { k: T.k, start: T.start, n: PAGE, key: T.mode === "sample" ? T.key : null };
    const v = set ? await TA("set", Object.assign({ recipe: T.recipe }, body)) : await TA("view", body);
    if (seq !== T.seq) return;
    T.v = v;
    afterView();
  } catch (e) { if (seq === T.seq) err(e); }
  finally {
    clearTimeout(slow);
    if (seq === T.seq) { $("tw-busy").hidden = true; document.querySelector(".tw-right").classList.remove("busy"); }
  }
}
async function afterView() {                             // 샘플이 바뀌었으면 그 샘플 쪽, 그래프
  const v = T.v;
  if (v.group && v.samples.length && !v.samples.includes(T.key)) {
    T.key = v.samples[0];
    T.start = 0;
    if (T.mode === "sample") {
      try { v.page = await TA("page", { k: v.k, start: 0, n: PAGE, key: T.key }); } catch (e) { return err(e); }
    }
  }
  if (!v.group || !v.samples.length) T.key = null;
  render();
  loadSeries();
}
async function loadPage() {
  const v = T.v;
  try {
    v.page = await TA("page", { k: v.k, start: T.start, n: PAGE, key: T.mode === "sample" && v.group ? T.key : null });
    renderTable();
  } catch (e) { err(e); }
}
async function loadSeries() {
  const v = T.v;
  if (!v.group || !T.key || !v.samples.includes(T.key)) { T.series = null; renderGraph(); return; }
  const seq = T.seq;
  try {
    const sr = await TA("series", { k: v.k, key: T.key });
    let vals = null;
    if (v.state) {                                       // 상태 색 순서: 그 단계 표 전체의 값으로 (샘플마다 색이 바뀌지 않게)
      const pk = JSON.stringify([T.recipe.steps.slice(0, v.k), T.recipe.group, v.state]);
      if (!T.profiles[pk]) T.profiles[pk] = await TA("profile", { k: v.k, cols: [v.state] });
      const c = T.profiles[pk].columns[0];
      vals = stateOrder(c && c.values ? c.values.map((p) => p[0]) : sr.state || []);
    }
    if (seq !== T.seq) return;
    sr.steps = viewSteps(v);
    T.series = sr; T.stateVals = vals;
    renderGraph();
  } catch (e) { err(e); }
}

// ------------------------------------------------------------ 화면
const recipeKey = (r) => JSON.stringify([r.sheet || null, r.group || null, r.state || null, r.steps]);
function status() {
  if (T.dirty && T.savedKey && recipeKey(T.recipe) === T.savedKey) T.dirty = false;   // 되돌려 저장한 상태로
  const el = $("lab-save");
  if (el) {
    el.textContent = T.dirty ? "저장 안 함" : T.savedAt;
    el.classList.toggle("bad", T.dirty);
  }
  $("tw-save").disabled = !T.dirty && !!T.savedAt;
  $("lab-undo").disabled = !T.hist.length;
  $("lab-redo").disabled = !T.fut.length;
}
function header() {
  if (!WEB && !$("tw-job")) {                            // 설치형: 머리에 작업 이름·저장 상태 칸
    $("lab-progress").insertAdjacentHTML("beforebegin", `<div class="lab-job" id="tw-job"><span id="lab-job-name" class="lab-job-name"></span><span id="lab-save" class="proj-status"></span></div>`);
  }
  if ($("tw-job")) $("tw-job").hidden = false;
  if (!WEB) $("lab-job-name").textContent = (T.v.file || T.v.name || "").split(/[\\/]/).pop();
  else if ($("lab-job-name")) $("lab-job-name").textContent = T.rec ? T.rec.name : `${stem(T.v.name)} · 다듬기`;
  const v = T.v, last = lastSize();
  $("lab-progress").innerHTML = `<span id="tw-size"><b>${num(v.orig.rows)}</b>×${num(v.orig.cols)} → <b>${num(last.n_rows)}</b>×${num(last.n_cols)}</span>`;
}
const stem = (name) => String(name || "").replace(/\.(csv|tsv|txt|xlsx|xlsm|xls)$/i, "");
function lastSize() { return T.v.k === T.k ? T.v : { n_rows: T.v.n_rows, n_cols: T.v.n_cols }; }
function render() {
  if (!T.shown || !T.v) return;
  const v = T.v;
  header();
  $("tw-title").textContent = v.name;
  $("tw-sheet").hidden = !(v.sheets && v.sheets.length > 1);
  if (!$("tw-sheet").hidden) $("tw-sheet").innerHTML = v.sheets.map((n) => `<option${n === v.sheet ? " selected" : ""}>${esc(n)}</option>`).join("");
  $("tw-group").innerHTML = `<option value="">(없음)</option>` + v.orig.names.map((n) => `<option${n === T.recipe.group ? " selected" : ""}>${esc(n)}</option>`).join("");
  $("tw-out").hidden = WEB;
  $("tw-download").hidden = !WEB;
  status();
  if (typingInEditor()) refreshRows(); else renderSteps();
  renderEditor(true);
  renderGraph();
  renderTable();
}
function prevSize(i) {                                   // i번 단계 앞의 크기
  if (i <= 1) return { n_rows: T.v.orig.rows, n_cols: T.v.orig.cols };
  const r = T.v.steps[i - 2];
  return r && !r.error ? r : null;
}
function renderSteps() {
  const keep = PHONE() ? document.querySelector("#tw-steps .tw-edit-li > .tw-edit") : null;   // 폰: 고치기 칸(쓰는 중인 칸)을 그대로 옮겨 붙임
  const v = T.v, steps = T.recipe.steps, errAt = v.error && v.error.step !== null ? v.error.step + 1 : -1;
  let h = `<li class="tw-step src${T.k === 0 ? " on" : ""}${T.k < 0 ? " after" : ""}" data-i="0"><span class="n">0</span>` +
    `<span class="b"><span class="k">원본</span><span class="s">${esc(v.name)}</span></span><span class="d">${num(v.orig.rows)}×${num(v.orig.cols)}</span><span></span></li>`;
  steps.forEach((s, j) => {
    const i = j + 1, rep = v.steps[j];
    const cls = ["tw-step", i === T.k ? "on" : "", i > T.k ? "after" : "", i === errAt ? "err" : ""].filter(Boolean).join(" ");
    h += `<li class="${cls}" data-i="${i}"${PHONE() ? "" : ' draggable="true"'}><span class="n">${i}</span>` +
      `<span class="b"><span class="k">${KIND[s.op] || s.op}</span><span class="s">${esc(stepSummary(s))}</span></span>` +
      `<span class="d">${esc(stepDelta(rep, prevSize(i)))}</span><button class="x" data-x="${i}" aria-label="단계 지우기">×</button></li>`;
    if (PHONE() && i === T.k && !T.fold) h += `<li class="tw-edit-li"></li>`;
  });
  $("tw-steps").innerHTML = h;
  const li = keep && T.editK === T.k ? document.querySelector("#tw-steps .tw-edit-li") : null;
  if (li) li.appendChild(keep);
}
function typingInEditor() {                              // 고치기 칸에 글을 쓰는 중 (그 칸을 다시 그리면 커서가 빠짐)
  const a = document.activeElement;
  return !!(a && a.tagName === "INPUT" && a.type !== "checkbox" && a.closest(".tw-edit"));
}
function refreshRows() {                                 // 단계 줄의 글·클래스만 고침 (목록을 다시 그리지 않음: 폰은 고치기 칸이 목록 안)
  const rows = document.querySelectorAll("#tw-steps li.tw-step");
  if (rows.length !== T.recipe.steps.length + 1) return renderSteps();
  const v = T.v, errAt = v.error && v.error.step !== null ? v.error.step + 1 : -1;
  T.recipe.steps.forEach((s, j) => {
    const i = j + 1, li = rows[i];
    li.querySelector(".s").textContent = stepSummary(s);
    li.querySelector(".d").textContent = stepDelta(v.steps[j], prevSize(i));
    li.classList.toggle("err", i === errAt);
  });
}
function inCols(i) {                                     // i번 단계에 들어가는 열 [{name, kind, empty}]
  const v = T.v;
  if (v.k === i && v.before) return v.before;
  if (v.k === i - 1) return v.cols;
  return (v.inputs[i - 1] || []).map((name) => ({ name, kind: "number", empty: 0 }));
}
const opt = (val, label, sel, dis) => `<option value="${esc(val)}"${sel ? " selected" : ""}${dis ? " disabled" : ""}>${esc(label)}</option>`;
const colSelect = (cols, cur, attr, withEmpty) => `<select ${attr}>` +
  (cur && !cols.some((c) => c.name === cur) ? opt(cur, cur, true) : "") + cols.map((c) => opt(c.name, withEmpty && c.empty ? `${c.name} · ${num(c.empty)}` : c.name, c.name === cur)).join("") + `</select>`;
const seg = (attr, items, cur) => `<div class="tw-seg" ${attr}>` + items.map(([val, label, dis]) =>
  `<button type="button" data-v="${esc(val)}"${val === cur ? ' class="on"' : ""}${dis ? " disabled" : ""}>${esc(label)}</button>`).join("") + `</div>`;
function editSlot() {
  if (PHONE()) return document.querySelector("#tw-steps .tw-edit-li");
  return $("tw-edit-slot");
}
function renderEditor(live) {
  const i = T.k, s = T.recipe.steps[i - 1];
  if (PHONE()) $("tw-edit-slot").innerHTML = "";
  const slot = editSlot();
  if (!s || !slot) { $("tw-edit-slot").innerHTML = ""; T.editK = null; return; }
  const box = slot.querySelector(".tw-edit");
  const typing = document.activeElement && document.activeElement.tagName === "INPUT" && document.activeElement.type !== "checkbox";
  if (live && box && T.editK === i && box.contains(document.activeElement) && typing) return updateEff(box);
  T.editK = i;
  const cols = inCols(i), group = followName(T.recipe.group, T.recipe.steps.slice(0, i - 1));
  const kindOf = (n) => (cols.find((c) => c.name === n) || {}).kind;
  let body = "";
  if (s.op === "drop_cols") {
    body = `<div class="tw-fld">열<div class="tw-checks">` + cols.map((c) =>
      `<label class="tw-check${c.name === group ? " off" : ""}"><input type="checkbox" data-drop="${esc(c.name)}"${colsOf(s).includes(c.name) ? " checked" : ""}${c.name === group ? " disabled" : ""}> <code>${esc(c.name)}</code></label>`).join("") + `</div></div>`;
  } else if (s.op === "rename") {
    const names = cols.map((c) => c.name), counts = {};
    for (const n of names) { const to = n === s.col ? s.to : n; counts[to] = (counts[to] || 0) + 1; }
    body = `<div class="tw-pairs">` + names.map((n) => {
      const val = n === s.col ? s.to : n;
      return `<code>${esc(n)}</code><span>→</span><input data-rn="${esc(n)}" value="${esc(val)}" class="${n === s.col && s.to !== n ? "" : "same"}${counts[val] > 1 || !String(val).trim() ? " bad" : ""}">`;
    }).join("") + `</div>`;
  } else if (s.op === "fill") {
    const c = colsOf(s)[0], text = kindOf(c) === "text";
    body = `<label class="tw-fld">열${colSelect(cols, c, 'data-f="col"', true)}</label>` +
      `<div class="tw-fld">채우기${seg('data-f="how"', Object.entries(HOW).map(([k, l]) => [k, l, k === "interp" && text]), s.how)}</div>` +
      (s.how === "value" ? `<label class="tw-fld">값<input data-f="value" value="${esc(s.value ?? "")}"></label>` : "") +
      (s.how === "drop_rows" ? "" : `<label class="tw-check${group ? "" : " off"}"><input type="checkbox" data-f="per_sample"${s.per_sample !== false && group ? " checked" : ""}${group ? "" : " disabled"}> 샘플 안에서만</label>`);
  } else if (s.op === "replace") {
    const c = colsOf(s)[0], vals = replaceValues(i, c), pairs = pairsOf(s);
    const fromField = (a, j) => vals
      ? `<select data-pf="${j}">` + opt("", "(빈 칸)", a === "") + vals.filter((x) => x !== "").map((x) => opt(x, x, x === a)).join("") +
        (a !== "" && !vals.includes(a) ? opt(a, a, true) : "") + `</select>`
      : `<input data-pf="${j}" value="${esc(a)}" placeholder="(빈 칸)">`;
    body = `<label class="tw-fld">열${colSelect(cols, c, 'data-f="col"', false)}</label>` +
      `<div class="tw-fld">값<div class="tw-pairs tw-pairs-x">` + pairs.map(([a, b], j) =>
        `${fromField(a, j)}<span>→</span><input data-pt="${j}" value="${esc(b)}" placeholder="(빈 칸)" list="tw-vals"><button type="button" class="x" data-pdel="${j}"${pairs.length < 2 ? " disabled" : ""} aria-label="짝 빼기">×</button>`).join("") +
      `</div></div><datalist id="tw-vals">${(vals || []).filter((x) => x !== "").map((x) => `<option value="${esc(x)}">`).join("")}</datalist>` +
      `<div class="row tw-row"><button type="button" data-padd="1">＋ 짝</button></div>`;
  } else if (s.op === "filter") {
    const novalue = s.cmp === "empty" || s.cmp === "not_empty";
    body = `<label class="tw-fld">열${colSelect(cols, s.col, 'data-f="col"', false)}</label>` +
      `<div class="tw-fld">조건<div class="tw-cond"><select data-f="cmp">${Object.entries(CMP).map(([k, l]) => opt(k, l, k === s.cmp)).join("")}</select>` +
      (novalue ? "" : `<input data-f="value" value="${esc(s.value ?? "")}"${String(s.value ?? "") === "" ? ' class="bad"' : ""}>`) + `</div></div>` +
      `<div class="tw-fld">${seg('data-f="keep"', [["1", "남기기"], ["0", "빼기"]], s.keep === false ? "0" : "1")}</div>`;
  } else if (s.op === "sort") {
    body = `<div class="tw-fld">기준<div class="tw-sorts">` + (s.by || []).map((b, j) =>
      `<div class="tw-sort">${colSelect(cols, b.col, `data-sc="${j}"`, false)}${seg(`data-sd="${j}"`, [["0", "↑"], ["1", "↓"]], b.desc ? "1" : "0")}` +
      `<button type="button" class="x" data-sdel="${j}"${(s.by || []).length < 2 ? " disabled" : ""} aria-label="기준 빼기">×</button></div>`).join("") +
      `</div></div>` + ((s.by || []).length < 3 ? `<div class="row tw-row"><button type="button" data-sadd="1">＋ 기준</button></div>` : "");
  }
  slot.innerHTML = `<div class="tw-edit" id="tw-edit"><h3><span class="n">${i}</span>${KIND[s.op]}</h3><div class="tw-err" hidden></div>${body}` +
    `<div class="tw-eff" hidden></div><div class="tw-edit-foot"><button type="button" data-mv="-1" aria-label="위로"${i < 2 ? " disabled" : ""}>↑</button>` +
    `<button type="button" data-mv="1" aria-label="아래로"${i >= T.recipe.steps.length ? " disabled" : ""}>↓</button><span class="grow"></span>` +
    `<button type="button" class="ghost danger" data-del="1">단계 지우기</button></div></div>`;
  updateEff(slot.querySelector(".tw-edit"));
}
function updateEff(box) {                                // 고치기 칸의 오류 줄·효과 줄
  const v = T.v, i = T.k, s = T.recipe.steps[i - 1], rep = v.steps[i - 1], e = box.querySelector(".tw-err"), f = box.querySelector(".tw-eff");
  const bad = v.error && v.error.step === i - 1 ? v.error : null;
  e.hidden = !bad;
  e.textContent = bad ? bad.message : "";
  const val = box.querySelector('[data-f="value"]');
  if (val && s.op === "filter") val.classList.toggle("bad", !!bad || String(s.value ?? "") === "");
  let t = "";
  if (rep && !rep.error && v.k === i) {
    const prev = prevSize(i) || {};
    if (s.op === "drop_cols") t = `${num(prev.n_cols)}열 → <b>${num(rep.n_cols)}</b>열`;
    else if (s.op === "fill" && s.how === "drop_rows") t = `<b>−${num(rep.dropped)}</b>행`;
    else if (s.op === "fill") {
      const sum = (cols) => colsOf(s).reduce((a, n) => a + ((cols || []).find((c) => c.name === n) || { empty: 0 }).empty, 0);
      t = `빈 칸 ${num(sum(v.before))} → <b>${num(sum(v.cols))}</b>`;
    } else if (s.op === "replace") t = `바뀐 칸 <b>${num(rep.changed)}</b>`;
    else if (s.op === "filter") t = `${num(prev.n_rows)}행 → <b>${num(rep.n_rows)}</b>행`;
    for (const w of rep.warnings || []) t += `<span class="tw-warn">${esc(w)}</span>`;
  }
  f.hidden = !t;
  f.innerHTML = t;
}
function replaceValues(i, col) {                         // 값 바꾸기: 그 열의 값 (50가지 이하면 고르기 칸, 넘으면 null → 입력 칸)
  const pk = JSON.stringify([T.recipe.steps.slice(0, i - 1), T.recipe.group, col]);
  const p = T.profiles[pk];
  if (p === undefined) {
    T.profiles[pk] = null;
    TA("profile", { k: i - 1, cols: [col] }).then((r) => { T.profiles[pk] = r; if (T.k === i) renderEditor(true); }).catch(() => {});
    return null;
  }
  const c = p && p.columns[0];
  if (!c || !c.values) return null;
  return [""].concat(c.values.map((x) => x[0]).sort());
}

// ------------------------------------------------------------ 그래프 (한 샘플: 숫자 열마다 띠 + 맨 아래 상태 띠)
const viewSteps = (v) => (v.recipe || T.recipe).steps.slice(0, v.k);   // 그 화면을 계산한 단계들
const origin = (n) => originName(n, T.series ? T.series.steps : viewSteps(T.v));   // 그래프의 열 이름 → 원본 이름 (그래프를 받은 때의 단계로: 고치는 중에도)
const lineColor = (n) => LINE_COLORS[Math.max(0, T.v.orig.names.indexOf(origin(n))) % LINE_COLORS.length];   // 색은 원본 열에 묶음
function renderGraph() {
  const box = $("tw-graph-box"), v = T.v;
  if (!v.group || !v.samples.length) { box.innerHTML = ""; box.hidden = true; return; }
  box.hidden = false;
  const sr = T.series, idx = Math.max(0, v.samples.indexOf(T.key));
  const numCols = sr ? sr.columns.filter((c) => c.kind === "number" && c.name !== v.state).map((c) => c.name) : [];
  if (numCols.length && (!T.showCols || !numCols.some((n) => T.showCols.has(origin(n))))) T.showCols = new Set(numCols.slice(0, 3).map(origin));
  if (!T.showCols) T.showCols = new Set();
  const few = sr ? sr.columns.filter((c) => new Set(sr.values[c.name].map(String)).size <= 12).map((c) => c.name) : [];
  if (v.state && !few.includes(v.state)) few.unshift(v.state);
  const many = v.samples.length > 2000;
  const sampleSel = many ? `<input id="tw-sample" value="${esc(T.key ?? "")}" size="6">`
    : `<select id="tw-sample">${v.samples.map((k) => opt(k, `${v.group} ${k}`, k === T.key)).join("")}</select>`;
  let h = `<div class="tw-graph-head"><div class="tw-nav"><button type="button" data-nav="-1" aria-label="앞 샘플">◀</button>${sampleSel}` +
    `<button type="button" data-nav="1" aria-label="다음 샘플">▶</button></div><span class="tw-nav-n">${num(idx + 1)} / ${num(v.n_samples)}</span><span class="grow"></span>` +
    numCols.slice(0, 8).map((n) => `<label class="check"><input type="checkbox" data-show="${esc(origin(n))}"${T.showCols.has(origin(n)) ? " checked" : ""}> <i style="background:${lineColor(n)}"></i>${esc(n)}</label>`).join("") +
    `<label class="inline">상태 열 <select id="tw-state">${opt("", "(없음)", !v.state)}${few.map((n) => opt(n, n, n === v.state)).join("")}</select></label></div>`;
  h += sr ? graphSvg(sr, numCols.slice(0, 8)) : `<svg id="tw-graph" viewBox="0 0 10 10" height="40"></svg>`;
  if (sr && v.state && sr.state) {
    const order = T.stateVals || stateOrder(sr.state), hasBlank = sr.state.some((x) => x === "");
    h += `<div class="tw-band-key">${order.map((x, j) => `<span><i style="background:${STATE_COLORS[j % STATE_COLORS.length]}"></i>${esc(x)}</span>`).join("")}` +
      (hasBlank ? `<span><i style="background:${NONE_COLOR}"></i>빈 칸</span>` : "") + `</div>`;
  }
  box.innerHTML = h;
}
function graphSvg(sr, numCols) {
  const v = T.v, w = Math.max(280, Math.floor($("tw-graph-box").clientWidth || 600));
  const P = 44, R = 8, bandH = PHONE() ? 62 : 84, gap = 8, stH = 16, top = 6;
  const shown = numCols.filter((n) => T.showCols.has(origin(n)));
  const st = v.state && sr.state ? sr.state : null;
  const L = sr.rows.length;
  const H = top + shown.length * (bandH + gap) + (st ? stH : 0) + 20;
  const xs = (t) => P + (L > 1 ? t / (L - 1) : 0.5) * (w - P - R);
  const half = L > 1 ? (w - P - R) / (L - 1) / 2 : 4;
  const runs = [];                                       // 상태가 같은 구간 [처음, 끝, 값]
  if (st) for (let a = 0, b = 0; a < L; a = b) { while (b < L && st[b] === st[a]) b++; runs.push([a, b - 1, st[a]]); }
  const order = T.stateVals || (st ? stateOrder(st) : []);
  const colOf = (x) => (x === "" ? NONE_COLOR : STATE_COLORS[Math.max(0, order.indexOf(String(x))) % STATE_COLORS.length]);
  const mono = `font-family="Consolas,monospace"`;
  let s = `<svg id="tw-graph" viewBox="0 0 ${w} ${H}" width="${w}" height="${H}" data-l="${L}" data-p="${P}" data-r="${R}">`;
  shown.forEach((name, ci) => {
    const y0 = top + ci * (bandH + gap), vals = sr.values[name];
    const ok = vals.filter((x) => x !== null && x !== undefined);
    let lo = ok.length ? Math.min(...ok) : 0, hi = ok.length ? Math.max(...ok) : 1;
    if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
    s += `<rect x="${P}" y="${y0}" width="${w - P - R}" height="${bandH}" fill="#fff" stroke="#cfcfca"/>`;
    for (const [a, b, x] of runs) if (x === "") s += `<rect x="${(xs(a) - half).toFixed(1)}" y="${y0}" width="${(xs(b) - xs(a) + 2 * half).toFixed(1)}" height="${bandH}" fill="${NONE_COLOR}"/>`;
    const step = Math.max(1, Math.floor(L / (2 * w)));
    let path = "", pen = false;
    for (let t = 0; t < L; t += step) {
      const x = vals[t];
      if (x === null || x === undefined) { pen = false; continue; }
      path += `${pen ? "L" : "M"}${xs(t).toFixed(1)},${(y0 + bandH - 4 - ((x - lo) / (hi - lo)) * (bandH - 8)).toFixed(1)}`;
      pen = true;
    }
    s += `<path fill="none" stroke="${lineColor(name)}" stroke-width="1.4" d="${path}"/>`;
    const f = (x) => String(Number(x.toPrecision(4)));
    s += `<text x="${P - 5}" y="${y0 + 9}" font-size="10" text-anchor="end" fill="#6b6b66" ${mono}>${f(hi)}</text>`;
    s += `<text x="${P - 5}" y="${y0 + bandH}" font-size="10" text-anchor="end" fill="#6b6b66" ${mono}>${f(lo)}</text>`;
    s += `<text x="${P + 6}" y="${y0 + 13}" font-size="11" fill="#111" ${mono}>${esc(name)}</text>`;
  });
  const ys = top + shown.length * (bandH + gap);
  if (st) {
    for (const [a, b, x] of runs) {
      const x0 = Math.max(P, xs(a) - half), x1 = Math.min(w - R, xs(b) + half);
      s += `<rect x="${x0.toFixed(1)}" y="${ys}" width="${Math.max(0.5, x1 - x0).toFixed(1)}" height="${stH}" fill="${colOf(x)}"/>`;
    }
    s += `<rect x="${P}" y="${ys}" width="${w - P - R}" height="${stH}" fill="none" stroke="#111"/>`;
    s += `<text x="${P - 5}" y="${ys + 12}" font-size="10" text-anchor="end" fill="#111" ${mono}>${esc(v.state.slice(0, 6))}</text>`;
  }
  const yt = ys + (st ? stH : 0) + 13;
  const ticks = L > 1 ? [0, 0.25, 0.5, 0.75, 1].map((q) => Math.round(q * (L - 1))) : [0];
  for (const t of Array.from(new Set(ticks))) s += `<text x="${xs(t).toFixed(1)}" y="${yt}" font-size="10" text-anchor="middle" fill="#6b6b66" ${mono}>${t}</text>`;
  if (T.hl !== null && T.hl < L) s += `<line x1="${xs(T.hl).toFixed(1)}" x2="${xs(T.hl).toFixed(1)}" y1="${top}" y2="${ys + (st ? stH : 0)}" stroke="#111" stroke-width="1"/>`;
  return s + `</svg>`;
}

// ------------------------------------------------------------ 표 미리보기
function renderTable() {
  const v = T.v, p = v.page, kinds = {}, grp = v.group;
  for (const c of v.cols) kinds[c.name] = c;
  $("tw-mode").hidden = !grp;
  if (grp) $("tw-mode").innerHTML = [["sample", `${grp} ${T.key ?? ""}`], ["all", "전체"]].map(([m, l]) =>
    `<button type="button" data-mode="${m}"${T.mode === m ? ' class="on"' : ""}>${esc(l)}</button>`).join("");
  $("tw-key").innerHTML = v.k > 0 && v.changed ? `<i style="background:var(--warn-bg);border:1px solid var(--warn)"></i>${v.k}단계에서 바뀜 ${num(v.changed)}` : "";
  const marks = new Set((p.marks || []).map(([r, c]) => r + "," + c));
  let h = `<thead><tr><th class="rn"></th>` + p.names.map((n) => {
    const c = kinds[n] || { kind: "text", empty: 0 };
    const badge = n === grp ? ` <span class="badge">샘플</span>` : n === v.state ? ` <span class="badge">상태</span>` : "";
    return `<th data-col="${esc(n)}"${n === T.sel ? ' class="sel"' : ""}><span class="cn">${esc(n)}${badge}</span><span class="cm">${c.kind === "number" ? "수" : "글"} · ` +
      (c.empty ? `<span class="blank">빈 ${num(c.empty)}</span>` : "빈 0") + `</span></th>`;
  }).join("") + `</tr></thead><tbody>`;
  if (!p.rows.length) h += `<tr><td class="tw-zero" colspan="${p.names.length + 1}">0행</td></tr>`;
  p.rows.forEach((row, r) => {
    const hl = T.hl !== null && T.mode === "sample" && p.start + r === T.hl;
    h += `<tr${hl ? ' class="hl"' : ""}><td class="rn">${num(p.rn[r])}</td>` + row.map((x, j) => {
      const n = p.names[j], cls = [(kinds[n] || {}).kind === "number" ? "" : "txt", x === "" ? "na" : "", marks.has(r + "," + j) ? "chg" : "", n === T.sel ? "colsel" : ""].filter(Boolean).join(" ");
      return `<td${cls ? ` class="${cls}"` : ""}>${esc(x)}</td>`;
    }).join("") + `</tr>`;
  });
  $("tw-table").innerHTML = h + `</tbody>`;
  const a = p.total ? p.start + 1 : 0, b = p.start + p.rows.length;
  $("tw-pos").textContent = `${num(a)}–${num(b)} / ${num(p.total)}`;
  $("tw-prev").disabled = p.start <= 0;
  $("tw-next").disabled = b >= p.total;
}

// ------------------------------------------------------------ 열 칸 (열 머리를 누르면)
async function openColMenu(th) {
  const name = th.dataset.col, menu = $("tw-colmenu");
  if (T.sel === name && !menu.hidden) return closeColMenu();
  T.sel = name;
  renderTable();
  try {
    const p = await TA("profile", { k: T.v.k, cols: [name] }), c = p.columns[0];
    if (!c || T.sel !== name) return;
    const dl = [["종류", c.kind === "number" ? "수" : "글"], ["빈 칸", num(c.empty), c.empty ? "blank" : ""], ["값", `${num(c.unique)}${c.unique_more ? "+" : ""}가지`]];
    if (c.kind === "number" && c.min !== null) dl.push(["최소", fmtV(c.min)], ["최대", fmtV(c.max)], ["평균", fmtV(c.mean)]);
    else if (c.top) dl.push(["가장 많은 값", `${c.top[0]} ${num(c.top[1])}`]);
    menu.innerHTML = `<div class="cmh"><b>${esc(name)}</b><dl>${dl.map(([a, b, k]) => `<dt>${a}</dt><dd${k ? ` class="${k}"` : ""}>${esc(b)}</dd>`).join("")}</dl></div>` +
      `<div class="cma">` + [["fill", "빈 칸 처리"], ["replace", "값 바꾸기"], ["filter", "행 거르기"], ["sort", "정렬 ↑↓"], ["rename", "이름 바꾸기"], ["drop_cols", "열 빼기"],
        ["group", "샘플 번호 열로"], ["state", "그래프 상태로"]].map(([a, l]) => `<button type="button" data-cm="${a}">${l}</button>`).join("") + `</div>`;
    menu.hidden = false;
    if (!PHONE()) {                                      // PC: 그 열 머리 바로 아래
      const head = $("tw-table").querySelector(`th[data-col="${CSS.escape(name)}"]`) || th;   // renderTable이 머리를 새로 그림: 새 칸으로 잼
      const right = document.querySelector(".tw-right").getBoundingClientRect(), r = head.getBoundingClientRect();
      menu.style.top = `${Math.round(r.bottom - right.top)}px`;
      menu.style.left = `${Math.round(Math.max(0, Math.min(r.left - right.left, right.width - 250)))}px`;
    } else { menu.style.top = menu.style.left = ""; }
  } catch (e) { err(e); }
}
const fmtV = (x) => String(Number(Number(x).toPrecision(6)));
function closeColMenu() {
  $("tw-colmenu").hidden = true;
  if (T.sel !== null) { T.sel = null; if (T.v) renderTable(); }
}

// ------------------------------------------------------------ 단계 고치기
function addStep(op, col) {
  const v = T.v, here = v.k === T.k ? v.cols : inCols(T.k + 1);
  const group = followName(T.recipe.group, T.recipe.steps.slice(0, T.k));
  remember();
  T.recipe.steps.splice(T.k, 0, defaultStep(op, col, here, group));
  T.k += 1;
  T.fold = false;
  $("tw-kinds").hidden = true;
  closeColMenu();
  compute(true);
}
function deleteStep(i) {
  remember();
  T.recipe.steps.splice(i - 1, 1);
  if (T.k >= i) T.k = Math.max(0, T.k - 1);
  compute(true);
}
function move(i, d) {
  const m = moveStep(T.recipe.steps, i, d);
  if (!m) return;
  remember();
  T.recipe.steps = m.steps;
  if (T.k === i) T.k = m.at;
  else if (T.k === m.at) T.k = i;
  compute(true);
}
function select(i) {
  const n = T.recipe.steps.length;
  i = Math.max(0, Math.min(n, i));
  if (i === T.k) {
    if (PHONE()) { T.fold = !T.fold; renderSteps(); renderEditor(); }
    return;
  }
  T.k = i; T.fold = false; T.hl = null;
  closeColMenu();
  renderSteps(); renderEditor();
  refresh(false);
}
function edit(fn, tag, now) {                            // 고른 단계를 고침
  const s = T.recipe.steps[T.k - 1];
  if (!s) return;
  remember(tag);
  fn(s);
  if (now) { renderSteps(); renderEditor(); } else refreshRows();
  compute(now);
}
function onEditor(e) {
  const t = e.target, s = T.recipe.steps[T.k - 1];
  if (!s) return;
  const b = t.closest("button");
  if (e.type === "click" && b) {
    if (b.dataset.mv) return move(T.k, Number(b.dataset.mv));
    if (b.dataset.del) return deleteStep(T.k);
    const sg = b.closest(".tw-seg");
    if (sg && b.dataset.v !== undefined) {
      const f = sg.dataset.f, val = b.dataset.v;
      if (f === "how") return edit((x) => { x.how = val; if (val === "value" && x.value === undefined) x.value = ""; }, "", true);
      if (f === "keep") return edit((x) => { x.keep = val === "1"; }, "", true);
      if (sg.dataset.sd !== undefined) return edit((x) => { x.by[Number(sg.dataset.sd)].desc = val === "1"; }, "", true);
    }
    if (b.dataset.padd) return edit((x) => { x.pairs = pairsOf(x).concat([["", ""]]); delete x.from; delete x.to; }, "", true);
    if (b.dataset.pdel !== undefined) return edit((x) => { x.pairs = pairsOf(x).filter((_, j) => j !== Number(b.dataset.pdel)); delete x.from; delete x.to; }, "", true);
    if (b.dataset.sadd) return edit((x) => { const used = x.by.map((q) => q.col); const c = inCols(T.k).find((q) => !used.includes(q.name)); x.by.push({ col: c ? c.name : used[0], desc: false }); }, "", true);
    if (b.dataset.sdel !== undefined) return edit((x) => { x.by.splice(Number(b.dataset.sdel), 1); }, "", true);
    return;
  }
  if (e.type === "click") return;
  const f = t.dataset.f;
  const typing = t.tagName === "INPUT" && t.type !== "checkbox";
  if (e.type === "input" && !typing) return;
  if (e.type === "change" && typing) return;
  if (t.dataset.drop !== undefined) return edit((x) => { const c = new Set(colsOf(x)); if (t.checked) c.add(t.dataset.drop); else c.delete(t.dataset.drop);
    x.cols = inCols(T.k).map((q) => q.name).filter((n) => c.has(n)); }, "", true);
  if (t.dataset.rn !== undefined) return editRename(t);
  if (f === "col") return edit((x) => { if (x.op === "filter") x.col = t.value; else x.cols = [t.value]; }, "", true);
  if (f === "value") return edit((x) => { x.value = t.value; }, "v" + T.k, false);
  if (f === "per_sample") return edit((x) => { x.per_sample = t.checked; }, "", true);
  if (f === "cmp") return edit((x) => { x.cmp = t.value; if (x.cmp !== "empty" && x.cmp !== "not_empty" && x.value === undefined) x.value = ""; }, "", true);
  if (t.dataset.pf !== undefined) return edit((x) => { const p = pairsOf(x); p[Number(t.dataset.pf)][0] = t.value; x.pairs = p; delete x.from; delete x.to; }, "pf" + T.k, !typing);
  if (t.dataset.pt !== undefined) return edit((x) => { const p = pairsOf(x); p[Number(t.dataset.pt)][1] = t.value; x.pairs = p; delete x.from; delete x.to; }, "pt" + T.k, false);
  if (t.dataset.sc !== undefined) return edit((x) => { x.by[Number(t.dataset.sc)].col = t.value; }, "", true);
}
function editRename(t) {                                 // 이름 바꾸기: 고친 칸의 열로, 뒤 단계의 같은 이름도 함께 바꿈 (묻지 않음)
  const i = T.k, s = T.recipe.steps[i - 1], c = t.dataset.rn, val = t.value.trim();
  if (!T.base || T.base.i !== i) T.base = { i, col: s.col, to: s.to, tail: clone(T.recipe.steps.slice(i)) };
  remember("rn" + i);
  s.col = c;
  s.to = t.value;
  const from = T.base.col === c ? T.base.to : c;
  T.recipe.steps.splice(i, T.recipe.steps.length - i, ...(val ? followRename(clone(T.base.tail), from, val) : clone(T.base.tail)));
  for (const el of document.querySelectorAll("#tw-edit [data-rn]")) {   // 다른 칸은 제 이름으로
    if (el !== t && el.value !== el.dataset.rn) el.value = el.dataset.rn;
    el.classList.toggle("same", el.dataset.rn !== c || el.value === c);
  }
  refreshRows();
  compute(false);
}

// ------------------------------------------------------------ 되돌리기·저장
function undo() {
  const h = T.hist.pop();
  if (!h) return;
  T.fut.push({ recipe: JSON.stringify(T.recipe), k: T.k });
  T.recipe = JSON.parse(h.recipe); T.k = h.k; T.dirty = true; T.tag = ""; T.base = null;
  renderSteps(); renderEditor();
  compute(true);
}
function redo() {
  const h = T.fut.pop();
  if (!h) return;
  T.hist.push({ recipe: JSON.stringify(T.recipe), k: T.k });
  T.recipe = JSON.parse(h.recipe); T.k = h.k; T.dirty = true; T.tag = ""; T.base = null;
  renderSteps(); renderEditor();
  compute(true);
}
async function flush() {                                 // 늦춰 둔 계산을 먼저
  if (T.timer) { clearTimeout(T.timer); T.timer = null; await refresh(true); }
}
async function save() {
  await flush();
  const b = $("tw-save");
  b.disabled = true;
  try {
    if (WEB) await saveWeb();
    else {
      const r = await TA("save", { out: $("tw-out").value.trim() });
      $("tw-out").value = r.path;
      T.v.file = r.recipe;
      T.dirty = false; T.savedAt = "저장됨 " + hhmm(); T.savedKey = recipeKey(T.recipe);
      LB().showMessage(`저장했음: ${r.path}`, `${num(r.rows)}행 × ${num(r.cols)}열 · 단계 파일 ${r.recipe}`, "", true);
      $("msg-hint").append(" ", studioLink("/?label=" + encodeURIComponent(r.recipe)));
    }
  } catch (e) { err(e); }
  status();
  header();
}
function studioLink(href) {
  const a = document.createElement("a");
  a.className = "btn-link"; a.href = href; a.target = "_blank"; a.textContent = "studio에서 쓰기 ↗";
  return a;
}
async function saveWeb() {
  const ST = window.DLStore.labels, base = stem(T.srcName || T.v.name);
  const r = await TA("save", { out: W().tableFile(base + "_다듬음.csv") });
  const out = W().readFile(r.path);
  const meta = { kind: "tablework", steps: r.steps, rows: r.rows, cols: r.cols, samples: r.samples, group: r.group, state: r.state, file: T.srcName || T.v.name };
  if ($("lab-save")) $("lab-save").textContent = "저장 중…";
  if (T.rec && !(await ST.list()).some((x) => x.id === T.rec.id)) T.rec = null;   // 그 사이 '내 작업'에서 지움: 새로
  if (!T.rec) { const p = await ST.create(`${base} · 다듬기`); T.rec = { id: p.id, name: p.name }; T.needData = true; }
  const rec = { work: r.work, meta, out };
  if (T.needData) rec.data = T.srcBytes;
  await ST.save(T.rec.id, rec);
  T.needData = false;
  T.dirty = false; T.savedAt = "저장됨 " + hhmm(); T.savedKey = recipeKey(T.recipe);
  if (window.DLLabels && window.DLLabels.render) window.DLLabels.render();
}
async function download() {                              // 웹: 결과 CSV 내려받기 (저장과 따로)
  await flush();
  try {
    const name = stem(T.srcName || T.v.name) + "_다듬음.csv";
    const r = await TA("save", { out: W().tableFile(name) });
    W().download(name, W().readFile(r.path), "text/csv");
  } catch (e) { err(e); }
}

// ------------------------------------------------------------ 이어 붙이기
function setup() {
  if (WEB) {                                             // 웹: 경로 칸 대신 고르기·끌어 놓기
    $("tw-path").hidden = true;
    $("tw-drop").hidden = W().noDir();
    $("tw-pick").textContent = "표 고르기";
    $("tw-pick").onclick = async () => pickWeb(await W().pick({ accept: ".csv,.tsv,.txt,.xlsx,.xlsm,.xls" }));
    const start = $("lab-start");
    start.addEventListener("dragover", (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) { e.preventDefault(); $("tw-drop").classList.add("drag"); } });
    start.addEventListener("dragleave", (e) => { if (!start.contains(e.relatedTarget)) $("tw-drop").classList.remove("drag"); });
    start.addEventListener("drop", (e) => {
      if (!e.dataTransfer || !e.dataTransfer.files.length) return;
      e.preventDefault();
      $("tw-drop").classList.remove("drag");
      pickWeb(e.dataTransfer.files);
    });
  } else {
    $("tw-pick").onclick = () => {
      const p = $("tw-path").value.trim().replace(/^["']|["']$/g, "");
      if (!p) return LB().showMessage("표 파일 경로를 넣으세요", "예: C:\\data\\공정.csv");
      if (/\.dltable$/i.test(p)) return openFile(p);
      openPath(p);
    };
    $("tw-path").onkeydown = (e) => { if (e.key === "Enter") $("tw-pick").click(); };
  }
  $("tw-save").onclick = save;
  $("tw-download").onclick = download;
  $("tw-group").onchange = () => { remember(); T.recipe.group = $("tw-group").value || null; T.key = null; compute(true); };
  $("tw-sheet").onchange = async () => {
    try { T.v = await TA("sheet", { sheet: $("tw-sheet").value, k: T.k, n: PAGE }); T.recipe = clone(T.v.recipe); T.dirty = true; T.profiles = {}; afterView(); }
    catch (e) { err(e); }
  };
  $("tw-add").onclick = () => { const k = $("tw-kinds"); k.hidden = !k.hidden; };
  $("tw-kinds").innerHTML = KINDS.map(([op, l]) => `<button type="button" data-op="${op}">${l}</button>`).join("");
  $("tw-kinds").onclick = (e) => { const b = e.target.closest("[data-op]"); if (b) addStep(b.dataset.op, T.sel); };
  const steps = $("tw-steps");
  steps.addEventListener("click", (e) => {
    if (e.target.closest(".tw-edit-li")) return;
    const x = e.target.closest("[data-x]");
    if (x) return deleteStep(Number(x.dataset.x));
    const li = e.target.closest("li.tw-step");
    if (li) select(Number(li.dataset.i));
  });
  let drag = null;                                        // PC: 줄을 끌어 순서 바꾸기
  steps.addEventListener("dragstart", (e) => { const li = e.target.closest("li.tw-step"); if (!li || li.dataset.i === "0") return e.preventDefault(); drag = Number(li.dataset.i); e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(drag)); });
  steps.addEventListener("dragover", (e) => {
    const li = e.target.closest("li.tw-step");
    if (drag === null || !li) return;
    e.preventDefault();
    for (const el of steps.querySelectorAll(".drop-above,.drop-below")) el.classList.remove("drop-above", "drop-below");
    const r = li.getBoundingClientRect(), below = e.clientY > r.top + r.height / 2 || li.dataset.i === "0";
    li.classList.add(below ? "drop-below" : "drop-above");
  });
  steps.addEventListener("drop", (e) => {
    const li = e.target.closest("li.tw-step");
    if (drag === null || !li) return;
    e.preventDefault();
    const below = li.classList.contains("drop-below"), at = Number(li.dataset.i);
    let to = below ? at + 1 : at;                          // 놓을 자리 (1부터, 그 자리 앞에)
    if (to > drag) to -= 1;
    to = Math.max(1, Math.min(T.recipe.steps.length, to));
    if (to !== drag) move(drag, to - drag);
    drag = null;
  });
  steps.addEventListener("dragend", () => { drag = null; for (const el of steps.querySelectorAll(".drop-above,.drop-below")) el.classList.remove("drop-above", "drop-below"); });
  for (const box of [$("tw-edit-slot"), steps]) {
    box.addEventListener("click", (e) => { if (e.target.closest(".tw-edit")) onEditor(e); });
    box.addEventListener("input", (e) => { if (e.target.closest(".tw-edit")) onEditor(e); });
    box.addEventListener("change", (e) => { if (e.target.closest(".tw-edit")) onEditor(e); });
    box.addEventListener("focusout", (e) => { if (e.target.dataset && e.target.dataset.rn !== undefined) T.base = null; });
  }
  const gbox = $("tw-graph-box");
  gbox.addEventListener("click", (e) => {
    const nb = e.target.closest("[data-nav]");
    if (nb) return nav(Number(nb.dataset.nav));
    const svg = e.target.closest("#tw-graph");
    if (svg && T.series) {                                 // 그 시점의 행이 있는 쪽으로
      const r = svg.getBoundingClientRect(), L = Number(svg.dataset.l), P = Number(svg.dataset.p), R = Number(svg.dataset.r);
      const sx = svg.viewBox.baseVal.width / r.width, x = (e.clientX - r.left) * sx;
      const t = Math.round(((x - P) / (svg.viewBox.baseVal.width - P - R)) * (L - 1));
      if (t < 0 || t >= L) return;
      T.hl = t; T.mode = "sample"; T.start = Math.floor(t / PAGE) * PAGE;
      renderGraph(); loadPage();
    }
  });
  gbox.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "tw-sample") return goSample(t.value);
    if (t.id === "tw-state") {
      remember();
      T.recipe.state = t.value ? origin(t.value) : null;
      return compute(true);
    }
    if (t.dataset.show !== undefined) {
      if (t.checked) T.showCols.add(t.dataset.show); else T.showCols.delete(t.dataset.show);
      renderGraph();
    }
  });
  $("tw-mode").onclick = (e) => { const b = e.target.closest("[data-mode]"); if (b && b.dataset.mode !== T.mode) { T.mode = b.dataset.mode; T.start = 0; T.hl = null; loadPage(); } };
  $("tw-prev").onclick = () => { T.start = Math.max(0, T.start - PAGE); loadPage(); };
  $("tw-next").onclick = () => { T.start += PAGE; loadPage(); };
  $("tw-table").addEventListener("click", (e) => { const th = e.target.closest("th[data-col]"); if (th) openColMenu(th); });
  $("tw-colmenu").onclick = (e) => {
    const b = e.target.closest("[data-cm]");
    if (!b || !T.sel) return;
    const a = b.dataset.cm, name = T.sel;
    if (a === "group" || a === "state") {
      remember();
      T.recipe[a] = originName(name, T.recipe.steps.slice(0, T.v.k));
      closeColMenu();
      return compute(true);
    }
    addStep(a, name);
  };
  document.addEventListener("click", (e) => {
    if ($("tw-colmenu").hidden || e.target.closest("#tw-colmenu") || e.target.closest("th[data-col]")) return;
    closeColMenu();
  });
  document.addEventListener("keydown", (e) => {
    if (!T.shown || PHONE()) return;
    if (e.key === "Escape" && !$("tw-colmenu").hidden) return closeColMenu();
    const tag = ((e.target && e.target.tagName) || "").toUpperCase(), ctrl = e.ctrlKey || e.metaKey;
    if (ctrl && (e.key === "z" || e.key === "Z") && tag !== "INPUT") { e.preventDefault(); return e.shiftKey ? redo() : undo(); }
    if (ctrl && (e.key === "y" || e.key === "Y") && tag !== "INPUT") { e.preventDefault(); return redo(); }
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || ctrl) return;
    if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown")) { e.preventDefault(); return move(T.k, e.key === "ArrowUp" ? -1 : 1); }
    if (e.key === "ArrowUp" || e.key === "ArrowDown") { e.preventDefault(); return select(T.k + (e.key === "ArrowUp" ? -1 : 1)); }
    if (e.key === "Delete" && T.k > 0) { e.preventDefault(); return deleteStep(T.k); }
    if (e.key === "[" || e.key === "]") return nav(e.key === "[" ? -1 : 1);
    if (e.key === "PageUp" && !$("tw-prev").disabled) { e.preventDefault(); return $("tw-prev").click(); }
    if (e.key === "PageDown" && !$("tw-next").disabled) { e.preventDefault(); return $("tw-next").click(); }
  });
  window.addEventListener("beforeunload", (e) => { if (T.open && T.dirty) { e.preventDefault(); e.returnValue = ""; } });
  let wide = innerWidth;
  window.addEventListener("resize", () => {               // 폰 ↔ PC: 고치기 칸 자리, 그래프 폭
    if (!T.shown || Math.abs(innerWidth - wide) < 40) return;
    wide = innerWidth;
    renderSteps(); renderEditor(); renderGraph();
  });
}
function nav(d) {
  const ks = T.v.samples, i = ks.indexOf(T.key);
  if (!ks.length) return;
  goSample(ks[Math.max(0, Math.min(ks.length - 1, (i < 0 ? 0 : i) + d))]);
}
function goSample(key) {
  if (!T.v.samples.includes(String(key))) return;
  T.key = String(key); T.start = 0; T.hl = null;
  if (T.mode === "sample") loadPage(); else renderTable();
  loadSeries();
}

setup();
window.DLTable = Object.assign({}, API, {
  openFile, openRecord, show, hide, undo, redo,
  active: () => T.shown, last: () => T.last && T.open, name: () => (T.v ? T.v.name : ""),
  dirty: () => T.open && T.dirty, current: () => (T.rec ? T.rec.id : null),
  forget: () => { T.last = false; },
});
})();
