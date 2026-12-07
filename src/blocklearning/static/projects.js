// BlockLearning 첫 화면 "내 프로젝트"와 자동 저장 (웹 버전, 설치형 모두).
// 처음 열면 첫 화면에서 프로젝트를 고르거나 새로 시작한다. 작업이 바뀌면(데이터·모델·과제·학습) 잠시 뒤 지금 프로젝트에
// 저장하고, 프로젝트가 없으면 처음 바뀔 때 데이터·과제 이름으로 만든다.
// 저장 위치: 웹은 이 브라우저(로그인 없음) 또는 구글 드라이브(로그인 시, 내 드라이브/BlockLearning/<프로젝트>/), store.js 참고.
// 설치형은 실행한 컴퓨터의 프로젝트 폴더 (pc.js가 같은 모양으로 줌).
(function () {
"use strict";
const PC = () => !window.DLS_WEB;
const S = () => window.DLStore || window.DLS_PC.store;
const WEBB = () => window.DLS_WEB || window.DLS_PC;
const KEY = "dlstudio-current";                       // 마지막으로 연 프로젝트 {kind, id, name} (첫 화면의 '이어서 하기')
const START = "dlstudio-start";                       // 새로 고친 뒤 할 일 (새 프로젝트 → task, 예시로 → quick)
const SAVE_DELAY = 1500;
const GUIDE_URL = "https://blocklearning.co.kr/guide.html";   // 사용 설명서 (설치형은 웹 주소로)

let cur = null, dirty = false, dataDirty = false, timer = null, saving = null, tab = "local", quietUntil = 0;
let sample = null;                                     // 연 '바로 써 보기' 모델 {name, file, …} (바뀌면 내 프로젝트로 저장하고 비움)

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function remember() { try { if (cur) localStorage.setItem(KEY, JSON.stringify(cur)); } catch (e) { /* 기억 못 해도 됨 */ } }
function forget() { try { localStorage.removeItem(KEY); } catch (e) { /* 없음 */ } }
function recall() { try { return JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { return null; } }
const store = (kind) => (kind === "drive" ? S().drive : S().local);
const defaultName = () => "제목 없는 프로젝트 " + new Date().toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
const mmdd = (d) => `${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;   // 이름 꼬리의 날짜 "12-07"
function autoName() {                                    // 데이터와 과제로 이름 짓기 (예: "심전도 정상·이상 · 시계열 분류 (11-24)")
  try {
    let data = "";
    if (st.dataName) data = st.dataName;
    else if (st.dataSrc && st.examples) {
      const e = st.examples.find((x) => x[0] === st.dataSrc);
      data = e ? e[1].split(" · ")[0].replace(/\s*\([^)]*\)\s*$/, "") : st.dataSrc;   // "이름 (분야) · 과제" → 이름
    } else {
      const v = ["csv-path", "folder-path", "series-path"].map((id) => ($(id) || {}).value || "").find((x) => x);
      data = (v || "").replace(/\s*\(파일 \d+개\)$/, "").replace(/[\\/]+$/, "").split(/[\\/]/).pop().replace(/\.(csv|tsv|txt|xlsx)$/i, "");   // 설치형은 칸에 전체 경로: 파일·폴더 이름만
    }
    const base = [data, st.sub ? st.sub.name : ""].filter(Boolean).join(" · ");
    return base ? `${base} (${mmdd(new Date())})` : defaultName();
  } catch (e) { return defaultName(); }
}
const AUTO_SUFFIX = / \((\d{2}-\d{2}|\d{1,2}\. \d{1,2}\.)\)( \d+)?$/;   // autoName·uniqueName이 붙이는 꼬리 "(11-26)", "(11-26) 2" (예전 꼴 "(11. 26.)"도)
async function uniqueName(kind, name) {               // 같은 이름이 있으면 뒤에 번호
  try {
    const names = new Set((await store(kind).list()).map((p) => p.name));
    let n = name, k = 2;
    while (names.has(n)) n = name + ' ' + k++;
    return n;
  } catch (e) { return name; }
}
function stepsText() {                                  // 만들기 단계 진행: 과제·데이터·모델·학습(다시 해야 하면 stale)
  const train = st.trained ? (st.trainedJson !== st.graphJson ? "stale" : true) : false;
  return JSON.stringify({ task: !!st.tpl, data: !!st.summary, model: !!(st.checked && st.checked.ok), train });
}
function stepsOf(card) {                                // 카드에 적힌 진행 (예전 기록은 한 줄 요약에서 어림)
  try { if (card.dataset.steps) return JSON.parse(card.dataset.steps); } catch (e) { /* 아래 */ }
  const meta = card.dataset.meta || "";
  return { task: !!meta, data: true, model: !!meta, train: /학습 \d+번/.test(meta) };
}
function paintSteps(p) {                                // 고른 (열지 않은) 프로젝트의 진행을 왼쪽 만들기 흐름에
  const set = (name, done, stale, locked) => {
    const b = document.querySelector(`.step[data-step="${name}"]`);
    if (!b) return;
    b.classList.toggle("done", !!done && !stale);
    b.classList.toggle("stale", !!stale);
    b.classList.toggle("locked", !!locked);
  };
  set("task", p.task);
  set("data", p.data);
  set("model", p.model, false, !p.data);
  set("train", p.train === true, p.train === "stale", !p.data);
  set("predict", false, false, !p.data || !p.train);
}
const day = (t) => { const d = new Date(t); return isNaN(d) ? "" : mmdd(d); };   // 이름 꼬리와 같은 꼴 "12-07"
function metaParts(meta) {                              // 한 줄 요약 "과제 · 학습 n번 · 최고 …" → 첫 화면 칸의 과제와 성적 (76.0% · R² 0.804 · 0.123)
  const parts = String(meta || "").split(" · "), last = parts[parts.length - 1] || "";
  const task = parts.length > 1 && !/^학습 \d+번$|최고|최저|학습함|아직/.test(parts[0]) ? parts[0] : "";
  const m = last.match(/^(.*?)\s*(-?[\d.]+%?)$/);
  const label = m ? m[1].replace(/^최[고저]\s*/, "").trim() : "";   // 숫자의 이름표 (test 정확도 · R² · AUC · 복원 오차…)
  return { task, score: m ? m[2] : "", label: ["R²", "AUC", "평균"].includes(label) ? `test ${label}` : label };
}
const scoreHtml = (score, label) =>                     // 큰 숫자 위에 작은 이름표 (무엇의 몇 %인지)
  `<span class="pv${score ? "" : " none"}">${label ? `<i>${esc(label)}</i>` : ""}${esc(score || "—")}</span>`;
function shortName(name, task) {                       // 칸 안에서는 자동 이름의 " · 과제 (11. 27.)" 꼬리를 뺌 (위 작은 줄에 이미 있음). 실제 이름은 그대로
  const s = String(name), key = ` · ${task} (`, i = task ? s.indexOf(key) : -1;
  if (i < 0) return s;
  const m = s.slice(i + key.length).match(/^(\d{2}-\d{2}|\d+\. \d+\.)\)/);   // 지금 꼴 (12-07), 예전 꼴 (11. 27.)
  return m ? (s.slice(0, i) + s.slice(i + key.length + m[0].length)).replace(/\s+/g, " ").trim() || s : s;
}
function metaText() {                                   // 첫 화면 카드의 한 줄 요약: 과제 · 학습 횟수 · 최고 시험 성적
  try {
    const runs = (st.runs || []).filter((r) => r.data_ok);
    const best = runs.reduce((a, r) => (r.results.test_metric !== null && r.results.test_metric !== undefined &&
      (!a || r.results.test_metric > a.results.test_metric) ? r : a), null);
    const name = best && best.results.metric_name;
    const score = !best ? "아직 학습 안 함" : name === "r2" ? `최고 R² ${best.results.test_metric.toFixed(3)}`
      : name === "mean" ? `최고 평균 ${best.results.test_metric.toFixed(3)}`
      : name === "auc" ? `최고 AUC ${best.results.test_metric.toFixed(3)}`
      : name === "recon" && st.sub && st.sub.task === "generation" ? `최저 복원 오차 ${Math.min(...runs.map((r) => r.results.test_metric ?? Infinity)).toFixed(3)}`
      : name === "recon" ? "학습함 (정상만)"
      : `최고 test ${name === "map50" ? "mAP@0.5" : "정확도"} ${(best.results.test_metric * 100).toFixed(1)}%`;
    return [st.sub ? st.sub.name : "", runs.length ? `학습 ${runs.length}번` : "", score].filter(Boolean).join(" · ");
  } catch (e) { return ""; }
}

// ------------------------------------------------------------ 머리의 프로젝트 단추와 저장 상태
function status(text, bad = false) {
  const el = $("proj-status");
  if (el) {
    el.textContent = text;
    el.classList.toggle("bad", bad);
    el.title = cur ? `작업이 바뀌면 '${cur.name}'에 자동으로 저장합니다 (${store(cur.kind).label})` : "데이터를 불러오면 자동으로 저장을 시작합니다";
  }
}
function showCurrent() {
  const b = $("btn-projects");
  const named = (cur || sample) && st.step !== "home";     // 홈에서는 '열린 프로젝트'를 따로 보이지 않음
  if (b) b.textContent = named ? (cur || sample).name : "내 프로젝트";
  if (b) b.title = named && cur ? `${cur.name} — ${store(cur.kind).label}에 저장 (누르면 첫 화면)` : named ? sample.name : "첫 화면: 프로젝트 목록";
  const own = $("btn-own");                                // ⑤ [이 데이터로 직접 만들기]: 바로 써 보기 모델일 때만
  if (own) own.hidden = !sample || !!cur;
}

// ------------------------------------------------------------ 자동 저장
function onChange(kind) {
  if (kind === "model" && Date.now() < quietUntil) return;   // 연 직후 화면이 다시 검사하는 것은 바뀜이 아님
  if (kind === "model" && sample && !cur && sig(st.graph) === sample.sig) return;   // 바로 써 보기: 블록이 그대로면 (검사가 늦게 끝나도) 바뀜이 아님
  dirty = true;
  if (kind === "data") dataDirty = true;
  clearTimeout(timer);
  timer = setTimeout(saveNow, SAVE_DELAY);
  status("저장 기다리는 중…");
}
async function saveNow() {
  if (saving) { await saving; }
  if (!dirty) return;
  let wantData = false;
  saving = (async () => {
    try {
      if (!WEBB().hasData()) { status(""); dirty = false; return; }     // 데이터가 없으면 저장할 것이 없음
      wantData = dataDirty || !cur;
      dirty = false;
      const kind = cur ? cur.kind : S().drive.available() && S().drive.signedIn() ? "drive" : "local";
      if (cur && wantData && AUTO_SUFFIX.test(cur.name)) {     // 지어 준 이름 그대로면 (사용자가 안 바꿨으면) 데이터가 바뀔 때 이름도 따라
        const next = autoName();
        if (next.replace(AUTO_SUFFIX, "") !== cur.name.replace(AUTO_SUFFIX, "")) {
          const nn = await uniqueName(cur.kind, next);
          await store(cur.kind).rename(cur.id, nn);
          cur.name = nn;
          remember(); showCurrent();
        }
      }
      const name = cur ? cur.name : await uniqueName(kind, sample ? sample.name : autoName());   // 바로 써 보기 모델을 바꿈: 그 이름으로
      const rec = WEBB().recordBytes(name, { dataCopy: wantData });
      if (!rec) { status(""); return; }                // 아직 모델이 없음: 데이터 사본은 다음 저장 때 (표시를 지우지 않음)
      status("저장 중…");
      if (!cur) {                                      // 처음 저장할 수 있을 때 프로젝트를 만듦 (빈 프로젝트가 생기지 않게)
        const p = await store(kind).create(name);
        cur = { kind, id: p.id, name: p.name };
        sample = null;
        remember(); showCurrent();
      }
      await store(cur.kind).save(cur.id, Object.assign(wantData ? rec : { project: rec.project }, { meta: metaText(), steps: stepsText() }));
      if (wantData) dataDirty = false;
      status("자동 저장됨 " + new Date().toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }));
    } catch (e) {
      dirty = true;
      if (wantData) dataDirty = true;
      if (e && /데이터/.test(String(e.message)) && !cur) { status(""); return; }
      status(e.needLogin ? "저장 안 됨: 구글 로그인 필요" : "저장 안 됨: " + (e.message || e), true);
    }
  })();
  await saving;
  saving = null;
}

// ------------------------------------------------------------ 열기·새로 만들기·가져오기·내보내기
async function openProject(kind, p) {
  if (cur && cur.id === p.id && WEBB().hasData()) return go(st.trained ? "train" : "model");   // 이미 연 프로젝트
  await saveNow();
  status("여는 중…");
  try {
    const rec = await store(kind).load(p.id);
    if (!rec || !rec.project) {
      cur = { kind, id: p.id, name: p.name };
      remember(); showCurrent();
      status("아직 저장된 내용이 없음");
      return go("task");
    }
    const r = await WEBB().openRecord(rec.project, rec.data);
    cur = { kind, id: p.id, name: p.name };
    sample = null;
    remember(); showCurrent();
    quietUntil = Date.now() + 3000;
    applyOpened(r);                                           // app.js
    dirty = false; dataDirty = false;
    if (r.notice) onChange("train");                          // 예시 데이터가 바뀌어 학습 결과를 비웠으면 그 상태를 저장 (카드 요약·진행도)
    status("열었음");
    showMessage(`'${p.name}'을(를) 열었음`, r.notice || "", "", true);
  } catch (e) { status("열지 못함", true); showError(e.message !== undefined ? e : { message: String(e) }); }
}
async function startFresh(then) {                        // 새 프로젝트: 지금 작업이 있으면 저장하고 깨끗한 화면으로 (새로 고침)
  await saveNow();
  cur = null;
  sample = null;
  if (WEBB().hasData()) {
    try { sessionStorage.setItem(START, then); } catch (e) { /* 없음 */ }
    forget();
    if (PC()) {
      try { await WEBB().reset(); } catch (e) { return showError(e); }   // 서버에 남은 작업을 비움
    }
    location.reload();
    return;
  }
  showCurrent();
  status("");
  afterStart(then);
}
async function afterStart(then) {
  const m = /^sample:(.*)$/.exec(then || "");
  let o = null;
  try { o = m && JSON.parse(m[1]); } catch (e) { o = null; }
  if (!o) return go("task");
  // [이 데이터로 직접 만들기]: 같은 과제·같은 예시 데이터에 그 모델과 같은 블록·학습 설정 (가중치는 새로), ③ 모델부터
  for (let i = 0; i < 80 && !(st.catalog && st.catalog.length); i++) await new Promise((r) => setTimeout(r, 250));
  const fam = st.catalog.find((f) => f.id === o.family), sub = fam && fam.subtasks.find((s) => s.id === o.subtask);
  if (sub) await chooseTemplate(fam, sub, sub.templates.find((t) => t.id === o.template) || sub.templates[0]);
  go("data");
  if (!(await loadData(Object.assign(dataOptions(), { example: o.example })))) return;
  if (o.graph) { if (st.ed) setGraph(o.graph); else { st.pendingGraph = o.graph; st.fitPending = true; } }
  if (o.settings) applySettings(o.settings);
  go("model");
}
function ownStart() {                                     // ⑤ [이 데이터로 직접 만들기]
  if (!sample || !st.summary) return;
  const sel = sample.selection || {}, settings = Object.assign({}, sample.settings);
  settings.keep_best = !!settings.keep_best;                  // 없으면 끈 채 학습한 것 (화면 기본값을 따르지 않게)
  if (settings.epochs && (phoneW() || matchMedia("(pointer: coarse)").matches)) settings.epochs = Math.min(settings.epochs, 5);   // 폰: 짧게
  startFresh("sample:" + JSON.stringify({ example: st.summary.example || st.dataSrc, family: sel.family || (st.fam && st.fam.id),
    subtask: sel.subtask || (st.sub && st.sub.id), template: sel.template, graph: sample.graph, settings }));
}
async function importFile() {
  const path = await WEBB().pickProject();
  if (!path) return;
  try {
    await saveNow();
    const r = await WEBB().api("/api/project/open", { path });
    const kind = tab === "drive" && S().drive.signedIn() ? "drive" : "local";
    const name = WEBB().openedName() || path.split("/").pop().replace(/\.(blocklearning|dlstudio)$/i, "");
    const p = await store(kind).create(name);
    cur = { kind, id: p.id, name: p.name };
    sample = null;
    remember(); showCurrent();
    applyOpened(r);
    dirty = true; dataDirty = true;
    await saveNow();
    showMessage(`가져왔음: '${name}' (${store(kind).label}에 저장)`, "", "", true);
  } catch (e) { showError(e.message !== undefined ? e : { message: String(e) }); }
}
function canExport() { return PC() ? REMOTE && !!cur : WEBB().hasData(); }   // 설치형: 서버에서 실행할 때 내 PC로 받기
async function exportFile() {
  if (PC()) {
    try { await saveNow(); if (cur) await WEBB().exportFile(cur.id); } catch (e) { showError(e); }
    return;
  }
  try {
    const rec = WEBB().recordBytes(cur ? cur.name : "", { withData: true });
    if (!rec) return showMessage("내보낼 것이 없음", "프로젝트를 열거나 데이터와 모델을 먼저 만드세요");
    const name = (cur ? cur.name : "blocklearning-project").replace(/[\\/:*?"<>|]/g, "_") + ".blocklearning";
    WEBB().download(name, rec.project);
    showMessage(`내려받았음: ${name}`, "데이터 사본·학습 기록까지 들어 있어, 다른 PC의 BlockLearning에서 [파일 가져오기]로 그대로 열 수 있습니다", "", true);
  } catch (e) { showError(e); }
}

// ------------------------------------------------------------ 첫 화면 "내 프로젝트"
const svgI = (d) => `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const ICON = {
  folder: svgI('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'),
  pen: svgI('<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13.5 6.5 4 4"/>'),
  trash: svgI('<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>'),
};
function ensureHome() {
  if ($("step-home")) return;
  const sec = document.createElement("section");
  sec.id = "step-home";
  sec.className = "panel";
  sec.hidden = true;
  sec.innerHTML = `
    <div class="home-top">
      <h1 class="wordmark" aria-label="BlockLearning"><span class="wb">Block</span><i></i><span class="wl">Learning</span></h1>
      <div class="hero-cta">
        <button class="primary lg" id="home-new">＋ 새 프로젝트</button>
        <button class="lg" id="home-video">▶ 사용 영상</button>
        <button class="lg" id="home-guide">사용 설명서 ↗</button>
      </div>
    </div>
    <div class="home-samples">
      <div class="sec-head"><h2>바로 써 보기</h2><span class="grow"></span><span id="home-samples-n" class="sec-n"></span></div>
      <div id="home-samples" class="proj-cards"></div>
    </div>
    <div class="home-projects">
      <div class="sec-head">
        <h2>내 프로젝트</h2>
        ${PC() ? "" : '<div class="tabs home-tabs"><button class="tab" data-kind="local">이 브라우저</button><button class="tab" data-kind="drive">구글 드라이브</button></div>'}
        <span class="grow"></span>
        <button id="home-import">파일 가져오기</button>
        <button id="home-export" hidden>지금 프로젝트 내려받기</button>
      </div>
      <div id="home-where" class="proj-where"></div>
      <div id="home-list" class="proj-cards"></div>
    </div>
    <p class="muted use-note">교육·실험용 도구입니다. 학습 결과를 의료 진단이나 제조 판정 같은 실제 결정에 그대로 쓰지 마세요.${PC() ? "" : ' <a href="privacy.html" target="_blank" rel="noopener">개인정보처리방침</a>'}</p>`;
  document.querySelector("main").prepend(sec);
  sec.querySelectorAll(".tab").forEach((b) => (b.onclick = () => { tab = b.dataset.kind; render(); }));
  $("home-new").onclick = () => startFresh("task");
  $("home-video").onclick = openVideo;
  $("home-guide").onclick = () => window.open(PC() ? GUIDE_URL : "guide.html", "_blank", "noopener");
  $("home-import").onclick = importFile;
  $("home-export").onclick = exportFile;
  const pickSample = (e) => {                             // 바로 써 보기: 한 번 누르면 바로 엶
    const card = e.target.closest("[data-file]");
    if (!card || (e.type === "keydown" && e.key !== "Enter" && e.key !== " ")) return;
    e.preventDefault();
    const item = (samples || []).find((x) => x.file === card.dataset.file);
    if (item) openSample(item);
  };
  $("home-samples").onclick = pickSample;
  $("home-samples").onkeydown = pickSample;
  if ($("btn-own")) $("btn-own").onclick = ownStart;
  $("home-list").onclick = async (e) => {
    const card = e.target.closest("[data-id]");
    if (!card) return;
    const b = e.target.closest("button[data-a]");
    const kind = tab, item = { id: card.dataset.id, name: card.dataset.name };
    try {
      if (!b && selId !== item.id) return selectCard(item.id);   // 처음 누르면 고르기만, 한 번 더 누르면 열기
      if (!b || b.dataset.a === "open") return openProject(kind, item);
      if (b.dataset.a === "rename") {
        const name = prompt("새 이름", item.name);
        if (!name || name.trim() === item.name) return;
        await store(kind).rename(item.id, name.trim());
        if (cur && cur.id === item.id) { cur.name = name.trim(); remember(); showCurrent(); onChange("model"); }
        return render();
      }
      if (b.dataset.a === "remove") {
        const where = kind === "drive" ? "구글 드라이브 휴지통으로 옮깁니다 (드라이브에서 되살릴 수 있음)"
          : `${PC() ? "이 컴퓨터" : "이 브라우저"}에서 지웁니다. 되살릴 수 없습니다`;
        if (!confirm(`'${item.name}'을(를) 지울까요? ${where}.`)) return;
        await store(kind).remove(item.id);
        const last = recall();
        if (last && last.id === item.id) forget();
        if (cur && cur.id === item.id) { cur = null; showCurrent(); status(""); }
        return render();
      }
    } catch (err) { showError(err.message !== undefined ? err : { message: String(err) }); }
  };
}
// ------------------------------------------------------------ 홈 '바로 써 보기': 학습된 모델 (samples/index.json, 웹·설치형이 같은 파일)
let samples = null, samplesLoading = null;
function loadSamples() {
  if (samples) return Promise.resolve(samples);
  if (!samplesLoading) samplesLoading = fetch(WEBB().samples + "index.json", { cache: "no-cache" })
    .then((r) => (r.ok ? r.json() : { samples: [] })).then((j) => (samples = j.samples || []))
    .catch(() => { samplesLoading = null; return []; });
  return samplesLoading;
}
const scoreText = (x) => (x.metric === "r2" ? x.score.toFixed(3) : `${(x.score * 100).toFixed(1)}%`);
const scoreLabel = (x) => (x.metric === "r2" ? "test R²" : "test 정확도");
async function renderSamples() {
  const list = await loadSamples(), el = $("home-samples");
  if (!el) return;
  $("home-samples-n").textContent = String(list.length);
  el.innerHTML = list.map((x) => `<div class="proj-card" role="button" tabindex="0" data-file="${esc(x.file)}">
    <div class="pc-top"><span class="pk">${esc(x.task)}</span><span class="badge">${esc(x.input)}</span></div>
    <div class="pc-main"><span class="pn">${esc(x.name)}</span>${scoreHtml(scoreText(x), scoreLabel(x))}</div></div>`).join("");
}
// 바로 써 보기 모델 열기: ⑤ 추론으로 바로. 연 것만으로는 내 프로젝트에 쌓지 않음 (블록·학습 등이 바뀌면 saveNow가 그 이름으로 새로 만듦)
// 처음 온 사람은 여기서 실행기·모델·예시 데이터를 받느라 오래 걸림: 누른 카드에 받는 중 줄을 보이고, 끝날 때까지 다른 카드는 막음
let sampleOpening = false;
async function openSample(item) {
  if (sample && sample.file === item.file && !cur && WEBB().hasData()) return go("predict");   // 이미 연 모델
  if (sampleOpening) return;
  sampleOpening = true;
  const box = $("home-samples"), card = box && box.querySelector(`[data-file="${CSS.escape(item.file)}"]`);
  if (box) box.classList.add("busy");
  if (card) { card.classList.add("opening"); card.setAttribute("aria-busy", "true"); }
  await new Promise((ok) => requestAnimationFrame(() => setTimeout(ok, 0)));   // 줄을 한 번 그린 뒤 무거운 일 (그려 둔 줄은 합성기가 계속 움직임)
  try { await openSampleNow(item); } finally {
    sampleOpening = false;
    if (box) box.classList.remove("busy");
    if (card) { card.classList.remove("opening"); card.removeAttribute("aria-busy"); }
  }
}
async function openSampleNow(item) {
  await saveNow();
  status("여는 중…");
  try {
    const r = await WEBB().openSample(item);
    cur = null;
    sample = Object.assign({}, item, { sig: sig(r.graph), graph: r.graph, settings: r.train_settings, selection: r.selection });
    quietUntil = Date.now() + 3000;
    applyOpened(r);                                           // app.js
    dirty = false; dataDirty = false;
    status("");
    go("predict");
  } catch (e) { status("열지 못함", true); showError(e.message !== undefined ? e : { message: String(e) }); }
}
// 사용 영상 창: 누를 때만 받아 재생, 닫으면 멈춤
function openVideo() {
  let d = $("video-dialog");
  if (!d) {
    d = document.createElement("div");
    d.id = "video-dialog";
    d.className = "dialog";
    d.innerHTML = `<div class="dialog-box video-box" role="dialog" aria-label="사용 영상">
      <div class="dialog-head"><b>사용 영상</b><button class="x" aria-label="닫기">×</button></div>
      <video src="${PC() ? "/static/" : "src/blocklearning/static/"}demo.webm" poster="${PC() ? "/static/" : "src/blocklearning/static/"}demo.jpg" controls muted playsinline></video></div>`;
    document.body.appendChild(d);
    const close = () => { d.hidden = true; d.querySelector("video").pause(); };
    d.querySelector(".x").onclick = close;
    d.onclick = (e) => { if (e.target === d) close(); };
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !d.hidden) close(); });
  }
  d.hidden = false;
  d.querySelector("video").play().catch(() => {});
}
// 탭을 새로 열 때마다 한 번: 짧은 인사와 사용 설명서 바로가기 (새로 고침에는 다시 띄우지 않음)
const WELCOMED = "blocklearning-welcomed";
function welcome() {
  try { if (sessionStorage.getItem(WELCOMED)) return; sessionStorage.setItem(WELCOMED, "1"); } catch (e) { return; }
  const d = document.createElement("div");
  d.id = "welcome-dialog";
  d.className = "dialog";
  d.innerHTML = `<div class="dialog-box welcome-box" role="dialog" aria-label="환영합니다">
    <div class="dialog-head"><b>반갑습니다!</b><button class="x" aria-label="닫기">×</button></div>
    <p>BlockLearning은 코딩 없이 블록을 이어 딥러닝 모델을 만들고 학습해 볼 수 있는 곳이에요. 처음이시라면 학습된 모델을 바로 써 보거나 사용 설명서와 함께 시작해 보세요.</p>
    <div class="welcome-cta"><button class="primary" id="welcome-try">바로 써 보기</button><button id="welcome-guide">사용 설명서 보기 ↗</button><button id="welcome-close">둘러보기</button></div></div>`;
  document.body.appendChild(d);
  const close = () => { d.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  d.querySelector(".x").onclick = close;
  $("welcome-close").onclick = close;
  $("welcome-guide").onclick = () => { $("home-guide").click(); close(); };
  $("welcome-try").onclick = async () => {                 // 바로 써 보기 목록의 첫 모델
    close();
    const list = await loadSamples();
    if (list.length) openSample(list[0]);
  };
  d.onclick = (e) => { if (e.target === d) close(); };
  document.addEventListener("keydown", onKey);
  $("welcome-try").focus();
}
async function render() {
  ensureHome();
  renderSamples();
  document.querySelectorAll("#step-home .tab").forEach((b) => b.classList.toggle("active", b.dataset.kind === tab));
  $("home-export").hidden = !canExport();
  const where = $("home-where"), list = $("home-list"), last = recall();
  list.innerHTML = "";
  if (tab === "drive") {
    const dv = S().drive;
    if (!dv.available()) {
      where.innerHTML = `<p class="muted">구글 드라이브 저장은 준비 중입니다. 지금은 '이 브라우저'에 저장됩니다.</p>`;
      return;
    }
    if (!dv.signedIn()) {
      where.innerHTML = `<p>구글 계정으로 로그인하면 <b>내 드라이브/BlockLearning/</b> 아래 프로젝트마다 폴더를 만들어 저장합니다. 다른 PC에서도 같은 계정으로 이어서 할 수 있습니다.</p>
        <p class="muted">권한은 "BlockLearning이 만든 파일만"(drive.file)입니다. 다른 드라이브 파일·메일·계정 정보는 볼 수 없습니다. 데이터 사본이 본인 드라이브에 올라가니, 회사·의료 데이터는 규정을 확인하세요.</p>
        <button class="primary" id="proj-login">구글로 로그인</button> <a href="privacy.html" target="_blank" rel="noopener">개인정보처리방침</a>`;
      $("proj-login").onclick = async () => {
        try { await dv.signIn(""); render(); if (dirty) saveNow(); }
        catch (e) { showError({ message: e.message }); }
      };
      return;
    }
    where.innerHTML = `<p class="muted">구글 드라이브에 연결됨 (내 드라이브/BlockLearning/). 1시간이 지나면 다시 로그인을 묻습니다. <button id="proj-logout">로그아웃</button></p>`;
    $("proj-logout").onclick = () => { dv.signOut(); render(); };
  } else where.innerHTML = "";
  list.innerHTML = `<p class="muted">불러오는 중…</p>`;
  try {
    const items = await store(tab).list();
    if (PC()) where.innerHTML = `<p class="muted">저장 폴더: <code>${esc(WEBB().dir())}</code></p>`;
    list.innerHTML = items.length ? items.map((p) => {
      const recent = last && last.id === p.id;
      const m = metaParts(p.meta);
      return `<div class="proj-card${selId === p.id ? " sel" : ""}" data-id="${esc(p.id)}" data-name="${esc(p.name)}" data-meta="${esc(p.meta || "")}" data-steps="${esc(p.steps || "")}">
        <div class="pc-top"><span class="pk">${esc([m.task, day(p.updated)].filter(Boolean).join(" · "))}</span>${recent ? '<span class="badge">최근</span>' : ""}
          <span class="pa"><button data-a="rename" class="ghost icon" title="이름 바꾸기" aria-label="이름 바꾸기">${ICON.pen}</button><button data-a="remove" class="ghost danger icon" title="지우기" aria-label="지우기">${ICON.trash}</button></span></div>
        <div class="pc-main"><span class="pn" title="${esc(p.name)}">${esc(shortName(p.name, m.task))}</span>${scoreHtml(m.score, m.label)}</div></div>`;
    }).join("") : `<div class="empty"><span class="fi">${ICON.folder}</span><b>아직 프로젝트가 없습니다</b>
      <span>데이터를 넣으면 자동으로 저장됩니다.</span></div>`;
  } catch (e) { list.innerHTML = `<p class="bad">${esc(e.message || e)}</p>`; }
}
// 프로젝트 카드 고르기: 처음 누르면 고르기만 (테두리), 같은 카드를 한 번 더 누르면 열기, 빈 곳을 누르면 고르기 풀기
let selId = null;
function selectCard(id) {
  selId = id;
  document.querySelectorAll("#home-list .proj-card").forEach((c) => c.classList.toggle("sel", c.dataset.id === id));
  const card = id && document.querySelector(`#home-list .proj-card[data-id="${CSS.escape(id)}"]`);
  const y0 = card ? card.getBoundingClientRect().top : 0;
  if (card && !(cur && cur.id === id)) paintSteps(stepsOf(card));   // 열지 않은 프로젝트: 저장해 둔 진행
  else markSteps();                                                   // 지금 연 프로젝트 (또는 고르지 않음): 지금 상태
  showSteps();
  if (card) {                                             // 폰: 위에 단계 줄이 새로 생겨 목록이 밀리면 그만큼 되돌림 (한 번 더 누를 때 같은 카드가 손가락 아래에)
    const dy = card.getBoundingClientRect().top - y0;
    if (Math.abs(dy) > 1) (card.closest("main") || document.scrollingElement).scrollBy(0, dy);
  }
}
// 왼쪽 '만들기' 흐름(과제~예측): 내 프로젝트 화면에서는 프로젝트를 골랐을 때만, 다른 단계에서는 늘
function showSteps() {
  showCurrent();
  if (st.step !== "home") markSteps();                    // 홈에서 고른 카드의 진행으로 칠한 것은 단계로 가면 지금 상태로 되돌림
  const show = st.step !== "home" || !!selId;
  document.querySelectorAll("#steps .nav-label, #steps .step:not(.home-step)").forEach((el) => (el.style.display = show ? "" : "none"));
  $("steps").classList.toggle("only-home", !show);              // 폰: 집 단추만 남으면 단계 줄을 통째로 숨김 (위 프로젝트 이름이 같은 일)
}
// 고른 프로젝트가 지금 연 것과 다르면, 만들기 단계를 누를 때 그 프로젝트를 먼저 열고 그 단계로
document.addEventListener("click", async (e) => {
  const b = e.target.closest("#steps .step:not(.home-step)");
  if (!b || st.step !== "home" || !selId || (cur && cur.id === selId)) return;
  const card = document.querySelector(`#home-list .proj-card[data-id="${CSS.escape(selId)}"]`);
  if (!card) return;
  e.stopImmediatePropagation();
  e.preventDefault();
  await openProject(tab, { id: card.dataset.id, name: card.dataset.name });
  if (cur && cur.id === card.dataset.id) go(b.dataset.step);
}, true);
document.addEventListener("click", (e) => {
  if (selId && !e.target.closest("#home-list .proj-card")) selectCard(null);
});
function home(fromHistory = false) {
  ensureHome();
  if (cur) tab = cur.kind;
  selId = null;                                             // 홈: 아무것도 고르지 않은 채 (작업하던 프로젝트는 메모리에 남아 다시 열면 바로)
  go("home", fromHistory === true);                       // 단추로 부르면 이벤트가 들어오므로 true일 때만
  render();
}

// ------------------------------------------------------------ 시작
async function init() {
  for (const id of ["btn-open", "btn-save"]) if ($(id)) $(id).hidden = true;       // 웹은 첫 화면 '내 프로젝트'로
  const box = document.createElement("div");                       // 사이드바 위: 지금 프로젝트 (누르면 첫 화면)
  box.className = "proj-switch";
  box.innerHTML = `<div class="ps-label">프로젝트</div><button id="btn-projects" class="proj-btn"></button><span id="proj-status" class="proj-status"></span>`;
  document.querySelector(".brand").after(box);
  const b = $("btn-projects");
  b.onclick = home;
  const nav = $("steps"), hb = document.createElement("button");     // 단계 줄 맨 앞: 첫 화면
  hb.className = "step home-step";
  hb.dataset.step = "home";
  hb.innerHTML = `<span class="n"><svg viewBox="0 0 20 20" width="15" height="15" aria-hidden="true"><path d="M3 9.5 10 3.5l7 6V17H12.5v-4.5h-5V17H3z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg></span><span class="sl">내 프로젝트<small>열기·새로 만들기</small></span>`;
  hb.onclick = home;
  nav.prepend(hb);
  document.querySelector(".brand").onclick = home;
  ensureHome();
  showCurrent();
  WEBB().onChange(onChange);
  window.addEventListener("beforeunload", (e) => { if (dirty) { saveNow(); e.preventDefault(); e.returnValue = ""; } });
  let then = "";
  try { then = sessionStorage.getItem(START) || ""; sessionStorage.removeItem(START); } catch (e) { /* 없음 */ }
  if (then) { await WEBB().ready; afterStart(then); return; }
  const q = new URLSearchParams(location.search), job = q.get("label");   // 데이터 준비 [학습 데이터로 쓰기]: 새 프로젝트로 그 정답을 불러옴
  if (job) {                                               // (웹: 보관함 작업 id, 설치형: 작업 파일 경로)
    await WEBB().ready;
    if (PC() && (st.summary || st.sub)) {                   // 설치형: 서버에 남은 작업은 그 프로젝트에 두고 비운 뒤 다시 (주소는 그대로)
      try { await WEBB().reset(); } catch (e) { return showError(e); }
      location.reload();
      return;
    }
    history.replaceState(null, "", location.pathname);
    for (let i = 0; i < 80 && !(st.catalog && st.catalog.length); i++) await new Promise((r) => setTimeout(r, 250));
    go("data");
    await loadData(Object.assign(dataOptions(), { label_job: job, confirmed_only: q.get("confirmed") === "1" }));
    return;
  }
  if (PC()) return resume();
  const last = recall();
  tab = last ? last.kind : "local";
  home();
  welcome();
}

// 설치형: 화면을 새로 고쳐도 서버에 남은 작업은 그대로 (app.js가 이어서 보임). 그 작업이 저장한 프로젝트면 계속 거기에 저장
async function resume() {
  home();
  welcome();
  try {
    await WEBB().ready;
    const r = await WEBB().current();
    const p = r.current && r.items.find((x) => x.id === r.current);
    if (p) { cur = { kind: "local", id: p.id, name: p.name }; remember(); showCurrent(); }
    if (st.step === "home") render();
  } catch (e) { /* 첫 화면은 그대로 */ }
}

window.DLProjects = { init, saveNow, current: () => cur, home, startNew: startFresh, showSteps };
})();
