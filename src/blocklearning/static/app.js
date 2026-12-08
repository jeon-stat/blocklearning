// BlockLearning 화면: 단계 ①과제 → ②데이터 → ③모델 → ④학습(내보내기). 계산은 모두 로컬 Python(API)에서.
"use strict";

const $ = (id) => document.getElementById(id);
const F = StudioGraph;
const WEB = !!window.DLS_WEB;
const pathVal = (id) => (($(id).dataset.path || $(id).value) || "").trim();   // 웹: 칸에는 고른 이름, 실제 위치는 data-path                          // 웹 버전(GitHub Pages): 계산을 브라우저 안(web.js)에서
const st = { step: "data", summary: null, ed: null, graph: null, checked: null, graphJson: "", trainedJson: "", defaults: [],
  trained: false, trainJob: null, checkTimer: null, checkSeq: 0,
  catalog: [], fam: null, sub: null, tpl: null };
const inputKind = () => (st.summary && st.summary.image ? "image" : st.sub && st.sub.input !== "audio" ? st.sub.input : "timeseries");   // 소리는 모델 쪽에서 시계열 (멜 칸 = 채널)
const isAudio = () => !!(st.summary && st.summary.audio);
// ------------------------------------------------------------ 소리: 스펙트로그램·파형 그림과 듣기 단추 (재생은 audio.js)
// 값은 멜 칸(채널)이 먼저 펼친 dB (멜 0 = 가장 낮은 소리). 그림은 위아래를 뒤집어 높은 소리가 위로 (그리기는 audio.js, 데이터 준비와 같음)
const specURL = (vals, H, W, tone = "ink", sal = null) => DLAudio.specURL(vals, H, W, tone, sal);
const cssLen = (v) => (typeof v === "number" ? v + "px" : v);
function specPic(vals, H, W, w, h, o = {}) {              // o: {key (듣기), tone, sal (어디를 봤나), axes (주파수·시간 눈금)}
  const sp = `<span class="spec"${o.key ? ` data-snd="${esc(o.key)}"` : ""} style="width:${cssLen(w)};height:${cssLen(h)}"><img src="${specURL(vals, H, W, o.tone, o.sal)}" alt=""><i class="playhead"></i></span>`;
  const a = st.summary && st.summary.audio;
  if (!o.axes || !a) return sp;
  const mel = (f) => 2595 * Math.log10(1 + f / 700), m0 = mel(a.fmin), m1 = mel(a.fmax);
  const fq = [8000, 4000, 2000, 1000, 0].filter((f) => f <= a.fmax).map((f) =>
    `<span style="top:${(100 * (1 - Math.max(0, mel(f) - m0) / (m1 - m0))).toFixed(1)}%">${f ? f / 1000 + "k" : "0 Hz"}</span>`).join("");
  const t = (v) => Number(v.toFixed(2));
  return `<div class="spec-ax"><div class="fq" style="height:${cssLen(h)}">${fq}</div>${sp}` +
    `<div class="tm"><span>0</span><span>${t(a.seconds / 2)}</span><span>${t(a.seconds)}초</span></div></div>`;
}
function wavePic(env, w, h, key, color = "#334155") {      // 파형: 구간마다 |값|의 최대 (위아래 대칭)
  return `<span class="spec wave"${key ? ` data-snd="${esc(key)}"` : ""} style="width:${cssLen(w)};height:${h}px"><img src="${DLAudio.waveURL(env, h, color)}" alt=""><i class="playhead"></i></span>`;
}
const sndBtn = (key, small) => `<button type="button" class="snd${small ? " sm" : ""}" data-snd="${esc(key)}" aria-label="듣기">${window.DLAudio ? DLAudio.ICON.spk : ""}</button>`;
// 그림: 펼친 값(또는 [H][W]) → 칸마다 색. 흑백은 H·W개, 컬러는 채널이 먼저 (R 전체, G 전체, B 전체). 밝기는 그림 안의 최소~최대
function pixelRGB(vals, H, W) {
  const flat = Array.isArray(vals[0]) ? vals.flat(Infinity) : vals, n = H * W, color = flat.length >= 3 * n;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < (color ? 3 * n : n); i++) { if (flat[i] < lo) lo = flat[i]; if (flat[i] > hi) hi = flat[i]; }
  if (hi - lo < 1e-12) hi = lo + 1;
  const v = (i) => Math.round((255 * (flat[i] - lo)) / (hi - lo));          // 실제 밝기 그대로 (값이 클수록 밝게)
  return (i) => (color ? [v(i), v(n + i), v(2 * n + i)] : [v(i), v(i), v(i)]);
}
function svgImage(vals, H, W, cell = 6) {
  if (H * W > 1024) return `<img src="${grayURL(vals, H, W)}" width="${W * cell}" height="${H * cell}" class="img" style="image-rendering:pixelated" alt="">`;
  const px = pixelRGB(vals, H, W);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W * cell}" height="${H * cell}" class="img" shape-rendering="crispEdges">`;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const [r, g, b] = px(y * W + x);
    s += `<rect x="${x}" y="${y}" width="1" height="1" fill="rgb(${r},${g},${b})"/>`;
  }
  return s + `</svg>`;
}

// 객체 탐지 그림: 흑백 그림 위에 정답(점선)·모델이 찾은 상자(실선, 점수) — 상자는 [클래스 번호, (점수,) x, y, w, h] 0–1 비율
const DET_COLORS = ["#e11d48", "#2563eb", "#16a34a", "#d97706", "#1f5fd1", "#0891b2", "#db2777", "#65a30d"];
const TASK_NAME = { generation: "생성", multi: "여러 정답", classification: "분류", regression: "회귀", detection: "객체 탐지", forecast: "시계열 예측", anomaly: "이상 탐지",
  segmentation: "구간 분할" };
const SEG_COLORS = ["#4d7c0f", "#1f5fd1", "#14b8a6", "#f97316", "#e11d48", "#a855f7", "#22c55e", "#eab308", "#0ea5e9", "#78716c"];   // 상태 0은 회색이 아닌 색 (정답 없음 SEG_NONE과 헷갈리지 않게, tablework.js와 같음)
const SEG_NONE = "#e3e6eb";                               // 정답 없는 시점 (상태 −1)
function segStrip(states, w = 240, h = 9) {              // 시점마다 상태 → 색 띠 (같은 상태가 이어지면 한 칸)
  const L = states.length;
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="seg-strip">`;
  for (let i = 0, j = 0; i < L; i = j) {
    while (j < L && states[j] === states[i]) j++;
    s += `<rect x="${((i * w) / L).toFixed(2)}" y="0" width="${(((j - i) * w) / L).toFixed(2)}" height="${h}" fill="${states[i] < 0 ? SEG_NONE : SEG_COLORS[states[i] % SEG_COLORS.length]}"/>`;
  }
  return s + "</svg>";
}
const segLegend = (names, none) => `<p class="muted fc-legend">${names.map((n, k) => `<span style="color:${SEG_COLORS[k % SEG_COLORS.length]}">■</span>&nbsp;${esc(n)}`).join(" · ")}` +
  (none ? ` · <span style="color:${SEG_NONE}">■</span>&nbsp;정답&nbsp;없음` : "") + `</p>`;   // 색 네모와 이름이 줄 끝에서 떨어지지 않게
const segHasNone = (rows) => rows.some((r) => r && r.some((v) => v < 0));
// 성적 글자: 정확도·mAP는 %, R²·AUC는 0–1, 복원 오차는 그대로 (낮을수록 좋음)
function metricText(name, v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  if (name === "mean") return "평균 " + v.toFixed(3);
  if (name === "r2") return "R² " + v.toFixed(3);
  if (name === "auc") return "AUC " + v.toFixed(3);
  if (name === "recon") return "복원 오차 " + Number(v.toPrecision(3));
  return (name === "map50" ? "mAP@0.5 " : "정확도 ") + pct(v);
}
// 여러 줄 그래프: series [{v: 값들, x0: 시작 위치, color, dash, width}] — 모두 같은 눈금, cut: 세로 점선 위치
function svgSeries(series, w = 300, h = 90, cut = null, bands = null, bandMax = null) {
  const all = series.flatMap((s) => s.v), n = Math.max(...series.map((s) => (s.x0 || 0) + s.v.length));
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const X = (i) => 3 + (i / Math.max(1, n - 1)) * (w - 6), Y = (v) => 3 + (1 - (v - lo) / (hi - lo)) * (h - 6);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="series">`;
  if (bands) { const m = bandMax || Math.max(...bands) || 1; bands.forEach((b, i) => (s += `<rect x="${X(i) - (w - 6) / n / 2}" y="0" width="${(w - 6) / n + 0.3}" height="${h}" fill="rgba(239,68,68,${(0.6 * b / m).toFixed(3)})"/>`)); }
  if (cut !== null) s += `<line x1="${X(cut - 0.5)}" y1="0" x2="${X(cut - 0.5)}" y2="${h}" stroke="#cbd5e1" stroke-dasharray="3 3"/>`;
  for (const sr of series) {
    const pts = sr.v.map((v, i) => `${X((sr.x0 || 0) + i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
    s += `<polyline fill="none" stroke="${sr.color}" stroke-width="${sr.width || 1.4}"${sr.dash ? ` stroke-dasharray="${sr.dash}"` : ""} points="${pts}"/>`;
  }
  return s + `</svg>`;
}
const FC_COLORS = { hist: "#64748b", y: "#0f172a", pred: "#1f5fd1", naive: "#f97316" };
function grayURL(vals, H, W) {                          // 펼친 값(흑백·컬러) → PNG 주소 (칸마다 rect보다 훨씬 가벼움)
  const px = pixelRGB(vals, H, W);
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d"), im = g.createImageData(W, H);
  for (let i = 0; i < W * H; i++) {
    const [r, gg, b] = px(i);
    im.data[i * 4] = r; im.data[i * 4 + 1] = gg; im.data[i * 4 + 2] = b;
    im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return c.toDataURL();
}
function detImage(vals, H, W, px, gts, preds, classes, minScore = 0.5) {
  const fs = Math.max(4.5, W / 12), col = (k) => DET_COLORS[k % DET_COLORS.length];
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${px}" height="${Math.round((px * H) / W)}" class="img det-img" role="img">` +
    `<image href="${grayURL(vals, H, W)}" width="${W}" height="${H}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
  for (const [k, x, y, w, h] of gts || [])
    s += `<rect x="${x * W}" y="${y * H}" width="${w * W}" height="${h * H}" fill="none" stroke="${col(k)}" stroke-width="1.6" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"><title>정답: ${esc(classes[k])}</title></rect>`;
  for (const [k, sc, x, y, w, h] of (preds || []).filter((p) => p[1] >= minScore)) {
    const label = `${classes[k]} ${Math.round(sc * 100)}%`;
    const tw = [...label].reduce((a, ch) => a + (ch.charCodeAt(0) > 255 ? 1 : 0.6), 0) * fs;   // 글자 폭 어림 (한글 1, 나머지 0.6)
    const ty = y * H > fs + 1 ? y * H - 1.5 : Math.min(H - 1, (y + h) * H + fs);
    const right = x * W + tw > W;                                  // 오른쪽 끝을 넘으면 상자 오른쪽 끝에 맞춤
    s += `<rect x="${x * W}" y="${y * H}" width="${w * W}" height="${h * H}" fill="${col(k)}" fill-opacity=".12" stroke="${col(k)}" stroke-width="2.2" vector-effect="non-scaling-stroke"><title>찾음: ${esc(label)}</title></rect>` +
      `<text x="${right ? Math.min(W - 0.5, (x + w) * W) : x * W + 0.5}" y="${ty}" font-size="${fs}" fill="${col(k)}" class="det-text"${right ? ' text-anchor="end"' : ""}>${esc(label)}</text>`;
  }
  return s + `</svg>`;
}
function detLegend(classes, withPred = true) {
  return `<div class="det-legend">${classes.map((c, k) => `<span><i style="--c:${DET_COLORS[k % DET_COLORS.length]}"></i>${esc(c)}</span>`).join("")}` +
    `<span class="muted">점선 = 정답${withPred ? " · 실선 = 모델이 찾은 상자 (점수)" : ""}</span></div>`;
}

// ------------------------------------------------------------ 공통
async function api(path, body) {
  if (WEB) return window.DLS_WEB.api(path, body);
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({ error: { message: `응답을 읽을 수 없음 (${r.status})` } }));
  if (!r.ok) throw j.error || { message: `오류 ${r.status}` };
  if (window.DLS_PC) window.DLS_PC.after(path, body, j);   // 설치형 '내 프로젝트' 자동 저장 (pc.js)
  return j;
}

// ------------------------------------------------------------ 설치형: 브라우저로 고른 파일을 BlockLearning을 실행한 컴퓨터로 올림
// (서버에서 실행하고 내 PC 브라우저로 볼 때, 내 PC의 파일을 서버에 두는 방법. 받은 위치를 경로 칸에 넣음)
function pickLocal(opts) {
  return new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    if (opts.accept) inp.accept = opts.accept;
    if (opts.dir) { inp.webkitdirectory = true; inp.multiple = true; }
    inp.onchange = () => resolve(Array.from(inp.files || []));
    inp.click();
  });
}
async function uploadFiles(files, onStep) {             // → 올린 파일 경로 (폴더면 폴더 경로)
  const batch = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join("");
  let last = null;
  for (let i = 0; i < files.length; i++) {
    const f = files[i], rel = f.webkitRelativePath || f.name;
    if (onStep) onStep(i + 1, files.length);
    const r = await fetch(`/api/upload?batch=${batch}&rel=${encodeURIComponent(rel)}`,
      { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: f });
    const j = await r.json().catch(() => ({ error: { message: `올리지 못함 (${r.status})` } }));
    if (!r.ok) throw j.error || { message: `올리지 못함 (${r.status})` };
    last = j;
  }
  return files[0].webkitRelativePath ? last.top : last.path;
}
async function pickUpload(opts, btn) {                   // 고르고 올리기 → 경로 (안 고르면 "")
  const files = await pickLocal(opts);
  if (!files.length) return "";
  const label = btn ? btn.textContent : "";
  try { return await uploadFiles(files, (i, n) => { if (btn && n > 1) btn.textContent = `올리는 중 ${i}/${n}`; }); }
  finally { if (btn) btn.textContent = label; }
}
let REMOTE = false;                                      // SSH로 접속한 서버에서 실행: 저장한 파일을 내 PC로도 받음
function fetchBack(files) {
  if (!REMOTE) return;
  for (const f of files || []) {
    const a = document.createElement("a");
    a.href = `/api/download?path=${encodeURIComponent(f)}`;
    a.download = f.split(/[\\/]/).pop();
    document.body.append(a);
    a.click();
    a.remove();
  }
}
function localSetup() {
  const picks = [                                         // [경로 칸, 고르기 설정, 고른 뒤 누를 단추]
    ["csv-path", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, "btn-csv"], ["folder-path", { dir: true }, "btn-folder"],
    ["series-path", { dir: true }, "btn-series-scan"], ["series-label-file", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, ""], ["folder-label-file", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, ""],
    ["predict-path", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, "btn-predict-csv"], ["predict-folder", { dir: true }, "btn-predict-folder"],
    ["predict-series", { dir: true }, "btn-predict-series"], ["audio-path", { dir: true }, "btn-audio"], ["predict-audio", { dir: true }, "btn-predict-audio"],
  ];
  for (const [id, opts, then] of picks) {
    const el = $(id);
    if (!el) continue;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "pick";
    b.textContent = opts.dir ? "폴더 고르기" : "파일 고르기";
    b.onclick = async () => {
      try {
        const p = await pickUpload(opts, b);
        if (!p) return;
        el.value = p;
        el.dispatchEvent(new Event("change"));
        if (then && $(then)) $(then).click();
      } catch (e) { showError(e); }
    };
    el.after(b);
  }
  $("amp-wrap").hidden = false;                           // 혼합 정밀도는 설치형(NVIDIA GPU)에서만
  api("/api/device").then((d) => {                       // 학습 장치: GPU 이름 또는 CPU
    REMOTE = !!d.remote;
    const sel = $("device");
    if (!sel) return;
    const auto = sel.querySelector('option[value="auto"]'), gpu = sel.querySelector('option[value="cuda"]');
    const gs = d.gpus || [], many = gs.length > 1;
    const mem = (g) => (g.used_gb === null || g.used_gb === undefined ? "" : ` · ${g.used_gb}/${g.total_gb}GB 사용 중`);
    if (auto) auto.textContent = d.gpu ? `자동 (GPU${many ? " " + d.auto : ""}: ${d.name})` : "자동 (CPU, GPU 없음)";
    if (gpu) gpu.disabled = !d.gpu;
    if (gpu && many) {                                    // GPU가 여럿 (공용 서버): 번호마다 고르게
      for (const g of gs) sel.add(new Option(`GPU ${g.index}: ${g.name}${mem(g)}`, `cuda:${g.index}`));
      gpu.remove();
    }
  }).catch(() => {});
}

let msgTimer = null;
// 데이터가 없을 때 ③·④·⑤는 내용 대신 안내 화면. 사이드바에는 아직 못 쓰는 단계를 흐리게
function renderEmpty() {
  const none = !st.summary;
  for (const s of ["model", "train", "predict"]) {
    const sec = $("step-" + s);
    if (sec) sec.classList.toggle("is-empty", none);
  }
  const lock = { model: none, train: none, predict: none || !st.trained };
  document.querySelectorAll(".step[data-step]").forEach((b) => {
    const why = lock[b.dataset.step];
    b.classList.toggle("locked", !!why);
    if (b.dataset.step in lock) b.title = !why ? "" : none ? "먼저 ② 데이터를 넣으세요" : "먼저 ④에서 학습하세요";
  });
  $("btn-next-data").disabled = none;                     // ② [다음]은 늘 보이고, 데이터를 넣기 전에는 누를 수 없음
}
document.addEventListener("click", (e) => {               // 안내 화면의 단추
  const b = e.target.closest(".empty-step [data-go]");
  if (b) go(b.dataset.go);
});
function hideMessage() { clearTimeout(msgTimer); $("message").hidden = true; }
function showMessage(msg, hint = "", detail = "", ok = false) {
  $("message").hidden = false;
  clearTimeout(msgTimer);                                // 떠 있는 알림: 성공 알림은 잠시 뒤 저절로 닫힘 (오류는 닫을 때까지)
  if (ok) msgTimer = setTimeout(() => ($("message").hidden = true), 4000);
  $("message").classList.toggle("ok", ok);
  $("msg-text").textContent = msg;
  $("msg-hint").textContent = hint ? "→ " + hint : "";
  $("msg-detail-box").hidden = !detail;
  $("msg-detail").textContent = detail || "";
}
const showError = (e) => showMessage(e.message || String(e), e.hint || "", e.detail || "");
$("msg-close").onclick = () => ($("message").hidden = true);

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (v) => (v === null || v === undefined ? "-" : (v * 100).toFixed(1) + "%");
const kv = (rows) => rows.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${v}</div>`).join("");

// ------------------------------------------------------------ 그림 (SVG)
function pathOf(vals, x0, y0, w, h) {
  if (!vals.length) return "";
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  return vals.map((v, i) => `${(x0 + (i / Math.max(1, vals.length - 1)) * w).toFixed(1)},${(y0 + h - ((v - lo) / (hi - lo)) * h).toFixed(1)}`).join(" ");
}
function svgLine(vals, w = 240, h = 50, color = "#1f5fd1") {
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}"><polyline fill="none" stroke="${color}" stroke-width="1.3" points="${pathOf(vals, 2, 2, w - 4, h - 4)}"/></svg>`;
}
const CH_COLORS = ["#1f5fd1", "#64748b", "#d97706", "#db2777", "#0d9488", "#65a30d"];
function svgChannels(vals, C, w = 240, h = 50) {           // 여러 채널 (채널이 먼저 이어 붙은 값): 채널마다 한 줄씩 위아래로, 저마다 눈금
  if (!C || C < 2) return svgLine(vals, w, h);
  const L = vals.length / C, hh = Math.max(18, Math.round(h / C * 1.2));
  return `<div class="ch-stack">${Array.from({ length: C }, (_, c) => svgLine(vals.slice(c * L, (c + 1) * L), w, hh, CH_COLORS[c % CH_COLORS.length])).join("")}</div>`;
}
const chLegend = (names) => (names && names.length > 1
  ? `<p class="muted fc-legend">${names.map((n, c) => `<span style="color:${CH_COLORS[c % CH_COLORS.length]}">━</span> ${esc(n)}`).join(" · ")}</p>` : "");
function svgStrips(rows, w = 300, color = "#6b6b66") {
  const n = Math.min(rows.length, 16), sh = 9, h = n * sh + 4;
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">`;
  for (let c = 0; c < n; c++) s += `<polyline fill="none" stroke="${color}" stroke-width="1" points="${pathOf(rows[c], 2, 2 + c * sh, w - 4, sh - 2)}"/>`;
  return s + `</svg>` + (rows.length > n ? `<div class="shape">… 채널 ${rows.length - n}개 더</div>` : "");
}
function svgBars(vals, w = 300, h = 46, labels = null, color = "#8f8f8a") {
  const n = vals.length, bw = Math.max(2, Math.min(28, (w - 4) / n - 2));
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const base = 2 + (h - 16) * (hi / span);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">`;
  vals.forEach((v, i) => {
    const x = 2 + i * (bw + 2), y = v >= 0 ? base - (v / span) * (h - 16) : base, hh = Math.abs(v / span) * (h - 16);
    s += `<rect x="${x}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1, hh).toFixed(1)}" fill="${color}"/>`;
    if (labels) s += `<text x="${x + bw / 2}" y="${h - 2}" font-size="10" text-anchor="middle" fill="#6b7280">${esc(labels[i])}</text>`;
  });
  return s + `</svg>`;
}

function svgScatter(y, pred, w = 300, h = 260) {       // 회귀: 가로 = 실제, 세로 = 예측, 대각선 = 완벽
  const L = 46, B = 34, T = 8, R = 8, all = y.concat(pred);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const px = (v) => L + ((v - lo) / (hi - lo)) * (w - L - R), py = (v) => h - B - ((v - lo) / (hi - lo)) * (h - B - T);
  const f = (v) => Number(v.toPrecision(3));
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="scatter">` +
    `<rect x="${L}" y="${T}" width="${w - L - R}" height="${h - B - T}" fill="#fbfbfc" stroke="#e3e6eb"/>` +
    `<line x1="${px(lo)}" y1="${py(lo)}" x2="${px(hi)}" y2="${py(hi)}" stroke="#9aa3af" stroke-dasharray="4 3"/>`;
  y.forEach((v, i) => (s += `<circle cx="${px(v).toFixed(1)}" cy="${py(pred[i]).toFixed(1)}" r="2.6" fill="#1f5fd1" fill-opacity=".55"/>`));
  s += `<text x="${L}" y="${h - 18}" font-size="11" fill="#6b7280">${f(lo)}</text><text x="${w - R}" y="${h - 18}" font-size="11" text-anchor="end" fill="#6b7280">${f(hi)}</text>` +
    `<text x="${(L + w) / 2}" y="${h - 4}" font-size="12" text-anchor="middle" fill="#1d2330">실제 값</text>` +
    `<text x="12" y="${(h - B) / 2}" font-size="12" text-anchor="middle" fill="#1d2330" transform="rotate(-90 12 ${(h - B) / 2})">예측 값</text>`;
  return s + `</svg>`;
}
function renderScatter(el, sc, mae, caption) {
  if (!sc) return ($(el).innerHTML = "");
  $(el).innerHTML = `<div class="scatter-box">${svgScatter(sc.y, sc.pred)}<div class="cm-cap">${esc(caption)} · 점이 점선(예측 = 실제)에 가까울수록 정확 · ` +
    `평균 오차(MAE) ${mae === null || mae === undefined ? "-" : Number(mae.toPrecision(4))}</div></div>`;
}

// ------------------------------------------------------------ 단계 이동
// 단계 이동은 브라우저 기록에도 남김: 뒤로·앞으로 가기(마우스 옆 단추·휴대폰 뒤로 밀기)가 사이트를 떠나지 않고 단계를 오감.
// 주소는 그대로 (새로 고치면 처음 화면부터). fromHistory: 뒤로·앞으로 가기로 온 것이라 기록을 더하지 않음
function go(step, fromHistory = false) {
  if (!$("step-" + step)) step = "task";
  if (window.DLAudio) DLAudio.stop();
  if (st.recJob) st.recJob.cancel();
  st.step = step;
  if (step === "train") renderLoss();                       // 손실 칩의 블록 목록은 지금 모델에서
  setTimeout(() => {                                         // 좁은 화면: 단계 줄이 가로로 밀리면 지금 단계가 보이게
    const s = document.querySelector("#steps .step.active"), bar = $("steps");
    if (s && bar && bar.scrollWidth > bar.clientWidth) bar.scrollLeft = s.offsetLeft - bar.offsetLeft - 8;
  }, 0);
  if (!fromHistory) {
    try {
      const h = history.state && history.state.dls;
      if (!h) history.replaceState({ dls: step }, "");       // 처음 화면: 지금 칸을 씀 (뒤로 한 번 더면 사이트를 떠남)
      else if (h !== step) history.pushState({ dls: step }, "");
    } catch (e) { /* 기록을 못 쓰는 환경 */ }
  }
  document.querySelectorAll("main > .panel").forEach((el) => (el.hidden = el.id !== "step-" + step));
  document.querySelectorAll(".step").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
  renderEmpty();
  if (step !== "model") { sheet("palette", false); sheet("side", false); if (st.ed) st.ed.cancelMode(); }   // ③ 폰 판·놓기 상태는 ③ 안에서만
  if (step === "model" && st.summary) { ensureEditor(); if (st.fitPending) fitSoon(); }   // 데이터가 없으면 편집기 대신 안내 (모양을 정할 수 없음)
  if (step === "predict") renderPredictStep();
  window.scrollTo(0, 0);
  const mainEl = document.querySelector("main");          // 사이드바 틀에서는 main이 스크롤됨
  if (mainEl) mainEl.scrollTop = 0;
  if (window.DLProjects && window.DLProjects.showSteps) window.DLProjects.showSteps();   // 웹: 만들기 흐름 보이기·숨기기
}
window.addEventListener("popstate", (e) => {
  const step = e.state && e.state.dls;
  if (!step) return;
  if (step === "home" && window.DLProjects) return window.DLProjects.home(true);   // 프로젝트 목록을 새로 그림
  go(step, true);
});
function markSteps() {
  $("btn-train-more").hidden = !st.trained;                   // 이어서 학습: 학습한 모델이 있을 때만
  $("btn-train").classList.toggle("primary", !st.trained);    // ④의 주 단추(주황)는 하나: 학습 전엔 학습 시작, 학습 뒤엔 다음: 추론
  $("btn-go-predict").classList.toggle("primary", !!st.trained);
  $("btn-train-next").hidden = !st.trained || !!st.training;   // 학습이 끝나면 위 조작 줄에도 (아래 단추는 샘플 따라가기 아래로 멀어짐)
  const mark = (name, done, stale) => {
    const b = document.querySelector(`.step[data-step="${name}"]`);
    b.classList.toggle("done", !!done && !stale);
    b.classList.toggle("stale", !!stale);
  };
  mark("task", st.tpl);
  mark("data", st.summary);
  mark("model", st.checked && st.checked.ok);
  mark("train", st.trained, st.trained && st.trainedJson !== st.graphJson);
  if (st.step === "predict") renderPredictStep();
  renderEmpty();
  for (const id of ["btn-export", "btn-export-pt"]) {        // 학습 전에는 내려받을 모델이 없음
    $(id).disabled = !st.trained;
    if (!st.trained) $(id).title = "④ 학습을 마치면 쓸 수 있습니다";
  }
  renderGuard();
}
// ④ 학습: 데이터가 없거나 모델에 문제가 있으면 학습 단추를 막고, 무엇을 하면 되는지 바로 보여 줌
function trainBlock() {
  if (!st.summary) return { why: "데이터가 아직 없습니다.", fix: [["data", "② 데이터 넣으러 가기"]] };
  const c = st.checked;
  if (c && !c.ok && st.graphJson === sig(st.graph)) {
    const first = c.issues[0];
    return { why: `모델에 문제가 ${c.issues.length}개 있어 학습할 수 없습니다: ${first ? first.message : ""}`,
      fix: [["model", "③ 모델 고치러 가기"], ["tpl", "추천 모델로 되돌리기"]] };
  }
  return null;
}
function renderGuard() {
  const b = trainBlock();
  $("train-guard").hidden = !b;
  if (b) $("train-guard").innerHTML = `<span>⚠ ${esc(b.why)}</span>` + b.fix.map(([k, t]) => `<button data-fix="${k}">${esc(t)}</button>`).join("");
  $("btn-train").disabled = !!b || !!st.training;
}
$("train-guard").onclick = (e) => {
  const k = (e.target.closest("[data-fix]") || {}).dataset;
  if (!k || !k.fix) return;
  if (k.fix === "data") return go("data");
  if (k.fix === "model") {
    go("model");
    const first = st.checked && st.checked.issues.find((i) => i.node);
    if (first && st.ed) st.ed.select(first.node);
    return;
  }
  const t = st.tpl ? st.tpl.graph : st.defaults.length ? st.defaults[0].graph : null;
  if (!t) return go("model");
  setGraph(t);
  showMessage("추천 모델로 되돌렸습니다", "③ 모델에서 Ctrl+Z(되돌리기)로 고치던 모델을 되살릴 수 있습니다", "", true);
};
document.querySelectorAll(".step").forEach((b) => (b.onclick = () => go(b.dataset.step)));

// ------------------------------------------------------------ 과제 목록
async function loadCatalog() {                           // 과제 목록. 고른 것은 id로 유지
  const ids = [st.fam && st.fam.id, st.sub && st.sub.id, st.tpl && st.tpl.id];
  const cat = await api("/api/tasks");
  st.catalog = cat.families;
  st.defaults = cat.defaults || [];
  st.fam = st.catalog.find((f) => f.id === ids[0]) || null;
  st.sub = (st.fam && st.fam.subtasks.find((s) => s.id === ids[1])) || null;
  st.tpl = (st.sub && (st.sub.templates || []).find((t) => t.id === ids[2])) || null;
  renderTask();
  renderDataGuide();
  renderTemplateButtons();
  if (st.ed) st.ed.redrawPalette();
}
document.querySelectorAll(".go").forEach((b) => (b.onclick = () => go(b.dataset.go)));

// ------------------------------------------------------------ ① 과제
const readyFirst = (xs, ok) => xs.filter(ok).concat(xs.filter((x) => !ok(x)));   // '준비 중'은 뒤로
function renderTask() {
  $("families").innerHTML = readyFirst(st.catalog, (f) => f.subtasks.some((s) => s.available)).map((f) => {
    const ready = f.subtasks.some((s) => s.available);
    return `<button class="tcard${st.fam === f ? " sel" : ""}${ready ? "" : " soon"}" data-f="${f.id}">` +
      `<div class="tn">${esc(f.name)}${ready ? "" : ` <span class="badge">준비 중</span>`}</div>` +
      `<div class="td">${esc(f.desc)}</div></button>`;
  }).join("");
  $("subtask-box").hidden = !st.fam;
  if (st.fam) $("subtasks").innerHTML = readyFirst(st.fam.subtasks, (s) => s.available).map((s) =>
    `<button class="tcard${st.sub === s ? " sel" : ""}${s.available ? "" : " soon"}" data-s="${s.id}">` +
    `<div class="tn">${esc(s.name)}${s.available ? "" : ` <span class="badge">준비 중</span>`}</div>` +
    `<div class="td">${esc(s.desc)}</div><div class="te">예: ${esc(s.examples_text)}</div></button>`).join("");
  $("template-box").hidden = !st.sub;
  if (st.sub) $("templates").innerHTML = st.sub.templates.map((t, i) =>
    `<button class="tcard${st.tpl === t ? " sel" : ""}" data-t="${t.id}">` +
    `<div class="tn">${esc(t.name)}${i === 0 ? ` <span class="badge rec">추천</span>` : ""}</div>` +
    `<div class="td">${esc(t.desc)}</div><div class="te">언제: ${esc(t.when)}</div></button>`).join("");
  markSteps();
}
function bringUp(el, block = "start") {                 // 고른 뒤 다음에 고를 곳이 화면 아래(밖)에 있으면 그리로 (PC·폰 모두)
  if (!el || el.hidden) return;
  requestAnimationFrame(() => {
    const r = el.getBoundingClientRect();
    if (r.top < 0 || (block === "start" ? r.top > innerHeight * 0.5 : r.bottom > innerHeight)) el.scrollIntoView({ behavior: "smooth", block });
  });
}
$("families").onclick = (e) => {
  const b = e.target.closest("[data-f]");
  if (!b) return;
  const f = st.catalog.find((x) => x.id === b.dataset.f);
  if (!f.subtasks.some((s) => s.available)) return showMessage(`'${f.name}'은(는) 준비 중입니다`, "지금은 분류·회귀를 쓸 수 있습니다");
  if (st.fam !== f) { st.fam = f; st.sub = null; st.tpl = null; }
  st.autoTask = false;
  renderTask();
  bringUp($("subtask-box"));                             // 다음: 어떤 데이터인가요?
};
$("btn-skip-task").onclick = () => {                     // 과제 없이: 데이터를 보고 정함
  st.autoTask = true;
  if (st.sub) { st.fam = null; st.sub = null; st.tpl = null; renderTask(); renderDataGuide(); renderTemplateButtons(); }
  go("data");
};
$("subtasks").onclick = (e) => {
  const b = e.target.closest("[data-s]");
  if (!b) return;
  const s = st.fam.subtasks.find((x) => x.id === b.dataset.s);
  if (!s.available) return showMessage(`'${s.name}'은(는) 준비 중입니다`, "같은 큰 틀의 다른 과제를 고르세요");
  st.autoTask = false;
  if (st.sub !== s) chooseTemplate(st.fam, s, s.templates[0]).then(() => bringUp($("template-box")));   // 다음: 대표 모델
  else bringUp($("template-box"));
};
$("templates").onclick = (e) => {
  const b = e.target.closest("[data-t]");
  if (!b) return;
  st.autoTask = false;
  chooseTemplate(st.fam, st.sub, st.sub.templates.find((x) => x.id === b.dataset.t))
    .then(() => bringUp($("template-box").querySelector(".next"), "center"));   // 다음: [다음: 데이터 넣기]
};
async function chooseTemplate(fam, sub, tpl) {
  try { await api("/api/task/select", { family: fam.id, subtask: sub.id, template: tpl.id }); } catch (e) { return showError(e); }
  const subChanged = st.sub !== sub;
  st.fam = fam; st.sub = sub; st.tpl = tpl;
  if (st.ed) setGraph(tpl.graph);
  else { st.pendingGraph = tpl.graph; st.fitPending = true; }
  renderTask();
  renderDataGuide();
  renderTemplateButtons();
  if (st.ed) st.ed.redrawPalette();
  if (subChanged && !st.autoTask && st.summary && st.summary.task !== sub.task)
    showMessage(`지금 불러온 데이터는 ${st.summary.task === "classification" ? "분류" : "회귀"}용입니다`, "② 데이터에서 이 과제에 맞는 데이터를 다시 불러오세요");
}
function applySelection(sel) {                           // 저장된 선택(id)을 목록에서 찾아 화면에 반영 (블록은 그대로)
  if (!sel) return;
  const fam = st.catalog.find((f) => f.id === sel.family);
  const sub = fam && fam.subtasks.find((s) => s.id === sel.subtask);
  const tpl = sub && (sub.templates || []).find((t) => t.id === sel.template);
  if (!tpl) return;
  st.fam = fam; st.sub = sub; st.tpl = tpl;
  renderTask(); renderDataGuide(); renderTemplateButtons();
  if (st.ed) st.ed.redrawPalette();
}

// ------------------------------------------------------------ ② 데이터
const GUIDE = {
  timeseries: { classification: "한 행 = 신호 한 구간, 열 = 시점마다의 값과 정답(클래스 이름).",
    regression: "한 행 = 신호 한 구간, 열 = 시점마다의 값과 정답(숫자)." },
  tabular: { classification: "한 행 = 샘플 하나, 열 = 측정 항목과 정답(클래스 이름).",
    regression: "한 행 = 샘플 하나, 열 = 측정 항목과 정답(숫자)." },
  image: { classification: "클래스마다 하위 폴더에 그림(png·jpg·bmp·gif·tif·webp). 예: 사진/양품, 사진/불량." },
};
GUIDE.timeseries.forecast = "한 행 = 한 시점 (시간 순서대로), 열 = 측정 항목.";
GUIDE.timeseries.anomaly = "한 행 = 신호 한 구간, 열 = 시점마다의 값과 상태(정상·결함). 정상만 학습합니다.";
GUIDE.tabular.multi = "한 행 = 샘플 하나, 열 = 측정 항목과 정답 여러 개.";
GUIDE.timeseries.segmentation = "한 행 = 한 시점 (시간 순서대로), 열 = 측정값들과 그 시점의 상태.";
GUIDE.tabular.anomaly = "한 행 = 샘플 하나, 열 = 측정 항목과 상태(정상·불량). 정상만 학습합니다.";
function renderDataGuide() {
  const sub = st.sub;
  $("data-task-name").textContent = sub ? `${st.fam.name} · ${sub.name}` : "";
  const img = sub && sub.input === "image", aud = sub && !st.autoTask && sub.input === "audio";
  const dir = window.DLS_WEB && DLS_WEB.noDir && DLS_WEB.noDir() ? "zip" : "폴더";   // 폰·태블릿 웹: 폴더 대신 zip
  $("data-guide").textContent = !sub || st.autoTask
    ? "데이터를 넣으면 과제와 추천 모델을 정합니다."
    : img ? `이미지 ${dir}: ${GUIDE.image.classification} 픽셀 CSV도 됩니다.`
    : aud ? `소리 ${dir}: 클래스마다 하위 폴더에 wav. 예: 소리/정상, 소리/고장.`
    : `CSV: ${GUIDE[sub.input][sub.task]}`;
  $("mine-title").hidden = $("mine-grid").hidden = false;
  const any = !sub || st.autoTask;                           // 과제 없이: 넣는 방법을 다 보임
  $("csv-card").hidden = !!aud;                              // 소리 과제: 소리 폴더(와 준비한 데이터)만
  $("audio-row").hidden = !aud && !any;
  $("image-row").hidden = !img && !any;
  $("image-width-box").hidden = !img;
  const ts = ((sub && sub.input === "timeseries") || any) && !(sub && (sub.task === "forecast" || sub.task === "segmentation"));   // 샘플마다 CSV 하나인 폴더: 시계열 과제에서만 (예측은 긴 CSV 하나)
  $("series-row").hidden = !ts;
  if (!ts) $("series-box").hidden = true;
  $("csv-path").placeholder = WEB ? "단추로 CSV·엑셀 파일 고르기" : img ? "C:\\data\\pixels.csv (픽셀 CSV)" : sub && sub.input === "tabular" ? "C:\\data\\table.csv" : "C:\\data\\ecg.csv";
  st.examples = sub && !st.autoTask ? sub.example_data : allExamples();
  renderExamples();
  renderLabelJobs();
  $("csv-format-body").innerHTML = csvFormat(any ? null : sub);
  if (sub && !st.autoTask) $("task").value = sub.task;
  $("normalize-text").textContent = "정규화";
}
async function renderLabelJobs() {                      // 웹: 데이터 준비 페이지에서 만든 작업 (이 브라우저 보관함)
  if (!WEB || !window.DLStore || !DLStore.labels) return;
  $("label-card").hidden = false;
  let items = [];
  try { items = await DLStore.labels.list(); } catch (e) { /* 보관함을 못 열면 빈 목록 */ }
  const seen = {};                                       // 같은 이름이 여럿이면 뒤의 것에 (2), (3)… (예전에 저장한 것도 구별되게)
  items = items.map((p) => { seen[p.name] = (seen[p.name] || 0) + 1; return seen[p.name] > 1 ? Object.assign({}, p, { name: `${p.name} (${seen[p.name]})` }) : p; });
  const kind = { series_folder: "시계열", long_table: "시계열(긴 표)", image_folder: "이미지", table: "표", audio_folder: "소리" };
  const schema = { class: "클래스", number: "숫자", segments: "구간", boxes: "도형" };
  const sub = st.sub && !st.autoTask ? st.sub : null;          // 과제를 골랐으면 그 과제에 맞는 작업만 (데이터 종류·정답 종류)
  if (sub) {
    const wantKind = { timeseries: "series_folder", tabular: "table", image: "image_folder", audio: "audio_folder" }[sub.input];
    const wantSchema = { classification: "class", regression: "number", detection: "boxes", segmentation: "segments" }[sub.task];
    const all = items.length;
    items = items.filter((p) => ((p.meta || {}).kind === "tablework" && (sub.input === "tabular" || sub.input === "timeseries")) ||
      (((p.meta || {}).kind === wantKind || (wantKind === "series_folder" && (p.meta || {}).kind === "long_table" && wantSchema !== "segments"))
      && (p.meta || {}).schema === wantSchema));
    if (all && !items.length) return void ($("label-jobs").innerHTML = `<p class="muted">${esc(sub.name)}에 맞는 작업이 없습니다</p>`);
  }
  $("label-jobs").innerHTML = items.length ? items.map((p) => {
    const m = p.meta || {};
    if (m.kind === "tablework") return `<div class="label-job"><div><b>${esc(p.name)}</b><span class="muted">${esc(tableworkLine(m))}</span></div>` +
      `<button data-job="${esc(p.id)}">불러오기</button></div>`;
    const ok = m.schema === "class" || m.schema === "number" || (m.schema === "boxes" && m.kind === "image_folder") ||
      (m.schema === "segments" && m.kind === "series_folder");
    return `<div class="label-job"><div><b>${esc(p.name)}</b><span class="muted">${esc(`${kind[m.kind] || ""} · ${schema[m.schema] || ""} 정답 · ${m.labeled || 0}/${m.total || 0}개`)}</span></div>` +
      (ok ? `<button data-job="${esc(p.id)}">불러오기</button>` : `<span class="muted">학습 과제 준비 중</span>`) + `</div>`;
  }).join("") : `<p class="muted">아직 없습니다. 데이터 준비에서 정답을 붙이면 여기서 불러올 수 있습니다.</p>`;
}
function tableworkLine(m) {                             // 표 다듬기 결과: 표 다듬기 · R행 × C열 · 샘플 S
  const n = (x) => Number(x || 0).toLocaleString("en-US");
  return `표 다듬기 · ${n(m.rows)}행 × ${n(m.cols)}열` + (m.group && m.samples ? ` · 샘플 ${n(m.samples)}` : "");
}
$("label-jobs").onclick = (e) => {
  const b = e.target.closest("[data-job]");
  if (b) loadData(Object.assign(dataOptions(), { label_job: b.dataset.job, confirmed_only: $("label-confirmed").checked }));
};
function allExamples() {                                 // 과제 없이: 쓸 수 있는 모든 예시 (과제 이름과 함께)
  const out = [], seen = new Set();
  for (const f of st.catalog) for (const s of f.subtasks) {
    if (!s.available) continue;
    for (const [k, name] of s.example_data || []) if (!seen.has(k)) { seen.add(k); out.push([k, `${name} · ${s.name}`]); }
  }
  return out.length ? out : [["ecg", "심전도 정상·이상 (의료)"]];
}
function subOfExample(k) {
  for (const f of st.catalog) for (const s of f.subtasks) if (s.available && (s.example_data || []).some((e) => e[0] === k)) return [f, s];
  return null;
}
function guessKind(s) {                                  // 이미지가 아니면: 글자 열이 있거나 열 이름이 항목 이름이고 열이 적으면 표, 아니면 시계열
  if (s.audio) return "audio";
  if (s.image) return "image";
  if (s.input_columns) return "tabular";
  const generic = (s.features || []).every((n) => /^(열\s*\d+|[a-z_]*\d+)$/i.test(String(n).trim()));
  return s.length <= 12 || (s.length <= 40 && !generic) ? "tabular" : "timeseries";
}
function findSub(input, task) {
  for (const f of st.catalog) for (const s of f.subtasks) if (s.available && s.input === input && s.task === task) return [f, s];
  return null;
}
async function autoPick(s) {                             // 과제를 안 골랐으면 데이터를 보고 과제·추천 모델을 정함
  const ex = s.example && subOfExample(s.example);
  const hit = ex && ex[1].task === s.task ? ex : findSub(guessKind(s), s.task);
  if (!hit) { $("auto-task").hidden = true; return; }
  if (st.sub !== hit[1]) await chooseTemplate(hit[0], hit[1], hit[1].templates[0]);
}
function renderAutoTask() {
  const s = st.summary, sub = st.sub;
  $("auto-task").hidden = !st.autoTask || !sub || !s;
  if ($("auto-task").hidden) return;
  const other = !s.image && !s.audio && findSub(sub.input === "tabular" ? "timeseries" : "tabular", s.task);
  const segAlt = st.pickLoad && st.pickLoad.group !== undefined && s.task === "classification" && findSub("timeseries", "segmentation");   // 표 다듬기 결과: 샘플마다 같은 상태 → 구간 분할도 됨
  const clsAlt = st.pickLoad && st.pickLoad.group !== undefined && s.task === "segmentation" && st.pickTask === "classification";   // 구간 분할로 바꾼 뒤 되돌리기
  $("auto-task").innerHTML = `과제: <b>${esc(sub.name)}</b> — 데이터를 보고 정했습니다 (추천 모델: ${esc(st.tpl ? st.tpl.name : "")}).` +
    (other ? ` <button data-sub="${esc(other[1].id)}">${sub.input === "tabular" ? "시계열 (값이 시간 순서)" : "표 데이터 (열마다 다른 항목)"}로 바꾸기</button>` : "") +
    (segAlt ? ` <button data-seg="1">구간 분할로 바꾸기</button>` : "") +
    (clsAlt ? ` <button data-cls="1">분류로 바꾸기</button>` : "") +
    ` <button data-go="task">① 과제 직접 고르기</button>`;
}
$("auto-task").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.go) return go(b.dataset.go);
  if (b.dataset.seg) return loadData(Object.assign({}, st.pickLoad, { task: "segmentation" }));
  if (b.dataset.cls) { const o = Object.assign({}, st.pickLoad); delete o.task; delete o.length; return loadData(o); }
  const hit = findSub(st.sub.input === "tabular" ? "timeseries" : "tabular", st.summary.task);
  if (hit) chooseTemplate(hit[0], hit[1], hit[1].templates[0]).then(() => onData(st.summary));
};
function renderExamples() {                             // 예시 카드: 이름 + (분야 · 과제), 불러온 것은 ✓
  $("example-btns").innerHTML = (st.examples || []).map(([k, label]) => {
    const [main, sub] = label.split(" · ");
    const m = /^(.*?)\s*\(([^)]*)\)\s*$/.exec(main), name = m ? m[1] : main;
    const meta = [m ? m[2] : "", sub || ""].filter(Boolean).join(" · ");
    const sel = st.summary && st.dataSrc === k;
    return `<button class="ex-card${sel ? " sel" : ""}" data-ex="${esc(k)}"><span class="ex-name">${esc(name)}</span>` +
      `<span class="ex-meta">${esc(meta)}</span>${sel ? `<span class="ex-check">✓ 불러옴</span>` : ""}</button>`;
  }).join("");
}
function csvFormat(sub) {                                // CSV 모양 예시 (작은 표)
  if (sub && sub.task === "forecast") {
    const rows = [["시각", "온도", "전력"], ["2026-03-01 00:00", "21.4", "310.2"], ["2026-03-01 01:00", "21.1", "298.7"], ["…", "…", "…"]];
    return `<table class="tab"><tr>${rows[0].map((c) => `<th>${esc(c)}</th>`).join("")}</tr>${rows.slice(1).map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table>` +
      `<p class="muted">날짜·시각 열이 있으면 요일·시각도 봅니다. 빈 칸은 앞뒤 값으로 메웁니다.</p>`;
  }
  if (sub && sub.task === "segmentation") {
    const rows = [["시각", "전류", "압력", "상태"], ["0.00", "0.46", "6.69", "대기"], ["0.01", "0.56", "6.68", "대기"], ["0.02", "1.83", "6.52", "동작"], ["…", "…", "…", "…"]];
    return `<table class="tab"><tr>${rows[0].map((c) => `<th>${esc(c)}</th>`).join("")}</tr>${rows.slice(1).map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table>` +
      `<p class="muted">값 열이 여럿이면 채널이 됩니다. 빈 칸은 앞뒤 값으로 메웁니다.</p>`;
  }
  const kind = sub && sub.input !== "audio" ? sub.input : "timeseries", reg = sub && sub.task === "regression";   // 소리 과제는 CSV 칸을 숨김
  const ex = {
    timeseries: [["t1", "t2", "t3", "…", "t140", reg ? "남은수명" : "정답"],
      ["0.12", "0.15", "0.11", "…", "0.09", reg ? "120" : "정상"], ["0.31", "0.29", "0.40", "…", "0.22", reg ? "35" : "이상"]],
    tabular: [["온도", "압력", "속도", reg ? "수율" : "정답"], ["182.1", "3.4", "1200", reg ? "92.5" : "양품"], ["190.6", "2.9", "1350", reg ? "81.0" : "불량"]],
    image: [["p1", "p2", "…", "p784", "정답"], ["0", "12", "…", "0", "숫자7"], ["0", "0", "…", "255", "숫자1"]],
  }[kind] || [];
  const tab = (rows) => `<table class="tab"><tr>${rows[0].map((c) => `<th>${esc(c)}</th>`).join("")}</tr>` +
    rows.slice(1).map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("") + `</table>`;
  const xl = `<p class="muted">엑셀(.xlsx)도 같은 모양이면 됩니다 (첫 시트).</p>`;
  if (kind !== "timeseries" || (sub && ["generation"].includes(sub.task))) return tab(ex) + xl;
  const long = [["샘플", "t", "진동", "온도", reg ? "남은수명" : "정답"], ["c001", "0", "0.12", "21.3", reg ? "120" : "정상"],
    ["c001", "1", "0.15", "21.4", reg ? "120" : "정상"], ["…", "…", "…", "…", "…"], ["c002", "0", "0.31", "22.0", reg ? "35" : "이상"]];
  return tab(ex) + `<p class="muted">한 행이 한 시점인 긴 표도 됩니다. 같은 번호의 행을 샘플 하나로 묶도록, 그 열을 눌러 '샘플 번호'로 두세요 (값 열마다 채널 하나).</p>` +
    tab(long) + xl;
}
$("example-btns").onclick = (e) => {
  const b = e.target.closest("[data-ex]");
  if (b) loadData(Object.assign(dataOptions(), { example: b.dataset.ex }));
};
function dataOptions() {
  const o = { normalize: $("normalize").checked, test_ratio: Number($("test-ratio").value) || 0.2 };
  if ($("label-col").value) o.label_col = Number($("label-col").value) - 1;
  if ($("task").value && $("task").value !== "auto") o.task = $("task").value;
  if (isAudio() || (st.sub && !st.autoTask && st.sub.input === "audio")) o.audio_seconds = Number($("audio-len").value) || 1;   // 예시·소리 폴더 같은 길이
  return o;
}
const EXAMPLE_EPOCHS = { iris: 100 };                    // 샘플이 아주 적은 예시: 30 epoch로는 덜 배움 (붓꽃 140개 → 100이면 90%대)
async function loadData(body) {                       // 성공하면 true
  $("data-issues").innerHTML = "";
  try {
    const r = await api("/api/data/load", body);
    if (r.tablework) {                                      // 표 다듬기 결과: 바로 불러오지 않고 열 역할 고르기를 엶
      const t = r.tablework;
      $("csv-path").value = WEB ? t.path.split(/[\\/]/).pop() : t.path;      // 웹: 칸에는 이름만 (경로는 Pyodide 안)
      $("csv-path").dataset.path = t.path;
      st.pickName = r.label_name || null;
      await openPick(t.path, null, { group: t.group, state: t.state || t.target || null, task: t.task || null, recipe: t.recipe || null });
      return false;
    }
    st.dataName = r.label_name || st.pickName || null;
    st.pickName = null;                     // 라벨링한 작업이면 그 이름 (프로젝트 이름에)
    if (!st.sub && st.catalog.length) st.autoTask = true;    // 과제 없이 넣은 데이터: 데이터를 보고 과제를 정함
    if (st.autoTask) { st.summary = r.summary; await autoPick(r.summary); }
    onData(r.summary);
    if (st.exEpochs && $("epochs").value === String(st.exEpochs)) $("epochs").value = 30;   // 앞 예시가 넣은 값을 손대지 않았으면 되돌림
    st.exEpochs = EXAMPLE_EPOCHS[body.example] || null;
    if (st.exEpochs) $("epochs").value = st.exEpochs;
    showMessage(`데이터를 불러왔음: 샘플 ${r.summary.n_train + r.summary.n_test}개`, "", "", true);
    setTimeout(() => {                                      // 결과가 화면 아래쪽이나 밖에 생기면 그리로 (역할을 바꿔 다시 불러올 때처럼 이미 보고 있으면 그대로)
      const el = $("data-summary");
      if (st.step === "data" && !el.hidden && el.getBoundingClientRect().top > window.innerHeight * 0.5) el.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 60);
    return true;
  } catch (e) {
    showError(e);
    $("data-issues").innerHTML = (e.issues || []).map((i) => `<li>${esc(i.message)}<span class="hint">→ ${esc(i.hint)}</span></li>`).join("");
    return false;
  }
}
// ④ 학습 화면 비우기: 새 데이터(다른 프로젝트 열기 포함)에는 지난 학습 결과·곡선·샘플을 남기지 않음
function clearPredictView() {                            // 추론 결과는 그 모델·데이터의 것: 바뀌면 지움
  $("predict-result").hidden = true;
  for (const id of ["predict-cards", "predict-table", "predict-gallery", "predict-note", "predict-issues", "gen-out", "predict-recipe"]) if ($(id)) $(id).innerHTML = "";
  if ($("predict-recipe")) $("predict-recipe").hidden = true;
  clearInfer();
  if (st.pad) st.pad.clear();                                // 그림판의 그림도 그 모델의 것
  if ($("draw-box")) $("draw-box").classList.remove("inked"); // 빈 그림판: 안내 글이 다시 보임
  if ($("draw-top")) $("draw-top").innerHTML = "";
  if ($("draw-classes")) drawClasses();
  $("gen-judge").hidden = true;
  st.predictCsv = st.genCsv = null;
  st.genSeed = 0;
  $("gen-csv").disabled = true;
}
function clearTrainView() {
  clearPredictView();
  $("step-train").classList.remove("old-result");
  $("train-result").innerHTML = `<p class="muted">학습이 끝나면 나옵니다</p>`;
  for (const id of ["train-warnings", "train-confusion", "train-scatter", "sample-flow", "sample-info", "train-status"]) $(id).innerHTML = "";
  $("cm-pick").hidden = true;
  $("sample-box").hidden = true;
  $("det-box").hidden = true;
  $("det-box").innerHTML = "";
  st.detPred = null;
  drawCurve([], "accuracy");
}
const lossKey = (s) => (s && s.losses ? JSON.stringify([s.losses.allowed, (s.losses.heads || []).map((h) => h.name)]) : "");
function onData(s) {
  st.summary = s;
  if (window.DLAudio) DLAudio.clear();                        // 받아 둔 소리는 지난 데이터의 것
  if (lossKey(s) !== st.lossKey) st.loss = null;              // 정답 종류가 바뀌면 손실은 기본으로 (자동 과제는 요약을 먼저 넣으므로 따로 기억)
  st.lossKey = lossKey(s);
  renderLoss();
  st.dataSrc = s.example || null;
  st.trained = false;
  clearTrainView();                                          // 지난 데이터·프로젝트의 학습 결과는 치움
  $("data-summary").hidden = false;
  const det = s.task === "detection", fc = s.forecast, ae = s.anomaly;
  const seg = s.task === "segmentation", multi = s.task === "multi";
  const task = multi ? `여러 정답 (${s.targets.length}개)` : s.task === "classification" ? `분류 (${s.classes.length}클래스)` : det ? `객체 탐지 (${s.classes.length}클래스)`
    : fc ? "시계열 예측" : ae ? "이상 탐지" : seg ? `구간 분할 (${s.classes.length}상태)` : s.task === "generation" ? "생성" : "회귀";
  const tab = inputKind() === "tabular" && !s.image;
  const cards = fc ? [["train 창", s.n_train], ["test 창 (뒤쪽 구간)", s.n_test], ["입력 길이", `지난 ${s.length}개`], ["예측 길이", `다음 ${fc.horizon}개`],
    ["맞힐 값 열", esc(fc.column)], ["점 수", fc.n_points]]
    : [[det ? "train 그림" : ae ? "train 샘플 (정상만)" : "train 샘플", s.n_train], [det ? "test 그림" : "test 샘플", s.n_test],
      ...(s.audio ? [["길이", `${s.audio.seconds}초`], ["스펙트로그램", `${s.audio.n_mels}×${s.audio.frames}`]]
        : [s.image ? ["크기 (픽셀)", `${s.image[0]}×${s.image[1]}`] : [tab ? "측정 항목 (열)" : "길이 (시점)", s.input_columns ? s.input_columns.length : s.length]]), ["과제", task]];
  if (s.audio && s.audio.fitted && !(s.predict_kinds || []).includes("example")) cards.push(["길이를 맞춘 파일", s.audio.fitted]);
  if (s.audio && s.audio.skipped) cards.push(["읽지 못해 뺀 파일", s.audio.skipped]);
  if (s.audio && $("audio-len").value !== String(s.audio.seconds)) $("audio-len").value = String(s.audio.seconds);
  if (s.audio) $("data-issues").innerHTML = (s.audio.non_wav ? [`<li>wav가 아닌 파일 ${s.audio.non_wav}개(${s.audio.non_wav_exts.map(esc).join("·")})는 읽지 않았습니다` +
      `<span class="hint">→ 데이터 준비(왼쪽 아래)에서 이 폴더를 소리 작업으로 열고 [학습 데이터로 쓰기]를 누르면 wav로 바꿔 씁니다</span></li>`] : [])
    .concat(s.audio.skipped_names.length ? [`<li>읽지 못한 파일: ${s.audio.skipped_names.map(esc).join(", ")}${s.audio.skipped > s.audio.skipped_names.length ? " …" : ""}` +
      `<span class="hint">→ PCM·float wav인지 확인하세요</span></li>`] : []).join("");
  if (ae) cards.push(["정상으로 본 클래스", esc(ae.normal)], ["이상으로 본 클래스", ae.others.length ? ae.others.map(esc).join(", ") : "없음 (정상만)"]);
  renderFcBox(s);
  renderRoleBox(s);
  if (det) cards.push(["상자", `${s.detection.n_boxes}개`], ["격자", `${s.detection.grid}×${s.detection.grid}칸`]);
  if (s.dropped_rows) cards.push(["정답이 비어 뺀 행", s.dropped_rows]);
  if (s.filled_cells) cards.push(["빈 칸을 채운 칸", `<span class="fill">${s.filled_cells}</span>`]);   // 미리보기의 채운 칸과 같은 색
  if (fc && fc.calendar.length) cards.push(["함께 보는 값", fc.calendar.some((c) => c.startsWith("시각")) ? "요일 · 시각" : "요일"]);
  else if (s.channels > 1 && !s.audio) cards.push(["채널", (s.channel_names || []).length ? s.channel_names.map(esc).join(" · ") : `${s.channels}개`]);
  if (multi) for (const t of s.targets) cards.push([`정답 '${esc(t.name)}'`, t.kind === "class" ? `${t.classes.length}클래스`
    : `${Number(t.range[0].toPrecision(3))} ~ ${Number(t.range[1].toPrecision(3))}`]);
  if (s.target_range) cards.push(["정답 범위", `${Number(s.target_range[0].toPrecision(3))} ~ ${Number(s.target_range[1].toPrecision(3))}`]);
  $("data-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") +
    Object.entries(s.class_counts).map(([k, v]) => `<div class="card cc"><div class="k">${det ? `'${esc(k)}' 상자` : seg ? `'${esc(k)}' 시점` : `클래스 '${esc(k)}'`}</div><div class="v">${v}</div></div>`).join("");
  const fmt = (v) => Number(Number(v).toPrecision(4));
  $("data-preview").classList.toggle("table", tab);
  $("data-preview").classList.toggle("thumbs", !!s.image);
  $("data-preview").classList.toggle("det", det);
  $("data-preview").classList.toggle("sounds", !!s.audio);
  $("data-preview").innerHTML = s.audio
    ? s.preview.map((p) => `<div class="pv"><div class="pv-head">${sndBtn(p.key)}<span class="lab">${esc(p.label)}</span></div>` +
      `${specPic(p.values, s.audio.n_mels, s.audio.frames, "100%", 72, { key: p.key })}</div>`).join("")
    : det
    ? s.preview.map((p) => `<div class="pv"><div class="lab">${esc(p.label)}</div>${detImage(p.values, s.image[0], s.image[1], 150, p.boxes, null, s.classes)}</div>`).join("") +
      detLegend(s.classes, false)
    : s.image
    ? s.preview.map((p) => `<div class="pv"><div class="lab">${esc(p.label)}</div>${svgImage(p.values, s.image[0], s.image[1], Math.max(3, Math.round(84 / s.image[1])))}</div>`).join("")
    : tab
    ? `<table class="tab"><tr>${colNames(s).map((f) => `<th>${esc(f)}</th>`).join("")}<th class="lab">정답</th></tr>` +
      s.preview.map((p) => `<tr>${cells(p.values, s).map((v, j) => `<td${(p.filled || []).includes(j) ? ' class="fill"' : ""}>${typeof v === "number" ? fmt(v) : esc(v)}</td>`).join("")}<td class="lab">${esc(p.label)}</td></tr>`).join("") + `</table>`
    : fc
    ? s.preview.map((p) => `<div class="pv"><div class="lab">${esc(p.label)}</div>${svgSeries([{ v: p.values, color: FC_COLORS.hist },
      { v: p.future, x0: p.values.length, color: FC_COLORS.y, width: 1.8 }], 240, 60, p.values.length)}</div>`).join("") +
      `<p class="muted fc-legend"><span style="color:${FC_COLORS.hist}">━</span> 모델이 보는 지난 값 · <span style="color:${FC_COLORS.y}">━</span> 맞힐 다음 값</p>`
    : seg
    ? s.preview.map((p) => `<div class="pv"><div class="lab">${esc(p.label)}</div>${svgChannels(p.values, s.channels, 240, 60)}${segStrip(p.states, 240)}</div>`).join("") +
      segLegend(s.classes, segHasNone(s.preview.map((p) => p.states))) + chLegend(s.channel_names)
    : s.preview.map((p) => `<div class="pv"><div class="lab">${esc(p.label)}</div>${svgChannels(p.values, s.channels, 240, 60)}</div>`).join("") +
      chLegend(s.channel_names);
  renderAutoTask();
  if (!st.autoTask && st.sub && st.sub.task !== s.task && !(st.sub.task === "multi" && s.columns))   // 여러 정답: 역할 표에서 정답을 더 고름
    showMessage(`불러온 데이터는 ${TASK_NAME[s.task] || s.task}용인데 고른 과제는 ${st.sub.name}입니다`, "① 과제를 데이터에 맞게 다시 고르거나, 맞는 데이터를 불러오세요");
  $("sample-index").max = s.n_test - 1;
  renderExamples();
  markSteps();
  if (st.ed) { st.ed.redrawPalette(); st.ed.redraw(); scheduleCheck(); }   // 입력 형태가 바뀌면 왼쪽 목록도
}
const ROLE_NAME = { input: "입력", target: "정답", group: "샘플 번호", skip: "안 씀" };
// 누를 때마다 다음 역할. 샘플 번호(세로로 긴 시계열: 한 행 = 한 시점, 같은 번호의 행이 샘플 하나)는 시계열 분류·회귀에서만
const roleNext = (r, withGroup) => ({ input: "target", target: withGroup ? "group" : "skip", group: "skip", skip: "input" })[r];
function renderRoleBox(s) {                               // ② 역할 표: CSV의 열마다 입력·정답·안 씀 (누르면 바뀜)
  const cols = s.columns;
  $("role-box").hidden = !cols;
  if (!cols) return;
  st.roles = cols.map((c) => c.role);
  $("role-channels").value = s.csv_channels || 1;
  const seg = s.task === "segmentation", grp = st.roles.includes("group");   // 구간 분할·샘플 번호: 값 열이 곧 채널, 대신 길이
  $("role-ch-box").hidden = seg || grp || inputKind() === "tabular";  // 표 데이터에는 채널이 없음
  $("role-len-box").hidden = !seg && !grp;
  if (seg || grp) $("role-length").value = s.length;
  $("role-len-name").textContent = seg ? "창 길이" : "샘플 길이";
  drawRoles();
}
function roleGroups(cols, roles) {                        // 같은 역할의 숫자 열이 8개 넘게 이어지면 칩 하나로 (시계열 CSV의 t1 … t140)
  const out = [], num = (c) => (c.kind || "number") === "number";
  for (let i = 0; i < cols.length;) {
    let j = i;
    while (j + 1 < cols.length && roles[j + 1] === roles[i] && num(cols[j + 1]) && num(cols[i])) j++;
    if (j - i + 1 >= 8) { out.push([i, j]); i = j + 1; } else { out.push([i, i]); i++; }
  }
  return out;
}
function drawRoleChips(el, noteEl, cols, roles) {         // 열 칩 (누르면 입력 → 정답 → 안 씀), 묶음 칩은 그 열들을 한꺼번에
  el.innerHTML = roleGroups(cols, roles).map(([a, b]) => {
    const name = b > a ? `${cols[a].name} … ${cols[b].name} · ${b - a + 1}열` : cols[a].name;
    const tip = b > a ? name : cols[a].sample && cols[a].sample.length ? `${cols[a].name}: ${cols[a].sample.join(", ")} …` : cols[a].name;
    return `<button type="button" class="role r-${roles[a]}" data-a="${a}" data-b="${b}" title="${esc(tip)}"><span>${esc(name)}</span><b>${ROLE_NAME[roles[a]]}</b></button>`;
  }).join("");
  const n = (r) => roles.filter((x) => x === r).length;
  noteEl.textContent = `입력 ${n("input")} · 정답 ${n("target")}` + (n("group") ? " · 샘플 번호 1" : "") + (n("skip") ? ` · 안 씀 ${n("skip")}` : "");
}
function groupOk() {                                      // 샘플 번호 역할을 쓸 수 있는 과제: 시계열 분류·회귀·이상 탐지·구간 분할 (과제를 안 골랐으면 늘)
  const sub = st.sub && !st.autoTask ? st.sub : null;
  return !sub || (sub.input === "timeseries" && !["forecast", "generation"].includes(sub.task));
}
function cycleRoles(e, roles, redraw) {
  const b = e.target.closest("[data-a]");
  if (!b) return;
  const a = Number(b.dataset.a), z = Number(b.dataset.b);
  const next = roleNext(roles[a], a === z && groupOk());     // 샘플 번호는 열 하나에만 (여러 열 묶음 칩은 건너뜀)
  if (next === "group") roles.forEach((r, j) => { if (r === "group") roles[j] = "skip"; });   // 샘플 번호 열은 하나
  for (let j = a; j <= z; j++) roles[j] = next;
  redraw();
}
const rolePick = (roles, r) => roles.map((x, j) => (x === r ? j : -1)).filter((j) => j >= 0);
function drawRoles() { drawRoleChips($("role-cols"), $("role-note"), st.summary.columns, st.roles); }
$("role-cols").onclick = (e) => cycleRoles(e, st.roles, drawRoles);
// CSV 열 고르기 (불러오기 전): 열마다 짐작한 역할을 채워 보여 주고, 사용자가 확인·바꾼 뒤 [불러오기]
function drawPick() {
  drawRoleChips($("pick-cols"), $("pick-note"), st.pick.cols, st.pick.roles);
  const seg = !!st.sub && !st.autoTask && st.sub.task === "segmentation", table = !!st.sub && !st.autoTask && st.sub.input === "tabular";
  const grp = st.pick.roles.includes("group");               // 세로로 긴 시계열: 값 열마다 채널 하나 (채널 칸 대신)
  $("pick-ch-box").hidden = seg || grp || table || rolePick(st.pick.roles, "input").length < 16;   // 채널은 값 열이 많은 시계열에서만
}
$("pick-cols").onclick = (e) => cycleRoles(e, st.pick.roles, drawPick);
$("pick-sheet").onchange = () => openPick(st.pick.path, $("pick-sheet").value);
async function openPick(path, sheet, preset) {          // preset: 표 다듬기의 샘플 번호 열·상태 열 이름
  $("data-issues").innerHTML = "";
  try {
    const r = await api("/api/data/columns", sheet ? { path, sheet } : { path });
    st.pick = { path, cols: r.columns, roles: r.columns.map((c) => c.role), sheet: r.sheet || null,
      tw: preset && preset.recipe ? { recipe: preset.recipe, task: preset.task } : null };   // 표 다듬기 결과: 레시피(⑤ 추론에 같은 단계)·짐작한 과제
    const many = (r.sheets || []).length > 1;               // 엑셀 시트가 여럿: 내용이 가장 큰 시트로 열고 바꿀 수 있게
    $("pick-sheet-box").hidden = !many;
    if (many) $("pick-sheet").innerHTML = r.sheets.map((n) => `<option${n === r.sheet ? " selected" : ""}>${esc(n)}</option>`).join("");
    if (r.group !== null && r.group !== undefined && groupOk() && !(st.sub && !st.autoTask && st.sub.input === "tabular") &&
        st.pick.roles[r.group] !== "target") {                // 샘플 번호로 보이는 열 (값이 덩어리로 이어짐), 샘플마다 다시 세는 순번 열은 안 씀
      st.pick.roles[r.group] = "group";
      for (const j of r.group_skip || []) if (st.pick.roles[j] === "input") st.pick.roles[j] = "skip";
    }
    if (preset) {                                            // 표 다듬기 결과: 짐작한 역할에서 다시 (웹·설치형 같은 규칙)
      const at = (name) => r.columns.findIndex((c) => c.name === name);
      const sj = preset.state ? at(preset.state) : -1, gj = preset.group ? at(preset.group) : -1;
      let roles = r.columns.map((c, j) => (j === sj ? "target" : sj >= 0 && c.role === "target" ? "input" : c.role === "group" ? "input" : c.role));
      if (gj >= 0 && gj !== sj && groupOk() && !(st.sub && !st.autoTask && st.sub.input === "tabular")) {   // 세로로 긴 시계열
        roles[gj] = "group";
        if (gj === r.group) for (const j of r.group_skip || []) if (roles[j] === "input") roles[j] = "skip";   // 샘플마다 다시 세는 순번 열
      }
      st.pick.roles = roles.map((x, j) => (x === "input" && r.columns[j].kind === "text" ? "skip" : x));   // 글자 열은 안 씀
    }
    const seg = !!st.sub && !st.autoTask && st.sub.task === "segmentation";
    $("pick-file").textContent = $("csv-path").value || path.split(/[\\/]/).pop();
    $("pick-info").textContent = `${r.n_rows}행 · 열 ${r.columns.length}개`;
    $("pick-ch-box").hidden = seg || (!!st.sub && !st.autoTask && st.sub.input === "tabular");
    $("pick-len-box").hidden = !seg;
    $("pick-channels").value = 1;
    $("pick-length").value = "";
    $("csv-pick").hidden = false;
    drawPick();
    $("csv-pick").scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (e) {
    showError(e);
    $("data-issues").innerHTML = (e.issues || []).map((i) => `<li>${esc(i.message)}<span class="hint">→ ${esc(i.hint)}</span></li>`).join("");
  }
}
$("btn-pick-load").onclick = async () => {
  const roles = st.pick.roles, seg = !$("pick-len-box").hidden;
  if (!rolePick(roles, "target").length) return showMessage("정답 열을 하나 이상 고르세요", "열 이름을 눌러 '정답'으로 바꾸세요");
  if (!rolePick(roles, "input").length) return showMessage("입력 열을 하나 이상 고르세요", "열 이름을 눌러 '입력'으로 바꾸세요");
  if (seg && rolePick(roles, "target").length !== 1) return showMessage("상태 열은 하나만 고르세요", "열 이름을 눌러 '정답'을 하나만 남기세요");
  const grp = rolePick(roles, "group");
  if (grp.length && rolePick(roles, "target").length !== 1) return showMessage("샘플 번호로 묶을 때는 정답 열을 하나만 고르세요", "열 이름을 눌러 '정답'을 하나만 남기세요");
  const o = Object.assign(dataOptions(), { path: st.pick.path, targets: rolePick(roles, "target"), skip: rolePick(roles, "skip"),
    channels: $("pick-ch-box").hidden ? 1 : Number($("pick-channels").value) || 1, ...(grp.length ? { group: grp[0] } : {}),
    ...(st.pick.sheet ? { sheet: st.pick.sheet } : {}) });
  delete o.label_col;
  if (seg) { o.task = "segmentation"; if (Number($("pick-length").value)) o.length = Number($("pick-length").value); }
  const tw = st.pick.tw;
  if (tw) {
    o.tablework = tw.recipe;
    if ((!st.sub || st.autoTask) && tw.task === "segmentation" && grp.length && rolePick(roles, "target").length === 1) o.task = "segmentation";   // 과제를 안 골랐으면 짐작대로
  }
  st.pickLoad = tw ? o : null;                              // ② 짐작한 과제 줄의 [구간 분할로 바꾸기]·[분류로 바꾸기]
  st.pickTask = tw ? tw.task || null : null;                // 표 다듬기의 짐작: 샘플마다 상태가 같으면 classification
  if (await loadData(o)) $("csv-pick").hidden = true;
};
$("btn-role-reload").onclick = () => {
  const pick = (r) => rolePick(st.roles, r);
  if (!pick("target").length) return showMessage("정답 열을 하나 이상 고르세요", "열 이름을 눌러 '정답'으로 바꾸세요");
  if (st.summary.task === "segmentation" && pick("target").length !== 1) return showMessage("상태 열은 하나만 고르세요", "열 이름을 눌러 '정답'을 하나만 남기세요");
  const grp = pick("group");
  if (grp.length && pick("target").length !== 1) return showMessage("샘플 번호로 묶을 때는 정답 열을 하나만 고르세요", "열 이름을 눌러 '정답'을 하나만 남기세요");
  const sameGroup = grp.length && st.summary.columns[grp[0]].role === "group";   // 묶음이 그대로면 길이 칸 값을 씀
  const keepGroup = (grp.length ? grp[0] : -1) === st.summary.columns.findIndex((c) => c.role === "group");   // 구간 분할: 묶음이 바뀌면 창 길이를 다시 짐작
  loadData({ roles_reload: { targets: pick("target"), skip: pick("skip"), channels: Number($("role-channels").value) || 1,
    group: grp.length ? grp[0] : null,
    length: (st.summary.task === "segmentation" && keepGroup) || sameGroup ? Number($("role-length").value) || 0 : 0 } });
};
function renderFcBox(s) {                               // 예측 데이터: 맞힐 열·입력·예측 길이·간격을 바꿔 다시 만들기
  const fc = s.forecast;
  $("fc-box").hidden = !fc;
  if (!fc) return;
  $("fc-column").innerHTML = fc.columns.map((c) => `<option${c === fc.column ? " selected" : ""}>${esc(c)}</option>`).join("");
  $("fc-column").disabled = fc.columns.length < 2;
  $("fc-L").value = s.length; $("fc-H").value = fc.horizon; $("fc-stride").value = fc.stride;
  $("fc-cal-box").hidden = !fc.has_times;
  $("fc-cal").checked = fc.calendar.length > 0;
  $("fc-time-col").textContent = fc.time_column || "";
  $("fc-note").textContent = "";
}
$("btn-fc-reload").onclick = () => loadData({ forecast_reload: { column: $("fc-column").value, L: Number($("fc-L").value) || 0,
  H: Number($("fc-H").value) || 0, stride: Number($("fc-stride").value) || 0, calendar: $("fc-cal").checked } });
$("btn-csv").onclick = () => {
  if (!pathVal("csv-path")) return showMessage("CSV 파일 경로를 넣으세요", "예: C:\\data\\ecg.csv");
  const o = Object.assign(dataOptions(), { path: pathVal("csv-path") });
  const own = st.sub && !st.autoTask;
  if (own && st.sub.input === "image") { o.image_width = Number($("image-width").value) || 0; return loadData(o); }   // 픽셀 CSV: 비우면 정사각형
  if (own && st.sub.task === "forecast") return loadData(o);                  // 시계열 예측: 맞힐 열은 불러온 뒤 고름
  openPick(pathVal("csv-path"));                                                // 그 밖: 열 고르기를 먼저
};
// 샘플마다 CSV 하나인 폴더 (시계열): 살펴보기 → 값 열·길이·정답 표 고르기 → 불러오기
const MODE_TEXT = { folders: "정답: 하위 폴더", file: "정답: 정답 표", none: "정답 없음" };
async function scanSeries() {
  const path = pathVal("series-path");
  if (!path) return showMessage("폴더 경로를 넣으세요", "예: C:\\data\\사이클 (사이클·환자마다 CSV 하나)");
  const label_file = pathVal("series-label-file");
  $("data-issues").innerHTML = "";
  try {
    const s = await api("/api/data/scan_folder", label_file ? { path, label_file } : { path });
    st.seriesScan = s;
    $("series-box").hidden = false;
    const [lo, med, hi] = s.lengths;
    $("series-info").innerHTML = `CSV <b>${s.n_files}</b>개 · 길이 <b>${lo}–${hi}</b> (중앙값 ${med}) · <b>${MODE_TEXT[s.mode]}</b>` +
      (s.classes ? ` (${s.classes.map(esc).join(", ")})` : "") +
      (s.skipped.length ? `<div class="muted">${s.skipped.map(esc).join(" · ")}</div>` : "");
    const prev = seriesColumns(), same = st.seriesScanPath === path;   // 같은 폴더를 다시 볼 때만 고른 값 유지
    st.seriesScanPath = path;
    const keep = same && prev.length && prev.every((c) => s.columns.includes(c)) ? prev : [s.default_column];
    $("series-columns").innerHTML = s.columns.map((c) => `<label class="chk"><input type="checkbox" value="${esc(c)}"${keep.includes(c) ? " checked" : ""}> ${esc(c)}</label>`).join("");
    if (!same || !$("series-length").value) $("series-length").value = s.default_length;
    const none = s.mode === "none";
    $("btn-series-load").hidden = none;
    $("series-guide").hidden = !none;
    if (none) $("series-guide").innerHTML = `<b>정답(클래스)이 없어 학습할 수 없습니다.</b> 아래 중 하나로 정답을 알려 주세요.<ol>` +
      `<li>클래스마다 하위 폴더로 나누기: <code>폴더/정상/*.csv</code>, <code>폴더/이상/*.csv</code></li>` +
      `<li>정답 표 CSV를 만들어 위 '정답 표 CSV' 칸에 넣기: 첫 열 = 파일 이름, 둘째 열 = 정답 (예: <code>Cycle_10,정상</code>)</li>` +
      (WEB ? `<li><a href="label.html" target="_blank" rel="noopener">데이터 준비에서 정답 붙이기</a> (새 탭): 같은 폴더를 고르고 정답을 붙인 뒤, 여기 '준비한 데이터'에서 불러오기</li></ol>`
        : `<li><a href="/label?folder=${encodeURIComponent(path)}&column=${encodeURIComponent(seriesColumns()[0] || "")}" target="_blank">` +
          `데이터 준비에서 정답 붙이기</a> (새 탭): 격자로 훑고, 규칙으로 한꺼번에, 하나씩 크게 보며</li></ol>`);
  } catch (e) {
    showError(e);
    $("data-issues").innerHTML = (e.issues || []).map((i) => `<li>${esc(i.message)}<span class="hint">→ ${esc(i.hint)}</span></li>`).join("");
  }
}
$("btn-series-scan").onclick = scanSeries;
function seriesColumns() { return [...document.querySelectorAll("#series-columns input:checked")].map((el) => el.value); }   // 둘 이상이면 여러 채널
$("btn-label").onclick = () => window.open(WEB ? "label.html" : "/label", "_blank");   // 데이터 준비는 따로 페이지 (새 탭)
$("series-path").oninput = () => {                        // 폴더를 바꾸면 이전 살펴보기 결과는 버림
  st.seriesScan = null;
  $("series-box").hidden = true;
};
$("series-label-file").onchange = () => { if (pathVal("series-path")) scanSeries(); };
$("btn-series-load").onclick = async () => {
  const cols = seriesColumns();
  if (!cols.length) return showMessage("값 열을 하나 이상 고르세요", "둘 이상 고르면 여러 채널 시계열이 됩니다");
  const o = Object.assign(dataOptions(), { series_folder: pathVal("series-path"), column: cols.length > 1 ? cols : cols[0],
    length: Number($("series-length").value) || (st.seriesScan && st.seriesScan.default_length) || 64,
    resample: $("series-resample").value });
  const lf = pathVal("series-label-file");
  if (lf) o.label_file = lf;
  delete o.label_col;                                      // 폴더 방식에는 '정답 열 번호'가 없음
  if (!(await loadData(o))) return;                      // 실패하면 이전 데이터 카드에 덧붙이지 않음
  if (st.summary && st.seriesScan) {
    const [lo, , hi] = st.seriesScan.lengths;
    $("data-cards").insertAdjacentHTML("beforeend", `<div class="card"><div class="k">원래 길이</div><div class="v">${lo}–${hi} → ${st.summary.length}</div></div>`);
  }
};
$("btn-audio").onclick = async () => {
  if (!pathVal("audio-path")) return showMessage("소리 폴더 경로를 넣으세요", "예: C:\\data\\소리 (안에 클래스별 하위 폴더)");
  const b = $("btn-audio"), label = b.textContent, o = Object.assign(dataOptions(), { audio_folder: pathVal("audio-path"), audio_seconds: Number($("audio-len").value) || 1 });
  delete o.label_col;
  b.disabled = true; b.textContent = "불러오는 중…";
  try { await loadData(o); } finally { b.disabled = false; b.textContent = label; }
};
$("btn-folder").onclick = () => {
  if (!pathVal("folder-path")) return showMessage("이미지 폴더 경로를 넣으세요", "예: C:\\data\\사진 (안에 클래스별 하위 폴더)");
  const lf = pathVal("folder-label-file");                // 정답 표가 있으면 하위 폴더 대신 표의 정답 (표에 없는 그림은 뺌)
  loadData(Object.assign(dataOptions(), { folder: pathVal("folder-path"), size: Number($("folder-size").value), ...($("folder-color").value === "rgb" ? { color: true } : {}),
    ...(lf ? { label_file: lf, only_labeled: true } : {}) }));
};

// ------------------------------------------------------------ ② 모델
function ensureEditor() {
  if (!st.ed) {
    st.ed = F.mount({ canvas: $("canvas"), palette: $("palette"), settings: $("settings") },
      { onChange: (g) => { st.graph = g; scheduleCheck(); }, getSummary: () => st.summary,
        onHint: (msg) => showMessage(msg, "", "", true), getInput: inputKind, onPreview: (id) => { st.previewNode = id; runPreview(); },
        onHistory: (u, r) => { $("btn-undo").disabled = !u; $("btn-redo").disabled = !r; },
        onZoom: (z) => ($("zoom-reset").textContent = Math.round(z * 100) + "%"),
        onSelect: (ids, edge) => {                       // 폰: 상자·선을 누르면 아래 막대가 그 상자 막대로 ([설정]을 눌러야 판), 빈 곳이면 원래 막대
          if (!phoneW()) return;
          const key = JSON.stringify([ids, edge]), on = !!(ids.length || edge);
          st.sideKey = key;
          dockSel(on);
          sideTop();
          if (!on) sheet("side", false);
        },
        onMode: (m) => { if (m) sheet("palette", false); },
        onPlaced: () => sheet("palette", false) });
    mountSheets();
    let es = "ortho";
    try { es = localStorage.getItem("dlstudio-edge-style") || "ortho"; } catch (e) { /* 없음 */ }
    $("edge-style").value = es;
    let fd = "v";
    try { fd = localStorage.getItem("dlstudio-flow-dir") || "v"; } catch (e) { /* 없음 */ }
    $("flow-dir").value = fd;
    wrapText();
    st.ed.setFlowDir(fd, false);
    let aw = false;
    try { aw = localStorage.getItem("dlstudio-auto-wrap") === "1"; } catch (e) { /* 없음 */ }
    $("auto-wrap").checked = aw;
    st.ed.setWrap(aw);
    st.ed.setEdgeStyle(es);
    setGraph(st.pendingGraph || (st.tpl ? st.tpl.graph : st.defaults.length ? st.defaults[0].graph : EMPTY_GRAPH));
  }
}
const sig = (g) => JSON.stringify(F.stripView(g || { nodes: [] }));   // 모델 비교: 화면용 값(위치·크기)은 빼고
const EMPTY_GRAPH = { version: 2, nodes: [{ id: "input", type: "input" }, { id: "n1", type: "output", inputs: ["input"] }] };
function setGraph(g, fresh) {
  ensureEditor();
  st.graph = JSON.parse(JSON.stringify(g));
  st.ed.set(st.graph, fresh);
  scheduleCheck();
  fitSoon();
}
// 모델을 통째로 바꾸면(대표 모델·프로젝트 열기) 처음에는 전체 보기. 판이 보일 때 맞춤 (안 보이면 모델 화면을 열 때)
function fitSoon() {
  st.fitPending = true;
  if (!st.ed || $("step-model").hidden || !$("canvas").clientWidth) return;
  requestAnimationFrame(() => { if (st.fitPending && st.ed) { st.ed.zoomOpen(); st.fitPending = false; } });
}
function scheduleCheck() {
  st.checkSeq++;                                         // 바뀌기 전 그래프의 검사 결과가 늦게 와도 그리지 않음
  clearTimeout(st.checkTimer);
  st.checkTimer = setTimeout(runCheck, 500);
}
async function runCheck() {
  if (!st.ed) return;
  const graph = st.graph;
  st.graphJson = sig(graph);
  if (!st.summary) {
    $("check-status").textContent = "② 데이터를 먼저 불러오세요";
    return;
  }
  const seq = ++st.checkSeq;
  $("check-status").textContent = "계산 중…";
  try {
    const c = await api("/api/model/check", { graph });
    if (seq !== st.checkSeq) return;
    st.checked = c;
    st.ed.decorate(c);
    $("check-status").textContent = c.ok ? "학습할 수 있음" : `문제 ${c.issues.length}개`;
    $("check-status").classList.toggle("bad", !c.ok);           // 폰: 문제가 있을 때만 보임
    renderIssues(c);
    renderPanel(c.panel);
    if (st.previewNode && !$("preview-box").hidden) runPreview();          // 미리보기를 켜 두었으면 고친 모델로 다시
  } catch (e) {
    if (seq === st.checkSeq) { $("check-status").textContent = ""; showError(e); }
  }
  markSteps();
}
function renderIssues(c) {
  $("model-issues").innerHTML = c.issues.length
    ? c.issues.map((i) => `<li data-node="${esc(i.node)}">${esc(i.message)}<span class="hint">→ ${esc(i.hint)}</span></li>`).join("")
    : `<li class="muted">없음</li>`;
}
$("model-issues").onclick = (e) => {                     // 문제를 누르면 그 상자를 선택
  const li = e.target.closest("[data-node]");
  if (li && st.ed && li.dataset.node) st.ed.select(li.dataset.node);
};
function renderWarnings(el, warns) {
  $(el).innerHTML = (warns || []).map((w) => `<li>⚠ ${esc(w.message)}<span class="hint">→ ${esc(w.hint)}</span></li>`).join("");
}
function renderConfusion(el, cm, recall, caption, pickable = false, classNames = null) {
  $("cm-pick").hidden = true;
  if (!cm) return ($(el).innerHTML = "");
  const names = classNames || st.summary.classes;
  let h = `<table class="cm${pickable ? " pick" : ""}"><tr><th>정답↓ 예측→</th>${names.map((n) => `<th>${esc(n)}</th>`).join("")}<th>재현율</th></tr>`;
  const mx = Math.max(1, ...cm.flat());                    // 칸 바탕: 개수에 비례한 회색 하나 (대각선은 굵은 테두리로)
  const tone = (v) => { const a = 0.6 * v / mx; return v ? ` style="background:rgba(17,17,17,${a.toFixed(3)})${a > 0.33 ? ";color:#fff" : ""}"` : ""; };
  cm.forEach((row, i) => {
    h += `<tr><th>${esc(names[i])}</th>${row.map((v, j) => `<td class="${i === j ? "diag" : ""}"${tone(v)}${pickable && v ? ` data-cell="${i},${j}" title="이 칸의 샘플 보기"` : ""}>${v}</td>`).join("")}` +
      `<td>${recall[i] === null ? "-" : pct(recall[i])}</td></tr>`;
  });
  $(el).innerHTML = h + `</table><div class="cm-cap">${esc(caption)}</div>`;
}
$("train-confusion").onclick = async (e) => {            // 혼동 행렬 칸 → 그 칸의 시험 샘플들
  const td = e.target.closest("[data-cell]");
  if (!td) return;
  const [i, j] = td.dataset.cell.split(",").map(Number), names = st.summary.classes;
  try {
    const r = await api("/api/samples", { cell: [i, j] });
    const im = st.summary.image, tab = inputKind() === "tabular" && !im;
    const au = st.summary.audio;
    const pic = (v) => (au ? specPic(v, au.n_mels, au.frames, 96, 40) : im ? svgImage(v, im[0], im[1], Math.max(2, Math.round(40 / im[1]))) : tab ? "" : svgLine(v, 120, 34));
    const item = (it) => `<button data-idx="${it.index}" title="test 샘플 ${it.index} 따라가 보기">${pic(it.input)}<span>#${it.index}</span></button>`;
    $("cm-pick").hidden = false;
    $("cm-pick").innerHTML = `<div class="cm-pick-head"><b>정답 '${esc(names[i])}' → 예측 '${esc(names[j])}'</b> ${i === j ? "(맞힌 샘플)" : "(틀린 샘플)"} ${r.indices.length}개` +
      (r.indices.length > r.items.length ? ` · 처음 ${r.items.length}개` : "") + ` <button class="x" data-close="1" aria-label="닫기">×</button></div>` +
      `<div class="cm-items">${r.items.map((it) => (au ? `<span class="cm-item">${item(it)}${sndBtn("test/" + it.index, true)}</span>` : item(it))).join("")}</div>` +
      "";
  } catch (err) { showError(err); }
};
$("cm-pick").onclick = (e) => {
  if (e.target.closest("[data-close]")) return ($("cm-pick").hidden = true);
  if (e.target.closest(".snd")) return;
  const b = e.target.closest("[data-idx]");
  if (!b) return;
  $("sample-index").value = b.dataset.idx;
  showSample();
  $("sample-box").scrollIntoView({ behavior: "smooth", block: "start" });
};
function renderPanel(p) {
  renderWarnings("panel-warnings", p && p.warnings);
  if (!p) return ($("panel").innerHTML = `<p class="muted">블록 문제를 고치면 계산됩니다</p>`);
  if (!p.ok) return ($("panel").innerHTML = `<p class="full">${esc(p.message)}</p>`);
  $("panel").innerHTML = kv([["파라미터 (배우는 값)", p.params.toLocaleString()],
    ...(p.frozen ? [["사전학습 (고정)", p.frozen.toLocaleString()]] : []),
    ["크기", `${p.mb < 0.1 ? p.mb.toFixed(3) : p.mb.toFixed(1)} MB`],
    ...(p.macs !== undefined ? [["곱셈·덧셈 (샘플 하나)", F.bigNum(p.macs)], ["중간 값 (샘플 하나)", `${p.act_mb < 0.1 ? p.act_mb.toFixed(3) : p.act_mb.toFixed(1)} MB`]] : [])]) +
    `<div class="acts img-acts"><button type="button" data-img="png">그림 저장 (PNG)</button><button type="button" data-img="svg">SVG</button></div>`;
}
function orderItems(order, graph, depth = 0, out = []) {   // 위상 순서대로 [id, 노드, 묶음 깊이] (묶음 안은 그 안 순서)
  for (const x of order || []) {
    const id = Array.isArray(x) ? x[0] : x, f = F.findNode(graph, id);
    if (f) out.push([id, f.node, depth]);
    if (Array.isArray(x)) orderItems(x[1], graph, depth + 1, out);
  }
  return out;
}
const blockName = (b) => F.label(b, st.summary);
function renderTemplateButtons() {                       // 고른 과제의 대표 모델들 (과제를 안 골랐으면 기본 예시)
  const src = st.sub ? st.sub.templates : st.defaults;
  const list = src.map((t) => [t.id, t.name, t.graph]);
  st.tplList = list;
  $("tpl-btns").innerHTML = src.map((t) => `<button data-tpl="${esc(t.id)}" title="${esc(`${t.desc}\n언제: ${t.when}`)}">${esc(t.name)}</button>`).join(" ");
  $("tpl-select").innerHTML = `<option value="" disabled>대표 모델</option>` +   // 폰: 단추 대신 한 칸 (도구 줄이 판을 덮지 않게)
    src.map((t) => `<option value="${esc(t.id)}">${esc(t.name)}</option>`).join("") + `<option value="__empty">빈 모델</option>`;
  $("tpl-select").value = st.tpl && list.some((x) => x[0] === st.tpl.id) ? st.tpl.id : "";   // 지금 고른 대표 모델 (없으면 '대표 모델')
}
function pickTemplate(id) {
  $("tpl-select").value = id;
  const t = st.sub && st.sub.templates.find((x) => x.id === id);
  if (t) return chooseTemplate(st.fam, st.sub, t);
  setGraph(st.tplList.find((x) => x[0] === id)[2]);
}
$("tpl-btns").onclick = (e) => {
  const b = e.target.closest("[data-tpl]");
  if (b) pickTemplate(b.dataset.tpl);
};
$("tpl-select").onchange = () => {
  const id = $("tpl-select").value;
  if (id === "__empty") { $("tpl-select").value = ""; return $("btn-clear").click(); }
  if (id) pickTemplate(id);
};
function setMore(btn, on) {                                 // 폰 '더 보기': 그 자리에서 펼치고 접음 (③은 보기 설정도 함께)
  const box = $(btn.getAttribute("aria-controls"));
  box.classList.toggle("open", on);
  btn.setAttribute("aria-expanded", on ? "true" : "false");
  if (box.id === "model-more") document.querySelector("#step-model .viewopt").open = on;
}
document.querySelectorAll(".more-btn").forEach((btn) => {
  btn.onclick = () => setMore(btn, btn.getAttribute("aria-expanded") !== "true");
  $(btn.getAttribute("aria-controls")).addEventListener("click", (e) => {   // 안의 단추 = PC 줄의 같은 단추를 누름, 누르면 접음
    const b = e.target.closest("[data-do]");
    if (!b) return;
    setMore(btn, false);
    $(b.dataset.do).click();
  });
});
new MutationObserver(() => {                                // 폰 '더 보기'의 이어서 학습 = PC 줄의 이어서 학습 (보이기·누를 수 있음)
  const m = document.querySelector('[data-do="btn-train-more"]'), b = $("btn-train-more");
  m.hidden = b.hidden; m.disabled = b.disabled;
}).observe($("btn-train-more"), { attributes: true, attributeFilter: ["hidden", "disabled"] });
$("btn-clear").onclick = () => { setGraph(EMPTY_GRAPH); showMessage("빈 모델로 새로 시작했습니다", "왼쪽 층을 끌어 Input과 Output 사이 선에 놓으세요. Ctrl+Z(되돌리기)로 이전 모델을 되살릴 수 있습니다", "", true); };
document.addEventListener("click", (e) => {                // 보기 설정: 바깥을 누르면 닫음 (폰은 '더 보기' 안에 펼쳐 둠)
  const d = document.querySelector(".viewopt[open]");
  if (d && !d.contains(e.target) && !phoneW()) d.open = false;
});
document.addEventListener("keydown", (e) => { const d = document.querySelector(".viewopt[open]"); if (e.key === "Escape" && d && !phoneW()) d.open = false; });
$("btn-autolayout").onclick = () => st.ed && st.ed.autoLayout();
function wrapText() {                                    // 세로(위→아래)는 열바꿈, 가로는 줄바꿈
  $("auto-wrap-text").textContent = $("flow-dir").value === "h" ? "자동 줄바꿈" : "자동 열바꿈";
}
$("auto-wrap").onchange = () => {                        // 자동 줄바꿈: 판 폭(세로면 높이)을 넘으면 다음 줄로
  try { localStorage.setItem("dlstudio-auto-wrap", $("auto-wrap").checked ? "1" : "0"); } catch (e) { /* 저장 안 돼도 됨 */ }
  if (st.ed) st.ed.setWrap($("auto-wrap").checked);
};
$("flow-dir").onchange = () => {                         // 방향은 이 브라우저에 기억
  try { localStorage.setItem("dlstudio-flow-dir", $("flow-dir").value); } catch (e) { /* 저장 안 돼도 됨 */ }
  if (st.ed) st.ed.setFlowDir($("flow-dir").value, true);
  wrapText();
};
$("edge-style").onchange = () => {                       // 선 모양은 이 브라우저에 기억 (모델에는 영향 없음)
  try { localStorage.setItem("dlstudio-edge-style", $("edge-style").value); } catch (e) { /* 저장 안 돼도 됨 */ }
  if (st.ed) st.ed.setEdgeStyle($("edge-style").value);
};
$("btn-undo").onclick = () => st.ed && st.ed.undo();
$("zoom-in").onclick = () => st.ed && st.ed.zoomIn();
$("zoom-out").onclick = () => st.ed && st.ed.zoomOut();
$("zoom-reset").onclick = () => st.ed && st.ed.zoomReset();
$("zoom-fit").onclick = () => st.ed && st.ed.zoomFit();
$("btn-redo").onclick = () => st.ed && st.ed.redo();
// ③ 폰(≤640): 블록 목록·설정은 아래에서 올라오는 판, 아래 막대 [＋ 블록] [정보] … [다음: 학습 →]
const phoneW = () => matchMedia("(max-width: 640px)").matches;
const sideEl = () => document.querySelector("#step-model .side");
function sideTop() {                                     // 설정 판: 다른 것을 고른 뒤 처음 보일 때 맨 위부터 (숨은 판은 스크롤을 바꿀 수 없어 보일 때 맞춤)
  if (!document.body.classList.contains("sheet-side") || st.sideShown === st.sideKey) return;
  sideEl().scrollTop = 0;
  st.sideShown = st.sideKey;
}
function sheetHead(el, name) {                           // 판 머리: 이름 + ✕ (PC에서는 CSS로 숨김)
  const h = document.createElement("div");
  h.className = "sheet-head";
  h.innerHTML = `<b>${esc(name)}</b><button type="button" class="x" aria-label="닫기">✕</button>`;
  el.prepend(h);
  return h;
}
function mountSheets() {
  sheetHead($("palette"), "블록").querySelector(".x").onclick = () => sheet("palette", false);
  sheetHead(sideEl(), "설정").onclick = (e) => {         // 머리를 누르면 50% ↔ 90%, ✕는 닫기
    if (e.target.closest(".x")) sheet("side", false);
    else document.body.classList.toggle("sheet-tall");
  };
  new MutationObserver(sideTitle).observe($("settings"), { childList: true });   // 설정을 바꿔 다시 그리면 머리 이름도
}
function sideTitle() {                                   // 설정 판 머리 = 설정 칸의 제목 (폰에서는 제목 대신 머리에, 아래 막대에도)
  const t = $("settings").querySelector("h4"), head = sideEl().querySelector(".sheet-head b");
  if (head) head.textContent = t ? t.textContent : "설정";
  $("dock-sel").textContent = t ? t.textContent : "";
}
function dockSel(on) {                                   // 폰 아래 막대: 고른 것이 있으면 [＋ 블록][고른 상자 이름][설정], 없으면 [＋ 블록][정보] … [다음: 학습]
  $("model-dock").classList.toggle("sel", on);
  $("dock-sel").hidden = !on;
  $("dock-side").textContent = on ? "설정" : "정보";
  sideTitle();
}
function sheet(name, on) {
  const b = document.body.classList, was = b.contains("sheet-" + name);
  b.toggle("sheet-" + name, on);
  if (on) b.remove(name === "side" ? "sheet-palette" : "sheet-side");
  if (!b.contains("sheet-side") || (name === "side" && on && !was)) b.remove("sheet-tall");
  $("sheet-back").hidden = !b.contains("sheet-palette");
  if (name !== "side" || !on) return;
  sideTop();
  sideTitle();
  requestAnimationFrame(() => {                          // 고른 상자가 판에 가리지 않게 판 위쪽으로
    if (st.ed) st.ed.reveal(sideEl().getBoundingClientRect().top - $("canvas").getBoundingClientRect().top);
  });
}
$("dock-palette").onclick = () => {                      // 놓기 중이면 취소, 아니면 목록 판 열고 닫기
  if (st.ed && st.ed.getMode()) return st.ed.cancelMode();
  sheet("palette", !document.body.classList.contains("sheet-palette"));
};
$("dock-side").onclick = () => sheet("side", !document.body.classList.contains("sheet-side"));
$("dock-sel").onclick = () => sheet("side", true);
$("sheet-back").onclick = () => sheet("palette", false);

// ------------------------------------------------------------ ③ 학습
function trainSettings() {
  lossTerms();                                              // 맞지 않는 손실 설정은 여기서 기본으로
  return { epochs: Number($("epochs").value) || 30, lr: Number($("lr").value) || 0.001, batch_size: Number($("batch").value) || 32,
    device: $("device").value, keep_best: $("keep-best").checked, early_stop: Number($("early-stop").value) || 0,
    optimizer: $("optimizer").value, weight_decay: Number($("weight-decay").value) || 0, schedule: $("schedule").value,
    grad_clip: Number($("grad-clip").value) || 0, amp: WEB ? "off" : $("amp").value,
    ...(st.loss ? { loss: st.loss } : {}) };
}
function optimText(s) {                                     // 학습 기록 비교: 'AdamW (wd 0.01) · cosine' (optim.describe)
  const o = { adam: "Adam", adamw: "AdamW", sgd: "SGD" }[s.optimizer || "adam"] || s.optimizer;
  const parts = [o + (Number(s.weight_decay) ? ` (wd ${s.weight_decay})` : "")];
  if (s.schedule && s.schedule !== "constant") parts.push({ cosine: "cosine", warmup_cosine: "warmup+cosine" }[s.schedule] || s.schedule);
  if (Number(s.grad_clip)) parts.push(`clip ${s.grad_clip}`);
  if (s.amp === "auto") parts.push("AMP");
  if (s.resume) parts.push("이어서 학습");
  return parts.join(" · ");
}
async function pollJob(id, onTick) {
  for (;;) {
    const j = await api(`/api/jobs/${id}`);
    onTick(j);
    if (j.state !== "running") return j;
    await new Promise((r) => setTimeout(r, 700));
  }
}
// 좁은 화면(≤900, 한 줄 배치)의 그래프 폭: 칸 폭만큼 그려 글자 크기를 그대로 (줄여 그리면 11px 글자가 6px). PC는 560 그대로
const narrowW = (el) => (innerWidth <= 900 ? Math.max(300, Math.min(560, (el && el.clientWidth) || innerWidth - 72)) : 560);
function drawCurve(progress, metricName) {           // 왼쪽 축 = 시험 성적 (0~100% 또는 R² 0~1), 오른쪽 축 = loss (가장 큰 값 기준)
  const loss = progress.map((p) => p.loss), vloss = progress.map((p) => p.val_loss), hasVal = vloss.some((v) => v !== undefined && v !== null);
  const W = narrowW($("curve")), H = 220, L = 46, R = 46, T = 30, B = 26, pw = W - L - R, ph = H - T - B;
  const n = progress.length, map = metricName === "map50", auc = metricName === "auc", recon = metricName === "recon";
  const acc = metricName !== "r2" && metricName !== "mean" && !auc && !recon;
  const mmax = recon && progress.length ? Math.max(1e-12, ...progress.map((p) => p.test_metric)) : 1;   // 복원 오차: 가장 큰 값 기준 (곡선이 없으면 0~1)
  const yv = (f) => T + (1 - f) * ph;
  let s = "";
  for (const f of [0, 0.5, 1]) {
    s += `<line x1="${L}" y1="${yv(f)}" x2="${L + pw}" y2="${yv(f)}" stroke="#e3e6eb"/>` +
      `<text x="${L - 6}" y="${yv(f) + 4}" font-size="11" text-anchor="end" fill="#1f5fd1">${acc ? f * 100 + "%" : recon ? Number((f * mmax).toPrecision(2)) : f}</text>`;
  }
  const lmax = Math.max(0, ...loss, ...(hasVal ? vloss.filter((v) => v !== undefined && v !== null) : [])) || 1;
  s += `<text x="${L + pw + 6}" y="${yv(1) + 4}" font-size="11" fill="#d63a2f">${Number(lmax.toPrecision(2))}</text>` +
    `<text x="${L + pw + 6}" y="${yv(0) + 4}" font-size="11" fill="#d63a2f">0</text>`;
  if (!n && !st.training) s += `<text x="${L + pw / 2}" y="${T + ph / 4 - 4}" font-size="13" text-anchor="middle" fill="#94a3b8">` +   // 두 줄로, 100%와 50% 눈금 사이 (좁은 화면에서도 눈금 글자와 겹치지 않게)
    `<tspan x="${L + pw / 2}">[학습 시작]을 누르면</tspan><tspan x="${L + pw / 2}" dy="17">epoch마다 곡선이 그려집니다</tspan></text>`;
  if (n) {
    const xs = (i) => L + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
    const lp = loss.map((v, i) => `${xs(i).toFixed(1)},${yv(v / lmax).toFixed(1)}`);
    const mp = progress.map((p, i) => `${xs(i).toFixed(1)},${yv(Math.max(0, Math.min(1, p.test_metric / mmax))).toFixed(1)}`);
    if (hasVal) {                                           // 검증 loss (점선)과 가장 좋았던 epoch (세로 점선)
      s += `<polyline fill="none" stroke="#d63a2f" stroke-width="1.5" stroke-dasharray="4 3" points="${vloss.map((v, i) => `${xs(i).toFixed(1)},${yv(v / lmax).toFixed(1)}`).join(" ")}"/>`;
      const be = progress[n - 1].best_epoch, bi = progress.findIndex((p) => p.epoch === be);
      if (bi >= 0) s += `<line x1="${xs(bi)}" y1="${T}" x2="${xs(bi)}" y2="${T + ph}" stroke="#8f8f8a" stroke-width="1.2" stroke-dasharray="3 3"/>`;
    }
    s += `<polyline fill="none" stroke="#d63a2f" stroke-width="2" points="${lp.join(" ")}"/>` +
      `<polyline fill="none" stroke="#1f5fd1" stroke-width="2" points="${mp.join(" ")}"/>`;
    if (n < 3) s += lp.map((p) => `<circle cx="${p.split(",")[0]}" cy="${p.split(",")[1]}" r="3.5" fill="#d63a2f"/>`).join("") +   // 점이 적으면 선이 안 보임
      mp.map((p) => `<circle cx="${p.split(",")[0]}" cy="${p.split(",")[1]}" r="3.5" fill="#1f5fd1"/>`).join("");
    s += n === 1 ? `<text x="${L + pw / 2}" y="${H - 8}" font-size="11" text-anchor="middle" fill="#6b7280">epoch 1</text>`
      : `<text x="${L}" y="${H - 8}" font-size="11" fill="#6b7280">epoch 1</text>` +
        `<text x="${L + pw}" y="${H - 8}" font-size="11" text-anchor="end" fill="#6b7280">${n}</text>`;
  }
  const legend = [[`test ${map ? "mAP@0.5" : auc ? "AUC" : recon ? "복원 오차" : acc ? "정확도" : metricName === "mean" ? "평균" : "R²"}`, "#1f5fd1", ""],
    ["loss", "#d63a2f", ""]];
  if (hasVal) legend.push(["검증 loss", "#d63a2f", "4 3"], ["가장 좋았던 epoch", "#6b6b66", "v"]);
  let lx = L;
  for (const [text, color, dash] of legend) {                // 범례 한 줄: 선 모양 + 이름
    s += dash === "v" ? `<line x1="${lx + 9}" y1="5" x2="${lx + 9}" y2="19" stroke="${color}" stroke-width="1.2" stroke-dasharray="3 3"/>`
      : `<line x1="${lx}" y1="12" x2="${lx + 18}" y2="12" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
    s += `<text x="${lx + 24}" y="16" font-size="12" fill="${color}">${text}</text>`;
    lx += 24 + [...text].reduce((w, c) => w + (c.charCodeAt(0) > 255 ? 12 : 7), 0) + 18;
  }
  $("curve").setAttribute("viewBox", `0 0 ${W} ${H}`);
  $("curve").innerHTML = s;
}
function showCurve() {                                    // 좁은 화면: [학습 시작]을 누르면 곡선이 보이게 (위에 붙은 시작·멈추기 줄 아래로)
  if (innerWidth > 900) return;
  const box = $("curve").closest(".box"), main = box.closest("main"), head = $("train-run");
  const stuck = head && getComputedStyle(head).position === "sticky" ? head.offsetHeight : 0;
  main.scrollBy({ top: box.getBoundingClientRect().top - main.getBoundingClientRect().top - stuck - 8, behavior: "smooth" });
}
async function runTrain(resume) {                           // resume: 지금 모델의 가중치에서 이어 학습
  if (!st.summary) return showMessage("데이터가 없음", "② 데이터 단계에서 먼저 불러오세요");
  ensureEditor();
  const graph = st.graph;
  const blocked = trainBlock();
  if (blocked) return showMessage(blocked.why, blocked.fix[0][1]);
  hideMessage();                                              // 지난 오류 알림은 지움 (이번 결과와 헷갈리지 않게)
  $("train-status").textContent = "학습 준비 중…";
  st.training = true;
  const epochs = trainSettings().epochs;
  trainBusy(true);
  showCurve();
  $("btn-train").disabled = $("btn-train-more").disabled = true;   // 두 번 눌러 두 학습이 돌지 않게
  $("btn-train-next").hidden = true;                                // 학습 중엔 [멈추기] 자리 (끝나면 markSteps가 다시 띄움)
  const oldCurve = [$("curve").innerHTML, $("curve").getAttribute("viewBox")];
  const keepOld = () => { $("step-train").classList.remove("old-result"); $("curve").innerHTML = oldCurve[0]; $("curve").setAttribute("viewBox", oldCurve[1]); };
  $("step-train").classList.add("old-result");                     // 지난 결과는 흐리게, 곡선은 비움 (끝난 것처럼 보이지 않게)
  drawCurve([], "accuracy");
  try {
    const { id } = await api("/api/train", { graph, settings: trainSettings(), ...(resume ? { resume: true } : {}) });
    st.trainJob = id;
    const json = sig(graph);
    $("train-status").textContent = "학습 중…";
    const ae = st.summary.anomaly;                              // 이상 탐지: 이상 샘플이 있으면 AUC, 없으면 복원 오차
    const metric = { classification: "accuracy", detection: "map50", segmentation: "accuracy", multi: "mean", generation: "recon" }[st.summary.task] || (ae ? (ae.n_anomaly ? "auc" : "recon") : "r2");
    const t0 = performance.now();
    const j = await pollJob(id, (j) => {
      drawCurve(j.progress, metric);
      renderLossParts(j.progress);
      const last = j.progress[j.progress.length - 1];
      const left = last && last.epoch < epochs ? ` · 약 ${fmtLeft(((performance.now() - t0) / 1000 / last.epoch) * (epochs - last.epoch))} 남음` : "";
      if (last) $("train-status").textContent = `epoch ${last.epoch} · loss ${last.loss.toFixed(4)} · test ${metricText(metric, last.test_metric)}${left}`;
      trainBusy(true, last ? last.epoch / epochs : null);
    });
    if (j.state === "done") {
      $("step-train").classList.remove("old-result");
      st.trained = true;
      st.trainedJson = json;
      st.trainedGraph = graph;
      clearPredictView();
      renderTrainResult(j.result);
      $("sample-box").hidden = false;
      showSample();
      const r = j.result;
      $("train-status").textContent = r.stopped ? `멈춤 (${r.epochs_done} epoch)` : "끝남";
      loadRuns();
      showMessage(`${r.stopped ? `학습 멈춤 (${r.epochs_done} epoch)` : "학습 끝남"}: test ${metricText(r.metric_name, r.test_metric)}`,
        "", "", true);
    } else if (j.state === "cancelled") { keepOld(); $("train-status").textContent = "멈춤"; }
    else { keepOld(); $("train-status").textContent = "실패"; showMessage("학습 실패", "학습률을 낮추거나 블록을 바꿔 보세요", j.error); }
  } catch (e) { keepOld(); $("train-status").textContent = ""; showError(e); }
  st.training = false;
  trainBusy(false);
  $("btn-train-more").disabled = false;
  markSteps();
}
$("btn-train").onclick = () => runTrain(false);
$("btn-train-more").onclick = () => runTrain(true);
function trainBusy(on, frac = null) {                         // 학습 중: 도는 표시 + epoch 막대 (첫 epoch 전에는 흐르는 막대)
  $("train-status").classList.toggle("busy", on);
  $("train-run").classList.toggle("training", on);         // 폰: 학습 중엔 [학습 시작] 자리에 [멈추기]
  const bar = $("train-bar");
  bar.hidden = !on;
  bar.classList.toggle("indet", on && frac === null);
  bar.firstElementChild.style.width = on && frac !== null ? `${Math.min(100, frac * 100)}%` : "";
}
$("btn-train-stop").onclick = () => st.trainJob && api(`/api/jobs/${st.trainJob}/cancel`, {}).catch(showError);
function renderSegResult(r) {                             // 구간 분할: 시점 정확도·혼동 행렬, 시험 창의 정답·예측 띠
  const names = st.summary.classes, a = r.test_metric;
  const v = a >= 0.9 ? ["good", `test 시점의 ${pct(a)}를 맞혔습니다.`, ""]
    : a >= 0.7 ? ["warn", `test 시점의 ${pct(a)}를 맞혔습니다. 짧은 상태를 놓치는 곳이 있습니다.`, "Epochs를 늘리거나 다른 대표 모델(U-Net식)을 써 보세요."]
    : ["bad", `test 시점의 ${pct(a)}만 맞혔습니다.`, "Epochs를 늘리거나, 필터를 더 넓게 보는 모델(TCN)을 써 보세요."];
  $("train-result").innerHTML = kv([["Epochs", epochsText(r)], ["test 시점 정확도", `<b>${pct(a)}</b>`], ["train 시점 정확도", pct(r.train_metric)]]) +
    `<div class="verdict ${v[0]}"><b>${esc(v[1])}</b>${v[2] ? `<div>다음: ${esc(v[2])}</div>` : ""}</div>`;
  renderWarnings("train-warnings", r.warnings);
  renderConfusion("train-confusion", r.confusion, r.recall, "시점마다 센 혼동 행렬");
  $("train-scatter").innerHTML = "";
  $("det-box").hidden = false;
  $("det-box").innerHTML = `<h3>test 창 (상태가 많이 바뀌는 것)</h3><div class="seg-gallery">` + r.seg_samples.map((p) =>
    `<div class="fc-card">${svgLine(p.x, 300, 60)}${segStrip(p.truth, 300)}${segStrip(p.pred, 300)}<div class="muted">맞힌 시점 ${pct(p.acc)}</div></div>`).join("") +
    `</div><p class="muted fc-legend">띠: 위 = 정답, 아래 = 예측</p>` + segLegend(names, segHasNone(r.seg_samples.map((p) => p.truth)));
}
function renderMultiResult(r, pick = 0) {                  // 정답 여러 개: 정답마다 성적 탭 → 그 정답의 혼동 행렬·산점도
  st.multiResult = r;
  $("det-box").hidden = true;
  pick = Math.max(0, Math.min(pick, r.heads.length - 1));
  const one = (h, v) => (v === null || v === undefined ? "-" : h.kind === "class" ? pct(v) : `R² ${v.toFixed(3)}`);
  const h = r.heads[pick];
  const rows = [["Epochs", epochsText(r)], ["test 평균", `<b>${r.test_metric.toFixed(3)}</b>`], ["train 평균", r.train_metric === null || r.train_metric === undefined ? "-" : r.train_metric.toFixed(3)]];
  const val = (v) => (v === null || v === undefined ? "-" : h.kind === "class" ? pct(v) : v.toFixed(3));   // 이름 칸에 정확도·R²가 있으니 값만
  const detail = [[`test ${h.kind === "class" ? "정확도" : "R²"}`, `<b>${val(h.metric)}</b>`], [`train ${h.kind === "class" ? "정확도" : "R²"}`, val(h.train_metric)]];
  if (h.kind === "value") detail.push(["test 평균 오차 MAE", Number(h.mae.toPrecision(4))]);
  $("train-result").innerHTML = kv(rows) +
    `<div class="head-tabs" role="tablist">${r.heads.map((x, i) => `<button type="button" role="tab" data-head="${i}" aria-selected="${i === pick}">${esc(x.name)} <b>${one(x, x.metric)}</b></button>`).join("")}</div>` +
    kv(detail);
  renderWarnings("train-warnings", r.warnings);
  if (h.kind === "class") {
    renderConfusion("train-confusion", h.confusion, h.recall, `test 데이터 · ${h.name}`, false, h.classes);
    $("train-scatter").innerHTML = "";
  } else {
    renderConfusion("train-confusion", null);
    renderScatter("train-scatter", h.scatter, h.mae, `test 데이터 · ${h.name}`);
  }
}
$("train-result").addEventListener("click", (e) => {
  const b = e.target.closest("[data-head]");
  if (b && st.multiResult) renderMultiResult(st.multiResult, Number(b.dataset.head));
});
function renderTrainResult(r) {
  drawCurve(r.curve || [], r.metric_name);                // 저장해 둔 학습 곡선 (프로젝트를 다시 열어도 보임, 예전 결과는 빈 축)
  if (r.heads) return renderMultiResult(r);
  if (r.seg_samples) return renderSegResult(r);
  if (r.metric_name === "map50") return renderDetResult(r);
  if (r.fc_samples) return renderFcResult(r);
  if (r.ae_samples) return renderAeResult(r);
  if (r.recon) return renderGenResult(r);
  $("det-box").hidden = true;
  const isAcc = r.metric_name === "accuracy";
  const f = (v) => (v === null ? "-" : isAcc ? pct(v) : v.toFixed(3));
  const m = (v) => (v === null || v === undefined ? "-" : Number(v.toPrecision(4)));
  const has = (v) => v !== null && v !== undefined;
  const base = isAcc ? baselineOf(r) : null;
  const rows = [["Epochs", epochsText(r)], [`test ${isAcc ? "정확도" : "R²"}`, `<b>${f(r.test_metric)}</b>`]];
  if (has(r.train_metric)) rows.push([`train ${isAcc ? "정확도" : "R²"}`, f(r.train_metric)]);
  if (has(base)) rows.push(["찍기 기준", pct(base)]);
  if (!isAcc) rows.push(["test 평균 오차 MAE", m(r.mae)], ["찍기 기준", `R² 0 <span class="muted">(늘 평균값만 답할 때)</span>`]);
  const v = verdict(r, base);
  $("train-result").innerHTML = kv(rows) + (v ? `<div class="verdict ${v[0]}"><b>${esc(v[1])}</b>${v[2] ? `<div>다음: ${esc(v[2])}</div>` : ""}</div>` : "");
  renderWarnings("train-warnings", r.warnings);
  renderConfusion("train-confusion", r.confusion, r.recall, "test 데이터", Array.isArray(r.pred));
  renderScatter("train-scatter", r.scatter, r.mae, "test 데이터");
}
// ---------------- 생성 결과: 복원 오차, 시험 샘플과 되살린 것, 새 샘플 만들기 (정규분포에서 뽑아 디코더로)
function genPic(v, w = 150) {                              // 샘플 하나 → 그림·신호·표 한 줄
  const s = st.summary, im = s.image;
  if (im) return svgImage(v, im[0], im[1], Math.max(2, Math.round(w / 1.6 / im[1])));
  if (inputKind() === "tabular") return `<span class="mono">${v.slice(0, 6).map((x) => Number(x.toPrecision(4))).join(", ")}${v.length > 6 ? " …" : ""}</span>`;
  return (s.channels || 1) > 1 ? svgChannels(v, s.channels, w, 50) : svgSeries([{ v, color: FC_COLORS.pred }], w, 50);
}
function renderGenResult(r) {
  const wide = st.summary.image ? "" : " wide";               // 신호·표는 칸을 넓게
  const m = (v) => (v === null || v === undefined ? "-" : Number(v.toPrecision(4)));
  $("train-result").innerHTML = kv([["Epochs", epochsText(r)], ["test 복원 오차", `<b>${m(r.test_metric)}</b>`], ["train 복원 오차", m(r.train_metric)]]);
  renderWarnings("train-warnings", r.warnings);
  $("train-confusion").innerHTML = $("train-scatter").innerHTML = "";
  $("det-box").hidden = false;
  $("det-box").innerHTML = `<h3>test 샘플 → 되살린 것</h3><div class="gen-grid pair${wide}">` +
    r.recon.map((p) => `<div class="gen-cell">${genPic(p.input, 110)}${genPic(p.output, 110)}</div>`).join("") + `</div>`;
  $("gen-out").innerHTML = "";                                // 모델이 바뀌었으니 ⑤의 샘플은 새로
  $("gen-judge").hidden = true;
  st.genSeed = 0;
  st.genCsv = null;
  $("gen-csv").disabled = true;
}
// ⑤ 생성 과제: 새 데이터 대신 새 샘플 만들기 (정규분포에서 뽑아 디코더로). 학습이 바뀌면 처음부터
async function makeGen() {
  try {
    const seed = st.genSeed || 0;
    st.genSeed = seed + 1;
    const label = $("gen-class-wrap").hidden || $("gen-class").value === "" ? undefined : Number($("gen-class").value);
    $("gen-make").disabled = true;
    const g = await api("/api/generate", { n: 16, seed, scale: Number($("gen-scale").value), label });
    st.genCsv = g.csv;
    $("gen-csv").disabled = false;
    $("gen-out").className = "gen-grid" + (st.summary.image ? "" : " wide");
    const j = g.judge;                                       // 분류기 채점 (진짜 데이터로 만든 kNN이 고른 클래스로 보나)
    $("gen-out").innerHTML = g.samples.map((v, i) => {
      const miss = j && j.pred[i] !== g.classes[i];
      return `<div class="gen-cell${g.classes ? " cap" : ""}">${genPic(v, 110)}` +
        (g.classes ? `<div class="${miss ? "gen-miss" : "muted"}">${esc(g.classes[i])}${miss ? ` → ${esc(j.pred[i])}` : ""}</div>` : "") + `</div>`;
    }).join("");
    $("gen-judge").hidden = !j;
    $("gen-judge").innerHTML = j ? [["분류기 채점 (고른 클래스로 봄)", `${pct(j.acc)} <span class="muted">${j.hit}/${j.n}</span>`],
      ["진짜 test 데이터", pct(j.real_acc)]]
      .map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${v}</div></div>`).join("") : "";
  } catch (e) { showError(e); }
  finally { $("gen-make").disabled = false; }
}
function genClassOptions() {                               // 클래스 조건 블록으로 학습했고 데이터에 클래스가 있으면 고를 칸
  const names = (st.summary && st.summary.gen_labels) || [];
  const on = names.length > 1 && !!st.trainedGraph && JSON.stringify(st.trainedGraph).includes('"class_cond"');
  $("gen-class-wrap").hidden = !on;
  const key = on ? names.join("\u0001") : "";
  if (on && $("gen-class").dataset.key !== key) {
    $("gen-class").dataset.key = key;
    $("gen-class").innerHTML = `<option value="">모두</option>` + names.map((c, i) => `<option value="${i}">${esc(c)}</option>`).join("");
  }
}
$("gen-make").onclick = makeGen;
$("gen-class").onchange = makeGen;
$("gen-csv").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([st.genCsv], { type: "text/csv;charset=utf-8" }));
  a.download = "generated.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
// ---------------- 시계열 예측 결과: MAE (원래 단위)·단순 예측과 비교·몇 칸 뒤까지 맞히는지·시험 창 예시
function horizonChart(model, naive, w = 300, h = 130) {   // 몇 칸 뒤 MAE: 세로축은 0부터 (작은 차이가 크게 출렁여 보이지 않게), 눈금·칸 표시
  const L = 40, R = 8, T = 6, B = 20, pw = w - L - R, ph = h - T - B, n = model.length;
  const mx = Math.max(1e-12, ...model, ...naive);
  const X = (i) => L + (n === 1 ? pw / 2 : (i / (n - 1)) * pw), Y = (v) => T + (1 - v / mx) * ph;
  const pts = (v) => v.map((y, i) => `${X(i).toFixed(1)},${Y(y).toFixed(1)}`).join(" ");
  let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="series">`;
  for (const f of [0, 0.5, 1]) s += `<line x1="${L}" x2="${L + pw}" y1="${Y(f * mx)}" y2="${Y(f * mx)}" stroke="#e3e6eb"/>` +
    `<text x="${L - 4}" y="${Y(f * mx) + 4}" font-size="10" text-anchor="end" fill="#6b7280">${Number((f * mx).toPrecision(2))}</text>`;
  if (naive.length) s += `<polyline fill="none" stroke="${FC_COLORS.naive}" stroke-width="1.4" stroke-dasharray="4 3" points="${pts(naive)}"/>`;
  s += `<polyline fill="none" stroke="${FC_COLORS.pred}" stroke-width="2" points="${pts(model)}"/>` +
    `<text x="${L}" y="${h - 5}" font-size="10" fill="#6b7280">1칸 뒤</text>` +
    `<text x="${L + pw}" y="${h - 5}" font-size="10" text-anchor="end" fill="#6b7280">${n}칸 뒤</text>`;
  return s + `</svg>`;
}
function fcVerdict(r) {
  const better = r.naive_mae > 0 ? 1 - r.mae / r.naive_mae : 0, tr = r.train_metric, t = r.test_metric;
  if (better <= 0) return ["bad", `test 구간의 평균 오차(MAE ${Number(r.mae.toPrecision(4))})가 단순 예측(${r.naive_name}, ${Number(r.naive_mae.toPrecision(4))})보다 크거나 같습니다.`,
    "Epochs를 늘리거나(50–100), 다른 대표 모델(MLP·Transformer)을 써 보거나, ② 데이터에서 입력 길이를 늘려 보세요."];
  if (tr !== null && tr !== undefined && tr - t > 0.2) return ["warn", `train 구간은 R² ${tr.toFixed(2)}인데 test 구간은 ${t.toFixed(2)}입니다. train 구간을 외운 것일 수 있습니다 (과적합).`,
    "층·채널을 줄이거나 Dropout을 넣거나, 데이터(기간)를 더 모아 보세요."];
  if (better >= 0.3) return ["good", `단순 예측(${r.naive_name})보다 오차가 ${Math.round(better * 100)}% 작습니다.`,
    ""];
  return ["warn", `단순 예측(${r.naive_name})보다 오차가 ${Math.round(better * 100)}% 작습니다. 나아졌지만 더 좋아질 수 있습니다.`,
    "Epochs를 늘리거나 다른 대표 모델을 써 보고, 입력 길이를 바꿔 보세요."];
}
function renderFcResult(r) {
  const m = (v) => (v === null || v === undefined ? "-" : Number(v.toPrecision(4)));
  const better = r.naive_mae > 0 ? 1 - r.mae / r.naive_mae : 0;
  const rows = [["Epochs", epochsText(r)], ["test 평균 오차 MAE", `<b>${m(r.mae)}</b>`], ["test RMSE", m(r.rmse)],
    ["단순 예측 MAE", `${m(r.naive_mae)} <span class="muted">${esc(r.naive_name)}</span>`],
    ["단순 예측보다", better >= 0 ? `오차 ${Math.round(better * 100)}% 작음` : `오차 ${Math.round(-better * 100)}% 큼`],
    ["test R²", r.test_metric.toFixed(3)]];
  if (r.train_metric !== null && r.train_metric !== undefined) rows.push(["train R²", r.train_metric.toFixed(3)]);
  const v = fcVerdict(r);
  $("train-result").innerHTML = kv(rows) + `<div class="verdict ${v[0]}"><b>${esc(v[1])}</b>${v[2] ? `<div>다음: ${esc(v[2])}</div>` : ""}</div>`;
  renderWarnings("train-warnings", r.warnings);
  renderConfusion("train-confusion", null);
  const H = r.mae_by_step.length;
  $("train-scatter").innerHTML = `<h3>몇 칸 뒤까지 맞히나 (test 구간 MAE)</h3>` +
    horizonChart(r.mae_by_step, r.naive_by_step || []) +
    `<p class="muted"><span style="color:${FC_COLORS.pred}">━</span> 모델 · <span style="color:${FC_COLORS.naive}">┅</span> 단순 예측</p>`;
  $("det-box").hidden = false;
  $("det-box").innerHTML = `<div class="row det-head"><h3>test 구간에서 예측한 모습</h3></div>` +
    `<p class="muted fc-legend"><span style="color:${FC_COLORS.hist}">━</span> 모델이 본 지난 값 · <span style="color:${FC_COLORS.y}">━</span> 실제 · <span style="color:${FC_COLORS.pred}">━</span> 예측</p>` +
    `<div class="fc-gallery">${r.fc_samples.map((p) => {
      const hist = p.history.slice(-Math.max(H * 3, 24));
      return `<div class="fc-card">${svgSeries([{ v: hist, color: FC_COLORS.hist }, { v: p.y, x0: hist.length, color: FC_COLORS.y, width: 1.8 },
        { v: p.pred, x0: hist.length, color: FC_COLORS.pred, width: 1.8 }], 280, 100, hist.length)}<div class="muted">test 창 ${p.index + 1}</div></div>`;
    }).join("")}</div>`;
}
// ---------------- 이상 탐지 결과: AUC·기준값·이상 점수 분포(기준값 바꿔 보기)·점수 높은 샘플의 입력과 되살린 값
function aeCounts(r, th) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  r.scores.forEach((s, i) => { const p = s > th, y = r.labels[i] === 1; if (p && y) tp++; else if (p) fp++; else if (y) fn++; else tn++; });
  return { tp, fp, fn, tn };
}
function aeVerdict(r) {
  const dist = r.mode === "distance";
  if (r.metric_name === "recon" && dist) return ["warn", "test 데이터에 이상 샘플이 없어 얼마나 잘 찾는지는 잴 수 없습니다.",
    "이상 샘플(결함 등)이 조금이라도 있으면 함께 넣어 보세요. 정답 열에 정상이 아닌 이름이 있으면 이상으로 봅니다."];
  if (dist && r.auc < 0.9) return [r.auc < 0.6 ? "bad" : "warn", `AUC ${r.auc.toFixed(2)} — 이상과 정상의 점수가 ${r.auc < 0.6 ? "거의 " : ""}섞여 있습니다.`,
    "사전학습 블록의 입력 크기를 바꿔 보거나(예: 224), 정상 그림을 더 모아 보세요. 아래 분포에서 기준값도 조정해 보세요."];
  if (r.metric_name === "recon") return ["warn", "test 데이터에 이상 샘플이 없어 얼마나 잘 찾는지는 잴 수 없습니다. 정상을 얼마나 잘 되살리는지만 봅니다.",
    "이상 샘플(결함 등)이 조금이라도 있으면 함께 넣어 보세요. 정답 열에 정상이 아닌 이름이 있으면 이상으로 봅니다."];
  const a = r.auc;
  if (a < 0.6) return ["bad", `AUC ${a.toFixed(2)} — 이상과 정상의 점수가 거의 섞여 있습니다.`,
    "Epochs를 늘리거나, 다른 대표 모델(Conv 오토인코더)을 써 보거나, 가운데 Dense를 더 작게 해 보세요."];
  if (a >= 0.9) return ["good", `AUC ${a.toFixed(2)} — 이상 샘플의 점수가 대부분 정상보다 높습니다.`,
    ""];
  return ["warn", `AUC ${a.toFixed(2)} — 이상을 어느 정도 가려내지만 섞이는 것이 있습니다.`,
    "Epochs를 늘리거나 다른 대표 모델을 써 보고, 아래 분포에서 기준값을 조정해 보세요."];
}
function aeHist(r, th) {                                   // 점수 분포: 정상(초록)·이상(빨강) 막대, 기준값 세로선
  const all = r.scores.concat(r.train_scores), sorted = all.slice().sort((a, b) => a - b);
  const hi = Math.max(sorted[Math.floor(sorted.length * 0.99)] || 1, th * 1.2), nb = 30, W = narrowW($("ae-hist")), Hh = 150, B = 22;
  const lo0 = Math.min(sorted[Math.floor(sorted.length * 0.01)] || 0, th);
  const logx = lo0 > 0 && hi / lo0 > 20;                   // 점수가 여러 자릿수에 걸치면 로그 눈금 (정상이 맨 왼쪽 한 칸에 몰리지 않게)
  const lo = logx ? Math.max(lo0, hi * 1e-4) : 0;
  const pos = (s) => Math.max(0, Math.min(1, logx ? Math.log(Math.max(s, lo) / lo) / Math.log(hi / lo) : s / hi));
  const bins = (arr) => { const c = new Array(nb).fill(0); arr.forEach((s) => c[Math.min(nb - 1, Math.floor(pos(s) * nb))]++); return c; };
  const nor = bins(r.scores.filter((_, i) => r.labels[i] === 0)), ab = bins(r.scores.filter((_, i) => r.labels[i] === 1));
  const mx = Math.max(1, ...nor, ...ab), bw = (W - 8) / nb;
  let s = `<svg viewBox="0 0 ${W} ${Hh}" width="${W}" height="${Hh}" class="ae-hist">`;
  for (let k = 0; k < nb; k++) {
    const x = 4 + k * bw, hn = (nor[k] / mx) * (Hh - B - 6), ha = (ab[k] / mx) * (Hh - B - 6);
    s += `<rect x="${x}" y="${Hh - B - hn}" width="${bw / 2 - 1}" height="${hn}" fill="#9a9a94"/>` +
      `<rect x="${x + bw / 2}" y="${Hh - B - ha}" width="${bw / 2 - 1}" height="${ha}" fill="#111"/>`;
  }
  const tx = 4 + pos(th) * (W - 8);
  s += `<line x1="${tx}" y1="0" x2="${tx}" y2="${Hh - B}" stroke="#0f172a" stroke-width="2" stroke-dasharray="4 3"/>` +
    `<text x="${tx + 4}" y="12" font-size="11" fill="#0f172a">기준값</text>` +
    `<text x="4" y="${Hh - 6}" font-size="11" fill="#6b7280">${logx ? Number(lo.toPrecision(2)) : 0}</text><text x="${W - 4}" y="${Hh - 6}" font-size="11" text-anchor="end" fill="#6b7280">${Number(hi.toPrecision(2))}+</text>`;
  return s + `</svg>`;
}
function renderAeResult(r) {
  const m = (v) => (v === null || v === undefined ? "-" : Number(v.toPrecision(3)));
  const both = r.metric_name === "auc";
  const rows = [["Epochs", epochsText(r)]];
  if (both) rows.push(["test AUC", `<b>${r.auc.toFixed(3)}</b>`]);
  else rows.push(["test 정상의 평균 이상 점수", `<b>${m(r.test_metric)}</b>`]);
  rows.push(["기준값 (처음)", `${m(r.threshold)} <span class="muted">(train 정상의 95%가 이 아래)</span>`]);
  const v = aeVerdict(r);
  $("train-result").innerHTML = kv(rows) + `<div class="verdict ${v[0]}"><b>${esc(v[1])}</b>${v[2] ? `<div>다음: ${esc(v[2])}</div>` : ""}</div>`;
  renderWarnings("train-warnings", r.warnings);
  renderConfusion("train-confusion", null);
  $("train-scatter").innerHTML = "";
  st.aeTh = r.threshold;
  const smax = Math.max(...r.scores, ...r.train_scores, r.threshold * 2);
  const tab = inputKind() === "tabular" && !st.summary.image, feats = st.summary.features || [];
  const emax = Math.max(1e-12, ...r.ae_samples.flatMap((p) => p.err || []));    // 차이 막대·배경은 모든 샘플에 같은 눈금
  const dist = r.mode === "distance", im = st.summary.image;                       // 정상과의 거리: 되살린 값이 없음
  $("det-box").hidden = false;
  $("det-box").innerHTML = `<div class="row det-head"><h3>이상 점수 분포 (test)</h3>` +
    `<label class="muted det-th">기준값 <input id="ae-th" type="range" min="0" max="1000" step="1" value="${Math.round(Math.sqrt(r.threshold / smax) * 1000)}"> <b id="ae-th-v"></b></label>` +
    `<button id="btn-ae-th">이 기준값을 예측에 쓰기</button></div>` +
    `<div id="ae-hist"></div><div id="ae-at" class="kv ae-at"></div>` +
    `<p class="muted"><span style="color:#9a9a94">■</span> 정상 · <span style="color:#111">■</span> 이상</p>` +
    `<h3>점수가 높은 test 샘플</h3><div class="ae-gallery">${r.ae_samples.map((p) => {
      const tag = `${p.label === 1 ? "정답 이상" : "정답 정상"} · 점수 ${m(p.score)}`;
      const pic = im
        ? [p.x].concat(p.recon ? [p.recon] : []).map((v) => `<img src="${grayURL(v, im[0], im[1])}" width="96" height="${Math.round((96 * im[0]) / im[1])}" class="ae-img" alt="">`).join("")
        : tab
        ? `<table class="attn-cols">${p.err.map((e, j) => `<tr><td>${esc(feats[j] || "열 " + (j + 1))}</td><td>${m(p.x[j])} → ${m(p.recon[j])}</td>` +
          `<td><span style="width:${Math.max(1, Math.round(Math.min(1, e / emax) * 120))}px;background:#ef4444"></span></td></tr>`).join("")}</table>`
        : svgSeries([{ v: p.x, color: "#0f172a" }, { v: p.recon, color: "#1f5fd1", dash: "4 2" }], 300, 90, null, p.err, emax);
      return `<div class="fc-card ${p.label === 1 ? "ab" : ""}">${pic}<div class="muted">${esc(tag)}</div></div>`;
    }).join("")}</div>` +
    (dist ? "" : `<p class="muted fc-legend">${im ? "왼쪽: 입력 · 오른쪽: 되살린 그림" : tab ? "열마다: 입력 → 되살린 값, 빨간 막대 = 그 열의 차이 (이상한 열)" : `<span style="color:#0f172a">━</span> 입력 · <span style="color:#1f5fd1">┅</span> 되살린 값 · 빨간 배경 = 차이가 큰 곳`}</p>`);
  const draw = () => {
    const th = st.aeTh, c = aeCounts(r, th);
    $("ae-th-v").textContent = m(th);
    $("ae-hist").innerHTML = aeHist(r, th);
    $("ae-at").innerHTML = both ? kv([["이상을 이상으로 (찾음)", `${c.tp} / ${c.tp + c.fn} <span class="muted">(재현율 ${pct(c.tp + c.fn ? c.tp / (c.tp + c.fn) : null)})</span>`],
      ["정상을 이상으로 (잘못 잡음)", `${c.fp} / ${c.fp + c.tn}`], ["이상이라고 한 것 중 진짜 이상", pct(c.tp + c.fp ? c.tp / (c.tp + c.fp) : null)]])
      : kv([["이상으로 판정되는 test 정상", `${c.fp} / ${c.fp + c.tn}`]]);
  };
  $("ae-th").oninput = (e) => { st.aeTh = (Number(e.target.value) / 1000) ** 2 * smax; draw(); };
  $("btn-ae-th").onclick = async () => {
    try {
      await api("/api/anomaly/threshold", { threshold: st.aeTh });
      r.threshold = st.aeTh;
      showMessage(`기준값을 ${m(st.aeTh)}(으)로 정했음`, "⑤ 추론과 샘플 따라가기의 이상 판정에 이 값을 씁니다", "", true);
    } catch (e) { showError(e); }
  };
  draw();
}
function detVerdict(r) {                               // 탐지 결과를 쉬운 말로 + 다음에 해 볼 일
  const t = r.test_metric, tr = r.train_metric;
  if (t === null || t === undefined) return null;
  if (t < 0.1) return ["bad", "아직 사물을 거의 찾지 못합니다.",
    "Epochs를 늘리거나(50–100), '깊은 탐지 모델'을 써 보거나, 상자를 그린 그림을 더 모아 보세요."];
  if (tr !== null && tr !== undefined && tr - t > 0.2)
    return ["warn", `train 그림은 ${pct(tr)}인데 test 그림은 ${pct(t)}입니다. train 그림을 외운 것일 수 있습니다 (과적합).`,
      "상자를 그린 그림을 더 모으거나, Epochs를 줄이거나, 채널을 줄여 보세요."];
  if (t >= 0.7) return ["good", `test 그림에서 mAP@0.5 ${pct(t)} — 사물의 위치와 종류를 잘 찾습니다.`,
    ""];
  return ["warn", `test 그림에서 mAP@0.5 ${pct(t)}입니다. 찾긴 하지만 더 좋아질 수 있습니다.`,
    "Epochs를 늘리거나 '깊은 탐지 모델'로 바꿔 보고, 아래 그림에서 어떤 사물을 놓치는지 보세요."];
}
function renderDetResult(r) {
  const cls = st.summary.classes || [], pr = r.pr || {};
  const rows = [["Epochs", epochsText(r)], ["test mAP@0.5", `<b>${pct(r.test_metric)}</b>`]];
  if (r.train_metric !== null && r.train_metric !== undefined) rows.push(["train mAP@0.5", pct(r.train_metric)]);
  (r.ap || []).forEach((a, k) => { if (a !== null) rows.push([`AP '${cls[k]}'`, pct(a)]); });
  if (pr.precision !== undefined) rows.push(["점수 50% 이상만 볼 때",
    `찾은 것 중 맞음 ${pct(pr.precision)} · 정답 중 찾음 ${pct(pr.recall)} <span class="muted">(잘못 찾음 ${pr.fp} · 놓침 ${pr.fn})</span>`]);
  const v = detVerdict(r);
  $("train-result").innerHTML = kv(rows) + (v ? `<div class="verdict ${v[0]}"><b>${esc(v[1])}</b>${v[2] ? `<div>다음: ${esc(v[2])}</div>` : ""}</div>` : "") +
    "";
  renderWarnings("train-warnings", r.warnings);
  renderConfusion("train-confusion", null);
  st.detPred = r.det_pred || null;
  $("train-scatter").innerHTML = "";
  $("det-box").hidden = !st.detPred;
  $("det-box").innerHTML = st.detPred ? `<div class="row det-head"><h3>test 그림에서 찾은 사물</h3>` +
    `<label class="muted det-th">점수 <input id="det-th" type="range" min="0.25" max="0.95" step="0.05" value="${st.detTh || 0.5}"> <b id="det-th-v">${Math.round((st.detTh || 0.5) * 100)}%</b> 이상만 보기</label></div>` +
    detLegend(cls) + `<div id="det-gallery" class="det-gallery"><p class="muted">그림을 불러오는 중…</p></div>` : "";
  if (!st.detPred) return;
  $("det-th").oninput = (e) => { st.detTh = Number(e.target.value); $("det-th-v").textContent = Math.round(st.detTh * 100) + "%"; drawDetGallery(); };
  api("/api/samples", { indices: Array.from({ length: Math.min(24, st.summary.n_test) }, (_, i) => i) })
    .then((s) => { st.detItems = s.items; drawDetGallery(); })
    .catch((e) => { $("det-gallery").innerHTML = `<p class="err">${esc(e.message || e)}</p>`; });
}
function drawDetGallery() {
  const el = $("det-gallery"), s = st.summary;
  if (!el || !st.detItems || !st.detPred) return;
  const th = st.detTh || 0.5;
  el.innerHTML = st.detItems.map((it) => {
    const p = st.detPred[it.index] || [], found = p.filter((q) => q[1] >= th).length;
    return `<div class="det-card">${detImage(it.input, s.image[0], s.image[1], 168, it.label, p, s.classes, th)}` +
      `<div class="muted">test ${it.index + 1} · 정답 ${it.label.length} · 찾음 ${found}</div></div>`;
  }).join("");
}
function baselineOf(r) {                                // 분류: 시험 데이터에서 가장 많은 클래스만 답할 때 정확도
  if (!r.confusion) return null;
  const rows = r.confusion.map((row) => row.reduce((a, b) => a + b, 0)), n = rows.reduce((a, b) => a + b, 0);
  return n ? Math.max(...rows) / n : null;
}
function verdict(r, base) {                              // 결과를 쉬운 말로 + 다음에 해 볼 일
  const t = r.test_metric, tr = r.train_metric, acc = r.metric_name === "accuracy";
  if (t === null || t === undefined) return null;
  const show = (v) => (acc ? pct(v) : v.toFixed(2));
  const gap = tr === null || tr === undefined ? 0 : tr - t;
  if (acc ? base !== null && t <= base + 0.02 : t < 0.1)
    return ["bad", acc ? `찍기 기준(${pct(base)})과 비슷합니다. 모델이 아직 거의 배우지 못했습니다.`
      : `R²가 ${t.toFixed(2)}로, 늘 평균값만 답하는 것(R² 0)과 비슷하거나 못합니다.`,
      "Epochs를 늘리거나, Learning rate를 바꿔 보거나(0.01 또는 0.0001), 다른 대표 모델을 써 보세요."];
  if (gap > (acc ? 0.1 : 0.2))
    return ["warn", `train 데이터는 ${show(tr)}인데 test 데이터는 ${show(t)}입니다. train 데이터를 외운 것일 수 있습니다 (과적합).`,
      "③ 모델에 Dropout 블록을 넣거나, 층·채널을 줄이거나, Epochs를 줄이거나, 데이터를 더 모아 보세요."];
  if (acc ? t >= 0.9 : t >= 0.8)
    return ["good", acc ? `학습에 쓰지 않은 test 데이터의 ${pct(t)}를 맞혔습니다.` : `test 데이터에서 R² ${t.toFixed(2)}로 잘 맞힙니다.`, ""];
  return ["warn", acc ? `test 데이터의 ${pct(t)}를 맞혔습니다 (찍기 기준 ${pct(base)}). 배우긴 했지만 더 좋아질 수 있습니다.`
    : `test 데이터에서 R² ${t.toFixed(2)}입니다.`,
    "Epochs를 늘리거나, 다른 대표 모델이나 블록을 바꿔 test 성적이 오르는지 보세요."];
}
function valuePic(v, b, w = 600) {                     // 층 하나의 값 그림: (C,H,W)는 채널마다 작은 그림, (C,L)은 줄, 나머지는 막대
  if (Array.isArray(v[0]) && Array.isArray(v[0][0])) {
    const n = Math.min(16, v.length), h = v[0].length, ww = v[0][0].length, cell = Math.max(2, Math.round(48 / ww));
    return `<div class="chans">${v.slice(0, n).map((ch) => svgImage(ch, h, ww, cell)).join("")}</div>` +
      (v.length > n ? `<div class="shape">… 채널 ${v.length - n}개 더</div>` : "");
  }
  if (Array.isArray(v[0]) && isAudio())                   // 소리: (채널, 시간)을 스펙트로그램처럼 색 지도로 (선 32개보다 읽기 쉬움)
    return specPic(v.flat(), v.length, v[0].length, "100%", Math.min(160, Math.max(48, v.length * 4)));
  if (Array.isArray(v[0])) return svgStrips(v, w);
  if (b.type === "output" && (st.summary.task === "forecast" || st.summary.task === "anomaly") && v.length > 1) return svgLine(v, w, 60);
  if (b.type === "output" && st.summary.task === "classification") {
    const m = Math.max(...v), ex = v.map((x) => Math.exp(x - m)), sum = ex.reduce((x, y) => x + y, 0);
    return svgBars(ex.map((x) => x / sum), Math.max(120, v.length * 60), 60, st.summary.classes, "#1f5fd1");
  }
  return svgBars(v, Math.min(w, v.length * 14 + 10));
}
const shapeOf = (v) => (Array.isArray(v) ? [v.length].concat(shapeOf(v[0]) || []) : null);

// ------------------------------------------------------------ 어텐션 열지도 (샘플 따라가기)
// at = {q, k, map, mean, first}: 질문 위치 q개 × 본 위치 k개의 softmax 가중치(head 평균). 입력 위에 '어디를 봤나'를 겹쳐 그림
const heat = (t) => `rgba(239,68,68,${(0.08 + 0.72 * t).toFixed(3)})`;      // 0–1 → 빨강 진하기
function attnFocus(at, graph) {                         // 무엇을 보여 줄지: CLS 자리가 본 곳 · 점수 가중치 · 모든 위치의 평균
  const cls = (graph.nodes || []).some((n) => n.type === "cls_token");
  if (at.q === 1) return { v: at.first, what: "위치마다 점수(softmax) — 클수록 더 많이 반영" };
  if (cls && at.k > 1) return { v: at.first.slice(1), what: "맨 앞 요약 자리(CLS)가 본 곳" };
  return { v: at.mean, what: "위치마다 받은 주의 (모든 위치가 본 정도의 평균)" };
}
function gridOf(n, H, W) {                              // 토큰 n개 → 그림 비율에 맞는 격자 (gh × gw)
  for (const d of [0, -1, 1, -2, 2]) {
    const gh = Math.round(Math.sqrt((n * H) / W)) + d;
    if (gh >= 1 && n % gh === 0) return [gh, n / gh];
  }
  return null;
}
function attnOverlay(focus, input) {                    // 입력(그림·신호·표) 위에 받은 주의를 겹침
  const v = focus, n = v.length, hi = Math.max(...v) || 1, im = st.summary.image;
  if (im) {
    const [H, W] = im, g = gridOf(n, H, W);
    if (g) {
      const [gh, gw] = g, px = 180;
      let s = `<svg viewBox="0 0 ${W} ${H}" width="${px}" height="${Math.round((px * H) / W)}" class="img">` +
        `<image href="${grayURL(input, H, W)}" width="${W}" height="${H}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
      for (let i = 0; i < gh; i++) for (let j = 0; j < gw; j++)
        s += `<rect x="${(j * W) / gw}" y="${(i * H) / gh}" width="${W / gw}" height="${H / gh}" fill="${heat(v[i * gw + j] / hi)}"><title>${(v[i * gw + j] * 100).toFixed(1)}%</title></rect>`;
      return s + `</svg>`;
    }
  }
  const feats = st.summary.features;
  if (!im && inputKind() === "tabular" && feats && feats.length === n)        // 표: 열마다 가로 막대 (열 이름이 길어도 겹치지 않게)
    return `<table class="attn-cols">${v.map((x, j) => `<tr><td>${esc(feats[j])}</td><td><span style="width:${Math.max(1, Math.round((x / hi) * 160))}px;background:${heat(x / hi)}"></span></td><td>${(x * 100).toFixed(1)}%</td></tr>`).join("")}</table>`;
  if (!im && !Array.isArray(input[0]) && input.length >= n) {          // 신호: 토큰 하나가 신호의 같은 길이 구간을 맡는다고 보고 배경에 칠함
    const w = 600, h = 70, bw = (w - 4) / n;
    let s = `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">`;
    v.forEach((x, j) => (s += `<rect x="${(2 + j * bw).toFixed(2)}" y="0" width="${(bw + 0.3).toFixed(2)}" height="${h}" fill="${heat(x / hi)}"><title>${j}번 위치 ${(x * 100).toFixed(1)}%</title></rect>`));
    return s + `<polyline fill="none" stroke="#1f2937" stroke-width="1.3" points="${pathOf(input, 2, 2, w - 4, h - 4)}"/></svg>`;
  }
  return svgBars(v, Math.min(600, n * 14 + 10), 60, null, "#ef4444");
}
function attnMatrix(m) {                                // 질문 위치(세로) × 본 위치(가로) 지도 → PNG
  const R = m.length, C = m[0].length, c = document.createElement("canvas");
  c.width = C; c.height = R;
  const g = c.getContext("2d"), im = g.createImageData(C, R);
  let hi = 0;
  for (const row of m) for (const x of row) if (x > hi) hi = x;
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
    const t = m[i][j] / (hi || 1), o = (i * C + j) * 4;
    im.data[o] = 255 - Math.round(176 * t); im.data[o + 1] = 255 - Math.round(185 * t); im.data[o + 2] = 255 - Math.round(26 * t); im.data[o + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  const sc = Math.max(1, Math.floor(160 / Math.max(R, C)));
  return `<img src="${c.toDataURL()}" width="${C * sc}" height="${R * sc}" style="image-rendering:pixelated;border:1px solid #e5e7eb" alt="어텐션 지도">`;
}
function attnPic(at, graph, input) {
  const f = attnFocus(at, graph);
  let html = `<div class="attn"><div><div class="shape">어디를 봤나 · ${esc(f.what)}</div>${attnOverlay(f.v, input)}</div>`;
  if (at.q > 1) html += `<div><div class="shape">어텐션 지도 · 세로 질문 위치 ${at.q}개 × 가로 본 위치 ${at.k}개${at.q > at.map.length || at.k > at.map[0].length ? " (줄여 그림)" : ""}</div>${attnMatrix(at.map)}</div>`;
  return html + `</div>`;
}

// ------------------------------------------------------------ ③ 블록 미리보기 (누를 때만)
async function runPreview() {
  const id = st.previewNode, f = id && F.findNode(st.graph, id);
  if (!f) { $("preview-box").hidden = true; return; }
  $("preview-box").hidden = false;
  $("preview-name").textContent = "· " + blockName(f.node);
  if (!st.summary) { $("preview-body").innerHTML = `<p class="muted">② 데이터를 먼저 불러오세요</p>`; return; }
  if (st.checked && !st.checked.ok) { $("preview-body").innerHTML = `<p class="muted">모델의 문제를 고치면 보입니다</p>`; return; }
  $("preview-body").innerHTML = `<p class="muted">계산 중…</p>`;
  try {
    const r = await api("/api/preview", { graph: st.graph, node: id });
    if (st.previewNode !== id) return;
    const shape = shapeOf(r.value) || [];
    $("preview-body").innerHTML = valuePic(r.value, f.node, 300) +
      `<p class="muted">정답 ${esc(r.label)} · 모양 (${shape.join(", ")})${r.trained ? "" : " · 학습 전"}</p>`;
  } catch (e) { $("preview-body").innerHTML = `<p class="err">${esc(e.message || e)}</p>`; }
}
$("preview-close").onclick = () => { $("preview-box").hidden = true; st.previewNode = null; };

// ------------------------------------------------------------ ④ 학습 기록
async function loadRuns() {
  try { st.runs = (await api("/api/runs")).runs; } catch (e) { st.runs = []; }
  renderRuns();
}
// ------------------------------------------------------------ ③ 모델 그림 저장 (PNG·SVG): 판의 블록 그림만, 화면 확대와 상관없이 원래 크기
const SVG_STYLE = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-opacity", "stroke-linecap", "stroke-linejoin",
  "opacity", "font-family", "font-size", "font-weight", "letter-spacing", "text-anchor", "dominant-baseline", "paint-order"];
function modelSvg() {
  if (st.ed) st.ed.select(null);                          // 고른 상자 테두리는 그림에 넣지 않음
  const src = document.querySelector("#canvas svg.flow-svg");
  if (!src) return null;
  const out = src.cloneNode(true), a = [src, ...src.querySelectorAll("*")], b = [out, ...out.querySelectorAll("*")];
  a.forEach((el, i) => {                                  // CSS로 칠한 색·글씨를 그 자리에 적어 둠 (파일만 열어도 같은 모양)
    const cs = getComputedStyle(el);
    if (cs.display === "none") return b[i].remove();
    b[i].setAttribute("style", SVG_STYLE.map((k) => `${k}:${cs.getPropertyValue(k)}`).join(";"));
    b[i].removeAttribute("class");
  });
  const box = src.getBBox(), pad = 16, x = box.x - pad, y = box.y - pad, w = Math.ceil(box.width + 2 * pad), h = Math.ceil(box.height + 2 * pad);
  out.setAttribute("xmlns", src.namespaceURI);             // SVG 이름공간 (파일로 열 때 필요)
  out.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
  out.setAttribute("width", w);
  out.setAttribute("height", h);
  const bg = document.createElementNS(src.namespaceURI, "rect");
  Object.entries({ x, y, width: w, height: h, fill: "#ffffff" }).forEach(([k, v]) => bg.setAttribute(k, v));
  out.insertBefore(bg, out.firstChild.nextSibling);       // <defs> 다음, 블록들 아래에 흰 바탕
  return { text: new XMLSerializer().serializeToString(out), w, h };
}
function saveBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
const imgName = (ext) => `${(modelName(st.graph) || "모델").replace(/[\\/:*?"<>|]+/g, " ").trim()}.${ext}`;
$("panel").addEventListener("click", (e) => {             // 모델 정보 칸의 그림 저장 (PNG·SVG)
  const b = e.target.closest("[data-img]");
  if (b) (b.dataset.img === "svg" ? saveSvg : savePng)();
});
function saveSvg() {
  const s = modelSvg();
  if (s) saveBlob(new Blob([s.text], { type: "image/svg+xml" }), imgName("svg"));
}
function savePng() {
  const s = modelSvg();
  if (!s) return;
  const img = new Image(), scale = 2;                    // 두 배로 그려 발표 자료에서도 선명하게
  img.onload = () => {
    const c = document.createElement("canvas");
    c.width = s.w * scale; c.height = s.h * scale;
    const g = c.getContext("2d");
    g.scale(scale, scale);
    g.drawImage(img, 0, 0);
    URL.revokeObjectURL(img.src);
    c.toBlob((blob) => blob && saveBlob(blob, imgName("png")), "image/png");
  };
  img.src = URL.createObjectURL(new Blob([s.text], { type: "image/svg+xml" }));
}
function modelName(g) {                                  // 대표 모델과 같으면 그 이름, 아니면 '직접 만든 모델'
  const s = sig(g);
  for (const f of st.catalog) for (const sub of f.subtasks) for (const t of sub.templates || []) if (sig(t.graph) === s) return t.name;
  for (const t of st.defaults) if (sig(t.graph) === s) return t.name;
  const n = (g.nodes || []).filter((x) => x.type !== "input" && x.type !== "output").length;
  return `직접 만든 모델 (블록 ${n}개)`;
}
function renderRuns() {
  const runs = st.runs || [];
  $("runs-box").hidden = !runs.length;
  $("cost-box").hidden = true;
  if (!runs.length) return;
  const ok = runs.filter((r) => r.data_ok && r.results.test_metric !== null && r.results.test_metric !== undefined);
  const better = (a, b) => (lowerBetter(b.results.metric_name) ? b.results.test_metric < a.results.test_metric : b.results.test_metric > a.results.test_metric);
  const best = ok.length ? ok.reduce((a, b) => (better(a, b) ? b : a)) : null;
  const when = (t) => {
    const d = new Date(t), today = new Date().toDateString() === d.toDateString();
    return isNaN(d) ? "" : d.toLocaleString("ko-KR", today ? { hour: "2-digit", minute: "2-digit" } : { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  };
  const f = (r, v) => metricText(r.results.metric_name, v);
  st.cmp = (st.cmp || []).filter((n) => runs.some((r) => r.n === n));
  $("runs").innerHTML = `<table class="tab runs"><tr><th title="둘을 고르면 비교">비교</th><th>#</th><th>언제</th><th>모델</th><th>Epochs</th><th>Learning rate</th><th>test</th><th>train</th><th></th></tr>` +
    runs.slice().reverse().map((r) => `<tr class="${r.current ? "cur" : ""}${r.data_ok ? "" : " other"}"${!r.current && r.data_ok && r.weights ? ` data-pick="${r.n}"` : ""}>` +
      `<td><label class="cmp-hit"><input type="checkbox" data-cmp="${r.n}"${st.cmp.includes(r.n) ? " checked" : ""} aria-label="${r.n}번 비교"></label></td><td>${r.n}</td><td>${esc(when(r.time))}</td><td>${esc(modelName(r.graph))}</td>` +
      `<td>${r.results.epochs_done ?? "-"}</td><td>${r.settings.lr ?? "-"}</td>` +
      `<td><b>${f(r, r.results.test_metric)}</b>${best && best.n === r.n && ok.length > 1 ? ' <span class="best" title="test 성적이 가장 좋음">★<span class="t"> 최고</span></span>' : ""}</td>` +
      `<td>${f(r, r.results.train_metric)}</td><td class="acts-cell">` +
      (r.current ? `<span class="badge rec">지금 모델</span>` : !r.data_ok ? `<span class="muted">다른 데이터</span>`
        : r.weights ? `<button data-run="${r.n}">이 모델로</button>` : "") +
      ` <button class="x-small" data-run-del="${r.n}" title="이 기록 지우기">×</button></td></tr>`).join("") + `</table>`;
  $("runs-cost").innerHTML = runsCostSvg(ok);
  $("cost-box").hidden = !$("runs-cost").innerHTML;   // 학습 기록마다 성적 대 곱셈·덧셈 (곡선·결과 아래)
  renderCompare();
}
const fitW = () => Math.max(300, Math.min(560, $("runs").clientWidth || innerWidth - 72));   // 학습 기록 그래프 폭: 폰에서는 줄이지 않고 좁게 그려 글씨 크기 유지
const lowerBetter = (mn) => mn === "recon" || mn === "mean";   // 복원 오차·정상의 이상 점수는 작을수록 좋음
function runsCostSvg(ok) {                                // 학습 기록마다 점 하나: 가로 = 곱셈·덧셈 (샘플 하나), 세로 = 시험 성적. 선 = 더 가볍고 더 좋은 기록이 없는 것들
  const mn = ok.length && ok[ok.length - 1].results.metric_name;
  const pts = ok.filter((r) => r.macs > 0 && r.results.metric_name === mn);
  if (pts.length < 2) return "";
  const low = lowerBetter(mn), score = (r) => r.results.test_metric;
  const W = fitW(), H = 220, L = 52, R = 16, T = 16, B = 34, pw = W - L - R, ph = H - T - B;
  const ms = pts.map((r) => r.macs), lo = Math.min(...ms), hi = Math.max(...ms), logx = hi / lo > 10;
  const fx = (m) => (logx ? Math.log10(m) : m), x0 = fx(lo), x1 = fx(hi);
  const ss = pts.map(score);
  let y0 = Math.min(...ss), y1 = Math.max(...ss);
  const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.15;
  y0 -= pad; y1 += pad;
  const xs = (m) => L + (x1 === x0 ? pw / 2 : ((fx(m) - x0) / (x1 - x0)) * pw);
  const ys = (v) => T + (1 - (v - y0) / (y1 - y0)) * ph;
  const front = [];                                       // 가벼운 순으로 보며, 앞의 것들보다 성적이 좋으면 선 위
  for (const r of pts.slice().sort((a, b) => a.macs - b.macs || (low ? score(a) - score(b) : score(b) - score(a)))) {
    const top = front[front.length - 1];
    if (!top || (low ? score(r) < score(top) : score(r) > score(top))) front.push(r);
  }
  const ax = (v) => metricText(mn, v).replace(/^(정확도|평균|R²|AUC|복원 오차|mAP@0.5) /, "");
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="runs-cost-svg" role="img" aria-label="test 성적 대 곱셈·덧셈">`;
  s += `<rect x="${L}" y="${T}" width="${pw}" height="${ph}" fill="#fff" stroke="#e5e7eb"/>`;
  for (const v of [y0 + pad, y1 - pad]) s += `<line x1="${L}" y1="${ys(v)}" x2="${L + pw}" y2="${ys(v)}" stroke="#eef0f3"/>` +
    `<text x="${L - 6}" y="${ys(v) + 4}" font-size="11" text-anchor="end" fill="#6b6b66">${esc(ax(v))}</text>`;
  s += `<text x="${L}" y="${H - 16}" font-size="11" fill="#6b6b66">${F.bigNum(lo)}</text><text x="${L + pw}" y="${H - 16}" font-size="11" text-anchor="end" fill="#6b6b66">${F.bigNum(hi)}</text>` +
    `<text x="${L + pw / 2}" y="${H - 3}" font-size="11" text-anchor="middle" fill="#2b2b2b">곱셈·덧셈 (샘플 하나${logx ? ", 로그 눈금" : ""}) →</text>` +
    `<text x="12" y="${T + ph / 2}" font-size="11" text-anchor="middle" fill="#2b2b2b" transform="rotate(-90 12 ${T + ph / 2})">test${low ? " (작을수록 좋음)" : ""}</text>`;
  if (front.length > 1) s += `<polyline fill="none" stroke="#111" stroke-width="1.5" stroke-dasharray="4 3" points="${front.map((r) => `${xs(r.macs).toFixed(1)},${ys(score(r)).toFixed(1)}`).join(" ")}"/>`;
  for (const r of pts) {
    const x = xs(r.macs), y = ys(score(r)), on = front.includes(r);
    s += `<g><title>${r.n}번 · ${esc(modelName(r.graph))} · 곱셈·덧셈 ${F.bigNum(r.macs)} · test ${esc(metricText(mn, score(r)))}</title>` +
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.current ? 6 : 4.5}" fill="${on ? "#111" : "#fff"}" stroke="#111" stroke-width="1.5"/>` +
      `<text x="${(x + 8).toFixed(1)}" y="${(y - 6).toFixed(1)}" font-size="11" fill="#0f172a"${r.current ? ' font-weight="700"' : ""}>${r.n}</text></g>`;
  }
  return `<div class="runs-cost-box"><h4>test 성적 대 곱셈·덧셈</h4>${s}</svg></div>`;
}
function lossText(s) {                                      // 학습 설정의 손실 → '교차 엔트로피 ×1 + 가중치 L2 ×0.0001' (없으면 기본)
  const L = lossInfo();
  if (!s || !s.loss || !L) return "기본";
  return s.loss.map((t) => `${t.head ? t.head + " · " : ""}${L.names[t.term] || t.term}${t.node ? ` (${t.node})` : ""} ×${t.w ?? 1}`).join(" + ");
}
function blockList(g) {                                     // 모델의 블록 이름들 (그래프 순서, 입력 빼고)
  return ((g && g.nodes) || []).filter((n) => n.type !== "input").map((n) => blockName(n));
}
function renderCompare() {                                  // 학습 기록 둘을 고르면: 다른 칸만 진하게
  const pick = (st.cmp || []).map((n) => st.runs.find((r) => r.n === n)).filter(Boolean);
  $("runs-compare").hidden = pick.length !== 2;
  if (pick.length !== 2) return;
  const [a, b] = pick.sort((x, y) => x.n - y.n), f = (r, v) => metricText(r.results.metric_name, v);
  const ba = blockList(a.graph), bb = blockList(b.graph);
  const only = (x, y) => x.filter((n) => !y.includes(n));
  const rows = [
    ["모델", modelName(a.graph), modelName(b.graph)],
    ["블록", only(ba, bb).map(esc).join(", ") || "같음", only(bb, ba).map(esc).join(", ") || "같음", true],
    ["Epochs", a.results.epochs_done ?? "-", b.results.epochs_done ?? "-"],
    ["Learning rate", a.settings.lr ?? "-", b.settings.lr ?? "-"],
    ["Batch size", a.settings.batch_size ?? "-", b.settings.batch_size ?? "-"],
    ["학습 방법", optimText(a.settings), optimText(b.settings)],
    ["가장 좋은 epoch 남기기", a.settings.keep_best ? "예" : "아니오", b.settings.keep_best ? "예" : "아니오"],
    ["손실", esc(lossText(a.settings)), esc(lossText(b.settings))],
    ["test", f(a, a.results.test_metric), f(b, b.results.test_metric)],
    ["train", f(a, a.results.train_metric), f(b, b.results.train_metric)],
  ];
  $("runs-compare").innerHTML = `<table class="tab cmp"><tr><th></th><th>${a.n}번</th><th>${b.n}번</th></tr>` +
    rows.map(([k, x, y, raw]) => `<tr class="${String(x) !== String(y) ? "diff" : ""}"><th>${k}</th><td>${raw ? x : esc(x)}</td><td>${raw ? y : esc(y)}</td></tr>`).join("") + `</table>` +
    compareCurveSvg(a, b);
}
function compareCurveSvg(a, b) {                          // 기록 둘의 학습 곡선을 한 그래프에: 실선 = 앞 기록, 점선 + 점 = 뒤 기록 (위에 그려 같은 곡선이어도 보이게; 파랑 = 시험 성적, 빨강 = loss)
  const ca = a.results.curve, cb = b.results.curve, mn = a.results.metric_name;
  if (!(ca && ca.length && cb && cb.length) || mn !== b.results.metric_name) return "";
  const W = fitW(), H = 210, L = 46, R = 46, T = 30, B = 26, pw = W - L - R, ph = H - T - B;
  const auc = mn === "auc", recon = mn === "recon", map = mn === "map50", acc = mn !== "r2" && mn !== "mean" && !auc && !recon;
  const both = ca.concat(cb);
  const mmax = recon ? Math.max(1e-12, ...both.map((p) => p.test_metric)) : 1, lmax = Math.max(1e-12, ...both.map((p) => p.loss));
  const E = Math.max(ca[ca.length - 1].epoch, cb[cb.length - 1].epoch, 1);
  const xs = (e) => L + (E === 1 ? pw / 2 : ((e - 1) / (E - 1)) * pw), yv = (f) => T + (1 - Math.max(0, Math.min(1, f))) * ph;
  const line = (c, get, color, dash) => `<polyline fill="none" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""} points="${c.map((p) => `${xs(p.epoch).toFixed(1)},${yv(get(p)).toFixed(1)}`).join(" ")}"/>`;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="cmp-curve-svg">`;
  for (const f of [0, 0.5, 1]) s += `<line x1="${L}" y1="${yv(f)}" x2="${L + pw}" y2="${yv(f)}" stroke="#e3e6eb"/>` +
    `<text x="${L - 6}" y="${yv(f) + 4}" font-size="11" text-anchor="end" fill="#1f5fd1">${acc ? f * 100 + "%" : recon ? Number((f * mmax).toPrecision(2)) : f}</text>`;
  s += `<text x="${L + pw + 6}" y="${yv(1) + 4}" font-size="11" fill="#d63a2f">${Number(lmax.toPrecision(2))}</text><text x="${L + pw + 6}" y="${yv(0) + 4}" font-size="11" fill="#d63a2f">0</text>`;
  const step = Math.max(1, Math.ceil(cb.length / 20));     // 점은 20개 안팎까지 (epoch가 많으면 건너뛰며)
  const dots = (c, get, color) => c.filter((p, i) => i % step === 0 || i === c.length - 1)
    .map((p) => `<circle cx="${xs(p.epoch).toFixed(1)}" cy="${yv(get(p)).toFixed(1)}" r="3" fill="#fff" stroke="${color}" stroke-width="1.5"/>`).join("");
  const gl = (p) => p.loss / lmax, gm = (p) => p.test_metric / mmax;
  s += line(ca, gl, "#d63a2f", "") + line(ca, gm, "#1f5fd1", "") +
    line(cb, gl, "#d63a2f", "5 4") + line(cb, gm, "#1f5fd1", "5 4") + dots(cb, gl, "#d63a2f") + dots(cb, gm, "#1f5fd1");
  s += `<text x="${L}" y="${H - 8}" font-size="11" fill="#6b7280">epoch 1</text><text x="${L + pw}" y="${H - 8}" font-size="11" text-anchor="end" fill="#6b7280">${E}</text>`;
  const name = `test ${map ? "mAP@0.5" : auc ? "AUC" : recon ? "복원 오차" : acc ? "정확도" : mn === "mean" ? "평균" : "R²"}`;
  let lx = W < 480 ? 6 : L;                               // 좁은 화면: 범례를 왼쪽 끝부터 (loss까지 들어가게)
  for (const [text, color, dash] of [[`${a.n}번`, "#111", ""], [`${b.n}번`, "#111", "5 4"], [name, "#1f5fd1", ""], ["loss", "#d63a2f", ""]]) {
    s += `<line x1="${lx}" y1="12" x2="${lx + 18}" y2="12" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""}/>` +
      (dash ? `<circle cx="${lx + 9}" cy="12" r="3" fill="#fff" stroke="${color}" stroke-width="1.5"/>` : "") +
      `<text x="${lx + 24}" y="16" font-size="12" fill="${color}">${esc(text)}</text>`;
    lx += 24 + [...text].reduce((w, c) => w + (c.charCodeAt(0) > 255 ? 12 : 7), 0) + 18;
  }
  return `<div class="cmp-curve">${s}</svg></div>`;
}
$("runs").addEventListener("change", (e) => {
  const n = Number(e.target.dataset.cmp);
  if (!n) return;
  st.cmp = (st.cmp || []).filter((x) => x !== n).concat(e.target.checked ? [n] : []).slice(-2);   // 둘까지 (셋째를 고르면 처음 것이 빠짐)
  renderRuns();
});
$("runs").onclick = async (e) => {                         // 줄을 누르면 그 학습의 모델로 (아래 곡선·결과·샘플이 모두 그 학습 것으로)
  const row = !st.training && !e.target.closest("button, input, label") && e.target.closest("tr[data-pick]");
  const b = row ? { dataset: { run: row.dataset.pick } } : e.target.closest("[data-run], [data-run-del]");
  if (!b) return;
  try {
    if (b.dataset.runDel) {
      if (!confirm(`${b.dataset.runDel}번 학습 기록을 지울까요? 되살릴 수 없습니다.`)) return;
      st.runs = (await api("/api/runs/delete", { n: Number(b.dataset.runDel) })).runs;
      return renderRuns();
    }
    const r = await api("/api/runs/restore", { n: Number(b.dataset.run) });
    applyTrained(r.graph, r.results, r.train_settings);
    st.runs = r.runs;
    renderRuns();
    showMessage(`${b.dataset.run}번 학습의 모델로 돌아왔습니다`, "③ 모델·⑤ 추론·내려받기 모두 이 모델로 합니다", "", true);
  } catch (err) { showError(err); }
};
function applySettings(s) {                              // 학습 설정 칸에 (연 프로젝트·되돌린 기록)
  if (!s) return;
  if (s.epochs) $("epochs").value = s.epochs;
  if (s.lr) $("lr").value = s.lr;
  if (s.batch_size) $("batch").value = s.batch_size;
  if (s.keep_best !== undefined) $("keep-best").checked = !!s.keep_best;
  if (s.early_stop !== undefined) $("early-stop").value = String(s.early_stop || 0);
  $("optimizer").value = s.optimizer || "adam";
  $("weight-decay").value = String(Number(s.weight_decay) || 0);
  $("schedule").value = s.schedule || "constant";
  $("grad-clip").value = String(Number(s.grad_clip) || 0);
  $("amp").value = s.amp === "auto" ? "auto" : "off";
  st.loss = s.loss || null;
  renderLoss();
}
// ------------------------------------------------------------ 손실 조립 (losses.py): 손실 = Σ 가중치 × 항, 정답 종류에 맞는 항만
const LOSS_OPT_LABEL = { smooth: "라벨 스무딩", gamma: "γ", delta: "δ", balance: "드문 클래스 무겁게" };
function lossInfo() { return st.summary && st.summary.losses; }
function lossFits(L, terms) {                              // 이 데이터에 맞는 손실인지 (정답 이름·항)
  const heads = Object.fromEntries((L.heads || []).map((h) => [h.name, h]));
  return terms.every((t) => (t.head ? heads[t.head] && heads[t.head].allowed.includes(t.term) : L.allowed.includes(t.term)));
}
function lossTerms() {
  const L = lossInfo();
  if (st.loss && L && !lossFits(L, st.loss)) st.loss = null;   // 다른 데이터의 손실 설정이 남았으면 기본으로
  return st.loss || (L ? L.default.map((t) => Object.assign({}, t)) : []);
}
function lossGroups(L) {                                    // 칩 줄: [{head, allowed}] — 정답이 하나면 한 줄
  return L.heads ? L.heads.map((h) => ({ head: h.name, allowed: h.allowed })).concat([{ head: null, allowed: L.allowed }])
    : [{ head: null, allowed: L.allowed }];
}
function renderLoss() {
  const L = lossInfo();
  if (!$("loss-terms")) return;
  if (!L) { $("loss-terms").innerHTML = ""; return; }
  const terms = lossTerms();
  document.querySelector(".loss-box").classList.toggle("multi", !!L.heads);
  if (L.heads) {
    $("loss-terms").innerHTML = lossGroups(L).map((g) => {
      const mine = terms.map((t, i) => [t, i]).filter(([t]) => (t.head ?? null) === g.head);
      return `<div class="loss-row"><span class="loss-k">${g.head === null ? "공통" : esc(g.head)}</span>` +
        mine.map(([t, i], n) => (n ? `<span class="lplus">+</span>` : "") + lossChip(L, t, i, g.allowed, g.head === null || mine.length > 1)).join("") +
        `<button type="button" class="ladd" data-add="${g.head === null ? "" : esc(g.head)}">+ 항</button></div>`;
    }).join("");
    $("loss-add").hidden = true;
    $("loss-reset").hidden = !st.loss;
    renderRecipes();
    return;
  }
  $("loss-add").hidden = false;
  $("loss-terms").innerHTML = terms.map((t, i) => (i ? `<span class="lplus">+</span>` : "") + lossChip(L, t, i, L.allowed, terms.length > 1)).join("");
  $("loss-reset").hidden = !st.loss;
  renderRecipes();
}
function lossChip(L, t, i, allowed, canDelete) {
  {
    const opts = L.options[t.term] || {};
    const fields = Object.entries(opts).map(([k, [d, lo, hi]]) => k === "node"
      ? `<label class="lopt">블록 <select data-i="${i}" data-k="node">${lossNodes().map(([id, nm]) => `<option value="${esc(id)}"${id === t.node ? " selected" : ""}>${esc(nm)}</option>`).join("")}</select></label>`
      : typeof d === "boolean"
      ? `<label class="lopt"><input type="checkbox" data-i="${i}" data-k="${k}"${t[k] ?? d ? " checked" : ""}> ${LOSS_OPT_LABEL[k] || k}</label>`
      : `<label class="lopt">${LOSS_OPT_LABEL[k] || k} <input type="number" data-i="${i}" data-k="${k}" min="${lo}" max="${hi}" step="0.1" value="${t[k] ?? d}"></label>`).join("");
    return `<span class="loss-term"><input type="number" class="lw" data-i="${i}" data-k="w" min="0" step="any" value="${t.w ?? 1}"> ×` +
      `<select data-i="${i}" data-k="term">${allowed.map((a) => `<option value="${a}"${a === t.term ? " selected" : ""}>${esc(L.names[a])}</option>`).join("")}</select>` +
      fields + (canDelete ? `<button type="button" class="ldel" data-del="${i}" aria-label="빼기">×</button>` : "") + `</span>`;
  }
}
function lossNodes() {                                       // 블록 출력 L1에 고를 블록: 입력·출력 빼고 (그래프 순서)
  const g = st.graph || { nodes: [] };
  return g.nodes.filter((n) => n.type !== "input" && n.type !== "output").map((n) => [n.id, `${blockName(n)} (${n.id})`]);
}
function lastHidden() { const ns = lossNodes(); return ns.length ? ns[ns.length - 1][0] : ""; }
// 조립 예시: 정답 종류마다 자주 쓰는 손실 (고르면 칩이 그대로 바뀜, 이어서 고칠 수 있음)
const LOSS_RECIPES = {
  class: [["드문 클래스에 무게", [{ term: "focal", w: 1, gamma: 2, balance: true }]],
    ["덜 확신하게 (라벨 스무딩)", [{ term: "ce", w: 1, smooth: 0.1, balance: false }]],
    ["가중치를 작게 (L2)", [{ term: "ce", w: 1, smooth: 0, balance: false }, { term: "l2", w: 0.0001 }]]],
  value: [["튀는 값에 덜 흔들리게 (Huber)", [{ term: "huber", w: 1, delta: 1 }]], ["평균 절대 오차 (MAE)", [{ term: "mae", w: 1 }]]],
  seq_class: [["짧은 상태도 놓치지 않게 (Dice)", [{ term: "ce", w: 1, smooth: 0, balance: true }, { term: "dice", w: 0.5 }]]],
};
const ANY_RECIPE = ["블록 출력을 드물게 (희소)", "act_l1"];
function lossKind() { const t = st.summary && st.summary.task; return t === "classification" ? "class" : t === "segmentation" ? "seq_class" : t === "detection" || t === "multi" ? null : "value"; }
function renderRecipes() {
  const k = lossKind(), list = (k && LOSS_RECIPES[k]) || [];
  const opts = list.map(([n], i) => `<option value="${i}">${esc(n)}</option>`).concat(st.graph && lossNodes().length ? [`<option value="act">${esc(ANY_RECIPE[0])}</option>`] : []);
  $("loss-recipe").innerHTML = `<option value="">조립 예시</option>` + opts.join("");
  $("loss-recipe").hidden = !opts.length;
}
$("loss-recipe").onchange = () => {
  const v = $("loss-recipe").value;
  $("loss-recipe").value = "";
  if (v === "") return;
  if (v === "act") return setLoss(lossTerms().filter((t) => t.term !== "act_l1").concat([{ term: "act_l1", w: 0.001, node: lastHidden() }]));
  setLoss(LOSS_RECIPES[lossKind()][Number(v)][1].map((t) => Object.assign({}, t)));
};
function setLoss(terms) {
  const L = lossInfo();
  st.loss = JSON.stringify(terms) === JSON.stringify(L.default) ? null : terms;
  renderLoss();
}
$("loss-terms").addEventListener("change", (e) => {
  const el = e.target, i = Number(el.dataset.i), k = el.dataset.k;
  if (k === undefined) return;
  const terms = lossTerms().map((t) => Object.assign({}, t));
  if (k === "term") terms[i] = Object.assign({ term: el.value, w: terms[i].w ?? 1 }, terms[i].head ? { head: terms[i].head } : {},
    el.value === "act_l1" ? { node: lastHidden() } : {});   // 항을 바꾸면 설정은 그 항의 기본
  else terms[i][k] = el.type === "checkbox" ? el.checked : k === "node" ? el.value : Number(el.value);
  setLoss(terms);
});
$("loss-terms").addEventListener("click", (e) => {
  const d = e.target.dataset.del, add = e.target.dataset.add;
  if (add !== undefined) {                                     // 정답 여러 개: 그 줄에 항 더하기 (공통 줄은 L2·L1)
    const g = lossGroups(lossInfo()).find((x) => (x.head ?? "") === add);
    const used = new Set(lossTerms().filter((t) => (t.head ?? "") === add).map((t) => t.term));
    const next = g.allowed.find((a) => !used.has(a)) || g.allowed[0];
    return setLoss(lossTerms().concat([Object.assign({ term: next, w: next === "l2" || next === "l1" ? 0.0001 : next === "act_l1" ? 0.001 : 1 },
      add ? { head: add } : {}, next === "act_l1" ? { node: lastHidden() } : {})]));
  }
  if (d === undefined) return;
  setLoss(lossTerms().filter((_, i) => i !== Number(d)));
});
$("loss-add").onclick = () => {
  const L = lossInfo();
  if (!L) return;
  const used = new Set(lossTerms().map((t) => t.term)), next = L.allowed.find((a) => !used.has(a)) || L.allowed[0];
  setLoss(lossTerms().concat([Object.assign({ term: next, w: next === "l2" || next === "l1" ? 0.0001 : next === "act_l1" ? 0.001 : 1 },
    next === "act_l1" ? { node: lastHidden() } : {})]));
};
$("loss-reset").onclick = () => setLoss(lossInfo().default.map((t) => Object.assign({}, t)));
function renderLossParts(progress) {                       // 항이 둘 이상이면 마지막 epoch의 항마다 값
  const last = progress[progress.length - 1], terms = last && last.terms;
  $("loss-parts").innerHTML = terms ? kv(Object.entries(terms).map(([k, v]) => [k, Number(v.toPrecision(4))])) : "";
}
function epochsText(r) {                                  // "30" · "21 (조기 종료) · 가장 좋았던 11"
  return `${r.epochs_done}${r.early_stopped ? " (조기 종료)" : ""}` + (r.best_epoch ? ` · 가장 좋았던 ${r.best_epoch}` : "");
}
function fmtLeft(sec) { return sec < 60 ? `${Math.max(1, Math.round(sec))}초` : `${Math.round(sec / 60)}분`; }
function applyTrained(graph, results, settings) {        // 학습한 모델을 지금 모델로 (기록 되돌리기)
  clearPredictView();
  setGraph(graph);
  st.graphJson = sig(graph);
  st.trained = true;
  st.trainedJson = st.graphJson;
  st.trainedGraph = graph;
  applySettings(settings);
  drawCurve([], results && results.metric_name);
  if (results && results.metric_name) renderTrainResult(results);
  $("sample-box").hidden = false;
  showSample();
  markSteps();
}

// ------------------------------------------------------------ ⑤ 추론
function renderPredictStep() {
  const s = st.summary, kinds = (s && s.predict_kinds) || [];
  const stale = st.trained && st.trainedJson !== st.graphJson;
  const guard = !s ? ["데이터와 모델이 아직 없습니다.", "data", "② 데이터 넣으러 가기"]
    : !st.trained ? ["학습한 모델이 없습니다. 먼저 학습하세요.", "train", "④ 학습하러 가기"] : null;
  $("predict-guard").hidden = !guard && !stale;
  const gen = !!s && s.task === "generation";
  $("predict-guard").innerHTML = guard ? `<span>⚠ ${esc(guard[0])}</span><button data-go="${guard[1]}">${esc(guard[2])}</button>`
    : stale ? `<span>${gen ? "새 샘플은" : "추론은"} 마지막으로 학습한 모델로 ${gen ? "만듭니다" : "합니다"}. ③에서 고친 내용은 다시 학습해야 반영됩니다.</span><button data-go="train">④ 다시 학습하러 가기</button>` : "";
  $("predict-inputs").hidden = !!guard || gen;
  $("gen-step").hidden = !!guard || !gen;
  if (gen) $("predict-result").hidden = true;
  if (gen) genClassOptions();
  if (gen && !guard && !$("gen-out").innerHTML) makeGen();
  document.querySelectorAll("#predict-inputs [data-kind]").forEach((el) => (el.hidden = !kinds.includes(el.dataset.kind)));
  if (kinds.includes("draw")) drawClasses();
  const other = $("predict-other"), fold = kinds.includes("draw");   // 그림판이 있으면 다른 입력은 접어 둠 (그림판만 먼저 보이게)
  if (other.classList.contains("fold") !== fold) { other.classList.toggle("fold", fold); other.open = !fold; }
  other.hidden = !kinds.some((k) => k !== "draw");
  if (s && kinds.includes("rows") && st.predictFormFor !== s) {
    st.predictFormFor = s;
    const means = s.feature_means || [];
    $("predict-form").innerHTML = s.input_columns
      ? s.input_columns.map((c, i) => `<label>${esc(c.name)} ${cellInput(c, i, c.kind === "cat" ? c.mode : Number(c.mean.toPrecision(6)))}</label>`).join("")
      : s.features.map((f, i) => `<label>${esc(f)} <input type="number" step="any" data-f="${i}" value="${means[i] ?? 0}"></label>`).join("");
  }
}
$("predict-guard").onclick = (e) => { const b = e.target.closest("[data-go]"); if (b) go(b.dataset.go); };
if (window.DLAudio) DLAudio.loader = (key) => api("/api/audio", { key });   // 듣기: 모델이 본 그 토막
async function runPredict(body, pick) {                   // pick: 결과에서 처음 펼칠 샘플 이름 (없으면 첫 샘플)
  $("predict-issues").innerHTML = "";
  $("predict-note").textContent = "추론하는 중…";
  try {
    const r = await api("/api/predict", body);
    st.predictCsv = r.csv;
    renderPredict(r, pick);
    return r;
  } catch (e) {
    $("predict-note").textContent = "";
    $("predict-result").hidden = true;                       // 지난 추론의 결과·표 다듬기 줄은 이 파일의 것이 아님
    for (const id of ["predict-cards", "predict-table", "predict-gallery", "predict-recipe"]) if ($(id)) $(id).innerHTML = "";
    if ($("predict-recipe")) $("predict-recipe").hidden = true;
    clearInfer();
    st.predictCsv = null;
    showError(e);
    $("predict-issues").innerHTML = (e.issues || []).map((i) => `<li>${esc(i.message)}<span class="hint">→ ${esc(i.hint)}</span></li>`).join("");
  }
}
function renderPredictDet(r) {                          // 탐지: 그림마다 찾은 상자 (그림 + 표)
  const s = r.summary, names = st.summary.classes, im = st.summary.image;
  const cards = [["그림", s.n], ["찾은 상자", s.n_boxes]].concat(Object.entries(s.counts).map(([c, n]) => [`'${c}'`, n]));
  if (s.no_box) cards.push(["찾은 것 없는 그림", s.no_box]);
  $("predict-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  const gt = (r.pics || []).some((p) => p.truth);
  $("predict-gallery").innerHTML = (r.pics || []).length ? (gt ? detLegend(names) : detLegend(names).replace("점선 = 정답 · ", "")) +
    `<div class="det-gallery">${r.pics.map((p, i) => `<div class="det-card" data-i="${r.rows[i].index}">${detImage(p.values, im[0], im[1], 168, p.truth || null, r.rows[i].boxes, names, s.score)}` +
      `<div class="muted">${esc(p.name)} · ${r.rows[i].boxes.length}개</div></div>`).join("")}</div>` +
    (r.rows.length > r.pics.length ? `<p class="muted">그림은 처음 ${r.pics.length}장만 보입니다. 전부는 아래 표와 CSV로.</p>` : "") : "";
  $("predict-table").innerHTML = `<tr><th>그림</th><th>찾은 상자</th><th>내용 (클래스 점수)</th></tr>` + r.rows.map((x) =>
    `<tr data-i="${x.index}"><td>${esc(x.name)}</td><td><b>${x.boxes.length}</b></td><td>${x.boxes.map((b) => `${esc(names[b[0]])} ${Math.round(b[1] * 100)}%`).join(", ") || '<span class="muted">없음</span>'}</td></tr>`).join("");
  $("predict-note").textContent = r.shown < s.n ? `표에는 처음 ${r.shown}개만 보입니다. 전부는 CSV로 내려받으세요.` : "";
  $("predict-result").hidden = false;
}
function renderPredictFcMany(r) {                       // 시계열 예측 (예시 새 데이터): 창마다 지난 값·실제·예측
  const s = r.summary, num = (v) => Number(Number(v).toPrecision(4));
  $("predict-cards").innerHTML = [["창", s.n], ["평균 오차 MAE", num(s.mae)], ["맞힌 값 열", s.column || "-"]]
    .map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  $("predict-gallery").innerHTML = `<p class="muted fc-legend"><span style="color:${FC_COLORS.hist}">━</span> 지난 값 · <span style="color:${FC_COLORS.y}">━</span> 실제 · <span style="color:${FC_COLORS.pred}">━</span> 예측</p>` +
    `<div class="fc-gallery">${r.rows.map((x) => { const hist = x.history.slice(-Math.max(s.horizon * 3, 24));
      return `<div class="fc-card" data-i="${x.index}">${svgSeries([{ v: hist, color: FC_COLORS.hist }, { v: x.y, x0: hist.length, color: FC_COLORS.y, width: 1.8 },
        { v: x.pred, x0: hist.length, color: FC_COLORS.pred, width: 1.8 }], 280, 100, hist.length)}<div class="muted">${esc(x.name)} · MAE ${num(x.mae)}</div></div>`; }).join("")}</div>`;
  $("predict-table").innerHTML = `<tr><th>창</th><th>평균 오차 MAE</th></tr>` + r.rows.map((x) => `<tr data-i="${x.index}"><td>${esc(x.name)}</td><td>${num(x.mae)}</td></tr>`).join("");
  $("predict-note").textContent = "";
  $("predict-result").hidden = false;
}
function renderPredictFc(r) {                           // 시계열 예측: 지난 값 + 다음 값 그래프와 표
  if (r.summary.many) return renderPredictFcMany(r);
  const s = r.summary, num = (v) => Number(Number(v).toPrecision(4)), hist = s.history.slice(-Math.max(s.pred.length * 3, 24));
  $("predict-cards").innerHTML = [["예측한 칸", s.n], ["맞힌 값 열", s.column || "-"], ["예측 평균", num(s.mean)], ["예측 범위", `${num(s.range[0])} ~ ${num(s.range[1])}`]]
    .map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  $("predict-gallery").innerHTML = svgSeries([{ v: hist, color: FC_COLORS.hist }, { v: s.pred, x0: hist.length, color: FC_COLORS.pred, width: 2 }], 600, 140, hist.length) +
    `<p class="muted fc-legend"><span style="color:${FC_COLORS.hist}">━</span> 파일 끝의 지난 값 · <span style="color:${FC_COLORS.pred}">━</span> 예측한 다음 값</p>`;
  $("predict-table").innerHTML = `<tr><th>몇 칸 뒤</th><th>예측</th></tr>` + r.rows.map((x) => `<tr><td>${esc(x.name)}</td><td><b>${num(x.pred)}</b></td></tr>`).join("");
  $("predict-note").textContent = "";
  $("predict-result").hidden = false;
}
function renderPredictAe(r) {                           // 이상 탐지: 샘플마다 이상 점수·판정
  const s = r.summary, num = (v) => Number(Number(v).toPrecision(3));
  const cards = [["샘플", s.n], ["기준값", s.threshold === null ? "-" : num(s.threshold)]];
  if (s.counts) cards.push(["이상으로 판정", s.counts["이상"]], ["정상으로 판정", s.counts["정상"]]);
  if (s.accuracy !== undefined) cards.push(["판정이 정답과 같음", pct(s.accuracy)]);
  $("predict-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  const head = ["샘플", "이상 점수", "판정"].concat(r.has_label ? ["정답", ""] : []);
  $("predict-table").innerHTML = `<tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>` + r.rows.map((x) =>
    `<tr class="${x.anomaly ? "bad" : ""}" data-i="${x.index}"><td>${esc(x.name)}</td><td>${num(x.score)}</td><td><b>${x.anomaly === null ? "-" : x.anomaly ? "이상" : "정상"}</b></td>` +
    (r.has_label ? `<td>${esc(x.label)}</td><td>${x.ok === null ? "" : x.ok ? "✓" : "✗"}</td>` : "") + `</tr>`).join("");
  $("predict-note").textContent = r.shown < s.n ? `표에는 처음 ${r.shown}개만 보입니다. 전부는 CSV로 내려받으세요.` : "";
  $("predict-result").hidden = false;
}
function renderPredictSeg(r) {                          // 구간 분할: 창마다 예측 구간 (정답이 있으면 함께)
  const s = r.summary;
  const cards = [["창", s.n]].concat(s.accuracy === null ? [] : [["시점 정확도", pct(s.accuracy)]]);
  $("predict-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  const head = ["창", "예측 구간"].concat(r.has_label ? ["정답", "맞힌 시점"] : []);
  $("predict-table").innerHTML = `<tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>` + r.rows.map((x) =>
    `<tr data-i="${x.index}"><td>${esc(x.name)}</td><td class="seg-cell">${segStrip(x.seg_pred, 200)}<div>${esc(x.pred)}</div></td>` +
    (r.has_label ? `<td class="seg-cell">${segStrip(x.seg_truth, 200)}<div>${esc(x.label)}</div></td><td>${pct(x.acc)}</td>` : "") + `</tr>`).join("");
  $("predict-note").innerHTML = segLegend(s.classes, r.has_label && segHasNone(r.rows.map((x) => x.seg_truth)));
  $("predict-result").hidden = false;
}
function renderPredictMulti(r) {                        // 정답 여러 개: 샘플마다 정답마다의 예측 (정답이 있으면 함께)
  const s = r.summary, cell = (v) => (typeof v === "number" ? Number(v.toPrecision(4)) : esc(v));
  const cards = [["샘플", s.n]].concat(s.score === null || s.score === undefined ? [] : [["평균 성적 (정답과 비교)", s.score.toFixed(3)]]);
  $("predict-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  const head = ["샘플"].concat(s.heads.map((h) => h.name));
  $("predict-table").innerHTML = `<tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr>` + r.rows.map((x) =>
    `<tr class="${x.ok === false ? "bad" : ""}" data-i="${x.index}"><td>${esc(x.name)}</td>` + x.multi_pred.map((v, j) =>
      `<td><b>${cell(v)}</b>${x.multi_label ? `<div class="muted">정답 ${cell(x.multi_label[j])}</div>` : ""}</td>`).join("") + `</tr>`).join("");
  $("predict-note").textContent = r.shown < s.n ? `표에는 처음 ${r.shown}개만 보입니다. 전부는 CSV로 내려받으세요.` : "";
  $("predict-result").hidden = false;
}
function renderRecipe(r) {                              // ⑤ 표 다듬기 단계를 새 파일에 적용했을 때만: 결과 아래 접힌 줄
  const el = $("predict-recipe"), x = r && r.recipe;
  el.hidden = !x;
  if (!x) { el.innerHTML = ""; return; }
  const TW = window.DLTable, num = (v) => Number(v || 0).toLocaleString("en-US");
  let prev = { n_rows: x.source_rows, n_cols: 0 };
  el.innerHTML = `<summary>표 다듬기 ${x.applied} / ${x.total}</summary><ol class="tw-steps mini">` + x.steps.map((st0, j) => {
    const rep0 = st0.report, d = st0.skipped ? "건너뜀" : rep0 && rep0.n_rows !== prev.n_rows ? `${rep0.n_rows > prev.n_rows ? "+" : "−"}${num(Math.abs(rep0.n_rows - prev.n_rows))}행` : "";
    if (rep0) prev = rep0;
    return `<li class="tw-step${st0.skipped ? " skip" : ""}"><span class="n">${j + 1}</span><span class="b"><span class="k">${esc(TW ? TW.KIND[st0.op] || st0.op : st0.op)}</span>` +
      `<span class="s">${esc(TW ? TW.stepSummary(st0.step) : "")}</span></span><span class="d">${esc(d)}</span></li>`;
  }).join("") + `</ol>`;
}
function renderPredict(r, pick) {
  clearInfer();
  renderRecipe(r);
  if (window.DLAudio) DLAudio.clear("new/");                 // 지난 추론의 소리
  $("infer-list").classList.toggle("audio", isAudio());
  if (r.summary.task === "segmentation") return renderPredictSeg(r);
  if (r.summary.task === "multi") { $("predict-gallery").innerHTML = ""; return renderPredictMulti(r); }
  $("predict-gallery").innerHTML = "";
  if (r.summary.task === "detection") return renderPredictDet(r);
  if (r.summary.task === "forecast") return renderPredictFc(r);
  if (r.summary.task === "anomaly") return renderPredictAe(r);
  const s = r.summary, cls = s.task === "classification", num = (v) => Number(Number(v).toPrecision(4));
  const cards = [["샘플", s.n]];
  if (cls && s.accuracy !== undefined) cards.push(["정확도 (정답과 비교)", pct(s.accuracy)]);
  if (!cls && s.mae !== undefined) cards.push(["평균 오차 MAE", num(s.mae)]);
  $("predict-cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
  $("predict-table").innerHTML = "";                         // 분류·회귀: 표 대신 왼쪽 목록 (CSV는 그대로)
  $("predict-table-wrap").hidden = true;
  $("infer-list").innerHTML = r.rows.map((x) => inferItem(x, cls)).join("");
  $("infer-split").hidden = false;
  $("predict-note").textContent = r.shown < s.n ? `목록에는 처음 ${r.shown}개만 보입니다. 전부는 CSV로 내려받으세요.` : "";
  $("predict-result").hidden = false;
  const at = pick && r.rows.find((x) => x.name === pick), row = at && document.querySelector(`#infer-list [data-i="${at.index}"]`);
  if (row) row.scrollIntoView({ block: "nearest" });
  if (r.rows.length) pickInfer((at || r.rows[0]).index);
}
$("btn-predict-example").onclick = () => { st.recs = []; runPredict({ example_new: true }); };
// ⑤ 그려서 추론: 그림판의 획 → 모델 입력 크기의 그림 (draw.js, 데이터셋마다 굵기·여백·흑백) → 그림 바이트로 추론 (웹·설치형 같은 predict.read_new).
// 손을 뗄 때마다 다시 추론 (잠깐 사이에 이어 그리면 묶어서, 추론 중에 그리면 끝난 뒤 한 번 더). 결과는 그림 한 줄을 고침
const DRAW_WAIT = 250;
let drawTimer = null, drawBusy = false, drawAgain = false;
async function drawPredict() {
  if (drawBusy) { drawAgain = true; return; }
  const im = st.summary && st.summary.image;
  const img = im && st.pad && DLDraw.image(st.pad.strokes(), im[0], im[1], DLDraw.preset(st.summary.example));
  if (!img) return;
  drawBusy = true;
  let r = null;
  try { r = await runPredict({ images: [img] }); } finally { drawBusy = false; }
  if (!st.pad.strokes().length) return clearPredictView();  // 추론하는 사이에 지웠음
  const top = r && r.rows && r.rows[0] && r.rows[0].probs;     // 그림판 옆 1·2·3위 (아래 목록과 같은 막대)
  if (top) $("draw-top").innerHTML = `<div class="pbars-k">확률</div>` + probRows(top);
  drawClasses(top && top[0] && top[0].name);
  if (drawAgain) { drawAgain = false; drawPredict(); }
}
function drawClasses(best) {                             // 그림판 옆: 이 모델이 아는 클래스 이름 (무엇을 그릴지), 지금 1위는 검게
  const el = $("draw-classes"), names = (st.summary && st.summary.classes) || [];
  if (!el) return;
  el.innerHTML = names.length <= 40 ? names.map((c) => `<span${c === best ? ' class="on"' : ""}>${esc(c)}</span>`).join("") : "";
  const on = el.querySelector(".on");                      // 폰의 한 줄 목록: 1위가 보이게 옆으로 밀어 둠
  if (on && el.scrollWidth > el.clientWidth) {
    const a = el.getBoundingClientRect(), b = on.getBoundingClientRect();
    el.scrollLeft += b.left - a.left - (a.width - b.width) / 2;
  }
}
if (window.DLDraw && $("draw-pad")) {
  st.pad = DLDraw.pad($("draw-pad"), { start: () => { clearTimeout(drawTimer); $("draw-box").classList.add("inked"); }, end: () => { clearTimeout(drawTimer); drawTimer = setTimeout(drawPredict, DRAW_WAIT); } });
  $("btn-draw-clear").onclick = () => { clearTimeout(drawTimer); drawAgain = false; clearPredictView(); };
}
$("btn-predict-audio").onclick = () => (pathVal("predict-audio") ? (st.recs = [], runPredict({ audio_folder: pathVal("predict-audio") })) : showMessage("소리 폴더 경로를 넣으세요"));
// ⑤ 듣고 추론: 누르면 멈출 때까지 마이크를 열어 두고, 소리가 날 때마다 그 토막(길이 + 0.4초)을 가장 큰 구간으로 맞춰
// 지금까지의 녹음·파일(새것이 위, 최대 MAX_CLIPS개)과 함께 추론. 녹음은 저장하지 않음
const MAX_CLIPS = 50;
const MIC_ERR = { NotAllowedError: ["마이크 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 마이크를 허용하세요"],
  SecurityError: ["마이크 권한이 막혀 있습니다", "주소창 왼쪽의 사이트 설정에서 마이크를 허용하세요"],
  NotFoundError: ["마이크를 찾지 못했습니다", "마이크를 꽂고 다시 누르세요"],
  NoMediaDevices: ["이 주소에서는 브라우저가 마이크를 열지 않습니다", "localhost나 https 주소로 여세요"] };
function recIdle() {
  const b = $("btn-predict-rec");
  b.disabled = false; b.classList.remove("on"); b.style.removeProperty("--p");
  b.textContent = "● 듣고 추론";
  $("rec-meter").classList.remove("on");
  $("rec-meter").firstElementChild.style.width = "0";
}
function clipOf(name, rate, pcm) { return { name, rate, pcm: DLAudio.b64(DLAudio.fit(pcm, rate, st.summary.audio.seconds)) }; }
async function predictClip(rec) {                          // 들은 토막 하나 → 목록에 쌓고 추론 (너무 조용하면 건너뜀)
  if (!(DLAudio.peakDb(rec.pcm) >= -40)) return;
  st.recN = (st.recN || 0) + 1;
  st.recs = [clipOf(`녹음 ${st.recN}`, rec.rate, rec.pcm)].concat(st.recs || []).slice(0, MAX_CLIPS);
  $("predict-issues").innerHTML = "";
  await runPredict({ clips: st.recs });
}
$("btn-predict-rec").onclick = async () => {
  const b = $("btn-predict-rec");
  if (st.recJob) return st.recJob.stop();                    // ■ 그만 듣기
  if (!isAudio()) return;
  b.disabled = true;                                         // 마이크를 여는 동안은 글자를 그대로 (단추 폭이 바뀌지 않게)
  let queue = Promise.resolve();                             // 추론은 하나씩 차례로
  try {
    st.recJob = DLAudio.listen(st.summary.audio.seconds, {
      onStart: () => { b.disabled = false; b.classList.add("on"); b.textContent = "■ 그만 듣기"; $("rec-meter").classList.add("on"); },
      onLevel: (m) => ($("rec-meter").firstElementChild.style.width = `${Math.min(100, Math.round(Math.sqrt(m) * 100))}%`),
      onProgress: (f) => b.style.setProperty("--p", `${(f * 100).toFixed(1)}%`),
      onClip: (rec) => { queue = queue.then(() => predictClip(rec)).catch(showError); },
    });
    await st.recJob;
  } catch (e) {
    const m = MIC_ERR[e && e.name];
    st.recJob = null;
    recIdle();
    return m ? showMessage(m[0], m[1]) : showError(e);
  }
  st.recJob = null;
  recIdle();
};
// ⑤ 소리 파일로 추론: 브라우저가 읽는 형식(wav·mp3·m4a·ogg)을 하나 이상 골라 8 kHz로 읽고 가장 큰 구간으로 맞춤 (파일은 PC 밖으로 나가지 않음)
$("btn-predict-files").onclick = () => {
  if (!isAudio()) return;
  const inp = document.createElement("input");
  inp.type = "file"; inp.multiple = true; inp.accept = "audio/*,.wav,.mp3,.m4a,.ogg";
  inp.onchange = async () => {
    const files = Array.from(inp.files || []).slice(0, MAX_CLIPS), b = $("btn-predict-files"), label = b.textContent, bad = [], clips = [];
    if (!files.length) return;
    b.disabled = true;
    try {
      for (const [i, f] of files.entries()) {
        if (files.length > 1) b.textContent = `읽는 중 ${i + 1}/${files.length}`;
        try { const a = await DLAudio.decode(f); clips.push(clipOf(f.name, a.rate, a.pcm)); } catch (e) { bad.push(f.name); }
      }
    } finally { b.disabled = false; b.textContent = label; }
    if (!clips.length) return showMessage("소리 파일을 읽지 못했습니다", "wav·mp3·m4a·ogg 파일을 고르세요");
    st.recs = clips.concat(st.recs || []).slice(0, MAX_CLIPS);
    await runPredict({ clips: st.recs });
    if (bad.length) $("predict-issues").innerHTML = `<li>읽지 못한 파일 ${bad.length}개: ${esc(bad.slice(0, 3).join(", "))}${bad.length > 3 ? " …" : ""}</li>`;
  };
  inp.click();
};
$("btn-predict-csv").onclick = () => (pathVal("predict-path") ? runPredict({ path: pathVal("predict-path") }) : showMessage("CSV 파일 경로를 넣으세요", "예: C:\\data\\new.csv"));
$("btn-predict-folder").onclick = (ev, pick) => (pathVal("predict-folder") ? runPredict({ folder: pathVal("predict-folder") }, pick) : showMessage("그림 폴더 경로를 넣으세요"));
$("btn-predict-series").onclick = () => (pathVal("predict-series") ? runPredict({ series_folder: pathVal("predict-series") }) : showMessage("폴더 경로를 넣으세요"));
$("btn-predict-rows").onclick = () => runPredict({ rows: [[...document.querySelectorAll("#predict-form [data-f]")].map(cellValue)] });
$("btn-predict-download").onclick = () => {
  if (!st.predictCsv) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([st.predictCsv], { type: "text/csv;charset=utf-8" }));
  a.download = "predictions.csv";
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
};

// ------------------------------------------------------------ 샘플 하나의 추론 과정 (④ 샘플 따라가기 · ⑤ 추론)
const isTab = () => !!st.summary && !st.summary.image && inputKind() === "tabular";
const numOf = (v) => (typeof v === "number" ? Number(v.toPrecision(4)) : v);
// 글자 열이 있는 표 (summary.input_columns): 값마다 0/1 칸을 원래 열 하나로 묶어 보임
function colNames(s) { return s.input_columns ? s.input_columns.map((c) => c.name) : s.features; }
function cells(values, s) {
  if (!s.input_columns) return values;
  let k = 0;
  return s.input_columns.map((c) => {
    if (c.kind !== "cat") return values[k++];
    const part = values.slice(k, (k += c.cats.length)), j = part.findIndex((v) => v > 0.5);
    return j < 0 ? "" : c.cats[j];
  });
}
function cellInput(c, j, v) {
  if (!c || c.kind !== "cat") return `<input type="number" step="any" data-f="${j}" value="${v}">`;
  return `<select data-f="${j}" data-cat="1">${(v === "" ? [""] : []).concat(c.cats).map((x) => `<option${x === v ? " selected" : ""}>${esc(x)}</option>`).join("")}</select>`;
}
const cellValue = (el) => (el.dataset.cat ? el.value : el.value.trim() === "" ? NaN : Number(el.value));
function inputPic(input, edit = false) {                  // 입력: 그림 · 표(열 이름과 값, edit면 고칠 수 있는 칸) · 신호
  const im = st.summary.image;
  if (im) return svgImage(input, im[0], im[1], Math.max(3, Math.round(96 / im[1])));
  if (isTab() && edit) {                                   // ⑤ 표 데이터: 열마다 값을 바꿀 수 있는 칸 (글자 열은 고르기)
    const cols = st.summary.input_columns, names = colNames(st.summary);
    return `<div class="infer-grid">${cells(input, st.summary).map((v, j) => `<label><span>${esc(names[j])}</span>` +
      (cols ? cellInput(cols[j], j, typeof v === "number" ? Number(v.toPrecision(6)) : v)
        : `<input type="number" step="any" data-f="${j}" value="${Number(v.toPrecision(6))}">`) + `</label>`).join("")}</div>`;
  }
  if (isTab())                                             // 표 데이터: 크기가 제각각이라 그림보다 표
    return `<table class="tab"><tr>${colNames(st.summary).map((f) => `<th>${esc(f)}</th>`).join("")}</tr>` +
      `<tr>${cells(input, st.summary).map((v) => `<td>${typeof v === "number" ? numOf(v) : esc(v)}</td>`).join("")}</tr></table>`;
  return svgChannels(input, st.summary.channels, 600, 60);
}
// a = /api/activations 응답. 그림마다 data-k (입력 input · 어디를 봤나 sal · 어텐션 attn · 블록 id): ⑤ 단계 줄·재생이 찾아 씀
function flowHtml(a, opts = {}) {
  const graph = st.trainedGraph || st.graph, im = st.summary.image, au = st.summary.audio;     // 값은 학습한 모델 기준
  let html = opts.noInput ? "" : au
    ? (a.audio ? `<div class="fs" data-k="wave"><div class="name">소리</div><div class="row snd-row">${sndBtn(a.audio.key)}${wavePic(a.audio.env, "100%", 46, a.audio.key)}</div></div>` : "") +
      `<div class="fs" data-k="input"><div class="name">스펙트로그램</div>${specPic(a.input, au.n_mels, au.frames, "100%", 160, { key: a.audio && a.audio.key, axes: true })}</div>`
    : `<div class="fs" data-k="input"><div class="name">입력</div>${inputPic(a.input)}</div>`;
  if (au && a.saliency && a.saliency.length)                // 소리: 회색 스펙트로그램 위에 빨강 (칸마다)
    html += `<div class="fs sal" data-k="sal"><div class="name">어디를 봤나 <span class="sal-key"><i></i>예측을 크게 바꾸는 곳</span></div>${specPic(a.input, au.n_mels, au.frames, "100%", 160, { tone: "gray", sal: a.saliency, axes: true })}</div>`;
  else if (a.saliency && a.saliency.length) {                  // 어디를 봤나: 입력의 어느 값이 예측을 크게 바꾸는가 (빨갈수록)
    const L = st.summary.length, C = st.summary.channels || 1;
    html += `<div class="fs sal" data-k="sal"><div class="name">어디를 봤나</div>${attnOverlay(a.saliency, im || C < 2 ? a.input : a.input.slice(0, L))}</div>`;
  }
  let all = "", mid = "", n = 0, out = "";
  for (const [id, b, depth] of orderItems(a.order, graph)) {
    const v = a.values[id];
    if (!v || b.type === "input") continue;
    const at = a.attention && a.attention[id];
    const one = `<div class="fs" data-k="${esc(id)}" style="margin-left:${depth * 12}px"><div class="name">${esc(blockName(b))}</div>${valuePic(v, b)}` +
      `${at ? attnPic(at, graph, a.input) : ""}</div>`;
    all += one;
    if (b.type === "output") out += one; else { mid += one; n++; }
  }
  // ④ 샘플 따라가기: 블록마다의 값은 접어 둠 (펼친 채 두면 [다음: 추론]이 한참 아래로), 입력·어디를 봤나·출력은 그대로
  html += opts.fold && n ? `<details class="flow-fold"${st.flowOpen ? " open" : ""}><summary>블록별 값 (${n})</summary>${mid}</details>${out}` : all;
  const ids = Object.keys(a.attention || {});
  if (ids.length) {                                       // 맨 위에 마지막 어텐션 블록의 '어디를 봤나'를 먼저
    const last = orderItems(a.order, graph).map(([id]) => id).filter((id) => ids.includes(id)).pop() || ids[ids.length - 1];
    const f = attnFocus(a.attention[last], graph);
    html = `<div class="fs attn-top" data-k="attn"><div class="name">어텐션 열지도 — 마지막 어텐션 블록이 어디를 봤나</div>` +
      `${attnOverlay(f.v, a.input)}<div class="shape">${esc(f.what)}. 빨갈수록 많이 봄. 블록마다의 지도는 아래 각 블록에 있습니다.</div></div>` + html;
  }
  return html;
}
async function showSample() {
  if (window.DLAudio) DLAudio.stop();
  const n = st.summary ? st.summary.n_test : 0;               // 데이터를 바꾸면 예전 번호가 범위를 넘을 수 있음 → 맞춤
  const i = Math.max(0, Math.min(Number($("sample-index").value) || 0, n - 1));
  $("sample-index").value = i;
  try {
    const a = await api("/api/activations", { sample_index: i });
    $("sample-info").textContent = `정답 ${numOf(a.label)} · 예측 ${numOf(a.prediction)}`;
    $("sample-flow").innerHTML = flowHtml(a, { fold: true });
  } catch (e) { showError(e); }
}
$("sample-flow").addEventListener("toggle", (e) => { if (e.target.matches(".flow-fold")) st.flowOpen = e.target.open; }, true);   // 다른 샘플로 넘겨도 펼친 채로
$("sample-index").onchange = showSample;
$("btn-prev").onclick = () => { $("sample-index").value = Math.max(0, Number($("sample-index").value) - 1); showSample(); };
$("btn-next").onclick = () => { $("sample-index").value = Number($("sample-index").value) + 1; showSample(); };

// ---------------- ⑤ 새 데이터 한 샘플의 추론 과정: 단계 줄 · 확률/값 · 블록마다 값 (▶ 재생), 표 데이터는 값을 바꿔 다시 추론
function thumbPic(vals, H, W, px = 40) {                   // 목록 썸네일 (큰 그림은 칸마다 rect 대신 PNG)
  if (H * W <= 256) return svgImage(vals, H, W, Math.max(1, Math.round(px / Math.max(H, W))));
  const k = px / Math.max(H, W);
  return `<img src="${grayURL(vals, H, W)}" width="${Math.round(W * k)}" height="${Math.round(H * k)}" class="img" style="image-rendering:pixelated" alt="">`;
}
function inferItem(x, cls) {                              // 왼쪽 목록 한 줄: 썸네일 · 이름 · 예측 (분류는 확신 막대) · 맞음/틀림
  const im = st.summary.image, num = (v) => Number(Number(v).toPrecision(4));
  if (isAudio())                                           // 소리: 줄 앞에 듣기 단추 (누르면 듣기만), 썸네일은 스펙트로그램
    return `<div class="infer-row" data-i="${x.index}">${sndBtn("new/" + x.index, true)}<button class="infer-item${cls && x.ok === false ? " bad" : ""}">` +
      `<span class="th">${x.input ? specPic(x.input, x.input_hw[0], x.input_hw[1], 72, 30) : ""}</span><span class="bd"><span class="nm">${esc(x.name)}</span>` +
      (cls ? `<span class="pv"><b>${esc(x.pred)}</b> <span class="muted">${pct(x.conf)}</span></span><span class="conf"><i style="width:${(x.conf * 100).toFixed(1)}%"></i></span>` : "") +
      `</span>` + (cls && x.ok !== null && x.ok !== undefined ? `<span class="mark">${x.ok ? "✓" : "✗"}</span>` : "") + `</button></div>`;
  const th = isTab() ? null : !x.input ? "" : im ? thumbPic(x.input, x.input_hw[0], x.input_hw[1]) : svgLine(x.input, 56, 28);
  const has = (v) => v !== null && v !== undefined;
  return `<button class="infer-item${cls && x.ok === false ? " bad" : ""}" data-i="${x.index}">` + (th === null ? "" : `<span class="th">${th}</span>`) +
    `<span class="bd"><span class="nm">${esc(x.name)}</span>` +
    (cls ? `<span class="pv"><b>${esc(x.pred)}</b> <span class="muted">${pct(x.conf)}</span></span><span class="conf"><i style="width:${(x.conf * 100).toFixed(1)}%"></i></span>`
      : `<span class="pv"><b>${num(x.pred)}</b>${has(x.label) ? ` <span class="muted">정답 ${num(x.label)} · 오차 ${num(x.err)}</span>` : ""}</span>`) +
    `</span>` + (cls && has(x.ok) ? `<span class="mark">${x.ok ? "✓" : "✗"}</span>` : "") + `</button>`;
}
function inferSteps(a) {                                   // 단계 줄: 입력 → 정규화 → 블록들 (학습한 그래프 순서) → 출력 → 확률/값
  const items = orderItems(a.order, st.trainedGraph || st.graph), out = items.find(([, b]) => b.type === "output");
  return (isAudio() ? [["wave", "소리"], ["input", "스펙트로그램"], ["norm", "정규화"]] : [["input", "입력"], ["norm", "정규화"]])
    .concat(items.filter(([, b]) => b.type !== "input" && b.type !== "output").map(([id, b]) => [id, blockName(b)]))
    .concat([[out ? out[0] : "out", "출력"], ["res", a.probs ? "확률" : "값"]]);
}
function inferWho(a) {
  const has = a.label !== null && a.label !== undefined;
  return `<b>${esc(a.name)}</b>${has ? ` <span class="muted">정답 ${esc(numOf(a.label))}</span>` : ""}`;
}
function probRows(probs) {                                 // 확률 막대 줄들 (1위만 진하게): .pbars 안에
  return probs.map((q, k) => `<div class="pbar${k === 0 ? " best" : ""}"><span class="pn">${esc(q.name)}</span>` +
    `<span class="pt"><i style="--w:${(q.p * 100).toFixed(1)}%"></i></span><span class="pp">${pct(q.p)}</span></div>`).join("");
}
function inferResult(a) {                                  // 분류: 확률 상위 5개 막대 · 회귀: 예측 값 (정답·오차) · 그 밖: 예측 글자
  if (a.probs) return `<div class="pbars">${probRows(a.probs)}</div>`;
  const has = a.label !== null && a.label !== undefined;
  if (typeof a.prediction === "number") {
    const num = (v) => Number(Number(v).toPrecision(4));
    return `<div class="pvalue"><span class="k">예측</span><b>${num(a.prediction)}</b>` +
      (has && typeof a.label === "number" ? `<span>정답 <b>${num(a.label)}</b></span><span>오차 <b>${num(a.prediction - a.label)}</b></span>` : "") + `</div>`;
  }
  return `<div class="pvalue"><span class="k">예측</span><b class="txt">${esc(a.prediction)}</b>${has ? `<span>정답 <b>${esc(a.label)}</b></span>` : ""}</div>`;
}
function renderInfer(el, a) {
  const edit = isTab(), steps = inferSteps(a);
  st.inferPlay = (st.inferPlay || 0) + 1;                  // 재생 중에 다른 샘플을 고르면 재생을 멈춤
  el.classList.remove("playing", "bars-zero");
  el.innerHTML = `<div class="infer-head"><span class="infer-who">${inferWho(a)}</span>` +
    (edit ? `<button class="infer-reset">원래 값</button>` : "") + `<button class="infer-play">▶ 재생</button></div>` +
    `<div class="infer-steps">${steps.map(([k, n], j) => `<span class="st"><button class="chip" data-k="${esc(k)}">${esc(n)}</button>` +
      (j < steps.length - 1 ? `<span class="arr">→</span>` : "") + `</span>`).join("")}</div>` +
    `<div class="infer-result" data-k="res">${inferResult(a)}</div>` +
    `<div class="flow wide infer-flow">${edit ? `<div class="fs infer-edit" data-k="input"><div class="name">입력</div>${inputPic(a.input, true)}</div>` : ""}` +
    `<div class="infer-rest">${flowHtml(a, { noInput: edit })}</div></div>`;
}
function clearInfer() {
  $("infer-split").hidden = $("infer-panel").hidden = true;
  $("predict-table-wrap").hidden = false;
  for (const id of ["infer-list", "infer-detail", "infer-panel"]) $(id).innerHTML = "";
  st.inferOrig = null;
  st.inferSeq = (st.inferSeq || 0) + 1;
}
async function pickInfer(i) {                              // 새 데이터 i의 추론 과정 (분류·회귀는 오른쪽, 그 밖은 결과 아래)
  const split = !$("infer-split").hidden, el = split ? $("infer-detail") : $("infer-panel");
  document.querySelectorAll("#predict-result [data-i].sel").forEach((x) => x.classList.remove("sel"));
  document.querySelectorAll(`#predict-result [data-i="${i}"]`).forEach((x) => x.classList.add("sel"));
  const seq = (st.inferSeq = (st.inferSeq || 0) + 1);
  try {
    const a = await api("/api/activations", { new_index: i });
    if (seq !== st.inferSeq) return;
    st.inferOrig = a;
    el.hidden = false;
    renderInfer(el, a);
    if (!split) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (e) { showError(e); }
}
function playInfer(el) {                                   // ▶ 재생: 단계마다 약 300ms, 지금 단계만 밝게 (앞은 흐리게), 끝에 확률 막대가 차오름
  const tok = (st.inferPlay = (st.inferPlay || 0) + 1);
  const keys = [...el.querySelectorAll(".infer-steps .chip")].map((c) => c.dataset.k);
  const lit = () => el.querySelectorAll("[data-k].on, [data-k].past");      // 단계만 (재생 중인 듣기 단추 .snd.on은 그대로)
  lit().forEach((x) => x.classList.remove("on", "past"));
  el.classList.add("playing", "bars-zero");
  keys.forEach((k, j) => setTimeout(() => {
    if (st.inferPlay !== tok) return;
    el.querySelectorAll(".on").forEach((x) => x.classList.replace("on", "past"));
    el.querySelectorAll(`[data-k="${CSS.escape(k)}"]`).forEach((x) => x.classList.add("on"));
    if (k === "res") el.classList.remove("bars-zero");
  }, 300 * j));
  setTimeout(() => {
    if (st.inferPlay !== tok) return;
    el.classList.remove("playing");
    lit().forEach((x) => x.classList.remove("on", "past"));
  }, 300 * keys.length + 900);
}
let inferTimer = null;
function inferEdited(el) {                                 // 표 데이터: 값을 바꾸고 잠깐 쉬면 그 값으로 다시 추론 (입력 칸은 그대로 둠)
  clearTimeout(inferTimer);
  inferTimer = setTimeout(async () => {
    const vals = [...el.querySelectorAll(".infer-edit [data-f]")].map(cellValue);
    if (!st.inferOrig || vals.some((v) => typeof v === "number" && !Number.isFinite(v))) return;
    const seq = (st.inferSeq = (st.inferSeq || 0) + 1), name = st.inferOrig.name;
    try {
      const a = await api("/api/activations", { rows: vals });
      if (seq !== st.inferSeq) return;
      a.name = name;
      el.querySelector(".infer-who").innerHTML = inferWho(a);
      el.querySelector(".infer-result").innerHTML = inferResult(a);
      el.querySelector(".infer-rest").innerHTML = flowHtml(a, { noInput: true });
    } catch (e) { showError(e); }
  }, 300);
}
for (const id of ["infer-detail", "infer-panel"]) {
  const el = $(id);
  el.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip[data-k]");
    if (chip) {
      const k = chip.dataset.k === "norm" ? "input" : chip.dataset.k;
      const t = el.querySelector(`.fs[data-k="${CSS.escape(k)}"], .infer-result[data-k="${CSS.escape(k)}"]`);
      if (t) t.scrollIntoView({ block: "center", behavior: "smooth" });
    } else if (e.target.closest(".infer-play")) playInfer(el);
    else if (e.target.closest(".infer-reset") && st.inferOrig) { clearTimeout(inferTimer); st.inferSeq++; renderInfer(el, st.inferOrig); }
  });
  el.addEventListener("input", (e) => { if (e.target.matches(".infer-edit [data-f]")) inferEdited(el); });
}
$("predict-result").addEventListener("click", (e) => {     // 목록·표의 행·그림 카드 → 그 샘플의 추론 과정
  if (e.target.closest(".snd")) return;                     // 듣기 단추는 듣기만 (audio.js)
  const row = e.target.closest("#infer-list [data-i], #predict-table [data-i], #predict-gallery [data-i]");
  if (row) pickInfer(Number(row.dataset.i));
});

// ------------------------------------------------------------ 저장·열기·내보내기
$("btn-save").onclick = async () => {
  const path = prompt("저장할 프로젝트 파일 경로 (.blocklearning)", "blocklearning-project.blocklearning");
  if (!path) return;
  try { fetchBack((await api("/api/project/save", { path })).files); showMessage(`저장했음: ${path}`, "", "", true); } catch (e) { showError(e); }
};
function applyOpened(r) {                                // 연 프로젝트를 화면에 (과제·데이터·모델·학습 결과)
  applySelection(r.selection);
  onData(r.summary);
  setGraph(r.graph, true);                               // 다른 프로젝트의 되돌리기 기록이 섞이지 않게
  st.graphJson = sig(r.graph);
  st.trained = r.trained;
  st.trainedGraph = r.trained ? (r.trained_graph || r.graph) : null;   // 학습 뒤 ③에서 고친 그래프를 열면 '다시 학습' 표시
  st.trainedJson = r.trained ? sig(st.trainedGraph) : "";
  if (r.trained && r.results && r.results.metric_name) { renderTrainResult(r.results); $("sample-box").hidden = false; showSample(); }
  applySettings(r.train_settings);
  st.runs = r.runs || [];
  renderRuns();
  scheduleCheck();
  go(r.trained ? "train" : "model");
}
$("btn-open").onclick = async () => {
  let path;
  try { path = WEB ? await window.DLS_WEB.pickProject() : await pickUpload({ accept: ".blocklearning,.dlstudio" }, $("btn-open")); }
  catch (e) { return showError(e); }
  if (!path) return;
  try {
    applyOpened(await api("/api/project/open", { path }));
    showMessage(`열었음: ${path.split(/[\\/]/).pop()}`, "", "", true);
  } catch (e) { showError(e); }
};
$("btn-export").onclick = async () => {                // torch만 있으면 읽는 파일 (정규화·모양 맞추기 포함)
  if (WEB) {                                             // 웹: PyTorch 코드 + 학습한 가중치를 내려받기
    try {
      const r = await api("/api/project/export", {});
      showMessage(`내려받았음: ${r.files.join(", ")}`, "두 파일을 같은 폴더에 두고 python model_pytorch.py로 실행하면 학습한 가중치를 불러옵니다", "", true);
    } catch (e) { showError(e); }
    return;
  }
  const path = prompt("내보낼 모델 파일 경로 (.pt)", "model.pt");
  if (!path) return;
  try {
    fetchBack((await api("/api/project/export", { path })).files);
    showMessage(`내보냈음: ${path}`, "파이썬에서 torch.jit.load로 읽고, 학습 CSV와 같은 열 순서의 원래 값(정답 열 빼고)을 넣으면 예측합니다",
      `import torch\nm = torch.jit.load("${path.replace(/\\/g, "/")}")\nscores = m(torch.tensor(rows, dtype=torch.float32))   # rows: (샘플 수, 특징 수)\n# 과제·클래스 이름: torch.jit.load(경로, _extra_files={"studio.json": ""})`, true);
  } catch (e) { showError(e); }
};
$("btn-export-pt").onclick = () => $("btn-export").onclick();

// ------------------------------------------------------------ 코드로 보기 (PyTorch · TensorFlow)
const CODE_NOTE = {
  pytorch: (trained) => trained
    ? "학습한 모델과 같은 코드입니다. [파일로 저장]하면 학습한 가중치(이름_weights.npz)도 함께 저장되고, 코드가 그 가중치를 불러옵니다."
    : "아직 학습하지 않았거나 학습한 뒤 고친 모델입니다. 코드 안의 train()으로 학습할 수 있습니다.",
  tensorflow: () => "같은 구조의 TensorFlow Keras 코드입니다. 학습한 가중치는 들어 있지 않아 train()으로 새로 학습합니다. 입력은 채널이 마지막인 모양입니다.",
};
let codeFw = "pytorch", codeFile = "";
async function showCode(fw) {
  if (!st.summary) return showMessage("데이터가 없음", "② 데이터 단계에서 먼저 불러오세요");
  ensureEditor();
  codeFw = fw || codeFw;
  document.querySelectorAll("#code-dialog .tab").forEach((b) => b.classList.toggle("active", b.dataset.fw === codeFw));
  $("code-dialog").hidden = false;
  $("code-note").textContent = "";
  $("code-text").textContent = "만드는 중…";
  $("code-copy").disabled = $("code-save").disabled = true;
  const fwNow = codeFw;
  try {
    const r = await api("/api/code", { graph: st.graph, framework: fwNow, settings: trainSettings() });
    if (codeFw !== fwNow) return;                              // 그사이 다른 탭을 눌렀으면 그 결과만 씀
    codeFile = r.filename;
    $("code-text").textContent = r.code;
    $("code-note").textContent = CODE_NOTE[fwNow](r.trained);
    $("code-copy").disabled = $("code-save").disabled = false;
  } catch (e) {                                              // 창은 열어 둠: 오류를 그 자리에 보이고 다른 탭(PyTorch)으로 바로 바꿀 수 있게
    if (codeFw !== fwNow) return;
    codeFile = "";
    $("code-text").textContent = e.message || String(e);
    $("code-note").textContent = e.hint || "";
  }
}
const closeCode = () => ($("code-dialog").hidden = true);
$("btn-code").onclick = () => showCode();
$("btn-code-train").onclick = () => showCode();
document.querySelectorAll("#code-dialog .tab").forEach((b) => (b.onclick = () => showCode(b.dataset.fw)));
$("code-close").onclick = closeCode;
$("code-dialog").onclick = (e) => { if (e.target === $("code-dialog")) closeCode(); };   // 바깥을 누르면 닫음
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("code-dialog").hidden) closeCode(); });
$("code-copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("code-text").textContent); showMessage("코드를 복사했음", "", "", true); }
  catch (e) { showMessage("복사하지 못함", "코드를 직접 끌어 골라 Ctrl+C 하세요"); }
};
$("code-save").onclick = async () => {
  const path = prompt("저장할 파이썬 파일 경로 (.py)", codeFile || "model.py");
  if (!path) return;
  try {
    const r = await api("/api/code/save", { graph: st.graph, framework: codeFw, settings: trainSettings(), path });
    fetchBack(r.files);
    showMessage(`저장했음: ${r.files.join(", ")}`, r.files.length > 1 ? "가중치 파일(.npz)을 코드와 같은 폴더에 두세요" : "", "", true);
  } catch (e) { showError(e); }
};

// 화면을 새로 고쳐도 서버에 남은 상태(데이터, 블록, 학습된 모델)를 이어서 씀. 첫 화면은 '내 프로젝트' (projects.js)
window.DLS_LOADED = (async () => {
  if (!WEB) localSetup();
  drawCurve([], "accuracy");
  if (!st.catalog.length) {                                  // 첫 로딩: 빈 화면 대신 무엇을 기다리는지
    $("families").innerHTML = `<p class="muted loading">준비 중…</p>`;
  }
  try {
    const s = await api("/api/state");
    await loadCatalog();
    applySelection(s.selection);
    if (s.summary) { onData(s.summary); go("data"); }
    if (s.graph) { st.pendingGraph = s.graph; st.graphJson = sig(s.graph); }
    if (s.trained) {
      st.trained = true;
      st.trainedGraph = s.trained_graph || s.graph;
      st.trainedJson = sig(st.trainedGraph);               // 편집한 그래프와 다르면 '다시 학습' 표시
      if (s.results && s.results.metric_name) renderTrainResult(s.results);
      $("sample-box").hidden = false;
      showSample();
    }
    applySettings(s.train_settings);
    st.runs = s.runs || [];
    renderRuns();
    if (s.summary) showMessage("이전 작업을 이어서 불러왔음", "", "", true);
    markSteps();
  } catch (e) { /* 처음 실행 */ }
})();
