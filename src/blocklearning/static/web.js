// BlockLearning 웹 버전(GitHub Pages)의 다리: 화면(app.js)의 api(path, body)를 서버 대신 브라우저 안에서 처리한다.
// - Python(blocklearning 패키지)은 Pyodide로 그대로 돌린다: 검사·데이터 읽기·과제·코드 생성·프로젝트 파일 (web.py)
// - 학습·샘플 따라가기는 TensorFlow.js 엔진(engine.js), 파일은 고르기(업로드 아님, 브라우저 안에만)·내려받기
// 데이터는 PC 밖으로 나가지 않는다. 로컬 실행(python -m blocklearning)에서는 이 파일을 쓰지 않는다.
(function () {
"use strict";
const PY_VERSION = "0.27.7";
const BASE = "src/blocklearning/";
const PY_FILES = ["__init__.py", "analysis.py", "anomaly.py", "blocks.py", "codegen.py", "core.py", "data.py", "detect.py", "forecast.py", "generate.py", "graph.py", "jobs.py", "layers.py", "audio.py", "losses.py", "nn_extra.py", "optim.py",
  "labeling.py", "labeling_sources.py", "predict.py", "pretrained.py", "project.py", "multi.py", "segment.py", "tablepandas.py", "tablework.py", "tablexpr.py", "tasks.py", "web.py", "weblabel.py"];
const PRETRAINED = BASE + "pretrained/";                 // 사전학습 가중치 (그 블록을 쓸 때만 받음)
const gotData = new Set();                               // 받아 둔 예시 데이터 파일 (예시를 누를 때만 받음)
const E = () => window.DLEngine;

const W = { py: null, mod: null, studio: null, data: null, trained: null, jobs: {}, running: null, n: 0 };

// ------------------------------------------------------------ 준비 (Pyodide + 우리 Python 코드)
function bootMessage(text, retry) {                     // 준비 단계 이름 (retry: 실패 — [다시 시도]로 새로 고침)
  let el = document.getElementById("web-boot");
  if (!el) {
    el = document.createElement("div");
    el.id = "web-boot";
    el.className = "web-boot";
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.classList.toggle("failed", !!retry);
  if (retry) {
    const b = document.createElement("button");
    b.textContent = "다시 시도";
    b.onclick = () => location.reload();
    el.append(" ", b);
  }
  el.hidden = !text;
}

async function boot() {
  bootMessage("Python 받는 중… 1/3");
  const py = await loadPyodide({ indexURL: `https://cdn.jsdelivr.net/pyodide/v${PY_VERSION}/full/` });
  bootMessage("numpy 받는 중… 2/3");
  await py.loadPackage(["numpy", "pillow"]);
  bootMessage("BlockLearning 코드 받는 중… 3/3");
  py.FS.mkdirTree("/app/blocklearning/data");
  await Promise.all(PY_FILES.map(async (f) => {
    const r = await fetch(BASE + f, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${f} 받지 못함 (${r.status})`);
    py.FS.writeFile(`/app/blocklearning/${f}`, await r.text());
  }));
  py.FS.mkdirTree("/data");
  py.runPython("import sys; sys.path.insert(0, '/app')");
  W.mod = py.pyimport("blocklearning.web");
  W.lab = py.pyimport("blocklearning.weblabel");
  W.studio = W.mod.WebStudio();
  W.py = py;
  bootMessage("");
}
const ready = boot().catch((e) => { bootMessage("준비하지 못함: " + e.message, true); throw e; });

// ------------------------------------------------------------ 도움 함수
function pyError(e) {                                   // Python 예외 → 화면 오류 모양
  const msg = String((e && e.message) || e);
  const m = msg.match(/UserError: (.*)/) || msg.match(/DataError: (.*)/) || msg.match(/(\w+Error: .*)\s*$/);
  return { message: m ? m[1].trim() : "처리 중 오류", hint: "", detail: msg.slice(-3000) };
}
function wrapped(json) {                                // web.py의 _wrap 결과 {status, body}
  const r = JSON.parse(json);
  if (r.status !== 200) throw (r.body && r.body.error) || { message: "오류" };
  return r.body;
}
function download(name, data, type = "application/octet-stream") {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
const baseName = (p) => String(p || "").trim().replace(/^["']|["']$/g, "").split(/[\\/]/).pop();
function bytesOf(proxy) {                               // Python bytes → Uint8Array
  const u8 = proxy.toJs();
  if (proxy.destroy) proxy.destroy();
  return u8;
}
function getData() {
  if (W.data) return W.data;
  const p = W.mod.data_payload(W.studio);
  const f32 = (k) => { const u8 = bytesOf(p.get(k)); return new Float32Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength)); };
  const meta = JSON.parse(p.get("meta"));
  W.data = Object.assign(meta, { X_train: f32("X_train"), X_test: f32("X_test"), y_train: f32("y_train"), y_test: f32("y_test") });
  p.destroy();
  return W.data;
}
function stateForPython(net) {                          // 엔진 가중치 → Python에 넘길 {이름: {shape, data(바이트), int}}
  const out = {};
  for (const [k, v] of Object.entries(net.state())) {
    const isInt = v.data instanceof Int32Array;
    out[k] = { shape: v.shape, data: new Uint8Array(v.data.buffer.slice(0)), int: isInt };
  }
  return W.py.toPy(out);
}
function clearTrained() {
  if (W.running) W.running.cancelled = true;
  if (W.trained) W.trained.net.dispose();
  W.trained = null;
  W.data = null;
}
const pyCall = (method, path, body) => {
  const r = JSON.parse(W.mod.call_json(W.studio, method, path, body === undefined ? "" : JSON.stringify(body)));
  if (r.status !== 200) throw (r.body && r.body.error) || { message: `오류 ${r.status}` };
  return r.body;
};

// ------------------------------------------------------------ 학습 일꾼 (train-worker.js): 화면과 다른 스레드에서 학습
// 일꾼이 GPU(WebGL)를 못 쓰는데 화면은 쓸 수 있으면 (OffscreenCanvas가 없는 브라우저 등) 화면 스레드에서 학습 (느린 CPU보다 나음)
let worker = null;
function trainWorker() {
  if (!worker) worker = new Promise((ok, no) => {
    const B = window.DL_BOOT || {};
    if (typeof Worker === "undefined" || !B.TF) return no(new Error("일꾼 없음"));
    const static_ = new URL(B.STATIC || "src/blocklearning/static/", location.href).href;
    const w = new Worker(static_ + "train-worker.js?v=" + Date.now());
    const runs = new Map();
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === "ready") {
        if (E().tf.getBackend() !== "cpu" && m.backend === "cpu") { w.terminate(); return no(new Error("일꾼 GPU 없음")); }
        return ok({ w, runs });
      }
      if (m.type === "error" && !m.id) { w.terminate(); return no(new Error(m.message)); }   // 준비 실패 (TF.js를 못 받음 등) → 화면 스레드로
      const r = runs.get(m.id);
      if (!r) return;
      if (m.type === "epoch") { if (r.onEpoch(m.p)) w.postMessage({ type: "cancel", id: m.id }); }
      else { runs.delete(m.id); m.type === "done" ? r.ok(m) : r.no(Object.assign(new Error(m.message), { name: m.name })); }
    };
    w.onerror = (e) => {                                   // 일꾼이 죽음 (메모리 부족 등): 하던 학습은 오류로, 다음엔 새 일꾼
      e.preventDefault();
      const err = new Error(e.message || "학습 일꾼이 멈춤");
      no(err); runs.forEach((r) => r.no(err)); runs.clear();
      w.terminate(); worker = null;
    };
    w.postMessage({ type: "init", tf: B.TF, engine: static_ + "engine.js?v=" + Date.now() });
  });
  return worker;
}
async function trainOffMain(plan, d, s, onEpoch, isCancelled) {   // E().train과 같은 결과 {net, result, out, outTr}
  let W_;
  try { W_ = await trainWorker(); }
  catch (e) {                                            // 일꾼을 못 쓰면 지금처럼 화면 스레드에서
    await E().ensurePretrained(plan, PRETRAINED);
    return E().train(plan, d, s, onEpoch, isCancelled);
  }
  const id = "t" + (++W.n), { w, runs } = W_;
  const m = await new Promise((ok, no) => {
    runs.set(id, { ok, no, onEpoch });
    const poll = setInterval(() => { if (!runs.has(id)) clearInterval(poll); else if (isCancelled && isCancelled()) w.postMessage({ type: "cancel", id }); }, 100);
    w.postMessage({ type: "train", id, plan, d, s, pretrained: new URL(PRETRAINED, location.href).href });   // 데이터는 복사 (화면 쪽도 계속 씀)
  });
  const net = new (E().Net)(plan, s.seed || 0);           // 일꾼이 학습한 가중치를 화면 쪽 모델에 (예측·미리보기·저장은 여기서)
  try { net.load(m.state); } catch (e) { net.dispose(); throw e; }
  return { net, result: m.result, out: m.out || undefined, outTr: m.outTr || undefined };
}

// ------------------------------------------------------------ 학습 (작업처럼: id → 진행 읽기)
function startTrain(body) {
  const plan = wrapped(W.mod.plan(W.studio, JSON.stringify(body.graph)));
  const data = getData();
  if (W.running) W.running.cancelled = true;
  const ls = wrapped(W.mod.loss_setup(W.studio, JSON.stringify(body.settings || {})));    // 조립한 손실 검사 (기본이면 spec 없음)
  const s = Object.assign({ epochs: 30, lr: 1e-3, batch_size: 32, seed: 0 }, body.settings || {}, { loss: ls.spec, class_weights: ls.class_weights });
  if (body.resume) {                                    // 이어 학습: 지금 모델의 가중치에서 (블록 구성이 같을 때만)
    const shapes = (p) => JSON.stringify(p.steps.map((st) => st.params || []));
    if (!W.trained) throw { message: "이어서 학습할 모델이 없음", hint: "먼저 [학습 시작]으로 학습하세요" };
    if (shapes(W.trained.plan) !== shapes(plan)) throw { message: "지금 모델과 블록 구성이 달라 이어서 학습할 수 없음", hint: "블록을 바꿨다면 [학습 시작]으로 처음부터 학습하세요" };
    s.init_state = W.trained.net.state();
  }
  const job = { id: "w" + (++W.n), kind: "train", state: "running", progress: [], result: null, error: null, cancelled: false };
  W.jobs[job.id] = job;
  W.running = job;
  keepAwake(true);
  const onEpoch = (p) => { job.progress.push(p); job.progress.splice(0, Math.max(0, job.progress.length - 100)); return job.cancelled; };
  const dist = plan.steps.find((st) => st.type === "output" && st.cfg.head === "distance");     // 이상 탐지 '정상과의 거리'
  (dist ? E().ensurePretrained(plan, PRETRAINED).then(() => E().fitDistance(plan, data, fitDistance(dist), onEpoch))
    : trainOffMain(plan, data, s, onEpoch, () => job.cancelled)).then(({ net, result, out, outTr }) => {
    if ((job.cancelled && !job.stopped) || W.data !== data) { net.dispose(); job.state = "cancelled"; return; }   // 다시 시작·데이터 바뀜은 버림
    if (result.gpu_bad) E().distrustGpu();                 // 일꾼의 GPU가 틀렸으면 화면 쪽 예측도 CPU로
    delete result.gpu_bad;
    result.stopped = !!job.stopped;
    result.curve = job.progress.map(({ terms, ...p }) => p);   // 학습 곡선: 프로젝트를 다시 열어도 그림 (Python jobs.curve_of와 같은 모양)
    if (out) Object.assign(result, wrapped(W.mod.task_result(W.studio, new Uint8Array(out.buffer), new Uint8Array(outTr.buffer))));   // 예측·이상 탐지
    if (W.trained) W.trained.net.dispose();
    const runSettings = Object.assign({}, body.settings || {}, body.resume ? { resume: true } : {});
    W.trained = { net, plan, graph: body.graph, settings: runSettings, results: result };
    const st = stateForPython(net);
    try { W.mod.set_trained(W.studio, JSON.stringify(body.graph), JSON.stringify(runSettings), JSON.stringify(result), st); }
    finally { st.destroy(); }
    job.result = result;
    job.state = "done";
    changed("train");
  }).catch((e) => {
    job.state = job.cancelled ? "cancelled" : "failed";
    job.error = `${e.name || "Error"}: ${e.message || e}`;
  }).finally(() => { if (W.running === job) { W.running = null; keepAwake(false); } });
  return { id: job.id };
}
function fitDistance(head) {                           // 정상 특징 → 정상과의 거리 값 (Python anomaly.fit_distance)
  const k = head.params.find((p) => p[0].endsWith(".basis"))[1][0];
  return async (F, n, c) => {
    const p = W.mod.fit_distance(W.studio, new Uint8Array(F.buffer, F.byteOffset, F.byteLength), n, c, k), out = {};
    try {
      for (const name of ["mean", "basis", "inv_var", "inv_rest"]) {
        const u8 = bytesOf(p.get(name));
        out[name] = new Float32Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength));
      }
    } finally { p.destroy(); }
    return out;
  };
}
function jobView(path) {
  const id = path.split("/")[3], job = W.jobs[id];
  if (!job) throw { message: "작업을 찾을 수 없음" };
  if (path.endsWith("/cancel")) { job.cancelled = job.stopped = true; return { ok: true }; }   // [멈추기]: 거기까지 학습한 것은 남김
  return { id: job.id, kind: job.kind, state: job.state, progress: job.progress.slice(), result: job.result, error: job.error };
}

// ------------------------------------------------------------ 생성: VAE는 정규분포에서 뽑은 잠재 값 → 디코더, 확산은 잡음에서 200번 걷어 냄 (core.api_generate)
async function generateNew(body) {
  if (!W.trained) throw { message: "학습된 모델이 없음", hint: "④ 학습 단계에서 먼저 학습하세요" };
  const d = getData();
  if (d.task !== "generation") throw { message: "생성 과제로 학습한 모델이 아님", hint: "① 과제에서 '생성'을 고르고 학습하세요" };
  const en = E(), tf = en.tf, net = W.trained.net, plan = W.trained.plan, kind = en.genKind(plan);
  if (!kind) throw { message: "모델에 VAE 잠재 공간이나 확산 시점 블록이 없음", hint: "모델에 'VAE 잠재 공간'이나 '확산 시점' 블록을 두세요" };
  const n = Math.max(1, Math.min(64, Number(body.n) || 16)), seed = Number(body.seed) || 0, scale = body.scale === undefined ? 1 : Number(body.scale);
  const K = en.condClasses(plan);
  const labels = K ? wrapped(W.mod.gen_labels(W.studio, K, n, body.label === undefined || body.label === null ? "" : String(body.label))) : null;
  let s = (seed * 2654435761 + 12345) >>> 0;
  const u = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297; };
  const normal = (len) => { const z = new Float32Array(len); for (let i = 0; i < len; i++) z[i] = Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()); return z; };
  const yT = labels ? tf.tensor1d(Int32Array.from(labels), "int32") : null;
  let out;
  try {
    if (kind === "diffusion") {                          // generate.sample: x_T ~ N(0, 1) → 시점마다 잡음을 걷어 냄
      const { beta, alpha, ab } = en.SCHED, F = d.n_features;
      const probe = en.toInput(new Float32Array(F), 1, net.kind, d.length, d.image, d.channels), shape = [n].concat(probe.shape.slice(1));
      probe.dispose();
      const lo = new Float32Array(F).fill(Infinity), hi = new Float32Array(F).fill(-Infinity);   // 학습 데이터의 열마다 범위 (x₀를 자름)
      for (let i = 0; i < d.X_train.length; i++) { const j = i % F, v = d.X_train[i]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; }
      const loT = tf.tensor(lo, [1].concat(shape.slice(1))), hiT = tf.tensor(hi, [1].concat(shape.slice(1)));
      let x = tf.tensor(normal(n * F), shape).mul(scale);
      for (let t = en.T_STEPS - 1; t >= 0; t--) {
        const nx = tf.tidy(() => {
          net.cond = { y: yT, t: tf.fill([n], t) };
          const abPrev = t > 0 ? ab[t - 1] : 1;                // generate.step: 모델이 맞힌 x₀를 범위로 자르고 사후 평균
          const x0 = tf.minimum(tf.maximum(net.forward(x, false).reshape(shape), loT), hiT);
          let m = x0.mul((Math.sqrt(abPrev) * beta[t]) / (1 - ab[t])).add(x.mul((Math.sqrt(alpha[t]) * (1 - abPrev)) / (1 - ab[t])));
          if (t > 0) m = m.add(tf.tensor(normal(n * F), shape).mul(Math.sqrt((beta[t] * (1 - ab[t - 1])) / (1 - ab[t])) * scale));
          return m;
        });
        x.dispose(); x = nx;
        if (t % 20 === 0) await new Promise((r) => setTimeout(r, 0));   // 화면이 멈추지 않게
      }
      out = x.dataSync().slice();
      [x, loT, hiT].forEach((v) => v.dispose());
    } else {
      const lat = plan.steps.find((st) => st.type === "vae_latent"), dim = lat.cfg.dim || 16, z = normal(n * dim).map((v) => v * scale);
      out = tf.tidy(() => { net.cond = { y: yT }; return net.generate(tf.tensor2d(z, [n, dim])); }).dataSync().slice();
    }
  } catch (e) { throw { message: String(e.message || e), hint: "모델에 'VAE 잠재 공간'이나 '확산 시점' 블록을 두고, VAE면 잠재 공간 뒤 블록이 앞쪽 블록을 쓰지 않게 하세요" }; }
  finally { net.cond = null; if (yT) yT.dispose(); }
  return wrapped(W.mod.gen_view(W.studio, new Uint8Array(out.buffer), n, seed, JSON.stringify(labels)));
}

// ------------------------------------------------------------ 샘플 따라가기 (④ 시험 샘플 · ⑤ 새 데이터 new_index · 직접 넣은 값 rows)
async function activations(body) {
  if (!W.trained) throw { message: "학습된 모델이 없음", hint: "④ 학습 단계에서 먼저 학습하세요" };
  const isNew = (body.new_index !== undefined && body.new_index !== null) || (body.rows !== undefined && body.rows !== null);
  const i = Number((isNew ? body.new_index : body.sample_index) || 0);
  const s = isNew ? wrapped(W.mod.sample_new(W.studio, i, JSON.stringify(body.rows ?? null))) : wrapped(W.mod.sample(W.studio, i));
  const d = getData(), net = W.trained.net, attention = {};
  const [values, out, sal] = await E().onSafe(() => {       // 혼동행렬과 같은 값이 나오게: GPU가 틀린 적 있으면 CPU로
    const x = E().toInput(Float32Array.from(s.x), 1, net.kind, d.length, d.image, d.channels);
    try {
      const v = Object.fromEntries(Object.entries(net.trace(x, attention)).map(([k, t]) => [k, E().thin(t)]));   // 층마다 줄이기
      let g = null;
      try { g = E().saliency(net, Float32Array.from(s.x), d); } catch (e) { g = null; }   // 기울기를 못 내는 블록이면 보이지 않음
      return [v, net.predict(x), g];
    } finally { x.dispose(); }
  });
  let pred, probs = null;
  if (d.task === "detection") pred = `상자 ${E().detDecode(out, 0, d.det, E().DET.show).length}개 찾음`;
  else if (d.task === "forecast") pred = `다음 ${out.length}개 (첫 값 ${Number(out[0].toPrecision(4))})`;
  else if (d.task === "segmentation") {                       // 시점마다 가장 큰 상태 → 구간 이름
    const K = d.seg.n_cls, L = d.seg.length, names = [];
    for (let t = 0; t < L; t++) {
      let b = 0;
      for (let k = 1; k < K; k++) if (out[k * L + t] > out[b * L + t]) b = k;
      if (!names.length || names[names.length - 1] !== b) names.push(b);
    }
    pred = names.slice(0, 5).map((k) => s.classes[k]).join(" → ") + (names.length > 5 ? ` … (구간 ${names.length}개)` : "");
  }
  else if (d.task === "anomaly") {
    let t = 0;
    for (let j = 0; j < out.length; j++) t += (out[j] - s.x[j]) ** 2;
    const sc = out.length === 1 && s.x.length > 1 ? out[0] : t / out.length, th = W.trained.results && W.trained.results.threshold;   // '정상과의 거리'면 출력이 점수
    pred = `이상 점수 ${Number(sc.toPrecision(3))}` + (th === undefined || th === null ? "" : sc > th ? " → 이상" : " → 정상");
  }
  else if (d.task === "classification") { let b = 0; for (let j = 1; j < out.length; j++) if (out[j] > out[b]) b = j; pred = s.classes[b]; probs = E().topProbs(out, s.classes, 5); }
  else if (d.task === "multi") pred = d.multi.heads.map((h) => {      // 정답마다: 분류는 가장 큰 클래스, 값은 그 칸
    if (h.kind !== "class") return `${h.name} ${Number(out[h.start].toPrecision(4))}`;
    let b = 0;
    for (let k = 1; k < h.size; k++) if (out[h.start + k] > out[h.start + b]) b = k;
    return `${h.name} ${h.classes[b]}`;
  }).join(" · ");
  else pred = out[0];
  const r = { index: isNew ? s.index : i, name: isNew ? s.name : `test 샘플 ${i}`, label: s.label, prediction: pred, input: s.input, values, attention, order: s.order, saliency: sal };
  if (probs) r.probs = probs;
  if (s.audio) r.audio = s.audio;                           // 소리: 듣기 키·파형 봉우리
  return r;
}

// ------------------------------------------------------------ 코드·가중치·프로젝트 (내려받기)
function codeSave(body) {
  let name = baseName(body.path);
  if (!/\.py$/i.test(name)) throw { message: "파이썬 파일(.py) 이름을 넣으세요", hint: "예: model_pytorch.py" };
  const stem = name.replace(/\.py$/i, ""), wname = stem + "_weights.npz";
  const r = pyCall("POST", "/api/code", Object.assign({}, body, { weights_file: wname }));
  download(name, r.code, "text/x-python");
  const files = [name];
  if (r.trained && r.framework === "pytorch" && W.trained) {
    const st = stateForPython(W.trained.net);
    try { download(wname, bytesOf(W.mod.weights_npz(W.studio, JSON.stringify(W.trained.graph), st))); } finally { st.destroy(); }
    files.push(wname);
  }
  return { files, trained: r.trained };
}
function exportModel() {
  if (!W.trained) throw { message: "학습된 모델이 없음", hint: "④ 학습 단계에서 먼저 학습하세요" };
  return codeSave({ graph: W.trained.graph, framework: "pytorch", settings: W.trained.settings, path: "model_pytorch.py" });
}
function projectSave(body) {
  let name = baseName(body.path) || "blocklearning-project.blocklearning";
  if (!/\.(blocklearning|dlstudio)$/i.test(name)) name += ".blocklearning";
  const st = W.trained ? stateForPython(W.trained.net) : null;
  try { download(name, bytesOf(W.mod.project_bytes(W.studio, st))); }
  catch (e) { throw pyError(e); }
  finally { if (st) st.destroy(); }
  return { ok: true, file: name };
}
async function loadTrained(r) {                        // {response, state, plan} → 엔진에 학습한 모델
  if (W.trained) { W.trained.net.dispose(); W.trained = null; }
  if (!r.state) return;
  await E().ensurePretrained(r.plan, PRETRAINED);         // 고정 가중치는 프로젝트에 없음 → 사전학습 파일에서
  const net = new (E().Net)(r.plan, 0);
  const st = {};
  for (const [k, v] of Object.entries(r.state)) st[k] = { shape: v.shape, data: v.int ? Int32Array.from(v.data) : Float32Array.from(v.data) };
  net.load(st);
  W.trained = { net, plan: r.plan, graph: r.response.graph, settings: r.response.train_settings || {}, results: r.response.results || {} };
}
async function projectOpen(body) {
  await ensureExample(W.mod.project_example(body.path));  // 예시 데이터로 만든 프로젝트: 그 예시 파일부터 받기 (파일 가져오기·열기)
  const r = wrapped(W.mod.record_open(W.studio, body.path, body.data_path || ""));
  W.openedName = r.name || "";
  W.data = null;
  await loadTrained(r);
  return r.response;
}
async function runRestore(body) {                      // 학습 기록의 모델로 돌아가기
  const r = wrapped(W.mod.run_restore(W.studio, Number(body.n)));
  await loadTrained(r);
  changed("train");
  return r.response;
}
async function predictNew(body) {                      // 새 데이터로 추론: Python이 읽고 정규화 → 엔진(CPU) → Python이 표로
  if (!W.trained) throw { message: "학습된 모델이 없음", hint: "④ 학습 단계에서 먼저 학습하세요" };
  const n = wrapped(W.mod.predict_prepare(W.studio, JSON.stringify(body))).n;
  const u8 = bytesOf(W.mod.predict_x(W.studio));
  const X = new Float32Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength));
  const d = getData(), net = W.trained.net;
  const x = E().toInput(X, n, net.kind, d.length, d.image, d.channels);
  let out;
  try { out = (await E().checkedPredict(net, x, n)).out; } finally { x.dispose(); }
  return wrapped(W.mod.predict_finish(W.studio, new Uint8Array(out.buffer)));
}
const VIEW = ["pos", "size", "brk", "shift"];
function bare(g) {                                     // 화면용 값을 뺀 그래프 (같은 모델인지 비교)
  return JSON.stringify(g, (k, v) => (VIEW.includes(k) ? undefined : v));
}
async function preview(body) {                         // ③ 블록 미리보기: 학습 샘플 하나가 그 블록을 지난 값
  const plan = wrapped(W.mod.plan(W.studio, JSON.stringify(body.graph)));
  await E().ensurePretrained(plan, PRETRAINED);
  const d = getData();
  const trained = !!W.trained && bare(W.trained.graph) === bare(body.graph);
  const net = trained ? W.trained.net : new (E().Net)(plan, 0);
  const x = E().toInput(d.X_train.slice(0, d.n_features), 1, net.kind, d.length, d.image, d.channels);
  try {
    const vals = net.trace(x);
    if (!(body.node in vals)) throw { message: "이 블록의 값을 찾을 수 없음", hint: "블록을 다시 고르세요" };
    const label = d.task === "detection" ? `상자 ${d.det.train[0].length}개` : d.task === "classification" ? d.classes[d.y_train[0]] : d.y_train[0];
    return { node: body.node, value: E().thin(vals[body.node]), trained, label };
  } finally { x.dispose(); if (!trained) net.dispose(); }
}

// ------------------------------------------------------------ 라벨링 (라벨링 페이지 · studio ② 라벨링한 데이터)
// 계산은 core.api_label 그대로 (numpy만 씀). 파일 경로가 필요한 동작만 여기서: 새로 만들기·합치기·내보내기(내려받기)·그림 보기
const LABEL_READ = new Set(["state", "items", "item", "rule_preview", "cluster", "normal_candidates", "columns", "clip"]);
const LABEL_OUT = new Set(["export", "export_yolo", "export_coco", "export_normals", "export_wavs", "split", "bundle"]);
let labelUrls = {};                                      // 그림 이름 → blob URL (크게 보기)
function resetLabelUrls() { Object.values(labelUrls).forEach((u) => URL.revokeObjectURL(u)); labelUrls = {}; }
function labelCall(op, body) {
  let r;
  if (op === "new") { resetLabelUrls(); r = wrapped(W.lab.new_job(W.studio, JSON.stringify(body))); }
  else if (op === "merge") r = wrapped(W.lab.merge_file(W.studio, body.file || ""));
  else if (op === "use" || op === "open") throw { message: "웹 버전은 라벨링 페이지의 작업 목록으로 엽니다", hint: "" };
  else if (op === "deep_suggest") return deepSuggest(body);
  else if (LABEL_OUT.has(op)) {                          // 내보내기: Pyodide 안에 쓴 파일을 내려받기
    r = wrapped(W.lab.export_file(W.studio, op, JSON.stringify(body)));
    for (const [name, p] of r.files) download(name, W.py.FS.readFile(p));
    return r;
  } else r = pyCall("POST", "/api/label/" + op, body);
  if (op === "add_audio" || op === "move_clip" || op === "add_images") changed("label-data");   // 소리 토막·사진을 더함: 데이터 사본도 바뀜
  else if (!LABEL_READ.has(op)) changed("label");
  return r;
}
function loadScript(src, integrity) {
  return new Promise((ok, no) => {
    const s = document.createElement("script");
    s.src = src;
    if (integrity) { s.integrity = integrity; s.crossOrigin = "anonymous"; }
    s.onload = ok;
    s.onerror = () => no(new Error("불러오지 못함: " + src));
    document.body.appendChild(s);
  });
}
async function ensureEngine() {                         // 라벨링 페이지: 학습 엔진(TF.js + engine.js)은 처음 쓸 때 불러옴
  if (window.tf && window.DLEngine) return;
  const B = window.DL_BOOT || {};
  if (!window.tf) await loadScript(B.TF[0], B.TF[1]);
  if (!window.DLEngine) await loadScript((B.STATIC || "src/blocklearning/static/") + "engine.js?v=" + Date.now());
}
async function deepSuggest(body) {                      // 딥러닝 제안: 정답 붙은 샘플로 대표 모델 학습 → 정답 없는 샘플에 확률
  const prep = wrapped(W.lab.deep_prepare(W.studio));
  if (body.onProgress) body.onProgress(`${prep.model} 준비 중… (처음이면 학습 엔진을 받느라 몇 초 걸립니다)`);
  await ensureEngine();
  const p = W.lab.deep_payload();
  const f32 = (k) => { const u8 = bytesOf(p.get(k)); return new Float32Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength)); };
  const meta = JSON.parse(p.get("meta"));
  const d = Object.assign(meta, { X_train: f32("X_train"), X_test: f32("X_test"), y_train: f32("y_train"), y_test: f32("y_test") });
  const Xp = f32("X_pred");
  p.destroy();
  const epochs = 40;
  keepAwake(true);
  let net, result;
  try {
    ({ net, result } = await trainOffMain(prep.plan, d, { epochs, lr: 0.003, batch_size: 32, seed: 0 },
      (pr) => { if (body.onProgress) body.onProgress(`${prep.model} 학습 중… ${pr.epoch}/${epochs}`); return false; }));
  } finally { if (!W.running) keepAwake(false); }
  let probs;
  const x = E().toInput(Xp, meta.n_pred, net.kind, d.length, d.image, d.channels);
  try {
    const out = (await E().checkedPredict(net, x, meta.n_pred)).out;
    const k = d.n_out;
    probs = new Float32Array(out.length);
    for (let i = 0; i < meta.n_pred; i++) {             // softmax
      let m = -Infinity, s = 0;
      for (let j = 0; j < k; j++) m = Math.max(m, out[i * k + j]);
      for (let j = 0; j < k; j++) { probs[i * k + j] = Math.exp(out[i * k + j] - m); s += probs[i * k + j]; }
      for (let j = 0; j < k; j++) probs[i * k + j] /= s;
    }
  } finally { x.dispose(); net.dispose(); }
  const acc = meta.n_test ? result.test_metric : null;
  const r = wrapped(W.lab.deep_apply(W.studio, new Uint8Array(probs.buffer), acc));
  changed("label");
  return Object.assign(r, { model: prep.model });
}
async function labelFileUrl(name) {                     // 그림 원본 → blob URL
  if (labelUrls[name]) return labelUrls[name];
  const p = String(W.lab.file_path(W.studio, name));
  const ext = (p.split(".").pop() || "").toLowerCase();
  const type = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", bmp: "image/bmp" }[ext] || "application/octet-stream";
  labelUrls[name] = URL.createObjectURL(new Blob([W.py.FS.readFile(p)], { type }));
  return labelUrls[name];
}
function labelWork() {                                   // 지금 작업 → {work: 정답 JSON 글자, meta: 목록 요약}
  return { work: String(W.lab.work_text(W.studio)), meta: JSON.parse(String(W.lab.summary(W.studio))) };
}
const labelData = () => bytesOf(W.lab.data_bytes(W.studio));
async function labelOpen(work, data) {                   // 보관함의 작업 → 라벨링 페이지에서 엶
  await ready;
  resetLabelUrls();
  W.py.FS.mkdirTree("/work");
  const p = `/work/label_${++W.n}.zip`;
  if (data && data.length) W.py.FS.writeFile(p, data);
  return wrapped(W.lab.open_job(W.studio, data && data.length ? p : "", work));
}
async function labelOpenBundle(path) {                  // 작업 묶음(.dllabel.zip) 가져오기
  await ready;
  resetLabelUrls();
  return wrapped(W.lab.open_bundle(W.studio, path));
}
async function useLabelJob(body) {                      // studio ②: 라벨링한 작업 → 학습 데이터
  const rec = await window.DLStore.labels.load(body.label_job);
  if (!rec || !rec.work) throw { message: "라벨링 작업을 찾을 수 없음", hint: "라벨링 페이지에서 작업을 다시 열어 저장하세요" };
  const item = (await window.DLStore.labels.list()).find((x) => x.id === body.label_job);
  if (item && item.meta && item.meta.kind === "tablework") {   // 표 다듬기: 저장한 결과 CSV → ②의 역할 고르기 (app.js loadData)
    if (!rec.out || !rec.out.length) throw { message: "표 다듬기 결과가 없음", hint: "데이터 준비에서 그 작업을 열고 [저장]을 다시 누르세요" };
    const base = String(item.meta.file || item.name || "table").replace(/\.(csv|tsv|txt|xlsx|xlsm|xls)$/i, "").slice(0, 80);
    const p = tableFile(base + "_다듬음.csv", rec.out, "/data/u");   // 고른 파일 자리: 프로젝트의 데이터 사본에 들어감 (web.py _root_re)
    let recipe = null;                                      // 레시피: ⑤ 추론에서 원본 모양 파일에 같은 단계를 (잇는 표는 결과 옆 j/에, 원본 자리도 그 폴더로)
    try { recipe = JSON.parse(rec.work); } catch (e) { recipe = null; }
    if (recipe) {
      for (const [j, bytes] of Object.entries(rec.joins || {})) writeNear(p, j, bytes);
      recipe.source = p.slice(0, p.lastIndexOf("/") + 1) + String(item.meta.file || "table.csv").replace(/[\\/]/g, "_");
    }
    return { tablework: { path: p, group: item.meta.group || null, state: item.meta.state || null, name: item.name, task: item.meta.task || null,
      target: item.meta.target || null, recipe },
      label_name: item.name };
  }
  clearTrained();
  W.py.FS.mkdirTree("/work");
  const p = `/work/label_${++W.n}.zip`;
  if (rec.data && rec.data.length) W.py.FS.writeFile(p, rec.data);
  const r = wrapped(W.lab.use_job(W.studio, rec.data && rec.data.length ? p : "", rec.work, !!body.confirmed_only));
  r.label_name = item ? item.name : "";
  changed("data");
  return r;
}

// 표 다듬기 (데이터 준비): Pyodide 안의 파일 쓰기·읽기 (원본 표 사본·결과 CSV)
function tableFile(name, bytes, root = "/work/tw_") {    // → <root><n>/<이름> (bytes가 있으면 씀)
  const dir = `${root}${++W.n}`;
  W.py.FS.mkdirTree(dir);
  const p = `${dir}/${String(name || "table.csv").replace(/[\\/]/g, "_")}`;
  if (bytes) W.py.FS.writeFile(p, bytes);
  return p;
}
const readFile = (p) => W.py.FS.readFile(p);
function writeNear(path, rel, bytes) {                    // path가 있는 폴더 아래 rel (표 다듬기가 잇는 표: 원본 옆 j/이름)
  const full = path.slice(0, path.lastIndexOf("/") + 1) + String(rel).replace(/^[\\/]+/, "").replace(/\.\.(\/|$)/g, "");
  W.py.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
  W.py.FS.writeFile(full, bytes);
  return full;
}

// ------------------------------------------------------------ 바뀜 알림 (자동 저장이 듣는 곳)
const listeners = [];
function changed(kind) { for (const f of listeners) { try { f(kind); } catch (e) { console.error(e); } } }

// 지금 작업을 기록 바이트로 (store.js가 브라우저 보관함·구글 드라이브에 씀). 데이터가 없거나 모델이 없으면 null
// opts.withData: 데이터를 프로젝트 파일 안에 함께 (내보내기), opts.dataCopy: 데이터 사본(data.zip)도 따로 만듦 (데이터가 바뀐 때만)
function recordBytes(name, opts = {}) {
  if (!W.studio || !W.studio.data) return null;
  const st = W.trained ? stateForPython(W.trained.net) : null;
  try {
    const out = { project: bytesOf(W.mod.record_project(W.studio, st, name || "", !!opts.withData)) };
    if (opts.dataCopy) out.data = bytesOf(W.mod.data_zip(W.studio));
    return out;
  } catch (e) {
    const err = pyError(e);
    if (/저장할 모델이 없음/.test(err.message)) return null;
    throw err;
  } finally { if (st) st.destroy(); }
}
// 예시 데이터 파일 받기: 예시 하나에 필요한 npz만 (처음 열 때 모두 받지 않게)
async function ensureExample(kind) {
  if (!kind) return;
  for (const f of JSON.parse(W.mod.example_files_json(kind))) {
    if (gotData.has(f)) continue;
    const res = await fetch(BASE + "data/" + f, { cache: "no-cache" });
    if (!res.ok) throw { message: `예시 데이터를 받지 못함: ${f}`, hint: "인터넷 연결을 확인하고 다시 누르세요" };
    W.py.FS.writeFile(`/app/blocklearning/data/${f}`, new Uint8Array(await res.arrayBuffer()));
    gotData.add(f);
  }
}
// 기록 바이트 → 열기 (화면용 응답). data는 없어도 됨 (예시 데이터, 또는 프로젝트 zip 안에 데이터가 있음)
async function openRecord(project, data) {
  await ready;
  W.py.FS.mkdirTree("/work");
  W.py.FS.writeFile("/work/open.blocklearning", project);
  if (data && data.length) W.py.FS.writeFile("/work/open.zip", data);
  await ensureExample(W.mod.project_example("/work/open.blocklearning"));
  return api("/api/project/open", { path: "/work/open.blocklearning", data_path: data && data.length ? "/work/open.zip" : "" });
}

// 홈 '바로 써 보기': 학습된 모델 파일을 누를 때만 받아 엶 (예시 데이터도 그때 받음)
async function openSample(item) {
  const res = await fetch(BASE + "samples/" + encodeURIComponent(item.file), { cache: "no-cache" });
  if (!res.ok) throw { message: `모델을 받지 못함: ${item.name}`, hint: "인터넷 연결을 확인하고 다시 누르세요" };
  return openRecord(new Uint8Array(await res.arrayBuffer()));
}

// ------------------------------------------------------------ api: 화면이 부르는 곳
async function api(path, body) {
  await ready;
  const method = body === undefined ? "GET" : "POST";
  try {
    if (path === "/api/train" && method === "POST") return startTrain(body);
    if (path.startsWith("/api/jobs/")) return jobView(path);
    if (path === "/api/activations") return await activations(body);
    if (path === "/api/project/export") return exportModel();
    if (path === "/api/code/save") return codeSave(body);
    if (path === "/api/project/save") return projectSave(body);
    if (path === "/api/project/open") return await projectOpen(body);
    if (path === "/api/runs/restore") return await runRestore(body);
    if (path === "/api/predict") return await predictNew(body);
    if (path === "/api/generate") return await generateNew(body || {});
    if (path === "/api/preview") return await preview(body);
    if (path === "/api/anomaly/threshold") {                // 이상 탐지 기준값: Python 결과와 엔진 쪽 결과 둘 다
      const r = pyCall(method, path, body);
      if (W.trained && W.trained.results) W.trained.results.threshold = r.threshold;
      return r;
    }
    if (path.startsWith("/api/label/")) return labelCall(path.slice("/api/label/".length), body || {});
    if (path === "/api/data/load" && body && body.label_job) return await useLabelJob(body);
    if (path === "/api/data/load") { clearTrained(); if (body && body.example) await ensureExample(body.example); }
    const r = pyCall(method, path, body);
    if (method === "POST") {
      if (path === "/api/data/load") changed("data");
      else if (path === "/api/model/check" || path === "/api/task/select") changed("model");
    }
    if (path === "/api/state" && W.trained) Object.assign(r, { trained: true, trained_graph: W.trained.graph, results: W.trained.results });
    if (path === "/api/runs/delete") changed("train");
    return r;
  } catch (e) {
    if (e && e.message !== undefined && !(e instanceof Error)) throw e;                // 이미 화면 오류 모양
    throw pyError(e);
  }
}

// ------------------------------------------------------------ 파일 고르기 (Pyodide 파일 시스템 /data에 씀)
// 폰·태블릿(손가락)은 폴더를 고를 수 없어 폴더 대신 zip 하나를 받아 Python zipfile로 풂 (풀면 그 폴더와 같은 모양). PC는 폴더 그대로.
const noDir = () => !!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);
const ZIP_ACCEPT = ".zip,application/zip,application/x-zip-compressed";
const ZIP_MAX_BYTES = 1e9;                                // web.py ZIP_MAX_BYTES와 같음
const isZip = (f) => /\.zip$/i.test(f.name);
const MIME = { wav: "audio/wav", mp3: "audio/mpeg", m4a: "audio/mp4", aac: "audio/aac", ogg: "audio/ogg", oga: "audio/ogg", opus: "audio/ogg",
  flac: "audio/flac", webm: "audio/webm", png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", bmp: "image/bmp", gif: "image/gif", webp: "image/webp", csv: "text/csv" };
function pick(opts) {                                     // opts.dir: 폴더 (폰이면 zip, opts.zipAccept·opts.files로 그림·CSV 여러 개도)
  return new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    if (opts.dir && noDir()) { inp.accept = opts.zipAccept || ZIP_ACCEPT; inp.multiple = !!opts.files; }
    else {
      if (opts.accept) inp.accept = opts.accept;
      if (opts.dir) { inp.webkitdirectory = true; inp.multiple = true; }
    }
    inp.onchange = () => resolve(Array.from(inp.files || []));
    inp.click();
  });
}
function tooBig() {
  return { message: `zip이 너무 큼 (파일 20,000개, 푼 크기 ${ZIP_MAX_BYTES / 1e9} GB까지)`, hint: "폴더를 나눠 zip 여러 개로" };
}
async function unzipInto(root, f, only, listing) {      // zip → `${root}/<zip 이름>` 폴더 (web.unzip_folder) → {path, n, files?}
  if (f.size > ZIP_MAX_BYTES) throw tooBig();
  const stem = f.name.replace(/\.zip$/i, "").replace(/[\\/:*?"<>|\x00-\x1f]/g, "_").trim() || "zip";
  const tmp = `${root}/__in.zip`;
  W.py.FS.mkdirTree(root);
  W.py.FS.writeFile(tmp, new Uint8Array(await f.arrayBuffer()));
  try { return wrapped(W.mod.unzip_folder(tmp, `${root}/${stem}`, only ? only.source : "", !!listing)); }
  finally { try { W.py.FS.unlink(tmp); } catch (e) { /* 다 풀면 Python이 지움 */ } }
}
// 고른 파일 → Pyodide 안 → {path: 경로 (폴더면 폴더), shown: 칸에 보일 이름}
// opts.only: 이 파일만 내용을 씀 (나머지는 빈 파일 — 수만 셈), opts.unzip: zip 하나면 풀어 폴더로, opts.asFolder: 여러 파일을 한 폴더에
async function writePicked(files, opts = {}) {
  await ready;
  const root = `/data/u${++W.n}`;
  if (opts.unzip && files.length === 1 && !files[0].webkitRelativePath && isZip(files[0])) {
    if (opts.onZip) opts.onZip();
    const r = await unzipInto(root, files[0], opts.only);
    return { path: r.path, shown: `${files[0].name} (파일 ${r.n}개)` };
  }
  const flat = !!opts.asFolder && !files[0].webkitRelativePath;   // ⑤ 그림·CSV를 여러 개 고름 → '고른 파일' 폴더 하나
  const base = flat ? `${root}/고른 파일` : root, used = new Set();
  let top = null, i = 0;
  for (const f of files) {
    let rel = f.webkitRelativePath || f.name;
    if (flat) {                                           // 같은 이름(폰 카메라의 image.jpg 등)은 뒤에 번호
      const m = rel.match(/^(.*?)(\.[^.]*)?$/);
      for (let k = 2; used.has(rel.toLowerCase()); k++) rel = `${m[1]}_${k}${m[2] || ""}`;
      used.add(rel.toLowerCase());
    }
    const p = `${base}/${rel}`;
    if (opts.onStep) opts.onStep(++i, files.length);
    W.py.FS.mkdirTree(p.slice(0, p.lastIndexOf("/")));
    W.py.FS.writeFile(p, !opts.only || opts.only.test(f.name) ? new Uint8Array(await f.arrayBuffer()) : new Uint8Array(0));
    if (f.webkitRelativePath) top = rel.split("/")[0];
  }
  if (flat) return { path: base, shown: `고른 파일 (파일 ${files.length}개)` };
  return top ? { path: `${root}/${top}`, shown: `${top} (파일 ${files.length}개)` } : { path: `${root}/${files[0].name}`, shown: files[0].name };
}
async function writeFiles(files, opts = {}) {           // → Pyodide 안의 경로 (폴더면 폴더 경로)
  return (await writePicked(files, opts)).path;
}
function showErr(e) {                                   // 고르기 중 오류 → 그 페이지의 오류 알림
  const m = e && e.message !== undefined && !(e instanceof Error) ? e : pyError(e);
  if (window.DLLabel && window.DLLabel.showError) window.DLLabel.showError(m);
  else if (typeof window.showMessage === "function") window.showMessage(m.message, m.hint || "", m.detail || "");
  else console.error(m);
}
async function pickInto(inputId, opts, btn) {
  const files = await pick(opts);
  if (!files.length) return false;
  return putInto(inputId, files, opts, btn);
}
// 파일(고른 것, 또는 화면이 만든 File — 예: 줄인 사진) → 경로 칸 (app.js의 pathVal이 읽는 dataset.path). opts는 pick과 같음
async function putInto(inputId, files, opts = {}, btn) {
  const label = btn ? btn.textContent : "";
  let r;
  try {
    r = await writePicked(files, { only: opts.only, unzip: !!opts.dir, asFolder: !!opts.asFolder,
      onZip: () => { if (btn) btn.textContent = "읽는 중"; },
      onStep: (i, n) => { if (btn && n > 1) btn.textContent = `읽는 중 ${i}/${n}`; } });
  } catch (e) { showErr(e); return false; }
  finally { if (btn) btn.textContent = label; }
  const el = document.getElementById(inputId);
  el.dataset.path = r.path;
  el.value = r.shown;
  return true;
}
// 데이터 준비의 소리(브라우저가 디코딩): zip → [{file, rel}] (rel = 폴더를 고른 것과 같은 'zip 이름/…', file.webkitRelativePath도 같게)
// opts.only(정규식): 이 이름만 돌려줌
async function unzipFiles(file, opts = {}) {
  await ready;
  const root = `/data/z${++W.n}`;
  try {
    const r = await unzipInto(root, file, opts.only || null, true), top = r.path.split("/").pop();
    return r.files.map((rel) => {
      const name = rel.split("/").pop();
      const f = new File([W.py.FS.readFile(`${r.path}/${rel}`)], name, { type: MIME[(name.split(".").pop() || "").toLowerCase()] || "" });
      Object.defineProperty(f, "webkitRelativePath", { value: `${top}/${rel}` });
      return { file: f, rel: `${top}/${rel}` };
    });
  } finally { W.py.pyimport("shutil").rmtree(root, true); }
}

// ------------------------------------------------------------ 학습 중 화면 켜 두기 (폰은 화면이 꺼지면 브라우저가 학습을 멈춤)
// 지원하지 않는 브라우저·절전 모드면 조용히 넘어감. 화면이 가려지면 브라우저가 놓고, 다시 보이면 다시 잡음
let wakeLock = null, wakeAsk = null, wakeWant = false;
async function keepAwake(on) {
  wakeWant = !!on;
  if (!wakeWant) {
    const l = wakeLock;
    wakeLock = null;
    if (l) { try { await l.release(); } catch (e) { /* 이미 놓음 */ } }
    return;
  }
  if (wakeLock || wakeAsk || !navigator.wakeLock || document.visibilityState !== "visible") return;
  try {
    wakeAsk = navigator.wakeLock.request("screen");
    const l = await wakeAsk;
    l.addEventListener("release", () => { if (wakeLock === l) wakeLock = null; });
    if (wakeWant) wakeLock = l; else await l.release();      // 잡는 동안 학습이 끝남
  } catch (e) { /* 안 됨: 넘어감 */ }
  finally { wakeAsk = null; }
}
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible" && wakeWant) keepAwake(true); });

// app.js를 불러온 뒤: 경로 칸을 '고르기'로, 열기는 파일 고르기로, 라벨링 단추는 안내로
function afterApp() {
  const $ = (id) => document.getElementById(id);
  for (const id of ["csv-path", "folder-path", "folder-label-file", "series-path", "series-label-file", "predict-path", "predict-folder", "predict-series", "audio-path", "predict-audio"]) {
    const el = $(id);
    if (!el) continue;
    el.readOnly = true;
    el.placeholder = /label-file$/.test(id) ? "정답 표 CSV·엑셀 (선택) — 단추로 고르기" : "단추로 고르세요 (브라우저 안에서만 읽음)";
  }
  const phone = noDir();                                 // 폰·태블릿: 폴더 대신 zip (단추 이름도)
  const wrapBtn = (btnId, inputId, opts, label, phoneLabel) => {
    const b = $(btnId);
    if (!b) return;
    const orig = b.onclick;
    if (label) b.textContent = phone && phoneLabel ? phoneLabel : label;
    b.onclick = async (ev) => { if (await pickInto(inputId, opts, b)) orig && orig.call(b, ev); };
  };
  const csvLoad = $("btn-csv") && $("btn-csv").onclick;
  wrapBtn("btn-csv", "csv-path", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, "CSV·엑셀 고르기");
  const panel = $("step-data"), dz = $("dropzone");      // CSV를 ② 데이터 화면에 끌어 놓기
  if (panel && dz && csvLoad) {
    dz.hidden = false;
    panel.addEventListener("dragover", (e) => { e.preventDefault(); panel.classList.add("drag"); });
    panel.addEventListener("dragleave", (e) => { if (!panel.contains(e.relatedTarget)) panel.classList.remove("drag"); });
    panel.addEventListener("drop", async (e) => {
      e.preventDefault();
      panel.classList.remove("drag");
      const f = Array.from((e.dataTransfer && e.dataTransfer.files) || []).find((x) => /\.(csv|tsv|txt|data|dat)$/i.test(x.name));
      if (!f) return window.showMessage && window.showMessage("CSV·엑셀 파일만 끌어 놓을 수 있습니다", "이미지 폴더는 [이미지 폴더 고르기]로 고르세요");
      const el = $("csv-path");
      el.dataset.path = await writeFiles([f]);
      el.value = f.name;
      csvLoad.call($("btn-csv"));
    });
  }
  wrapBtn("btn-folder", "folder-path", { dir: true }, "이미지 폴더 고르기", "이미지 zip 고르기");
  if (phone) for (const [id, name] of [["image-row", "이미지 zip"], ["audio-row", "소리 zip"], ["series-row", "시계열 zip"]]) {   // 카드 이름도 단추처럼
    const h = $(id) && $(id).querySelector(".src-head b");
    if (h) h.textContent = name;
  }
  wrapBtn("btn-predict-csv", "predict-path", { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" }, "CSV 파일 고르고 추론");      // ⑤ 추론
  const predictFolder = $("btn-predict-folder") && $("btn-predict-folder").onclick;
  wrapBtn("btn-predict-folder", "predict-folder", { dir: true, files: true, zipAccept: "image/*,.zip", asFolder: true }, "그림 폴더 고르고 추론", "그림 고르고 추론");
  const shot = $("btn-predict-photo");                    // 폰: 사진 찍고 추론 (찍은 사진을 줄여 모아 둔 사진들과 함께 그림 폴더 추론으로 — 결과 목록에 한 줄씩 늘어남)
  if (shot && phone && predictFolder && window.DLPhoto) {
    shot.hidden = false;
    let shots = [], k = 0, dir = null;
    const two = (v) => String(v).padStart(2, "0");
    shot.onclick = async (ev) => {
      const files = await DLPhoto.pickPhotos({ camera: true });
      if (!files.length) return;
      const t = new Date(), name = `사진 ${String(++k).padStart(3, "0")} ${two(t.getHours())}:${two(t.getMinutes())}:${two(t.getSeconds())}.jpg`;   // 찍은 순서·시각 (이름 순 = 찍은 순)
      let f;
      try { f = new File([await DLPhoto.shrink(files[0])], name, { type: "image/jpeg" }); } catch (e) { return showErr(e); }
      shots = shots.concat([f]).slice(-50);                // 최근 50장까지 (소리 녹음 추론과 같은 한도), 새 사진은 목록 끝에 한 줄 더함
      if (!(await putInto("predict-folder", shots, { asFolder: true }, shot))) return;
      const old = dir;
      dir = $("predict-folder").dataset.path.replace(/\/고른 파일$/, "");
      if (old && /^\/data\/u\d+$/.test(old)) try { W.py.pyimport("shutil").rmtree(old, true); } catch (e) { /* 지난 사진 폴더: 못 지워도 됨 */ }
      predictFolder.call(shot, ev, name);                  // 방금 찍은 사진의 결과를 펼침
    };
  }
  wrapBtn("btn-predict-series", "predict-series", { dir: true, files: true, zipAccept: ".csv,.zip", asFolder: true }, "폴더 고르고 추론", "파일 고르고 추론");
  wrapBtn("btn-series-scan", "series-path", { dir: true }, "폴더 고르기", "zip 고르기");
  wrapBtn("btn-audio", "audio-path", { dir: true, only: /\.wav$/i }, "소리 폴더 고르기", "소리 zip 고르기");          // 소리: wav만 읽음 (나머지는 수만 셈)
  wrapBtn("btn-predict-audio", "predict-audio", { dir: true, only: /\.wav$/i }, "소리 폴더 고르고 추론", "소리 zip 고르고 추론");
  for (const id of ["series-label-file", "folder-label-file"]) {   // 정답 표 (선택): 시계열 폴더·이미지 폴더
    const lf = $(id);
    if (!lf) continue;
    const b = document.createElement("button");
    b.textContent = "정답 표 고르기";
    b.onclick = async () => { if (await pickInto(id, { accept: ".csv,.tsv,.txt,.data,.dat,.xlsx,.xlsm,.xls" })) lf.dispatchEvent(new Event("change")); };
    lf.after(b);
  }
  const dev = $("device");
  if (dev && dev.closest("label")) dev.closest("label").hidden = true;      // 웹은 브라우저가 알아서 (GPU가 있으면 WebGL)
  const ex = $("btn-export-pt");
  if (ex) ex.textContent = "학습한 모델 내려받기 (PyTorch 코드 + 가중치)";
  const be = $("btn-export");
  if (be) { be.textContent = "내려받기"; be.title = "학습한 모델을 PyTorch 코드와 가중치(.npz)로 내려받기"; }
  document.body.classList.add("web");
}

window.DLS_WEB = { api, afterApp, ready, writeFiles, recordBytes, openRecord, pick, pickInto, putInto, unzipFiles, keepAwake, noDir,
  labelFileUrl, labelWork, labelData, labelOpen, labelOpenBundle,
  onChange: (f) => listeners.push(f), hasData: () => !!(W.studio && W.studio.data), openedName: () => W.openedName || "",
  download, openSample, samples: BASE + "samples/", tableFile, readFile, writeNear,
  pickProject: async () => { const f = await pick({ accept: ".blocklearning,.dlstudio,.zip" }); return f.length ? writeFiles(f) : null; } };
})();
