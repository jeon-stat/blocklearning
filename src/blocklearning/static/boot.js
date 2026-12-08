// BlockLearning 웹 버전 시작: 로컬 실행과 같은 화면(static/index.html)을 불러오고, 계산에 쓸 스크립트를 차례로 불러온다.
// 외부(CDN) 스크립트는 버전을 고정하고 내용 해시(SRI)가 맞을 때만 실행한다 — CDN 파일이 바뀌면 실행하지 않음.
(async () => {
  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost"))
    navigator.serviceWorker.register("sw.js").catch(() => {});   // 두 번째부터 빨리 (sw.js: 버전 박힌 CDN 파일은 받아 둠, 이 사이트 파일은 늘 네트워크 먼저)
  const STATIC = "src/blocklearning/static/";
  const CDN = [
    ["https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js", "sha384-90so5tCKvl0xs9agU29IMKlAVzhfzFX7QO//YxQkRhJG58bBZrFN+2ZTRB026X5X"],
    ["https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js", "sha384-vE8hbVJ4lezako5rlvE7bY0BVzWlFhZncPlckrqNwcUQpVtgbENTgZ8TBbnPjZre"],
  ];
  window.DL_BOOT = { STATIC, TF: CDN[1] };                        // 라벨링 페이지가 학습 엔진을 필요할 때 불러옴 (web.js)
  const LABEL = document.body.dataset.page === "label";        // 라벨링 페이지 (label.html): 학습 엔진(TF.js)은 필요 없음
  const html = await (await fetch(STATIC + (LABEL ? "label.html" : "index.html"), { cache: "no-cache" })).text();
  const doc = new DOMParser().parseFromString(html, "text/html");
  doc.body.querySelectorAll("script").forEach((s) => s.remove());
  document.body.className = doc.body.className;
  document.body.replaceChildren(...Array.from(doc.body.childNodes).map((n) => document.importNode(n, true)));
  if (!LABEL) {                     // 첫 화면은 '내 프로젝트' (projects.js가 띄움): 스크립트를 받는 동안 ① 과제 화면 대신 '여는 중'
    document.querySelectorAll("main > .panel").forEach((el) => (el.hidden = true));
    document.querySelectorAll(".step.active").forEach((b) => b.classList.remove("active"));
    for (const id of ["btn-open", "btn-save"]) if (document.getElementById(id)) document.getElementById(id).hidden = true;   // 웹에는 없는 단추
    const w = document.createElement("section");
    w.id = "boot-wait";
    w.className = "panel";
    w.innerHTML = '<p class="muted loading">화면 받는 중…</p>';
    document.querySelector("main").prepend(w);
  }
  const say = (t) => { const p = document.querySelector("#boot-wait p"); if (p) p.textContent = t; };   // 지금 받는 것
  const v = "?v=" + Date.now();                              // 새 버전을 바로 쓰게 (브라우저 캐시 피함)
  const css = document.querySelector('link[href*="static/style.css"]');
  if (css) {                                                 // 먼저 바꿈: 캐시에 남은 옛 style.css로 그린 화면이 잠깐 보이지 않게
    const fresh = css.cloneNode();                           // 새 것을 다 받은 뒤에 옛 것을 뺌 (그 사이 맨 글자 화면이 번쩍이지 않게)
    fresh.href = STATIC + "style.css" + v;
    fresh.onload = () => css.remove();
    css.after(fresh);
  }
  // 스크립트는 한꺼번에 받고(async = false: 받는 건 동시에, 실행은 넣은 차례대로) 다 받을 때까지 몇 개째인지 보임
  const load = (src, integrity) => new Promise((ok, no) => {
    const s = document.createElement("script");
    s.src = src;
    s.async = false;
    if (integrity) { s.integrity = integrity; s.crossOrigin = "anonymous"; }
    s.onload = ok;
    s.onerror = () => no(new Error("불러오지 못함: " + src));
    document.body.appendChild(s);
  });
  const STUDIO = ["engine.js", "store.js", "web.js", "photo.js", "graph.js", "tablework.js", "audio.js", "draw.js", "app.js", "projects.js"];
  const LABELS = ["store.js", "web.js", "photo.js", "audio.js", "label.js", "tablework.js", "labels.js"];   // 데이터 준비 페이지 (label.html)
  const NAMES = ["Python 실행기", "학습 엔진(TensorFlow.js)"];
  const all = (LABEL ? CDN.slice(0, 1) : CDN).map(([src, sri], i) => [src, sri, NAMES[i]])
    .concat((LABEL ? LABELS : STUDIO).map((f) => [STATIC + f + v, "", "화면"]));
  const got = all.map(() => false);
  const show = () => { const k = got.indexOf(false); say(k < 0 ? "화면 여는 중…" : `${all[k][2]} 받는 중… ${got.filter(Boolean).length}/${all.length}`); };
  show();
  await Promise.all(all.map(([src, sri], i) => load(src, sri).then(() => { got[i] = true; show(); })));
  if (LABEL) return window.DLLabels.init();
  window.DLS_WEB.afterApp();
  window.DLProjects.init();
})().catch((e) => {
  const p = document.createElement("p"), b = document.createElement("button");
  p.style.padding = "24px";
  p.textContent = "BlockLearning을 열 수 없음: " + e.message + " ";
  b.textContent = "다시 시도";
  b.onclick = () => location.reload();
  p.append(b);
  document.body.replaceChildren(p);
});
