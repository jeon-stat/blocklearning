// 소리: 듣기(WebAudio, 한 번에 하나) · 녹음(마이크) · 길이 맞추기(fit — Python audio.fit과 같은 규칙) · wav · base64
// · 데이터 준비의 읽기(decode: wav·mp3·m4a·ogg → 8 kHz 모노)와 자르기(split) · 스펙트로그램·파형 그림.
// 화면의 듣기 단추 .snd[data-snd]와 스펙트로그램·파형 .spec[data-snd]는 이 파일이 문서 전체에서 받아 처리한다 (키마다 소리 하나).
// 소리를 받는 방법은 DLAudio.loader(key) → {rate, pcm: base64 int16} (app.js가 /api/audio로 정함). 녹음은 PC 밖으로 나가지 않는다.
(function () {
"use strict";
const ICON = {
  spk: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z"/><path d="M15.5 9a4 4 0 0 1 0 6"/><path d="M18 6.5a7.5 7.5 0 0 1 0 11"/></svg>',
  stop: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1.5" fill="currentColor"/></svg>',
};

// ------------------------------------------------------------ 계산 (node 시험에서도 씀)
function fitStart(pcm, n) {                               // 길이 n 창의 시작 (audio.fit과 같은 규칙). 짧으면 음수 = 앞을 0으로 채움
  const L = pcm.length;
  if (L <= n) return -Math.floor((n - L) / 2);
  const c = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) c[i + 1] = c[i] + pcm[i] * pcm[i];
  const m = L - n + 1, e = new Float64Array(m);
  let k = 0;
  for (let i = 0; i < m; i++) { e[i] = c[i + n] - c[i]; if (e[i] > e[k]) k = i; }
  const lim = 0.99 * e[k];
  let lo = k, hi = k;
  while (lo > 0 && e[lo - 1] >= lim) lo--;
  while (hi < m - 1 && e[hi + 1] >= lim) hi++;
  return Math.floor((lo + hi) / 2);
}
function take(pcm, s, n) {                                // pcm[s : s+n] (밖은 0)
  const out = new Float32Array(n), a = Math.max(0, s), b = Math.min(pcm.length, s + n);
  if (b > a) out.set(pcm.subarray ? pcm.subarray(a, b) : pcm.slice(a, b), a - s);
  return out;
}
function fit(pcm, rate, seconds) {                        // audio.fit: 짧으면 가운데에 두고 0 채움, 길면 소리 에너지가 가장 큰 구간
  const n = Math.round(rate * seconds);
  return take(pcm, fitStart(pcm, n), n);
}
// 데이터 준비 '조용한 곳에서 나누기': 10 ms 칸마다 소리 크기(dB)를 재서 기준보다 큰 칸이 '소리'.
// 기준 = max(95번째 백분위 − 30 dB, min(10번째 백분위(배경) + 10 dB, 99번째 백분위 − 20 dB)) — 조용히 녹음한 파일에서 배경 잡음까지 소리로 보지 않게.
// 0.15초보다 짧은 조용함은 이어 붙이고, 0.08초보다 짧은 소리는 버림. 거의 조용한 파일(95번째 백분위 < −60 dBFS)은 소리 없음
const QUIET = { frame: 0.01, db: 30, noise: 10, head: 20, gap: 0.15, min: 0.08, floor: -60 };
function quietThr(sorted) {                               // 정렬한 칸별 dB → 소리 기준 (Python audio.quiet_thr와 같음)
  return Math.max(percentile(sorted, 95) - QUIET.db, Math.min(percentile(sorted, 10) + QUIET.noise, percentile(sorted, 99) - QUIET.head));
}
function percentile(sorted, q) {                          // numpy percentile (선형)
  const p = (sorted.length - 1) * q / 100, i = Math.floor(p), f = p - i;
  return i + 1 < sorted.length ? sorted[i] + (sorted[i + 1] - sorted[i]) * f : sorted[i];
}
function sounds(pcm, rate) {                              // → 소리 구간 [[시작, 끝)] (표본 위치)
  const f = Math.max(1, Math.round(rate * QUIET.frame)), m = Math.floor(pcm.length / f);
  if (!m) return pcm.length ? [[0, pcm.length]] : [];
  const db = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let s = 0;
    for (let i = j * f; i < (j + 1) * f; i++) s += pcm[i] * pcm[i];
    db[j] = 10 * Math.log10(s / f + 1e-12);
  }
  const sorted = Float64Array.from(db).sort();
  if (percentile(sorted, 95) < QUIET.floor) return [];
  const thr = quietThr(sorted), gap = Math.round(QUIET.gap / QUIET.frame), min = Math.round(QUIET.min / QUIET.frame), runs = [];
  let a = -1;
  for (let j = 0; j <= m; j++) {
    const on = j < m && db[j] > thr;
    if (on && a < 0) a = j;
    if (!on && a >= 0) {
      const last = runs[runs.length - 1];
      if (last && a - last[1] < gap) last[1] = j; else runs.push([a, j]);
      a = -1;
    }
  }
  return runs.filter(([s, e]) => e - s >= min).map(([s, e]) => [s * f, e === m ? pcm.length : e * f]);
}
// 데이터 준비 자르기 → 토막마다 원래 소리 안의 창 [시작, 끝) (밖은 0으로 채움)
//   whole: 파일 하나 = 토막 하나 (길이는 ②가 나중에 맞춤)
//   fixed: 앞에서부터 겹치지 않게 seconds씩, 마지막 조각이 절반보다 짧으면 버리고 아니면 뒤를 0으로 (짧은 파일도 하나는 남김)
//   quiet: 찾은 소리마다 seconds 토막 하나 — 짧으면 소리 가운데를 중심으로 원래 소리에서(파일 끝에서는 안쪽으로), 길면 그 안의 가장 큰 구간
function ranges(pcm, rate, mode, seconds) {
  const n = Math.round(rate * seconds), L = pcm.length;
  if (!L) return [];
  if (mode === "fixed") {
    const out = [];
    for (let s = 0; s < L; s += n) {
      if (L - s < n / 2 && out.length) break;
      out.push([s, s + n]);
    }
    return out;
  }
  if (mode === "quiet") return sounds(pcm, rate).map(([a, b]) => {
    let s;
    if (b - a > n) s = a + fitStart(pcm.subarray ? pcm.subarray(a, b) : pcm.slice(a, b), n);
    else if (L <= n) s = fitStart(pcm, n);
    else s = Math.max(0, Math.min(L - n, Math.round((a + b - n) / 2)));
    return [s, s + n];
  });
  return [[0, L]];
}
function split(pcm, rate, mode, seconds) { return ranges(pcm, rate, mode, seconds).map(([s, e]) => take(pcm, s, e - s)); }
// ⑤ 계속 듣기: 10 ms 칸마다 소리 크기(dB)를 재서, 배경(조용할 때 천천히 따라감)보다 15 dB 넘게 크고 −55 dBFS보다 큰 칸이 오면 소리 시작.
// 시작 0.2초 앞부터 (길이 + 0.4초)를 한 토막으로 내보내고, 배경 + 8 dB 아래로 0.15초 조용해지면 다음 소리를 기다림. 처음 0.3초는 배경만 잼 (완전한 0은 빼고)
const LISTEN = { pre: 0.2, tail: 0.4, rise: 15, min: -55, fall: 8, hold: 0.15, warm: 0.3, follow: 0.005, dead: -100 };
function detector(rate, seconds) {                        // push(소리 조각) → 이번에 끝난 토막들 [Float32Array]. progress(): 지금 토막을 얼마나 모았나 (0–1)
  const f = Math.max(1, Math.round(rate * QUIET.frame)), pre = Math.round(rate * LISTEN.pre), len = Math.round(rate * (seconds + LISTEN.tail));
  const warm = Math.round(LISTEN.warm / QUIET.frame), hold = Math.round(LISTEN.hold / QUIET.frame);
  let buf = new Float32Array(0), base = 0, total = 0, acc = 0, k = 0, frames = 0;
  let noise = null, state = 0, start = 0, quiet = 0;      // state 0 기다림 · 1 모으는 중 · 2 조용해지기를 기다림
  function push(chunk) {
    const nb = new Float32Array(buf.length + chunk.length);
    nb.set(buf); nb.set(chunk, buf.length); buf = nb;
    const out = [];
    for (let i = 0; i < chunk.length; i++) {
      acc += chunk[i] * chunk[i]; total++;
      if (++k < f) continue;
      const db = 10 * Math.log10(acc / f + 1e-12);
      acc = 0; k = 0;
      if (db < LISTEN.dead) continue;                     // 완전한 0 (마이크가 막 열릴 때 등)은 배경으로 치지 않음
      if (++frames <= warm) { noise = noise === null ? db : noise + (db - noise) / frames; continue; }   // 처음엔 평균으로 배경을 잼
      if (state === 0) {
        if (db > noise + LISTEN.rise && db > LISTEN.min) { state = 1; start = Math.max(base, total - f - pre); }
        else noise = db < noise ? db : noise + (db - noise) * LISTEN.follow;
      } else if (state === 2) {                           // 배경이 커졌어도 천천히 따라가 언젠가는 다시 기다림
        quiet = db < noise + LISTEN.fall ? quiet + 1 : 0;
        noise = db < noise ? db : noise + (db - noise) * LISTEN.follow;
        if (quiet >= hold) state = 0;
      }
      if (state === 1 && total >= start + len) {
        out.push(buf.slice(start - base, start - base + len));
        state = 2; quiet = 0;
      }
    }
    const cut = state === 1 ? start : total - pre - 2 * f;  // 앞쪽은 버림 (모으는 중이면 시작부터 남김)
    if (cut > base) { buf = buf.slice(cut - base); base = cut; }
    return out;
  }
  return { push, progress: () => (state === 1 ? Math.min(1, (total - start) / len) : 0) };
}
function toInt16(pcm) {
  const out = new Int16Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = Math.max(-32768, Math.min(32767, Math.round(pcm[i] * 32768)));
  return out;
}
function b64(pcm) {                                       // Float32 [-1, 1] → int16 리틀엔디언 base64 (Python audio.from_b64)
  const v = toInt16(pcm), u8 = new Uint8Array(v.length * 2);
  for (let i = 0; i < v.length; i++) { u8[2 * i] = v[i] & 255; u8[2 * i + 1] = (v[i] >> 8) & 255; }
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return typeof btoa === "function" ? btoa(s) : Buffer.from(s, "binary").toString("base64");
}
function fromB64(s, rate) {
  const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary");
  const n = bin.length >> 1, pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) { let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8); if (v >= 32768) v -= 65536; pcm[i] = v / 32768; }
  return { rate, pcm };
}
function wav(pcm, rate) {                                 // 16비트 모노 wav 바이트
  const v = toInt16(pcm), buf = new ArrayBuffer(44 + v.length * 2), d = new DataView(buf);
  const str = (o, t) => { for (let i = 0; i < t.length; i++) d.setUint8(o + i, t.charCodeAt(i)); };
  str(0, "RIFF"); d.setUint32(4, 36 + v.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true); d.setUint32(24, rate, true);
  d.setUint32(28, rate * 2, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true); str(36, "data"); d.setUint32(40, v.length * 2, true);
  for (let i = 0; i < v.length; i++) d.setInt16(44 + 2 * i, v[i], true);
  return new Uint8Array(buf);
}
function peakDb(pcm) {                                    // 가장 큰 |값|의 dBFS (조용한 녹음 가리기)
  let m = 0;
  for (let i = 0; i < pcm.length; i++) { const a = Math.abs(pcm[i]); if (a > m) m = a; }
  return m > 0 ? 20 * Math.log10(m) : -Infinity;
}

if (typeof window === "undefined") {                      // node 시험
  module.exports = { fit, take, ranges, split, sounds, detector, b64, fromB64, wav, peakDb, toInt16 };
  return;
}

// ------------------------------------------------------------ 데이터 준비: 소리 파일 읽기 (브라우저가 아는 형식 → rate 모노)
async function decode(file, rate = 8000) {                // decodeAudioData가 그 문맥의 표본화율로 바꿔 줌 → 채널 평균
  const buf = await file.arrayBuffer();
  const a = await new OfflineAudioContext(1, 1, rate).decodeAudioData(buf);
  const pcm = new Float32Array(a.length), k = a.numberOfChannels;
  for (let ch = 0; ch < k; ch++) { const d = a.getChannelData(ch); for (let i = 0; i < d.length; i++) pcm[i] += d[i] / k; }
  return { rate: a.sampleRate, pcm };
}

// ------------------------------------------------------------ 그림: 스펙트로그램 (값은 멜 칸이 먼저, 멜 0 = 가장 낮은 소리 → 위아래 뒤집어 높은 소리가 위)·파형
const SPEC_TONES = { ink: [[255, 255, 255], [224, 231, 255], [129, 140, 248], [67, 56, 202], [30, 27, 75]], gray: [[255, 255, 255], [203, 213, 225], [100, 116, 139]] };
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
  return stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f));
}
function specURL(vals, H, W, tone = "ink", sal = null) {   // PNG 주소. 밝기는 그림 안 최소~최대, sal(어디를 봤나)은 빨강을 캔버스 안에서 섞음
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < H * W; i++) { if (vals[i] < lo) lo = vals[i]; if (vals[i] > hi) hi = vals[i]; }
  if (hi - lo < 1e-9) hi = lo + 1;
  let sl = null;
  if (sal && sal.length === H * W) sl = sal;
  else if (sal && sal.length === W) sl = Array.from({ length: H * W }, (_, i) => sal[i % W]);    // 시점마다 하나면 세로로 같게
  const shi = sl ? sl.reduce((a, b) => Math.max(a, b), 0) || 1 : 1;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d"), im = g.createImageData(W, H), stops = SPEC_TONES[tone] || SPEC_TONES.ink;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (H - 1 - y) * W + x, o = (y * W + x) * 4;
    let [r, gg, b] = ramp(stops, (vals[i] - lo) / (hi - lo));
    if (sl) { const t = sl[i] / shi, a = 0.72 * t * t; r = Math.round(r * (1 - a) + 239 * a); gg = Math.round(gg * (1 - a) + 68 * a); b = Math.round(b * (1 - a) + 68 * a); }
    im.data[o] = r; im.data[o + 1] = gg; im.data[o + 2] = b; im.data[o + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return c.toDataURL();
}
function waveURL(env, h, color = "#334155") {             // 파형: 구간마다 |값|의 최대 (위아래 대칭)
  const n = env.length || 1, hi = Math.max(1e-6, ...env), c = document.createElement("canvas");
  c.width = n; c.height = h;
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, n, h);
  g.fillStyle = color;
  g.fillRect(0, h / 2 - 0.5, n, 1);
  env.forEach((v, x) => { const a = Math.max(0.5, (v / hi) * (h / 2 - 1)); g.fillRect(x, h / 2 - a, 1, 2 * a); });
  return c.toDataURL();
}

// ------------------------------------------------------------ 듣기 (한 번에 하나)
let ctx = null, cur = null, token = 0;
const cache = new Map();
function ac() {
  if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
  return ctx;
}
function sel(attr, key) { return document.querySelectorAll(`${attr}[data-snd="${CSS.escape(key)}"]`); }
function mark(key, on) {
  sel(".snd", key).forEach((b) => { b.classList.toggle("on", on); b.innerHTML = on ? ICON.stop : ICON.spk; });
  sel(".spec", key).forEach((s) => s.classList.toggle("playing", on));
}
function stop() {
  token++;
  if (!cur) return;
  const c = cur;
  cur = null;
  cancelAnimationFrame(c.raf);
  try { c.src.onended = null; c.src.stop(); } catch (e) { /* 이미 끝남 */ }
  mark(c.key, false);
}
async function play(key, load, from) {                    // from: 0–1 (누른 가로 위치), 없으면 단추 (재생 중에 다시 누르면 멈춤)
  const same = cur && cur.key === key;
  stop();
  if (same && from === undefined) return;
  const t = ++token, c = ac();
  if (c.state === "suspended") await c.resume();
  let buf = cache.get(key);
  if (!buf) {
    const r = await load(key);
    if (t !== token) return;
    if (!r || !r.pcm) { sel(".snd", key).forEach((b) => (b.disabled = true)); return; }
    const pcm = typeof r.pcm === "string" ? fromB64(r.pcm, r.rate).pcm : r.pcm;
    buf = c.createBuffer(1, Math.max(1, pcm.length), r.rate);
    buf.getChannelData(0).set(pcm);
    cache.set(key, buf);
  }
  const src = c.createBufferSource();
  src.buffer = buf;
  src.connect(c.destination);
  const off = Math.max(0, Math.min(buf.duration - 0.01, (from || 0) * buf.duration));
  src.start(0, off);
  cur = { key, src, t0: c.currentTime - off, dur: buf.duration, raf: 0 };
  mark(key, true);
  const tick = () => {
    if (!cur || cur.src !== src) return;
    const p = Math.min(1, (c.currentTime - cur.t0) / cur.dur) * 100;
    sel(".spec", key).forEach((s) => { const h = s.querySelector(".playhead"); if (h) h.style.left = p + "%"; });
    cur.raf = requestAnimationFrame(tick);
  };
  tick();
  src.onended = () => { if (cur && cur.src === src) { cancelAnimationFrame(cur.raf); cur = null; mark(key, false); } };
}
function clear(prefix = "") {                             // 데이터·추론이 바뀌면 받아 둔 소리를 버림
  for (const k of [...cache.keys()]) if (k.startsWith(prefix)) cache.delete(k);
  if (cur && cur.key.startsWith(prefix)) stop();
}
document.addEventListener("click", (e) => {
  const b = e.target.closest(".snd[data-snd]");
  const sp = !b && e.target.closest(".spec[data-snd]");
  if (!b && !sp) return;
  e.preventDefault();
  const key = (b || sp).dataset.snd, load = window.DLAudio.loader;
  if (!key || !load) return;
  if (b) return void play(key, load).catch(() => {});
  const r = sp.getBoundingClientRect();
  play(key, load, r.width ? Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) : 0).catch(() => {});
});

// ------------------------------------------------------------ 녹음 (seconds초, 끝나면 마이크를 바로 닫음)
async function openMic() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw Object.assign(new Error("마이크 없음"), { name: "NoMediaDevices" });
  return navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
}
function record(seconds, opts = {}) {
  let finish = null, done = false, early = null;
  const c = ac(), wake = c.state === "suspended" ? c.resume() : null;   // 누른 순간에 소리 장치를 깨움 (iPhone Safari: 누름 밖에서 만들면 소리가 안 들어옴)
  const p = (async () => {
    const stream = await openMic();
    if (early !== null) { stream.getTracks().forEach((t) => t.stop()); return null; }   // 마이크를 여는 동안 멈춤·떠남
    if (wake) await wake.catch(() => {});
    if (c.state === "suspended") await c.resume();
    const node = c.createMediaStreamSource(stream), proc = c.createScriptProcessor(4096, 1, 1);
    const total = Math.round(seconds * c.sampleRate), chunks = [];
    let n = 0;
    return new Promise((ok) => {
      finish = (keep) => {
        if (done) return;
        done = true;
        proc.onaudioprocess = null;
        try { node.disconnect(); proc.disconnect(); } catch (e) { /* 이미 끊김 */ }
        stream.getTracks().forEach((t) => t.stop());
        if (!keep) return ok(null);
        const pcm = new Float32Array(Math.min(n, total));
        let o = 0;
        for (const ch of chunks) { const k = Math.min(ch.length, pcm.length - o); if (k <= 0) break; pcm.set(ch.subarray(0, k), o); o += k; }
        ok({ rate: c.sampleRate, pcm });
      };
      proc.onaudioprocess = (ev) => {
        const d = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(d));
        n += d.length;
        let m = 0;
        for (let i = 0; i < d.length; i++) m = Math.max(m, Math.abs(d[i]));
        if (opts.onLevel) opts.onLevel(m);
        if (opts.onProgress) opts.onProgress(Math.min(1, n / total));
        if (n >= total) finish(true);
      };
      node.connect(proc);
      proc.connect(c.destination);                        // ScriptProcessor는 출력에 이어야 돎 (출력은 0이라 소리는 안 남)
      if (opts.onStart) opts.onStart();
    });
  })();
  p.stop = () => (finish ? finish(true) : (early = true));     // ■ 멈추기: 거기까지 녹음한 것으로
  p.cancel = () => (finish ? finish(false) : (early = false)); // 단계를 떠남: 버림
  return p;
}

// ⑤ 계속 듣기: 멈출 때까지 마이크를 열어 두고, 소리가 날 때마다 opts.onClip({rate, pcm}) (detector). 멈추면 마이크를 바로 닫음
function listen(seconds, opts = {}) {
  let finish = null, early = false;
  const c = ac(), wake = c.state === "suspended" ? c.resume() : null;   // 누른 순간에 소리 장치를 깨움 (record와 같음)
  const p = (async () => {
    const stream = await openMic();
    if (early) { stream.getTracks().forEach((t) => t.stop()); return; }
    if (wake) await wake.catch(() => {});
    if (c.state === "suspended") await c.resume();
    const node = c.createMediaStreamSource(stream), proc = c.createScriptProcessor(4096, 1, 1), det = detector(c.sampleRate, seconds);
    return new Promise((ok) => {
      finish = () => {
        proc.onaudioprocess = null;
        try { node.disconnect(); proc.disconnect(); } catch (e) { /* 이미 끊김 */ }
        stream.getTracks().forEach((t) => t.stop());
        ok();
      };
      proc.onaudioprocess = (ev) => {
        const d = ev.inputBuffer.getChannelData(0);
        let m = 0;
        for (let i = 0; i < d.length; i++) m = Math.max(m, Math.abs(d[i]));
        if (opts.onLevel) opts.onLevel(m);
        for (const pcm of det.push(d)) if (opts.onClip) opts.onClip({ rate: c.sampleRate, pcm });
        if (opts.onProgress) opts.onProgress(det.progress());
      };
      node.connect(proc);
      proc.connect(c.destination);
      if (opts.onStart) opts.onStart();
    });
  })();
  p.stop = p.cancel = () => (finish ? finish() : (early = true));
  return p;
}

window.DLAudio = { ICON, play, stop, clear, record, listen, fit, take, ranges, split, decode, specURL, waveURL, b64, fromB64, wav, peakDb, loader: null };
})();
