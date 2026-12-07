// BlockLearning 웹 학습 엔진 (TensorFlow.js): Python이 준 계획(codegen.plan_dict)대로 모델을 만들고 학습한다.
// PyTorch(GraphNet)와 계산이 같도록 층마다 PyTorch 식을 TF.js 연산으로 그대로 옮겼다 — 값의 모양은 PyTorch처럼 채널이 먼저
// (시계열 (N, C, L), 이미지 (N, C, H, W), 순환 층 입력 (N, L, 1)), 가중치 이름·모양도 PyTorch state_dict와 같다.
// 그래서 학습한 가중치를 그대로 PyTorch 코드로 내보낼 수 있다. 브라우저(전역 tf)와 node(require)에서 함께 쓴다.
(function () {
"use strict";
const tf = globalThis.tf || require("@tensorflow/tfjs");          // 브라우저: 전역 tf, node: 부르는 쪽이 globalThis.tf를 넣어 줌

// ------------------------------------------------------------ 난수 (seed로 같은 결과)
function rng(seed) {
  let s = (seed >>> 0) || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
const prod = (a) => a.reduce((x, y) => x * y, 1);
// 잠깐 양보 (화면 그리기·단추가 돌게). tf.nextFrame은 창이 숨겨지면 멈춰서 학습도 멈춤 → MessageChannel·setImmediate
const yieldNow = () => new Promise((r) => {
  if (typeof MessageChannel !== "undefined") { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); }
  else setImmediate(r);
});

// ------------------------------------------------------------ 가중치 만들기 (PyTorch 기본 초기화와 같은 분포)
function initParam(step, name, shape, kind, rand, init) {
  const n = prod(shape);
  if (kind === "frozen" || init === "pretrained") {             // 사전학습 가중치 (ensurePretrained로 미리 받아 둠). 미세조정이면 weight
    const src = (PRETRAINED[step.type] || {})[name.slice(step.key.length + 1)];
    return src && src.length === n ? tf.tensor(src, shape) : tf.zeros(shape);
  }
  if (kind === "count") return tf.scalar(0, "int32");
  if (kind === "buffer" && step.type === "output") return tf.zeros(shape);   // 정상과의 거리: 학습 때 정상 샘플에서 채움
  if (init === "ones") return tf.ones(shape);
  if (init === "zeros") return tf.zeros(shape);
  if (init === "const0.25") return tf.fill(shape, 0.25);
  if (init === "normal1" || init === "normal02") {               // Box–Muller (seed로 같은 값)
    const sd = init === "normal1" ? 1 : 0.02, v = new Float32Array(n);
    for (let i = 0; i < n; i++) v[i] = Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()) * sd;
    return tf.tensor(v, shape);
  }
  const leaf = name.split(".").pop();
  if (step.type === "bn") {
    if (leaf === "weight" || leaf === "running_var") return tf.ones(shape);
    return tf.zeros(shape);
  }
  let bound;
  if (["lstm", "gru", "simple_rnn"].includes(step.type)) bound = 1 / Math.sqrt(step.cfg.hidden);
  else if (step.type === "conv_t" || step.type === "conv_t2d") bound = 1 / Math.sqrt(prod(step.params[0][1].slice(1)));
  else {                                                     // Conv·Linear: kaiming_uniform(a=√5) → U(±1/√fan_in), bias도 같음
    const wshape = leaf === "bias" ? null : shape;
    let fanIn;
    if (wshape) fanIn = prod(wshape.slice(1));
    else {
      const wname = name.slice(0, -"bias".length) + "weight";
      const w = step.params.find((p) => p[0] === wname);
      fanIn = prod(w[1].slice(1));
    }
    bound = 1 / Math.sqrt(fanIn);
  }
  const v = new Float32Array(n);
  for (let i = 0; i < n; i++) v[i] = (rand() * 2 - 1) * bound;
  return tf.tensor(v, shape);
}

// ------------------------------------------------------------ 사전학습 가중치 (src/blocklearning/pretrained/<종류>.bin·.json, Python과 같은 파일)
const PRETRAINED = {};                                     // 종류 → {블록 안 이름: Float32Array}
function setPretrained(kind, index, buf) {                // index: [[이름, 모양], …] · buf: float32(little-endian) 바이트
  const flat = new Float32Array(buf), out = {};
  let i = 0;
  for (const [name, shape] of index) { const n = prod(shape); out[name] = flat.subarray(i, i + n); i += n; }
  if (i !== flat.length) throw new Error("사전학습 가중치 파일이 목록과 다름: " + kind);
  PRETRAINED[kind] = out;
}
const pretrainedKinds = (plan) => [...new Set(plan.steps.filter((st) => st.params.some((p) => p[2] === "frozen" || p[3] === "pretrained")).map((st) => st.type))];
async function ensurePretrained(plan, base) {             // 계획에 필요한 사전학습 가중치를 (처음 한 번) 받음
  for (const kind of pretrainedKinds(plan)) {
    if (PRETRAINED[kind]) continue;
    const get = async (ext) => {
      const r = await fetch(`${base}${kind}.${ext}`);
      if (!r.ok) throw new Error(`사전학습 가중치를 받지 못함 (${r.status})`);
      return ext === "json" ? r.json() : r.arrayBuffer();
    };
    const [index, buf] = await Promise.all([get("json"), get("bin")]);
    setPretrained(kind, index, buf);
  }
}

// ------------------------------------------------------------ 층 계산 (PyTorch와 같은 식)
const ACT = {
  relu: (x) => tf.relu(x),
  leaky_relu: (x) => tf.leakyRelu(x, 0.01),
  gelu: (x) => x.mul(tf.erf(x.div(Math.SQRT2)).add(1)).mul(0.5),
  silu: (x) => x.mul(tf.sigmoid(x)),
  elu: (x) => tf.elu(x),
  mish: (x) => x.mul(tf.tanh(tf.softplus(x))),
  softplus: (x) => tf.softplus(x),
  sigmoid: (x) => tf.sigmoid(x),
  tanh: (x) => tf.tanh(x),
  selu: (x) => tf.selu(x),
  relu6: (x) => tf.relu6(x),
  hardswish: (x) => x.mul(tf.relu6(x.add(3))).div(6),
  hardsigmoid: (x) => tf.relu6(x.add(3)).div(6),
  softmax: (x) => (x.rank === 2 ? tf.softmax(x) : chFirst(tf.softmax(chLast(x)))),          // 채널 방향 (PyTorch dim=1)
};

function conv1d(x, w, b, cfg) {                       // x (N, C, L), w (out, in/g, k)
  const k = cfg.kernel, d = cfg.dilation || 1, s = cfg.stride || 1, g = cfg.groups || 1;
  const pad = cfg.padding === "valid" ? 0 : cfg.padding === "causal" ? 0 : Math.floor((d * (k - 1)) / 2);
  let h = tf.transpose(x, [0, 2, 1]);                     // (N, L, C)
  if (pad) h = tf.pad(h, [[0, 0], [pad, pad], [0, 0]]);
  if (cfg.padding === "causal" && d * (k - 1)) h = tf.pad(h, [[0, 0], [d * (k - 1), 0], [0, 0]]);   // 과거만 봄
  let kern = tf.transpose(w, [2, 1, 0]);                  // (k, in/g, out)
  if (d > 1) {                                            // TF.js는 dilation의 기울기를 못 함 → 커널 사이에 0을 끼운 같은 커널
    const z = tf.zeros([d - 1, kern.shape[1], kern.shape[2]]), parts = [];
    tf.unstack(kern, 0).forEach((kj, j) => { if (j) parts.push(z); parts.push(kj.expandDims(0)); });
    kern = tf.concat(parts, 0);                           // (d·(k−1)+1, in/g, out)
  }
  const one = (hh, kk) => tf.conv1d(hh, kk, s, "valid", "NWC");
  let y;
  if (g === 1) y = one(h, kern);
  else {                                                  // groups: 채널을 나눠 따로 계산하고 이어 붙임
    const hs = tf.split(h, g, 2), ks = tf.split(kern, g, 2);
    y = tf.concat(hs.map((hh, i) => one(hh, ks[i])), 2);
  }
  y = y.add(b);
  return tf.transpose(y, [0, 2, 1]);
}

function conv2d(x, w, b, cfg) {                       // x (N, C, H, W), w (out, in/g, k, k)
  const k = cfg.kernel, s = cfg.stride || 1, d = cfg.dilation || 1, g = cfg.groups || 1;
  const pad = cfg.padding === "valid" ? 0 : Math.floor((d * (k - 1)) / 2);
  let h = tf.transpose(x, [0, 2, 3, 1]);
  if (pad) h = tf.pad(h, [[0, 0], [pad, pad], [pad, pad], [0, 0]]);
  let kern = tf.transpose(w, [2, 3, 1, 0]);               // (k, k, in/g, out)
  if (d > 1) {                                            // dilation: 커널 칸 사이에 0을 끼움 (기울기가 되는 연산만)
    const [kh, kw, ci, co] = kern.shape;
    kern = kern.reshape([kh, 1, kw, 1, ci, co]).pad([[0, 0], [0, d - 1], [0, 0], [0, d - 1], [0, 0], [0, 0]])
      .reshape([kh * d, kw * d, ci, co]).slice([0, 0, 0, 0], [d * (kh - 1) + 1, d * (kw - 1) + 1, ci, co]);
  }
  const one = (hh, kk) => tf.conv2d(hh, kk, s, "valid");
  let y;
  if (g === 1) y = one(h, kern);
  else { const hs = tf.split(h, g, 3), ks = tf.split(kern, g, 3); y = tf.concat(hs.map((hh, i) => one(hh, ks[i])), 3); }
  return tf.transpose(y.add(b), [0, 3, 1, 2]);
}

function avgPool1d(x, k) {                            // (N, C, L) → (N, C, ⌊L/k⌋)
  const [N, C, L] = x.shape, Lk = Math.floor(L / k);
  return x.slice([0, 0, 0], [N, C, Lk * k]).reshape([N, C, Lk, k]).mean(3);
}

function avgPool2d(x) {                               // 2×2
  const [N, C, H, W] = x.shape, H2 = Math.floor(H / 2), W2 = Math.floor(W / 2);
  return x.slice([0, 0, 0, 0], [N, C, H2 * 2, W2 * 2]).reshape([N, C, H2, 2, W2, 2]).mean([3, 5]);
}

function batchNorm(x, P, key, training, pending) {
  const C = x.shape[1], axes = x.rank === 2 ? [0] : x.rank === 3 ? [0, 2] : [0, 2, 3];
  const bshape = x.rank === 2 ? [1, C] : x.rank === 3 ? [1, C, 1] : [1, C, 1, 1];
  let mean, varr;
  if (training) {
    const m = tf.moments(x, axes);
    mean = m.mean; varr = m.variance;                     // 정규화는 편향 분산 (PyTorch와 같음)
    const n = x.size / C;
    const unbiased = varr.mul(n / Math.max(1, n - 1));
    pending.push([P[key + ".running_mean"], tf.keep(P[key + ".running_mean"].mul(0.9).add(mean.mul(0.1)))]);
    pending.push([P[key + ".running_var"], tf.keep(P[key + ".running_var"].mul(0.9).add(unbiased.mul(0.1)))]);
    pending.push([P[key + ".num_batches_tracked"], null]);
  } else {
    mean = P[key + ".running_mean"]; varr = P[key + ".running_var"];
  }
  return x.sub(mean.reshape(bshape)).div(varr.reshape(bshape).add(1e-5).sqrt())
    .mul(P[key + ".weight"].reshape(bshape)).add(P[key + ".bias"].reshape(bshape));
}

function linear(x, W, b) { return tf.matMul(x, W, false, true).add(b); }

function rnn(x, P, key, cfg, type) {                  // x (N, C, L) → 마지막 숨은 값 (N, H·방향) 또는 줄 (N, H·방향, L)
  const H = cfg.hidden, layers = cfg.layers || 1, bi = !!cfg.bidirectional;
  let seq = tf.transpose(x, [0, 2, 1]);                    // (N, L, C)
  for (let l = 0; l < layers; l++) {
    const f = rnnDir(seq, P, `${key}.rnn`, `l${l}`, H, type);
    seq = bi ? tf.concat([f, tf.reverse(rnnDir(tf.reverse(seq, 1), P, `${key}.rnn`, `l${l}_reverse`, H, type), 1)], 2) : f;
  }
  const L = seq.shape[1];
  if (cfg.return_sequences) return tf.transpose(seq, [0, 2, 1]);
  if (bi) return tf.concat([seq.slice([0, L - 1, 0], [-1, 1, H]).squeeze([1]), seq.slice([0, 0, H], [-1, 1, H]).squeeze([1])], 1);
  return seq.slice([0, L - 1, 0], [-1, 1, -1]).squeeze([1]);
}
function rnnDir(seq, P, pre, sfx, H, type) {         // 한 방향 한 층: (N, L, I) → (N, L, H)
  {
    const Wih = P[`${pre}.weight_ih_${sfx}`], Whh = P[`${pre}.weight_hh_${sfx}`];
    const bih = P[`${pre}.bias_ih_${sfx}`], bhh = P[`${pre}.bias_hh_${sfx}`];
    const [N, L, I] = seq.shape;
    const xw = tf.matMul(seq.reshape([N * L, I]), Wih, false, true).add(bih).reshape([N, L, -1]);   // 모든 시점의 입력 쪽을 한 번에
    const steps = tf.unstack(xw, 1);
    let h = tf.zeros([N, H]), c = tf.zeros([N, H]);
    const outs = [];
    for (let t = 0; t < L; t++) {
      const hw = tf.matMul(h, Whh, false, true).add(bhh);
      if (type === "lstm") {
        const [i, f, g, o] = tf.split(steps[t].add(hw), 4, 1);       // 순서 i, f, g, o
        c = tf.sigmoid(f).mul(c).add(tf.sigmoid(i).mul(tf.tanh(g)));
        h = tf.sigmoid(o).mul(tf.tanh(c));
      } else if (type === "gru") {
        const [xr, xz, xn] = tf.split(steps[t], 3, 1), [hr, hz, hn] = tf.split(hw, 3, 1);   // 순서 r, z, n
        const r = tf.sigmoid(xr.add(hr)), z = tf.sigmoid(xz.add(hz));
        const n = tf.tanh(xn.add(r.mul(hn)));
        h = tf.scalar(1).sub(z).mul(n).add(z.mul(h));
      } else {
        h = tf.tanh(steps[t].add(hw));
      }
      outs.push(h);
    }
    return tf.stack(outs, 1);
  }
}

function se(x, P, key, cfg) {
  const s = spatialOf(x).mean(-1);
  const a = ACT[cfg.act || "relu"](linear(s, P[key + ".fc1.weight"], P[key + ".fc1.bias"]));
  const w = tf.sigmoid(linear(a, P[key + ".fc2.weight"], P[key + ".fc2.bias"]));
  return x.mul(chanW(w, x));
}

function layer(st, ins, P, training, pending) {
  const c = st.cfg, k = st.key, x = ins[0];
  switch (st.type) {
    case "conv": return conv1d(x, P[k + ".weight"], P[k + ".bias"], c);
    case "conv2d": return conv2d(x, P[k + ".weight"], P[k + ".bias"], c);
    case "pool": return avgPool1d(x, c.size);
    case "pool2d": return avgPool2d(x);
    case "global_avg": return x.mean(-1);
    case "global_avg2d": return x.mean([2, 3]);
    case "last_step": { const L = x.shape[2]; return x.slice([0, 0, L - 1], [-1, -1, 1]).squeeze([2]); }
    case "bn": return batchNorm(x, P, k, training, pending);
    case "act": return ACT[c.kind](x);
    case "dropout": return training && (c.rate || 0.5) > 0 ? tf.dropout(x, c.rate ?? 0.5) : x;
    case "flatten": return x.reshape([x.shape[0], -1]);
    case "output":
      if (c.head === "distance") return normalDistance(x, P, k);
      if (c.head === "seq") {                                 // 구간 분할: 시점마다 1×1 필터 → (상태, L)을 펼침 (PyTorch와 같은 순서)
        const y = conv1d(x, P[k + ".0.weight"], P[k + ".0.bias"], { kernel: 1 });
        return y.reshape([y.shape[0], -1]);
      }
      if (c.head === "grid") {                                // 탐지: 격자 칸마다 1×1 필터 → (값, G, G)를 펼침 (PyTorch와 같은 순서)
        const y = conv2d(x, P[k + ".0.weight"], P[k + ".0.bias"], { kernel: 1 });
        return y.reshape([y.shape[0], -1]);
      }
      // falls through
    case "dense": {
      const flat = st.in_shape.length >= 2, kk = k + (flat ? ".1" : "");
      return linear(flat ? x.reshape([x.shape[0], -1]) : x, P[kk + ".weight"], P[kk + ".bias"]);
    }
    case "lstm": case "gru": case "simple_rnn": return rnn(x, P, k, c, st.type);
    case "se": return se(x, P, k, c);
    case "add": return ins.slice(1).reduce((a, b) => a.add(b), ins[0]);
    case "concat": return tf.concat(ins, 1);
    case "multiply": return ins.slice(1).reduce((a, b) => a.mul(b), ins[0]);
    case "average": return ins.slice(1).reduce((a, b) => a.add(b), ins[0]).div(ins.length);
    case "maximum": return ins.slice(1).reduce((a, b) => tf.maximum(a, b), ins[0]);
    default: {
      const f = EXTRA[st.type];
      if (!f) throw new Error("모르는 층: " + st.type);
      return f(x, st, P, k, training, ins);
    }
  }
}

// 이상 탐지 출력 '정상과의 거리' (nn_extra.NormalDistance와 같은 식): 주성분 방향 거리²/분산 + 나머지 거리²/나머지 분산, ÷ 특징 수
function normalDistance(f, P, k) {
  const d = f.sub(P[k + ".mean"]), p2 = tf.matMul(d, P[k + ".basis"], false, true).square();
  const s = p2.mul(P[k + ".inv_var"]).sum(1).add(d.square().sum(1).sub(p2.sum(1)).mul(P[k + ".inv_rest"]));
  return s.div(d.shape[1]).expandDims(1);
}

// ------------------------------------------------------------ 추가 블록 (nn_extra.py와 같은 식). x는 채널이 먼저: (N, C, L) · (N, C, H, W)
const spatialOf = (x) => (x.rank === 2 ? x.expandDims(-1) : x.reshape([x.shape[0], x.shape[1], -1]));   // (N, C, 위치 수)
const chanW = (w, x) => w.reshape([w.shape[0], w.shape[1]].concat(new Array(x.rank - 2).fill(1)));      // (N, C) → x에 곱할 모양
function chLast(x) { return x.rank === 2 ? x : tf.transpose(x, x.rank === 3 ? [0, 2, 1] : [0, 2, 3, 1]); }
function chFirst(y) { return y.rank === 2 ? y : tf.transpose(y, y.rank === 3 ? [0, 2, 1] : [0, 3, 1, 2]); }
function linearCh(x, W, b) {                          // 위치마다 채널에 Linear (PyTorch: x.movedim(1, -1) → Linear)
  if (x.rank === 2) return linear(x, W, b);
  const h = chLast(x), sh = h.shape;
  const y = linear(h.reshape([-1, sh[sh.length - 1]]), W, b);
  return chFirst(y.reshape(sh.slice(0, -1).concat([W.shape[0]])));
}
const toSeq = (x) => tf.transpose(spatialOf(x), [0, 2, 1]);                      // (N, T, C)
const fromSeq = (y, shape) => tf.transpose(y, [0, 2, 1]).reshape([shape[0], y.shape[2]].concat(shape.slice(2)));
function splitHeads(z, h) { const [n, t, c] = z.shape; return z.reshape([n, t, h, c / h]).transpose([0, 2, 1, 3]); }
const joinHeads = (y) => { const [n, h, t, d] = y.shape; return y.transpose([0, 2, 1, 3]).reshape([n, t, h * d]); };
function rope(x) {                                     // (N, heads, T, d): 짝 (2i, 2i+1)을 위치 × 10000^(−2i/d)만큼 돌림
  const [n, h, T, d] = x.shape, ang = new Float32Array(T * (d / 2));
  for (let p = 0; p < T; p++) for (let i = 0; i < d / 2; i++) ang[p * (d / 2) + i] = p * Math.pow(10000, -(2 * i) / d);
  const a = tf.tensor(ang, [T, d / 2]), cos = tf.cos(a), sin = tf.sin(a);
  const [x1, x2] = tf.unstack(x.reshape([n, h, T, d / 2, 2]), 4);
  return tf.stack([x1.mul(cos).sub(x2.mul(sin)), x1.mul(sin).add(x2.mul(cos))], 4).reshape([n, h, T, d]);
}
// 샘플 따라가기의 어텐션 지도: trace(x, attn)가 도는 동안만 블록마다 softmax 가중치(head 평균)를 받아 둠
let ATT = null, ATT_NODE = null;
let VAE_KL = null;                                       // 학습 중 forward: VAE 잠재 공간 블록마다 [β, KL] (손실에 더함)
let COND = null;                                         // 생성: 클래스 조건·확산 시점 블록이 쓸 값 {y: (N,) int32, t: (N,) 시점} (Net.cond)
const TIME_FREQS = 16;                                   // 확산 시점: 사인·코사인 16쌍 (nn_extra.TimeEmbed)
const perChannel = (e, x) => e.reshape([e.shape[0], e.shape[1]].concat(new Array(x.rank - 2).fill(1)));
const keepAttn = (w) => { if (ATT && ATT_NODE) ATT[ATT_NODE] = w.slice([0], [1]).squeeze([0]); };   // 배치 첫 샘플
function attend(q, k, v, causal) {                    // (N, h, T, d) → softmax(QKᵀ/√d)V
  let att = tf.matMul(q, k, false, true).mul(1 / Math.sqrt(q.shape[3]));
  if (causal) {
    const T = att.shape[2], m = tf.linalg.bandPart(tf.ones([T, T]), -1, 0);     // 아래 삼각(자기 포함) = 1
    att = att.mul(m).add(m.sub(1).mul(1e9));                                       // 미래 = −1e9 (PyTorch masked_fill과 같은 값)
  }
  const w = tf.softmax(att);
  if (ATT) keepAttn(w.mean(1));
  return tf.matMul(w, v);
}
function qkv(x, P, k, heads) {
  const s = toSeq(x), z = linear(s.reshape([-1, s.shape[2]]), P[k + ".qkv.weight"], P[k + ".qkv.bias"]).reshape([s.shape[0], s.shape[1], -1]);
  return tf.split(z, 3, 2).map((t) => splitHeads(t, heads));
}
const proj = (y, x, P, k) => {                         // (N, T, C) → Linear → 원래 모양
  const o = linear(y.reshape([-1, y.shape[2]]), P[k + ".proj.weight"], P[k + ".proj.bias"]).reshape(y.shape);
  return fromSeq(o, x.shape);
};
function poolMat(L, out) { return Array.from({ length: out }, (_, i) => [Math.floor((i * L) / out), Math.ceil(((i + 1) * L) / out)]); }
function adaptive(x, size, mode) {                    // PyTorch Adaptive*Pool과 같은 구간 [⌊iL/n⌋, ⌈(i+1)L/n⌉)
  const red = (t, ax) => (mode === "max" ? t.max(ax, true) : t.mean(ax, true));
  const along = (t, ax) => tf.concat(poolMat(t.shape[ax], size).map(([a, b]) => {
    const begin = new Array(t.rank).fill(0), sz = t.shape.slice();
    begin[ax] = a; sz[ax] = b - a;
    return red(t.slice(begin, sz), ax);
  }), ax);
  let y = along(x, 2);
  if (x.rank === 4) y = along(y, 3);
  return y;
}
function interpMat(L, out) {                          // 선형 보간 (align_corners=False): (L, out) 행렬
  const M = new Float32Array(L * out);
  for (let i = 0; i < out; i++) {
    const src = Math.max(0, ((i + 0.5) * L) / out - 0.5), i0 = Math.min(Math.floor(src), L - 1), i1 = Math.min(i0 + 1, L - 1), w1 = src - i0;
    M[i0 * out + i] += 1 - w1; M[i1 * out + i] += w1;
  }
  return tf.tensor(M, [L, out]);
}
function alongLast(x, M) { const sh = x.shape; return tf.matMul(x.reshape([-1, sh[sh.length - 1]]), M).reshape(sh.slice(0, -1).concat([M.shape[1]])); }
function convT(x, W, b, cfg, two) {                   // ConvTranspose: 입력 칸 사이에 0 (stride−1개) → 양쪽 채움 → 뒤집은 커널로 보통 Conv
  const k = cfg.kernel, s = cfg.stride || 2;
  const [p, op] = s === 2 ? ({ 1: [0, 1], 2: [0, 0], 3: [1, 1], 4: [1, 0], 5: [2, 1] })[k] : [(k - 1) / 2, 0];
  const dil = (t, ax) => {                             // ax 축(마지막 또는 높이)에 0 끼우기: 0·1 행렬을 곱함 (값은 그대로)
    if (s === 1) return t;                             // (5차원 pad를 쓰면 브라우저 GPU(WebGL)가 계산 프로그램을 만들지 못함)
    const last = ax === t.rank - 1, u = last ? t : t.transpose([0, 1, 3, 2]);
    const sh = u.shape, n = sh[sh.length - 1], nd = (n - 1) * s + 1;
    const E = new Float32Array(n * nd);
    for (let i = 0; i < n; i++) E[i * nd + i * s] = 1;
    const r = tf.matMul(u.reshape([-1, n]), tf.tensor2d(E, [n, nd])).reshape(sh.slice(0, -1).concat([nd]));
    return last ? r : r.transpose([0, 1, 3, 2]);
  };
  let h = dil(x, 2);
  if (two) h = dil(h, 3);
  const lo = k - 1 - p, hi = k - 1 - p + op, padv = [[0, 0], [0, 0], [lo, hi]].concat(two ? [[lo, hi]] : []);
  h = h.pad(padv);
  const kern = tf.reverse(W, two ? [2, 3] : [2]).transpose(two ? [1, 0, 2, 3] : [1, 0, 2]);   // (out, in, k…)
  return two ? conv2d(h, kern, b, { kernel: k, padding: "valid" }) : conv1d(h, kern, b, { kernel: k, padding: "valid" });
}
function sinTable(c, n) {
  const v = new Float32Array(c * n);
  for (let ch = 0; ch < c; ch++) for (let p = 0; p < n; p++) {
    const a = p / Math.pow(10000, (ch - (ch % 2)) / c);
    v[ch * n + p] = ch % 2 === 0 ? Math.sin(a) : Math.cos(a);
  }
  return tf.tensor(v, [c, n]);
}
function specMats(nFft, nMels, nMfcc) {               // Spectrogram 고정 표 (nn_extra.Spectrogram과 같은 식)
  const nf = Math.floor(nFft / 2) + 1, cosk = new Float32Array(nf * nFft), sink = new Float32Array(nf * nFft);
  for (let f = 0; f < nf; f++) for (let n = 0; n < nFft; n++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / nFft), a = (2 * Math.PI * f * n) / nFft;
    cosk[f * nFft + n] = w * Math.cos(a); sink[f * nFft + n] = w * Math.sin(a);
  }
  const sr = 16000, mel = (v) => 2595 * Math.log10(1 + v / 700), hz = (m) => 700 * (Math.pow(10, m / 2595) - 1);
  const pts = Array.from({ length: nMels + 2 }, (_, i) => hz((mel(sr / 2) * i) / (nMels + 1)));
  const fb = new Float32Array(nMels * nf);
  for (let m = 0; m < nMels; m++) for (let j = 0; j < nf; j++) {
    const fr = (sr / 2) * j / (nf - 1);
    const up = pts[m + 1] > pts[m] ? (fr - pts[m]) / (pts[m + 1] - pts[m]) : 0, down = pts[m + 2] > pts[m + 1] ? (pts[m + 2] - fr) / (pts[m + 2] - pts[m + 1]) : 0;
    fb[m * nf + j] = Math.max(0, Math.min(up, down));
  }
  const dct = new Float32Array(nMfcc * nMels);
  for (let q = 0; q < nMfcc; q++) for (let m = 0; m < nMels; m++) dct[q * nMels + m] = Math.sqrt((q === 0 ? 1 : 2) / nMels) * Math.cos((Math.PI / nMels) * (m + 0.5) * q);
  return { cos: tf.tensor(cosk, [nf, 1, nFft]), sin: tf.tensor(sink, [nf, 1, nFft]), mel: tf.tensor(fb, [nMels, nf]), dct: tf.tensor(dct, [nMfcc, nMels]), nf };
}
const uni = (n) => tf.randomUniform([n]);
function perSample(x, fn) { return tf.stack(tf.unstack(x, 0).map((xi, i) => fn(xi, i))); }
function imgTransform(x, mats) {                      // 그림 (N, C, H, W)에 샘플마다 변환 (출력 칸 → 입력 칸, 픽셀 단위 8값)
  return tf.transpose(tf.image.transform(tf.transpose(x, [0, 2, 3, 1]), tf.tensor2d(mats), "bilinear", "constant"), [0, 3, 1, 2]);
}
const EXTRA = {
  vae_latent: (x, st, P, k, training) => {               // nn_extra.VAELatent: 학습 때 z = μ + σ·ε 와 KL, 평가 때 z = μ
    const mu = linear(x, P[k + ".mu.weight"], P[k + ".mu.bias"]);
    if (!training) return mu;
    const lv = linear(x, P[k + ".logvar.weight"], P[k + ".logvar.bias"]).clipByValue(-10, 10);
    if (VAE_KL) VAE_KL.push([st.cfg.beta ?? 1, tf.scalar(-0.5).mul(tf.add(1, lv).sub(mu.square()).sub(lv.exp()).sum(1).mean())]);
    return mu.add(lv.mul(0.5).exp().mul(tf.randomNormal(mu.shape)));
  },
  class_cond: (x, st, P, k) => {                         // nn_extra.ClassCond: 샘플마다 그 클래스의 값(채널마다)을 더함
    if (!COND || !COND.y) return x;
    const K = st.cfg.classes ?? 10, y = tf.minimum(tf.maximum(COND.y, tf.scalar(0, "int32")), tf.scalar(K - 1, "int32"));
    return x.add(perChannel(tf.gather(P[k + ".emb.weight"], y), x));
  },
  time_embed: (x, st, P, k) => {                         // nn_extra.TimeEmbed: 시점 t → 사인·코사인 → Linear → 채널마다 더함
    if (!COND || !COND.t) return x;
    const f = tf.tensor1d(Array.from({ length: TIME_FREQS }, (_, i) => Math.exp((-Math.log(10000) * i) / TIME_FREQS)));
    const a = COND.t.reshape([-1, 1]).mul(f.reshape([1, -1]));
    return x.add(perChannel(linear(tf.concat([tf.sin(a), tf.cos(a)], 1), P[k + ".proj.weight"], P[k + ".proj.bias"]), x));
  },
  glu: (x, st, P, k) => {
    const h = linearCh(x, P[k + ".proj.weight"], P[k + ".proj.bias"]);
    const [a, g] = tf.split(h, 2, 1);
    return a.mul(st.cfg.gate === "silu" ? g.mul(tf.sigmoid(g)) : tf.sigmoid(g));
  },
  dw_conv: (x, st, P, k) => conv1d(x, P[k + ".weight"], P[k + ".bias"], { kernel: st.cfg.kernel || 3, groups: x.shape[1] }),
  dw_conv2d: (x, st, P, k) => conv2d(x, P[k + ".weight"], P[k + ".bias"], { kernel: st.cfg.kernel || 3, groups: x.shape[1] }),
  sep_conv: (x, st, P, k) => conv1d(conv1d(x, P[k + ".depthwise.weight"], P[k + ".depthwise.bias"], { kernel: st.cfg.kernel || 3, groups: x.shape[1] }),
    P[k + ".pointwise.weight"], P[k + ".pointwise.bias"], { kernel: 1 }),
  sep_conv2d: (x, st, P, k) => conv2d(conv2d(x, P[k + ".depthwise.weight"], P[k + ".depthwise.bias"], { kernel: st.cfg.kernel || 3, groups: x.shape[1] }),
    P[k + ".pointwise.weight"], P[k + ".pointwise.bias"], { kernel: 1 }),
  max_pool: (x, st) => { const s = st.cfg.size || 2, [N, C, L] = x.shape, Lk = Math.floor(L / s); return x.slice([0, 0, 0], [N, C, Lk * s]).reshape([N, C, Lk, s]).max(3); },
  max_pool2d: (x) => { const [N, C, H, W] = x.shape, H2 = Math.floor(H / 2), W2 = Math.floor(W / 2); return x.slice([0, 0, 0, 0], [N, C, H2 * 2, W2 * 2]).reshape([N, C, H2, 2, W2, 2]).max([3, 5]); },
  global_max: (x) => spatialOf(x).max(-1),
  global_max2d: (x) => spatialOf(x).max(-1),
  adaptive_pool: (x, st) => adaptive(x, st.cfg.size || 4, st.cfg.mode || "avg"),
  first_step: (x) => x.slice([0, 0, 0], [-1, -1, 1]).squeeze([2]),
  attn_pool: (x, st, P, k) => {
    const s = spatialOf(x), sc = linearCh(s, P[k + ".score.weight"], P[k + ".score.bias"]).squeeze([1]);   // (N, T)
    const w = tf.softmax(sc);
    if (ATT) keepAttn(w.expandDims(1));
    return s.mul(w.expandDims(1)).sum(-1);
  },
  upsample: (x, st) => {
    const sp = x.shape.slice(2);
    if ((st.cfg.mode || "nearest") === "nearest") {
      const dbl = (t, ax) => { const sh = t.shape.slice(); sh[ax] *= 2; return tf.stack([t, t], ax + 1).reshape(sh); };   // 칸마다 두 번
      return x.rank === 3 ? dbl(x, 2) : dbl(dbl(x, 3), 2);
    }
    if (x.rank === 3) return alongLast(x, interpMat(sp[0], sp[0] * 2));
    const w = alongLast(x, interpMat(sp[1], sp[1] * 2));                       // 가로 → 세로 (bilinear는 축마다 나눠 됨)
    return tf.transpose(alongLast(tf.transpose(w, [0, 1, 3, 2]), interpMat(sp[0], sp[0] * 2)), [0, 1, 3, 2]);
  },
  pixel_shuffle: (x) => {
    if (x.rank === 3) { const [N, C, L] = x.shape; return x.reshape([N, C / 2, 2, L]).transpose([0, 1, 3, 2]).reshape([N, C / 2, L * 2]); }
    const [N, C, H, W] = x.shape;
    return x.reshape([N, C / 4, 2, 2, H, W]).transpose([0, 1, 4, 2, 5, 3]).reshape([N, C / 4, H * 2, W * 2]);
  },
  conv_t: (x, st, P, k) => convT(x, P[k + ".weight"], P[k + ".bias"], st.cfg, false),
  conv_t2d: (x, st, P, k) => convT(x, P[k + ".weight"], P[k + ".bias"], st.cfg, true),
  eca: (x, st, P, k) => {
    const s = spatialOf(x).mean(-1).expandDims(1);                                  // (N, 1, C)
    const kk = st.cfg.kernel || 3, y = conv1d(s, P[k + ".conv.weight"], tf.zeros([1]), { kernel: kk });
    return x.mul(chanW(tf.sigmoid(y.squeeze([1])), x));
  },
  spatial_attn: (x, st, P, k) => spatialPart(x, st, P, k),
  cbam: (x, st, P, k) => {
    const f = spatialOf(x), mlp = (v) => linear(tf.relu(linear(v, P[k + ".fc1.weight"], P[k + ".fc1.bias"])), P[k + ".fc2.weight"], P[k + ".fc2.bias"]);
    const ca = tf.sigmoid(mlp(f.mean(-1)).add(mlp(f.max(-1))));
    return spatialPart(x.mul(chanW(ca, x)), st, P, k);
  },
  mha: (x, st, P, k) => {
    let [q, kk, v] = qkv(x, P, k, st.cfg.heads || 2);
    if (st.cfg.pos === "rope") { q = rope(q); kk = rope(kk); }
    return proj(joinHeads(attend(q, kk, v, !!st.cfg.causal)), x, P, k);
  },
  linear_attn: (x, st, P, k) => {
    let [q, kk, v] = qkv(x, P, k, st.cfg.heads || 2);
    q = tf.elu(q).add(1); kk = tf.elu(kk).add(1);
    const kv = tf.matMul(kk, v, true, false), z = tf.scalar(1).div(tf.matMul(q, kk.sum(2, true), false, true).add(1e-6));
    return proj(joinHeads(tf.matMul(q, kv).mul(z)), x, P, k);
  },
  nonlocal: (x, st, P, k) => {
    const s = toSeq(x), L = (n) => linearCh(tf.transpose(s, [0, 2, 1]), P[k + `.${n}.weight`], P[k + `.${n}.bias`]);   // (N, h, T)
    const th = L("theta"), ph = L("phi"), g = L("g");
    const att = tf.softmax(tf.matMul(th, ph, true, false));                     // (N, T, T)
    if (ATT) keepAttn(att);
    const y = tf.matMul(att, g, false, true);                                    // (N, T, h)
    const o = linear(y.reshape([-1, y.shape[2]]), P[k + ".out.weight"], P[k + ".out.bias"]).reshape([y.shape[0], y.shape[1], -1]);
    return x.add(fromSeq(o, x.shape));
  },
  cross_attn: (x, st, P, k, training, ins) => {
    const h = st.cfg.heads || 2, s = toSeq(x), r = toSeq(ins[1]);
    const lin = (t, n) => linear(t.reshape([-1, t.shape[2]]), P[k + `.${n}.weight`], P[k + `.${n}.bias`]).reshape([t.shape[0], t.shape[1], -1]);
    const [kk, v] = tf.split(lin(r, "kv"), 2, 2);
    return proj(joinHeads(attend(splitHeads(lin(s, "q"), h), splitHeads(kk, h), splitHeads(v, h), false)), x, P, k);
  },
  pos_enc: (x, st, P, k) => {
    const c = x.shape[1], n = prod(x.shape.slice(2));
    const pe = st.cfg.mode === "learned" ? P[k + ".pe"] : sinTable(c, n);
    return x.add(pe.reshape(x.shape.slice(1)));
  },
  patch_embed: (x, st, P, k) => {
    const p = st.cfg.patch || 4, y = conv2d(x, P[k + ".proj.weight"], P[k + ".proj.bias"], { kernel: p, stride: p, padding: "valid" });
    return y.reshape([y.shape[0], y.shape[1], -1]);
  },
  cls_token: (x, st, P, k) => tf.concat([P[k + ".cls"].reshape([1, -1, 1]).tile([x.shape[0], 1, 1]), x], 2),
  layernorm: (x, st, P, k) => {
    const h = chLast(x), m = tf.moments(h, -1, true);
    return chFirst(h.sub(m.mean).div(m.variance.add(1e-5).sqrt()).mul(P[k + ".weight"]).add(P[k + ".bias"]));
  },
  rmsnorm: (x, st, P, k) => x.mul(tf.rsqrt(x.square().mean(1, true).add(1e-5))).mul(P[k + ".weight"].reshape([-1].concat(new Array(x.rank - 2).fill(1)))),
  groupnorm: (x, st, P, k) => groupNorm(x, st.cfg.groups || 4, P, k),
  instancenorm: (x, st, P, k) => groupNorm(x, x.shape[1], P, k),
  prelu: (x, st, P, k) => tf.relu(x).add(P[k + ".weight"].mul(tf.minimum(x, 0))),
  spatial_dropout: (x, st, P, k, training) => {
    const r = st.cfg.rate ?? 0.1;
    if (!training || !r) return x;
    const keep = tf.randomUniform([x.shape[0], x.shape[1]]).greaterEqual(r).toFloat().div(1 - r);
    return x.mul(chanW(keep, x));
  },
  drop_path: (x, st, P, k, training) => {
    const r = st.cfg.rate ?? 0.1;
    if (!training || !r) return x;
    return x.mul(uni(x.shape[0]).greaterEqual(r).toFloat().div(1 - r).reshape([x.shape[0]].concat(new Array(x.rank - 1).fill(1))));
  },
  gaussian_noise: (x, st, P, k, training) => (training ? x.add(tf.randomNormal(x.shape).mul(st.cfg.std ?? 0.1)) : x),
  slice: (x, st) => { const b = new Array(x.rank).fill(0), s = new Array(x.rank).fill(-1); b[1] = st.cfg.start || 0; s[1] = st.cfg.count; return x.slice(b, s); },
  reshape: (x, st) => x.reshape(st.cfg.height ? [x.shape[0], st.cfg.channels, st.cfg.height, -1] : [x.shape[0], st.cfg.channels, -1]),
  permute: (x) => tf.transpose(x, x.rank === 3 ? [0, 2, 1] : [0, 1, 3, 2]),
  to_seq: (x) => x.reshape([x.shape[0], x.shape[1], -1]),
  crop: (x, st) => { const a = st.cfg.amount || 1, b = [0, 0].concat(x.shape.slice(2).map(() => a)), s = [-1, -1].concat(x.shape.slice(2).map((v) => v - 2 * a)); return x.slice(b, s); },
  pad: (x, st) => { const a = st.cfg.amount || 1; return x.pad([[0, 0], [0, 0]].concat(x.shape.slice(2).map(() => [a, a]))); },
  embedding: (x, st, P, k) => {
    const bins = st.cfg.bins || 32, idx = tf.clipByValue(tf.floor(x.squeeze([1]).add(3).div(6).mul(bins)), 0, bins - 1).toInt();
    const e = tf.gather(P[k + ".weight"], idx.reshape([-1])).reshape(idx.shape.concat([-1]));   // (N, …, dim)
    return chFirst(e);
  },
  spectrogram: (x, st) => {
    const c = st.cfg, nFft = c.n_fft || 32, hop = c.hop || 8, M = specMats(nFft, c.n_mels || 16, c.n_mfcc || 13), z = tf.zeros([M.nf]);
    const re = conv1d(x, M.cos, z, { kernel: nFft, stride: hop, padding: "valid" }), im = conv1d(x, M.sin, z, { kernel: nFft, stride: hop, padding: "valid" });
    const p = re.square().add(im.square());                                        // (N, 주파수, 시간)
    if ((c.mode || "log") === "log") return tf.log1p(p).expandDims(1);
    const mm = tf.log1p(tf.matMul(M.mel.expandDims(0).tile([p.shape[0], 1, 1]), p));
    return (c.mode === "mel" ? mm : tf.matMul(M.dct.expandDims(0).tile([p.shape[0], 1, 1]), mm)).expandDims(1);
  },
  rand_flip: (x, st, P, k, training) => {
    if (!training) return x;
    const dir = st.cfg.dir || "h", N = x.shape[0], pick = (t, ax) => {
      const m = uni(N).less(0.5).reshape([N].concat(new Array(t.rank - 1).fill(1))).toFloat();
      return tf.reverse(t, ax).mul(m).add(t.mul(tf.scalar(1).sub(m)));
    };
    if (x.rank === 3) return pick(x, 2);
    let y = x;
    if (dir.includes("h")) y = pick(y, 3);
    if (dir.includes("v")) y = pick(y, 2);
    return y;
  },
  rand_rotate: (x, st, P, k, training) => {
    if (!training) return x;
    const [N, , H, W] = x.shape, cx = (W - 1) / 2, cy = (H - 1) / 2, deg = st.cfg.degrees || 15;
    return imgTransform(x, Array.from({ length: N }, () => {
      const a = (Math.random() * 2 - 1) * deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
      return [c, -s, cx - c * cx + s * cy, s, c, cy - s * cx - c * cy, 0, 0];
    }));
  },
  rand_zoom: (x, st, P, k, training) => {
    if (!training) return x;
    const [N, , H, W] = x.shape, cx = (W - 1) / 2, cy = (H - 1) / 2, f = st.cfg.frac ?? 0.1;
    return imgTransform(x, Array.from({ length: N }, () => { const z = 1 / (1 + (Math.random() * 2 - 1) * f); return [z, 0, cx - z * cx, 0, z, cy - z * cy, 0, 0]; }));
  },
  rand_shift: (x, st, P, k, training) => {
    if (!training) return x;
    const f = st.cfg.frac ?? 0.1;
    if (x.rank === 4) {
      const [N, , H, W] = x.shape;
      return imgTransform(x, Array.from({ length: N }, () => [1, 0, (Math.random() * 2 - 1) * f * W, 0, 1, (Math.random() * 2 - 1) * f * H, 0, 0]));
    }
    const L = x.shape[2], m = Math.round(L * f);
    if (!m) return x;
    const padded = x.pad([[0, 0], [0, 0], [m, m]]);
    return perSample(padded, (xi) => xi.slice([0, Math.floor(Math.random() * (2 * m + 1))], [-1, L]));
  },
  mnv3s: (x, st, P, k, training) => mnv3s(x, st, P, k, training),
  rand_scale: (x, st, P, k, training) => (training ? x.mul(uni(x.shape[0]).mul(2).sub(1).mul(st.cfg.frac ?? 0.2).add(1).reshape([x.shape[0]].concat(new Array(x.rank - 1).fill(1)))) : x),
  rand_stretch: (x, st, P, k, training) => {
    if (!training) return x;
    const L = x.shape[2], f = st.cfg.frac ?? 0.1;
    return perSample(x, (xi) => {
      const n = Math.max(2, Math.round(L * (1 + (Math.random() * 2 - 1) * f))), y = alongLast(xi, interpMat(L, n));
      if (n >= L) { const a = Math.floor((n - L) / 2); return y.slice([0, a], [-1, L]); }
      const a = Math.floor((L - n) / 2);
      return y.pad([[0, 0], [a, L - n - a]]);
    });
  },
};
// Google MobileNetV3-Small 특징 추출기 (nn_extra.MobileNetV3Small과 같은 식, BatchNorm은 접혀 있음). 안에서는 (N, H, W, C)로 계산
const MNV3S = [[16, 3, 16, 16, 8, 0, 2], [16, 3, 72, 24, 0, 0, 2], [24, 3, 88, 24, 0, 0, 1], [24, 5, 96, 40, 24, 1, 2],
  [40, 5, 240, 40, 64, 1, 1], [40, 5, 240, 40, 64, 1, 1], [40, 5, 120, 48, 32, 1, 1], [48, 5, 144, 48, 40, 1, 1],
  [48, 5, 288, 96, 72, 1, 2], [96, 5, 576, 96, 144, 1, 1], [96, 5, 576, 96, 144, 1, 1]];
// 브라우저 GPU(WebGL)는 묶음 크기가 바뀔 때마다 계산 프로그램을 다시 준비함 (이 층은 수십 개라 오래 걸림) → 늘 MNV3S_B장씩
const MNV3S_B = 64;
function mnv3s(x, st, P, k, training = false) {
  const n = x.shape[0];
  if (n === MNV3S_B || training || tf.getBackend() === "cpu") return mnv3sCore(x, st, P, k);   // 학습(미세조정) 묶음은 크기가 늘 같음
  const parts = [];
  for (let i = 0; i < n; i += MNV3S_B) {
    let xb = x.slice(i, Math.min(MNV3S_B, n - i));
    const m = xb.shape[0];
    if (m < MNV3S_B) xb = tf.concat([xb, tf.zeros([MNV3S_B - m].concat(xb.shape.slice(1)))]);   // 빈 그림으로 채움 (결과는 버림)
    const y = mnv3sCore(xb, st, P, k);
    parts.push(m < MNV3S_B ? y.slice(0, m) : y);
  }
  return parts.length === 1 ? parts[0] : tf.concat(parts);
}
function mnv3sCore(x, st, P, k) {
  const map = st.cfg.out === "map", n = x.shape[0], w = (nm) => P[`${k}.${nm}`];   // 특징 지도: 그림을 2배로, 앞 블록 8개까지
  const flat = x.reshape([n, -1]);
  const lo = flat.min(1).reshape([n, 1, 1, 1]), hi = flat.max(1).reshape([n, 1, 1, 1]);
  let h = x.sub(lo).div(tf.maximum(hi.sub(lo), 1e-6));                      // 그림마다 0~1
  if (h.shape[1] === 1) h = h.tile([1, 3, 1, 1]);
  const [H, Wd] = h.shape.slice(2), th = map ? 2 * H : st.cfg.size || 128, tw = map ? 2 * Wd : st.cfg.size || 128;
  if (H !== th || Wd !== tw) {                                              // bilinear (align_corners=False), 가로 → 세로
    const a = alongLast(h, interpMat(Wd, tw));
    h = tf.transpose(alongLast(tf.transpose(a, [0, 1, 3, 2]), interpMat(H, th)), [0, 1, 3, 2]);
  }
  h = tf.transpose(h.mul(2).sub(1), [0, 2, 3, 1]);                        // −1~1
  const pad = (t, kk, s) => {                                               // TensorFlow 'SAME' (stride 2면 아래·오른쪽을 더)
    const [, H, Wd] = t.shape, need = (L) => Math.max((Math.ceil(L / s) - 1) * s + kk - L, 0), ph = need(H), pw = need(Wd);
    return ph || pw ? t.pad([[0, 0], [ph >> 1, ph - (ph >> 1)], [pw >> 1, pw - (pw >> 1)], [0, 0]]) : t;
  };
  const conv = (t, nm, s) => {
    const W = w(nm + ".weight"), kk = W.shape[2];
    return tf.conv2d(pad(t, kk, s), tf.transpose(W, [2, 3, 1, 0]), s, "valid").add(w(nm + ".bias"));
  };
  const dw = (t, nm, s) => {
    const W = w(nm + ".weight"), kk = W.shape[2];
    return tf.depthwiseConv2d(pad(t, kk, s), tf.transpose(W, [2, 3, 0, 1]), s, "valid").add(w(nm + ".bias"));
  };
  const pw = (t, nm) => {                                                   // 1×1
    const W = w(nm + ".weight"), sh = t.shape;
    return tf.matMul(t.reshape([-1, sh[3]]), W.reshape([W.shape[0], W.shape[1]]), false, true).add(w(nm + ".bias"))
      .reshape(sh.slice(0, 3).concat([W.shape[0]]));
  };
  const fc = (z, nm) => { const W = w(nm + ".weight"); return tf.matMul(z, W.reshape([W.shape[0], W.shape[1]]), false, true).add(w(nm + ".bias")); };
  h = ACT.hardswish(conv(h, "stem", 2));
  MNV3S.slice(0, map ? 8 : MNV3S.length).forEach(([i, kk, e, o, q, hs, s], j) => {
    const act = hs ? ACT.hardswish : tf.relu, b = `blocks.${j}.`;
    let y = e !== i ? act(pw(h, b + "expand")) : h;
    y = act(dw(y, b + "dw", s));
    if (q) y = y.mul(tf.relu6(fc(tf.relu(fc(y.mean([1, 2]), b + "se1")), b + "se2").add(3)).mul(0.16667).reshape([n, 1, 1, e]));   // 원래 모델의 상수
    y = pw(y, b + "project");
    h = s === 1 && i === o ? h.add(y) : y;
  });
  if (map) return tf.transpose(h, [0, 3, 1, 2]);                            // (N, 48, H/8, W/8)
  return ACT.hardswish(fc(ACT.hardswish(pw(h, "last")).mean([1, 2]), "head"));
}
function spatialPart(x, st, P, k) {                   // 위치마다 [채널 평균, 채널 최댓값] → k칸 Conv → sigmoid → 곱함
  const m = tf.concat([x.mean(1, true), x.max(1, true)], 1), kk = st.cfg.kernel || 7;
  const y = x.rank === 4 ? conv2d(m, P[k + ".conv.weight"], P[k + ".conv.bias"], { kernel: kk }) : conv1d(m, P[k + ".conv.weight"], P[k + ".conv.bias"], { kernel: kk });
  return x.mul(tf.sigmoid(y));
}
function groupNorm(x, g, P, k) {                      // (N, C, …) → 묶음(g)마다 평균·분산 (편향 분산, eps 1e-5) → 채널마다 배율·이동
  const sh = x.shape, N = sh[0], C = sh[1], r = x.reshape([N, g, -1]), m = tf.moments(r, 2, true);
  const y = r.sub(m.mean).div(m.variance.add(1e-5).sqrt()).reshape(sh);
  const cs = [1, C].concat(new Array(x.rank - 2).fill(1));
  return y.mul(P[k + ".weight"].reshape(cs)).add(P[k + ".bias"].reshape(cs));
}

// ------------------------------------------------------------ 모델
class Net {
  constructor(plan, seed = 0) {
    this.plan = plan;
    this.kind = plan.kind;
    this.P = {};                                          // 이름 → tf.Variable (PyTorch state_dict 이름)
    this.trainable = [];
    this.nameOf = {};                                     // TF.js 변수 이름 → PyTorch 이름
    this.frozen = new Set();                              // 사전학습 가중치 (학습 안 함, 저장한 가중치에 없어도 됨)
    this.start = null;                                    // 특징을 미리 뽑아 둔 학습: 입력 대신 이 층의 출력을 받음
    const rand = rng(seed * 7919 + 17);
    for (const st of plan.steps) {
      for (const [name, shape, kind, init] of st.params) {
        // TF.js 변수 이름은 전체에서 겹치면 안 됨 → 자동 이름, 우리 이름은 nameOf로
        const first = initParam(st, name, shape, kind, rand, init);
        const v = tf.variable(first, kind === "weight", undefined, kind === "count" ? "int32" : "float32");
        first.dispose();                                    // 변수가 값을 따로 쥠 (안 버리면 모델마다 남음)
        this.P[name] = v;
        this.nameOf[v.name] = name;
        if (kind === "weight") this.trainable.push(v);
        if (kind === "frozen") this.frozen.add(name);
      }
    }
  }

  forward(x, training = false, pending = [], record = null) {
    const vals = this.start ? { [this.start]: x } : { x: this.kind === "rnn" ? tf.transpose(x, [0, 2, 1]) : x };   // 순환 모델 입력 (N, L, 1) → 층들이 쓰는 (N, 1, L)
    VAE_KL = training ? [] : null;
    this.kl = VAE_KL;
    COND = this.cond || null;
    for (const st of this.plan.steps) {
      if (st.name in vals) continue;                      // 미리 뽑아 둔 특징
      ATT_NODE = st.node;
      const y = layer(st, st.inputs.map((n) => vals[n]), this.P, training, pending);
      vals[st.name] = y;
      if (record) record[st.node] = y;
    }
    if (record) {
      for (const [rid, nm] of Object.entries(this.plan.aliases || {})) record[rid] = vals[nm];
    }
    return vals[this.plan.out];
  }

  generate(z) {                                          // GraphNet.generate: 잠재 값 z → 잠재 공간 블록 뒤(디코더)만
    const lat = this.plan.steps.find((st) => st.type === "vae_latent");
    if (!lat) throw new Error("모델에 VAE 잠재 공간 블록이 없음");
    const vals = { [lat.name]: z };
    COND = this.cond || null;
    for (const st of this.plan.steps) {
      if (st.name === lat.name || !st.inputs.every((n) => n in vals)) continue;
      vals[st.name] = layer(st, st.inputs.map((n) => vals[n]), this.P, false, []);
    }
    if (!(this.plan.out in vals)) throw new Error("디코더(잠재 공간 뒤)가 잠재 공간 앞의 블록을 씀");
    return vals[this.plan.out];
  }

  predict(X, batch = 256) {                           // eval, 묶음으로 나눠 계산 → Float32Array (N × n_out)
    // 묶음 크기는 batch 또는 2의 거듭제곱으로만 (모자라면 0으로 채우고 결과에서 잘라냄): 처음 보는 크기의 GPU 프로그램은
    // 탭이 뒤에 있을 때 가끔 틀린 값을 냄 (같은 크기를 다시 쓰면 맞음). 평가 모드는 샘플끼리 섞지 않아 채운 줄이 영향 없음
    const N = X.shape[0], out = [];
    for (let i = 0; i < N; i += batch) {
      const m = Math.min(batch, N - i), size = m === batch ? batch : Math.min(batch, 2 ** Math.ceil(Math.log2(Math.max(m, 8))));
      const y = tf.tidy(() => {
        let xb = X.slice(i, m);
        if (size > m) xb = tf.concat([xb, tf.zeros([size - m].concat(X.shape.slice(1)), X.dtype)]);
        const o = this.forward(xb, false);
        return size > m ? o.slice(0, m) : o;
      });
      out.push(y.dataSync().slice());
      y.dispose();
    }
    const flat = new Float32Array(out.reduce((a, b) => a + b.length, 0));
    let o = 0;
    for (const a of out) { flat.set(a, o); o += a.length; }
    return flat;
  }

  forwardTo(x, name) {                                // 이름이 name인 층까지만 계산 (그 층의 출력)
    const vals = { x: this.kind === "rnn" ? tf.transpose(x, [0, 2, 1]) : x };
    for (const st of this.plan.steps) {
      if (st.name in vals) continue;
      vals[st.name] = layer(st, st.inputs.map((n) => vals[n]), this.P, false, []);
      if (st.name === name) return vals[name];
    }
    return vals[name];
  }

  trace(x1, attn = null) {                            // 샘플 하나 → 노드 id마다 값 (배치 차원 뺀 중첩 배열). attn이 있으면 어텐션 지도도
    return tf.tidy(() => {
      const rec = {};
      const got = attn ? {} : null;
      ATT = got;
      try { this.forward(x1, false, [], rec); } finally { ATT = null; ATT_NODE = null; }
      const out = {};
      for (const [k, v] of Object.entries(rec)) out[k] = v.squeeze([0]).arraySync();
      if (attn) for (const [k, v] of Object.entries(got)) attn[k] = attnView(v.arraySync());
      return out;
    });
  }

  numParams() { return this.trainable.reduce((a, v) => a + v.size, 0); }

  state() {                                           // 이름 → {shape, data(Float32Array·Int32Array)}
    const out = {};
    for (const [k, v] of Object.entries(this.P)) out[k] = { shape: v.shape, data: v.dataSync().slice() };
    return out;
  }

  load(state) {                                       // {이름: {shape, data}} (모양이 맞아야 함)
    for (const [k, v] of Object.entries(this.P)) {
      const s = state[k];
      if (!s && this.frozen.has(k)) continue;
      if (!s) throw new Error("가중치가 없음: " + k);
      if (prod(s.shape) !== v.size) throw new Error(`가중치 모양이 다름: ${k}`);
      v.assign(tf.tensor(s.data, v.shape, v.dtype));
    }
  }

  dispose() { Object.values(this.P).forEach((v) => v.dispose()); }
}

// 입력 바로 뒤의 고정(사전학습) 층 하나만 입력을 쓰면 그 층 이름 (학습 때 특징을 한 번만 뽑음, graph.GraphNet.frozen_head와 같음)
function frozenHead(plan) {
  const st = plan.steps[0];
  if (!st || st.inputs.length !== 1 || st.inputs[0] !== "x" || !st.params.length || !st.params.every((p) => p[2] === "frozen")) return null;
  return plan.steps.slice(1).some((s) => s.inputs.includes("x")) ? null : st.name;
}
async function headFeatures(net, X, batch = MNV3S_B, isCancelled = null) {   // 고정 층의 출력 (묶음마다, 화면이 멈추지 않게)
  const st = net.plan.steps[0], N = X.shape[0], parts = [];
  for (let i = 0; i < N; i += batch) {
    if (isCancelled && isCancelled()) { parts.forEach((t) => t.dispose()); throw stopped(); }   // [멈추기]: 특징을 뽑는 중에도 바로
    const y = tf.tidy(() => layer(st, [X.slice(i, Math.min(batch, N - i))], net.P, false, []));
    await y.data();
    parts.push(y);
    await yieldNow();
  }
  const out = tf.concat(parts);
  parts.forEach((t) => t.dispose());
  return out;
}

// 이상 탐지 출력 '정상과의 거리': 경사 학습 없이 학습 몫(정상)의 특징 분포를 한 번 계산해 넣음 (jobs._fit_distance와 같음).
// fit(특징 Float32Array, n, 특징 수) → {mean, basis, inv_var, inv_rest} (Python anomaly.fit_distance가 계산)
async function featuresAt(net, X, name, batch = 64) {
  const N = X.shape[0], parts = [];
  for (let i = 0; i < N; i += batch) {
    const y = tf.tidy(() => net.forwardTo(X.slice(i, Math.min(batch, N - i)), name));
    await y.data();
    parts.push(y);
    await yieldNow();
  }
  const out = tf.concat(parts);
  parts.forEach((t) => t.dispose());
  return out;
}
async function fitDistance(plan, d, fit, onEpoch) {
  const net = new Net(plan, 0);
  const head = plan.steps.find((st) => st.name === plan.out), src = head.inputs[0];
  const Xtr = toInput(d.X_train, d.n_train, plan.kind, d.length, d.image, d.channels), Xte = toInput(d.X_test, d.n_test, plan.kind, d.length, d.image, d.channels);
  let Ftr = null, Fte = null;
  try {
    Ftr = await featuresAt(net, Xtr, src);
    Fte = await featuresAt(net, Xte, src);
    const p = await fit(await Ftr.data(), d.n_train, Ftr.shape[1]);
    for (const [k, v] of Object.entries(p)) { const t = net.P[`${head.key}.${k}`]; t.assign(tf.tensor(v, t.shape)); }
    net.start = src;
    const te = await checkedPredict(net, Fte, d.n_test), tr = await checkedPredict(net, Ftr, d.n_train), out = te.out, outTr = tr.out;
    net.start = null;
    const y = Array.from(d.y_test), m = aeMetric(out, d.X_test, y);
    if (onEpoch) onEpoch({ epoch: 1, loss: 0, test_metric: m });
    const result = { epochs_done: 1, test_metric: m, metric_name: aeHasBoth(y) ? "auc" : "recon", warnings: [], confusion: null, recall: null };
    if (!te.ok || !tr.ok) gpuWarn(result);
    return { net, out, outTr, result };
  } catch (e) { net.dispose(); throw e; }
  finally { net.start = null; [Xtr, Xte, Ftr, Fte].forEach((t) => t && t.dispose()); }
}

// ------------------------------------------------------------ 데이터 모양: (n, 특징) → 모델 입력
function toInput(X, n, kind, length, image, channels = 1) {   // X: Float32Array (n × 특징), 여러 채널이면 채널이 먼저
  if (kind === "image") return tf.tensor4d(X, [n, channels || 1, image[0], image[1]]);
  const x = tf.tensor3d(X, [n, channels || 1, length]);
  if (kind !== "rnn") return x;
  const t = x.transpose([0, 2, 1]);                        // 순환 모델: (n, L, C)
  x.dispose();
  return t;
}

// ------------------------------------------------------------ 어디를 봤나 (analysis.saliency와 같음): |∂ 예측 / ∂ 입력|, 가장 큰 것이 1
// X: 샘플 하나의 정규화한 값 (데이터 순서), d: 데이터 정보 (task, length, channels, image, seg, multi, det)
function saliency(net, X, d) {
  const C = d.channels || 1, L = d.length;
  const shape = (xf) => (net.kind === "image" ? xf.reshape([1, C, d.image[0], d.image[1]])
    : net.kind === "rnn" ? xf.reshape([1, C, L]).transpose([0, 2, 1]) : xf.reshape([1, C, L]));
  const score = (o, xf) => {
    if (d.task === "classification") return o.max();
    if (d.task === "segmentation") return o.reshape([d.seg.n_cls, -1]).max(0).sum();
    if (d.task === "multi") return tf.addN(d.multi.heads.map((h) => (h.kind === "class" ? o.slice([h.start], [h.size]).max() : o.slice([h.start], [1]).sum())));
    if (d.task === "detection") return o.reshape([d.det.per_cell, -1]).slice([0, 0], [1, -1]).sum();
    if (d.task === "anomaly" && o.size === xf.size) return o.sub(xf).square().sum();
    return o.sum();
  };
  const g = tf.tidy(() => {
    const xv = tf.tensor1d(X);
    return tf.grad((xf) => score(net.forward(shape(xf), false).reshape([-1]), xf))(xv).abs();
  });
  let v = g.dataSync().slice();
  g.dispose();
  if (C > 1 && !d.audio) {                                   // 여러 채널 (시계열·컬러 그림): 시점·픽셀마다 더함 (소리는 칸마다 그대로)
    const s = new Float32Array(L);
    for (let c = 0; c < C; c++) for (let t = 0; t < L; t++) s[t] += v[c * L + t];
    v = s;
  }
  const hi = v.reduce((a, b) => Math.max(a, b), 0) || 1;
  return Array.from(v, (x) => Math.round((x / hi) * 1e4) / 1e4);
}

// 생성: 복원 오차 (generate.metric과 같음) — 정규화한 값의 평균 제곱 오차
function genMetric(out, X) {
  let s = 0;
  for (let i = 0; i < X.length; i++) s += (out[i] - X[i]) ** 2;
  return s / Math.max(1, X.length);
}
// 생성: 확산 (DDPM, generate.py와 같음) — cosine 잡음 일정, 시점 200개, 모델은 원래 값 x₀를 맞힘, 성적은 시점 100에서 맞힌 x₀
const T_STEPS = 200, EVAL_T = 100, EVAL_SEED = 12345;
const SCHED = (() => {
  const T = T_STEPS, s = 0.008, f = Array.from({ length: T + 1 }, (_, i) => Math.cos(((i / T + s) / (1 + s)) * Math.PI / 2) ** 2);
  const beta = new Float64Array(T), alpha = new Float64Array(T), ab = new Float64Array(T);
  let c = 1;
  for (let t = 0; t < T; t++) {
    beta[t] = Math.min(0.999, Math.max(1e-5, 1 - f[t + 1] / f[t]));
    alpha[t] = 1 - beta[t]; c *= alpha[t]; ab[t] = c;
  }
  return { beta, alpha, ab };
})();
function genKind(plan) {                               // GraphNet.gen_kind
  return plan.steps.some((st) => st.type === "time_embed") ? "diffusion" : plan.steps.some((st) => st.type === "vae_latent") ? "vae" : null;
}
function condClasses(plan) {                           // GraphNet.cond_classes
  const ks = plan.steps.filter((st) => st.type === "class_cond").map((st) => st.cfg.classes ?? 10);
  return ks.length ? Math.min(...ks) : 0;
}
function noised(x, rand) {                             // generate.noised: (x_t, t, 맞힐 원래 값 x)
  const n = x.shape[0], ts = Array.from({ length: n }, () => Math.floor(rand() * T_STEPS));
  const a = tf.tensor1d(ts.map((t) => SCHED.ab[t])).reshape([n].concat(new Array(x.rank - 1).fill(1)));
  const eps = tf.randomNormal(x.shape, 0, 1, "float32", Math.floor(rand() * 2147483647));
  return { xin: x.mul(a.sqrt()).add(eps.mul(tf.sub(1, a).sqrt())), t: tf.tensor1d(ts), target: x.reshape([n, -1]) };
}
function genPredict(net, X, labels, diff, batch = 256) {   // generate.predict: VAE는 되살린 것, 확산은 시점 100에서 걷어 낸 것
  const N = X.shape[0], out = new Float32Array(N * (X.size / Math.max(1, N)));
  const a = SCHED.ab[EVAL_T];
  let o = 0;
  for (let i = 0; i < N; i += batch) {
    const m = Math.min(batch, N - i), size = m === batch ? batch : Math.min(batch, 2 ** Math.ceil(Math.log2(Math.max(m, 8))));   // Net.predict처럼
    const y = tf.tidy(() => {
      let xb = X.slice(i, m);
      if (size > m) xb = tf.concat([xb, tf.zeros([size - m].concat(X.shape.slice(1)), X.dtype)]);
      const lab = labels ? Int32Array.from({ length: size }, (_, j) => (j < m ? labels[i + j] : 0)) : null;
      net.cond = { y: lab ? tf.tensor1d(lab, "int32") : null };
      let r;
      if (diff) {
        const eps = tf.randomNormal(xb.shape, 0, 1, "float32", EVAL_SEED + i);
        const xt = xb.mul(Math.sqrt(a)).add(eps.mul(Math.sqrt(1 - a)));
        net.cond.t = tf.fill([size], EVAL_T);
        r = net.forward(xt, false);                      // 모델이 맞힌 원래 값
      } else r = net.forward(xb, false);
      return r.reshape([size, -1]).slice(0, m);
    });
    const v = y.dataSync();
    out.set(v, o); o += v.length;
    y.dispose();
  }
  net.cond = null;
  return out;
}

// ------------------------------------------------------------ 지표 (jobs.py와 같음)
function metric(out, y, task, nOut) {
  const n = y.length;
  if (task === "classification") {
    let ok = 0;
    for (let i = 0; i < n; i++) ok += argmax(out, i, nOut) === y[i] ? 1 : 0;
    return ok / n;
  }
  let mu = 0; for (let i = 0; i < n; i++) mu += y[i]; mu /= n;
  let ss = 0, se = 0;
  for (let i = 0; i < n; i++) { ss += (y[i] - mu) ** 2; se += (out[i * nOut] - y[i]) ** 2; }
  return ss > 0 ? 1 - se / ss : NaN;
}
// 시계열 예측: 다음 H개 전체를 펼친 R² (forecast.metric과 같음)
function fcMetric(out, y) {
  let mu = 0; for (let i = 0; i < y.length; i++) mu += y[i]; mu /= y.length;
  let ss = 0, se = 0;
  for (let i = 0; i < y.length; i++) { ss += (y[i] - mu) ** 2; se += (out[i] - y[i]) ** 2; }
  return ss > 0 ? 1 - se / ss : NaN;
}
// 이상 탐지 (anomaly.py와 같음): 점수 = (입력 − 복원)²의 평균, AUC (같은 점수는 평균 순위), 정상만 있으면 평균 점수
function aeScores(out, X, n) {
  if (out.length === n && X.length > n) return Float64Array.from(out);   // 출력 '정상과의 거리': 모델이 점수를 바로 냄
  const m = X.length / n, s = new Float64Array(n);
  for (let i = 0; i < n; i++) { let t = 0; for (let j = 0; j < m; j++) t += (out[i * m + j] - X[i * m + j]) ** 2; s[i] = t / m; }
  return s;
}
function aeAuc(s, y) {
  const idx = Array.from(s, (_, i) => i).sort((a, b) => s[a] - s[b]), r = new Float64Array(s.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && s[idx[j + 1]] === s[idx[i]]) j++;
    for (let k = i; k <= j; k++) r[idx[k]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  let np = 0, rs = 0;
  for (let i = 0; i < y.length; i++) if (y[i] === 1) { np++; rs += r[i]; }
  const nn = y.length - np;
  return np && nn ? (rs - (np * (np + 1)) / 2) / (np * nn) : NaN;
}
const aeHasBoth = (y) => y.some((v) => v === 1) && y.some((v) => v === 0);
function aeMetric(out, X, y) {
  const s = aeScores(out, X, y.length);
  return aeHasBoth(y) ? aeAuc(s, y) : s.reduce((a, b) => a + b, 0) / s.length;
}
// 손실 조립 (losses.py와 같은 식): 전체 = Σ w × 항. ctx: {seg, det, cw (클래스 가중치 — 정답 여러 개면 {정답 이름: 가중치}), reg,
// heads (정답 여러 개의 머리: 정답 항은 head 이름으로 그 머리 칸·정답 열만, 정답 yb는 (B, 정답 수))}
// 구간 분할의 정답 없는 시점 (상태 −1 → 원-핫이 모두 0): 0번 상태로 계산하고 무게 0, 평균은 정답 있는 시점 수로 (losses.py와 같음)
function buildLoss(spec, ctx) {
  const cwOf = {};
  if (Array.isArray(ctx.cw)) cwOf[""] = tf.tensor1d(Float32Array.from(ctx.cw));
  else if (ctx.cw) for (const [k, v] of Object.entries(ctx.cw)) cwOf[k] = tf.tensor1d(Float32Array.from(v));
  const heads = ctx.heads ? Object.fromEntries(ctx.heads.map((h, j) => [h.name, [j, h]])) : null;
  const flat = (out, yb) => [out.reshape([-1, ctx.seg.n_cls, ctx.seg.length]).transpose([0, 2, 1]).reshape([-1, ctx.seg.n_cls]),
    yb.reshape([-1, ctx.seg.n_cls])];                      // 구간 분할: (B, K·L)·(B, L, K) → 시점마다 한 줄 (B·L, K)
  const wmean = (per, oh, t, cwT, keep) => {
    if ((!t.balance || !cwT) && !keep) return per.mean();
    let w = t.balance && cwT ? tf.matMul(oh, cwT.reshape([-1, 1])).reshape([-1]) : null;
    w = w && keep ? w.mul(keep) : w || keep;
    return per.mul(w).sum().div(tf.maximum(w.sum(), 1e-12));
  };
  const term = (t, out, yb, net, rec) => {
    if (t.term === "act_l1") {                               // 고른 블록의 출력 크기 평균 (forward가 노드마다 담아 둔 값)
      if (!rec || !rec[t.node]) throw new Error(`'${t.node}' 블록의 값을 찾을 수 없음 (없는 블록이거나 고정한 사전학습 블록 안)`);
      return rec[t.node].abs().mean();
    }
    if (t.term === "l2") return tf.addN(net.trainable.map((v) => v.square().sum()));
    if (t.term === "l1") return tf.addN(net.trainable.map((v) => v.abs().sum()));
    let o = out, y = yb, cwT = cwOf[""] || null, seg = ctx.seg;
    if (heads && t.head !== undefined && t.head !== null) {   // 정답 여러 개: 그 정답의 머리 칸·정답 열
      const [j, h] = heads[t.head];
      o = out.slice([0, h.start], [-1, h.size]);
      const yj = yb.slice([0, j], [-1, 1]).reshape([-1]);
      if (h.kind === "class") y = tf.oneHot(yj.toInt(), h.size).toFloat();
      else { o = o.reshape([-1]); y = yj; }
      cwT = cwOf[h.name] || null;
      seg = null;
    }
    switch (t.term) {
      case "ce": case "focal": {
        // log-softmax = o − logΣexp(o): tf.logSoftmax의 기울기는 WebGL에서 묶음 크기가 홀수 등일 때 NaN이 됨
        let [p, oh] = seg ? flat(o, y) : [o, y], keep = null;
        const K = p.shape[1], logp = p.sub(tf.logSumExp(p, 1, true));
        if (seg) {                                          // 정답 없는 시점: 원-핫을 0번 상태로 (torch의 clamp_min(0)), 무게 keep = 0
          keep = oh.sum(1);
          oh = oh.add(tf.scalar(1).sub(keep).reshape([-1, 1]).mul(tf.oneHot(tf.tensor1d([0], "int32"), K).toFloat()));
        }
        if (t.term === "ce") {
          const sm = t.smooth || 0, q = oh.mul(1 - sm).add(sm / K);
          return wmean(q.mul(logp).sum(1).neg(), oh, t, cwT, keep);
        }
        const lp = oh.mul(logp).sum(1);
        return wmean(tf.pow(tf.relu(tf.scalar(1).sub(tf.exp(lp))), t.gamma).mul(lp).neg(), oh, t, cwT, keep);
      }
      case "dice": {
        const K = ctx.seg.n_cls, keep = y.sum(2, true);          // 정답 없는 시점 (원-핫이 모두 0): 예측도 세지 않음
        const p = tf.softmax(o.reshape([-1, K, ctx.seg.length]).transpose([0, 2, 1])).mul(keep);   // (B, L, K)
        const inter = p.mul(y).sum([0, 1]), tot = p.sum([0, 1]).add(y.sum([0, 1]));
        return tf.scalar(1).sub(inter.mul(2).add(1).div(tot.add(1))).mean();
      }
      case "mse": return o.sub(y).square().mean();
      case "mae": return o.sub(y).abs().mean();
      case "huber": {                                       // 0.5·min(e,δ)² + δ·(e − min(e,δ)) (tf.where의 비교는 기울기가 없음)
        const e = o.sub(y).abs(), m = tf.minimum(e, t.delta);
        return m.square().mul(0.5).add(e.sub(m).mul(t.delta)).mean();
      }
      case "det": return detLoss(o, y, ctx.det.grid, ctx.det.per_cell);
      default: throw new Error("모르는 손실: " + t.term);
    }
  };
  const fn = (out, yb, net, rec) => {
    let total = null;
    const parts = spec.map((t) => {
      const v = term(t, out, yb, net, rec);
      total = total ? total.add(v.mul(t.w)) : v.mul(t.w);
      return [t.label, v];
    });
    return { total, parts };
  };
  fn.dispose = () => Object.values(cwOf).forEach((t) => t.dispose());
  fn.needsRecord = spec.some((t) => t.term === "act_l1");
  return fn;
}

// 정답 여러 개 (multi.py와 같음): 정답마다 분류 정확도·값 R², 전체는 평균
function multiMetric(out, y, heads, nOut) {
  const T = heads.length, n = y.length / T, vals = [];
  heads.forEach((h, j) => {
    if (h.kind === "class") {
      let ok = 0;
      for (let i = 0; i < n; i++) {
        let b = 0;
        for (let k = 1; k < h.size; k++) if (out[i * nOut + h.start + k] > out[i * nOut + h.start + b]) b = k;
        if (b === Math.round(y[i * T + j])) ok++;
      }
      vals.push(ok / n);
    } else {
      let m = 0, v = 0, e = 0;
      for (let i = 0; i < n; i++) m += y[i * T + j] / n;
      for (let i = 0; i < n; i++) { v += (y[i * T + j] - m) ** 2 / n; e += (out[i * nOut + h.start] - y[i * T + j]) ** 2 / n; }
      if (v > 0) vals.push(1 - e / v);
    }
  });
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN;
}

// 구간 분할 (segment.py와 같음): 시점 정확도 (정답 없는 시점 −1은 세지 않음). out은 창마다 (상태 K, 길이 L)을 펼친 것
function segMetric(out, y, K, L) {
  const n = y.length / L;
  let ok = 0, m = 0;
  for (let i = 0; i < n; i++) for (let t = 0; t < L; t++) {
    if (y[i * L + t] < 0) continue;
    let b = 0;
    for (let k = 1; k < K; k++) if (out[(i * K + k) * L + t] > out[(i * K + b) * L + t]) b = k;
    m++;
    if (b === y[i * L + t]) ok++;
  }
  return m ? ok / m : NaN;
}
// 구간 분할의 기본 손실 (segment.torch_loss와 같음): 시점마다 교차 엔트로피, 정답 없는 시점 (원-핫이 모두 0)은 빼고 정답 있는 시점의 평균
function segCE(yb, logits) {
  const per = yb.mul(logits.sub(tf.logSumExp(logits, -1, true))).sum(-1).neg();
  return per.sum().div(tf.maximum(yb.sum(), 1e-12));
}
function argmax(out, i, k) { let b = 0; for (let j = 1; j < k; j++) if (out[i * k + j] > out[i * k + b]) b = j; return b; }
function confusion(out, y, k) {
  const cm = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let i = 0; i < y.length; i++) cm[y[i]][argmax(out, i, k)]++;
  const rec = cm.map((r, i) => { const s = r.reduce((a, b) => a + b, 0); return s ? r[i] / s : null; });
  return [cm, rec];
}
function regressionView(out, y, nOut) {
  let mae = 0;
  for (let i = 0; i < y.length; i++) mae += Math.abs(out[i * nOut] - y[i]);
  const k = Math.min(200, y.length), ys = [], ps = [];
  for (let i = 0; i < k; i++) { ys.push(y[i]); ps.push(out[i * nOut]); }
  return [mae / y.length, { y: ys, pred: ps }];
}

// ------------------------------------------------------------ 학습 방법 (optim.py와 같음)
const OPT_MOMENTUM = 0.9, OPT_WARMUP = 0.05;
function optimConfig(s) {
  return { optimizer: s.optimizer || "adam", weight_decay: Number(s.weight_decay) || 0, schedule: s.schedule || "constant",
    grad_clip: Number(s.grad_clip) || 0 };
}
function lrAt(step, total, lr, schedule) {                 // optim.lr_at
  if (schedule === "constant" || total <= 1) return lr;
  let t;
  if (schedule === "warmup_cosine") {
    const warm = Math.max(1, Math.round(total * OPT_WARMUP));
    if (step < warm) return lr * (step + 1) / warm;
    t = (step - warm) / Math.max(1, total - warm);
  } else t = step / total;
  return lr * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, t)));
}
// 한 묶음 갱신 (torch와 같은 순서): 기울기 → 전체 크기 자르기 → weight decay (AdamW는 가중치를 줄인 뒤) → 옵티마이저
function optimStep(opt, oc, vars, lr, f) {
  const { value, grads } = tf.variableGrads(f, vars);
  const byName = Object.fromEntries(vars.map((v) => [v.name, v]));
  const names = Object.keys(grads);
  if (oc.grad_clip) {
    const norm = Math.sqrt(tf.addN(names.map((k) => grads[k].square().sum())).dataSync()[0]);
    const c = oc.grad_clip / (norm + 1e-6);
    if (c < 1) for (const k of names) grads[k] = grads[k].mul(c);
  }
  if (oc.weight_decay && oc.optimizer !== "adamw") for (const k of names) grads[k] = grads[k].add(byName[k].mul(oc.weight_decay));
  if (oc.optimizer === "sgd") opt.setLearningRate(lr); else opt.learningRate = lr;
  if (oc.weight_decay && oc.optimizer === "adamw") for (const k of names) byName[k].assign(byName[k].mul(1 - lr * oc.weight_decay));
  opt.applyGradients(grads);
  return value;
}

// ------------------------------------------------------------ 학습 (jobs.fit·train_job과 같은 흐름)
// d: {X_train, X_test (Float32Array), y_train, y_test (Float32Array·Int32Array), n_train, n_test, task, n_out, length, image}
// s: {epochs, lr, batch_size, seed}. onEpoch({epoch, loss, test_metric}) → true면 멈춤.
async function train(plan, d, s, onEpoch, isCancelled) {
  const net = new Net(plan, s.seed || 0);
  const det = d.task === "detection" ? d.det : null;       // 탐지: {grid, per_cell, n_cls, train, test (그림마다 정답 상자)}
  const seg = d.task === "segmentation" ? d.seg : null;    // 구간 분할: {n_cls, length}, 정답은 시점마다 상태 번호
  const multi = d.task === "multi" ? d.multi : null;      // 정답 여러 개: {heads}, 정답은 (샘플, 정답 수)
  const genK = d.task === "generation" ? genKind(plan) : null, diff = genK === "diffusion";   // 생성: VAE·확산 (generate.py)
  const reg = !det && !seg && !multi && d.task !== "classification" && !diff;   // 회귀·예측·이상 탐지: 맞힐 값을 출력마다 정규화 (jobs.target_scale). 확산은 잡음을 맞힘
  const labTr = genK ? Int32Array.from(d.y_train) : null, labTe = genK ? Int32Array.from(d.y_test) : null;   // 클래스 조건 블록이 쓸 클래스
  const ae = d.task === "anomaly", fc = d.task === "forecast", gen = d.task === "generation";
  const nY = ae || fc || multi || gen ? d.n_out : 1;
  const target = ae || gen ? d.X_train : d.y_train;       // 이상 탐지·생성은 입력을 되살림
  const score = (out, which) => {
    const y = which === "test" ? d.y_test : d.y_train;
    if (det) return detMetric(out, det[which], det);
    if (fc) return fcMetric(out, y);
    if (ae) return aeMetric(out, which === "test" ? d.X_test : d.X_train, y);
    if (gen) return genMetric(out, which === "test" ? d.X_test : d.X_train);
    if (seg) return segMetric(out, y, seg.n_cls, seg.length);
    if (multi) return multiMetric(out, y, multi.heads, d.n_out);
    return metric(out, y, d.task, d.n_out);
  };
  const mu = new Float64Array(nY), sd = new Float64Array(nY).fill(1);
  if (reg) {
    for (let i = 0; i < d.n_train; i++) for (let j = 0; j < nY; j++) mu[j] += target[i * nY + j] / d.n_train;
    const q = new Float64Array(nY);
    for (let i = 0; i < d.n_train; i++) for (let j = 0; j < nY; j++) q[j] += (target[i * nY + j] - mu[j]) ** 2;
    for (let j = 0; j < nY; j++) sd[j] = Math.sqrt(q[j] / d.n_train) || 1;
  }
  const T = multi ? multi.heads.length : 0;
  if (multi) multi.heads.forEach((h, j) => {              // 값 정답만 정규화 (multi.target_scale): 출력 칸 h.start의 평균·표준편차
    if (h.kind !== "value") return;
    let m = 0, q = 0;
    for (let i = 0; i < d.n_train; i++) m += d.y_train[i * T + j] / d.n_train;
    for (let i = 0; i < d.n_train; i++) q += (d.y_train[i * T + j] - m) ** 2;
    mu[h.start] = m; sd[h.start] = Math.sqrt(q / d.n_train) || 1;
  });
  const back = (out) => (reg || multi ? out.map((v, i) => v * sd[i % nY] + mu[i % nY]) : out);
  const outLayer = () => {                                 // 출력층 (정규화 되돌림을 접어 넣는 곳)
    const last = plan.steps.find((st) => st.name === plan.out), kk = last.key + (last.in_shape.length >= 2 ? ".1" : "");
    return [net.P[kk + ".weight"], net.P[kk + ".bias"]];
  };
  if (s.init_state) {                                      // 이어 학습: 지금 모델의 가중치에서 (jobs.train_job init_state)
    net.load(s.init_state);
    if (reg || multi) {                                    // 원래 단위로 접어 넣었던 되돌림을 풂 (_unfold_target_scale)
      const [W, b] = outLayer(), sdT = tf.tensor1d(Float32Array.from(sd)), muT = tf.tensor1d(Float32Array.from(mu));
      tf.tidy(() => { b.assign(b.sub(muT).div(sdT)); W.assign(W.div(sdT.reshape([-1, 1]))); });
      sdT.dispose(); muT.dispose();
    }
  }
  const Xtr = toInput(d.X_train, d.n_train, plan.kind, d.length, d.image, d.channels);
  const Xte = toInput(d.X_test, d.n_test, plan.kind, d.length, d.image, d.channels);
  const head = frozenHead(plan);                           // 고정한 사전학습 층: 특징을 한 번만 뽑고 뒷부분만 학습
  let Ftr = Xtr, Fte = Xte;
  if (head) {
    try { Ftr = await headFeatures(net, Xtr, MNV3S_B, isCancelled); Fte = await headFeatures(net, Xte, MNV3S_B, isCancelled); }
    catch (e) { if (Ftr !== Xtr) Ftr.dispose(); [Xtr, Xte].forEach((t) => t.dispose()); net.dispose(); throw e; }
  }
  const ytr = seg ? tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(d.y_train), "int32"), seg.n_cls).toFloat().reshape([d.n_train, seg.length, seg.n_cls]))
    : det ? tf.tensor2d(d.y_train, [d.n_train, d.n_out])
    : diff ? tf.zeros([d.n_train, 1])                      // 확산: 맞힐 값(잡음)은 묶음마다 만듦
    : multi ? tf.tensor2d(Float32Array.from(d.y_train, (v, i) => { const h = multi.heads[i % T]; return h.kind === "value" ? (v - mu[h.start]) / sd[h.start] : v; }), [d.n_train, T])
    : reg ? tf.tensor2d(Float32Array.from(target, (v, i) => (v - mu[i % nY]) / sd[i % nY]), [d.n_train, nY])
    : tf.oneHot(tf.tensor1d(Int32Array.from(d.y_train), "int32"), d.n_out).toFloat();
  const oc = optimConfig(s), lr0 = s.lr || 1e-3;
  const opt = oc.optimizer === "sgd" ? tf.train.momentum(lr0, OPT_MOMENTUM, true) : tf.train.adam(lr0, 0.9, 0.999, 1e-8);
  const rand = rng((s.seed || 0) * 104729 + 3);
  const spec = s.loss || (multi ? multi.heads.map((h) => ({ term: h.kind === "class" ? "ce" : "mse", w: 1, head: h.name, label: h.name })) : null);
  const custom = spec ? buildLoss(spec, { seg, det, cw: s.class_weights, reg, heads: multi && multi.heads }) : null;   // 조립한 손실 (없으면 과제의 기본)
  const vaeKL = (loss, yb) => (gen && net.kl && net.kl.length       // 생성 (VAE): + β·KL ÷ 출력 수 (jobs.fit)
    ? net.kl.reduce((a, [b, k]) => a.add(k.mul(b / yb.shape[1])), loss) : loss);
  const lossOf = (out, yb, rec) => (custom ? custom(out, yb, net, rec).total
    : det ? detLoss(out, yb, det.grid, det.per_cell)
    : seg ? segCE(yb, out.reshape([-1, seg.n_cls, seg.length]).transpose([0, 2, 1]))   // 시점마다
    : reg ? tf.losses.meanSquaredError(yb, out) : tf.losses.softmaxCrossEntropy(yb, out));
  // 가장 좋은 epoch·조기 종료 (jobs.fit과 같음): 학습 몫의 10%를 검증 몫으로 떼어 검증 손실(탐지는 검증 mAP)로 고름
  const ctr = labTr ? tf.tensor1d(labTr, "int32") : null;
  let Xfit = Ftr, yfit = ytr, Xv = null, yv = null, vIdx = null, cfit = ctr, cv = null;
  if ((s.keep_best || s.early_stop) && d.n_train >= 20) {
    const r2 = rng((s.seed || 0) * 7907 + 11), order = Array.from({ length: d.n_train }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r2() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const nv = Math.max(2, Math.round(d.n_train * 0.1));
    vIdx = order.slice(0, nv);
    const vi = tf.tensor1d(vIdx, "int32"), ti = tf.tensor1d(order.slice(nv), "int32");
    [Xv, yv, Xfit, yfit] = [tf.gather(Ftr, vi), tf.gather(ytr, vi), tf.gather(Ftr, ti), tf.gather(ytr, ti)];
    if (ctr) [cv, cfit] = [tf.gather(ctr, vi), tf.gather(ctr, ti)];
    vi.dispose(); ti.dispose();
  }
  const bs = Math.max(1, s.batch_size || 32), n = Xfit.shape[0];
  const total = (s.epochs || 30) * Math.ceil(n / bs);
  let step = 0;
  let halted = false, done = 0, bestKey = Infinity, bestEpoch = null, since = 0, early = false, bestState = null, kept = [];
  const dropBest = () => { if (bestState) Object.values(bestState).forEach((t) => t.dispose()); bestState = null; };
  net.start = head;
  try {
    for (let epoch = 1; epoch <= (s.epochs || 30); epoch++) {
      const perm = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
      let lossSum = 0, nb = 0, lastYield = Date.now();
      const termSum = {};
      for (let i = 0; i < n; i += bs) {
        if (Date.now() - lastYield > 50) { await yieldNow(); lastYield = Date.now(); }   // 화면이 멈추지 않게 · [멈추기]를 받음
        if (isCancelled && isCancelled()) { halted = true; break; }                        // 묶음마다 확인: 바로 멈춤
        step++;
        const idx = perm.slice(i, i + bs);
        if (idx.length === 1 && n > 1) continue;            // BatchNorm은 학습 때 샘플 하나짜리 묶음을 못 받음
        const pending = [];
        const loss = tf.tidy(() => {
          const ii = tf.tensor1d(idx, "int32");
          const xb = tf.gather(Xfit, ii), yb = tf.gather(yfit, ii), cb = cfit ? tf.gather(cfit, ii) : null;
          return optimStep(opt, oc, net.trainable, lrAt(step - 1, total, lr0, oc.schedule), () => {
            net.cond = genK ? { y: cb } : null;                // 클래스 조건: 이 묶음의 클래스
            if (diff) {                                     // 확산: x_t를 넣고 원래 값을 맞힘 (jobs.fit)
              const { xin, t, target } = noised(xb, rand);
              net.cond.t = t;
              return tf.losses.meanSquaredError(target, net.forward(xin, true, pending).reshape([idx.length, -1]));
            }
            const rec = custom && custom.needsRecord ? {} : null;
            const out = net.forward(xb, true, pending, rec);
            if (!custom) return vaeKL(lossOf(out, yb), yb);
            const { total: tot, parts } = custom(out, yb, net, rec);
            kept = parts.map(([k, v]) => [k, tf.keep(v)]);          // 항마다의 값 (학습 곡선)
            return vaeKL(tot, yb);
          });
        });
        for (const [buf, val] of pending) {
          if (val) { buf.assign(val); val.dispose(); } else tf.tidy(() => buf.assign(buf.add(tf.scalar(1, "int32"))));   // 정수(int32) 그대로 +1 (숫자 1을 더하면 실수가 됨)
        }
        net.cond = null;
        lossSum += (await loss.data())[0];
        loss.dispose();
        for (const [k, v] of kept) { termSum[k] = (termSum[k] || 0) + (await v.data())[0]; v.dispose(); }
        kept = [];
        nb++;
      }
      if (halted) break;                                      // 멈춘 epoch는 채점하지 않음 (그 앞 epoch까지 기록)
      const out = back(genK ? genPredict(net, Fte, labTe, diff) : net.predict(Fte));
      done = epoch;
      let valLoss = null;
      if (Xv && genK) {                                       // 생성: 클래스를 넣어 검증 손실 (확산은 늘 같은 잡음으로)
        const vr = rng((s.seed || 0) * 31 + 7);
        valLoss = tf.tidy(() => {
          net.cond = { y: cv };
          if (!diff) return lossOf(net.forward(Xv, false), yv).dataSync()[0];
          const { xin, t, target } = noised(Xv, vr);
          net.cond.t = t;
          return tf.losses.meanSquaredError(target, net.forward(xin, false).reshape([Xv.shape[0], -1])).dataSync()[0];
        });
        net.cond = null;
        if (valLoss < bestKey) {
          bestKey = valLoss; bestEpoch = epoch; since = 0;
          if (s.keep_best) { dropBest(); bestState = Object.fromEntries(Object.entries(net.P).map(([k, v]) => [k, tf.clone(v)])); }
        } else since++;
      } else if (Xv) {                                        // 검증 손실 (평가 모드)
        const vo = tf.tidy(() => net.forward(Xv, false));
        valLoss = custom && custom.needsRecord
          ? tf.tidy(() => { const r = {}; return lossOf(net.forward(Xv, false, [], r), yv, r).dataSync()[0]; })
          : tf.tidy(() => lossOf(vo, yv).dataSync()[0]);
        const key = det ? -detMetric(await vo.data(), vIdx.map((i) => det.train[i]), det) : valLoss;
        vo.dispose();
        if (key < bestKey) {
          bestKey = key; bestEpoch = epoch; since = 0;
          if (s.keep_best) { dropBest(); bestState = Object.fromEntries(Object.entries(net.P).map(([k, v]) => [k, tf.clone(v)])); }
        } else since++;
      }
      const p = { epoch, loss: lossSum / Math.max(1, nb), test_metric: score(out, "test") };
      if (valLoss !== null) Object.assign(p, { val_loss: valLoss, best_epoch: bestEpoch });
      if (custom) p.terms = Object.fromEntries(Object.entries(termSum).map(([k, v]) => [k, v / Math.max(1, nb)]));
      const stop = onEpoch && onEpoch(p);
      if (stop || (isCancelled && isCancelled())) break;
      if (s.early_stop && Xv && since >= s.early_stop) { early = true; break; }
      await yieldNow();
    }
    if (bestState) { for (const [k, v] of Object.entries(bestState)) net.P[k].assign(v); dropBest(); }   // 가장 좋았던 epoch로
    if (reg || multi) {                                     // 정규화한 정답으로 배운 출력층에 되돌림을 접어 넣음 (원래 단위로 냄)
      const [W, b] = outLayer();
      const sdT = tf.tensor1d(Float32Array.from(sd)), muT = tf.tensor1d(Float32Array.from(mu));
      W.assign(W.mul(sdT.reshape([-1, 1]))); b.assign(b.mul(sdT).add(muT));
      sdT.dispose(); muT.dispose();
    }
    // 마지막 평가: GPU(WebGL) 값을 쓰되, 앞 32개를 CPU로 맞춰 봄. 다르면 (브라우저 GPU가 드물게 틀린 값을 냄) 전체를 CPU로.
    // 사전학습 층이 있으면 뽑아 둔 특징에서 (CPU로 그 큰 층을 다시 돌리지 않게)
    // [멈추기]로 중간에 멈추면 학습 데이터 채점과 CPU로 맞춰 보기는 건너뜀 (무거운 모델은 몇 분 걸림). 학습 출력이 결과에 꼭 필요한 과제(이상 탐지 기준값 등)는 그대로
    const chk = (n) => (halted ? 0 : n);
    const te = genK ? { out: genPredict(net, Fte, labTe, diff), ok: true } : await checkedPredict(net, Fte, chk(d.n_test));
    const tr = genK ? { out: genPredict(net, Ftr, labTr, diff), ok: true }
      : halted && !(ae || fc || seg || multi || gen) ? null : await checkedPredict(net, Ftr, chk(d.n_train));
    net.start = null;
    const out = te.out, outTr = tr ? tr.out : null;
    const r = { epochs_done: done, test_metric: score(out, "test"),
      metric_name: det ? "map50" : ae ? (aeHasBoth(d.y_test) ? "auc" : "recon") : gen ? "recon" : multi ? "mean" : reg ? "r2" : "accuracy", warnings: [], confusion: null, recall: null,
      train_metric: outTr ? score(outTr, "train") : null,   // 학습 데이터 성적 (시험과 차이가 크면 외운 것)
      best_epoch: bestEpoch, early_stopped: early, n_val: vIdx ? vIdx.length : 0 };
    if (!te.ok || (tr && !tr.ok)) gpuWarn(r);
    if (det) Object.assign(r, detResult(out, det.test, det));
    else if (ae || fc || seg || multi || gen) return { net, result: r, out, outTr };   // 결과 화면 값은 Python (jobs.task_result)이 출력으로 만듦
    else if (reg) [r.mae, r.scatter] = regressionView(out, d.y_test, d.n_out);
    else {
      [r.confusion, r.recall] = confusion(out, d.y_test, d.n_out);
      r.pred = Array.from({ length: d.n_test }, (_, i) => argmax(out, i, d.n_out));   // 시험 샘플마다 예측 (틀린 샘플 모아 보기)
    }
    return { net, result: r };
  } finally {
    net.start = null;
    dropBest();
    if (custom) custom.dispose();
    if (Xv) [Xv, yv, Xfit, yfit].forEach((t) => t.dispose());
    if (cv) [cv, cfit].forEach((t) => t.dispose());
    if (ctr) ctr.dispose();
    net.cond = null;
    [Xtr, Xte, ytr].forEach((t) => t.dispose());
    if (head) [Ftr, Fte].forEach((t) => t.dispose());
    opt.dispose();
  }
}

// ------------------------------------------------------------ 객체 탐지 (detect.py와 같은 식·순서)
const DET = { coord: 5, noobj: 0.5, scoreMin: 0.05, show: 0.5, nms: 0.5, match: 0.5, maxDet: 50, keep: 0.25 };
function detLoss(out, t, G, A) {                      // 있음(BCE) + 사물 칸 위치·크기 제곱 오차 × 5 + 클래스 교차 엔트로피, 그림 수로 나눔
  const N = out.shape[0], o = out.reshape([N, A, G, G]), y = t.reshape([N, A, G, G]);
  const part = (a, n) => [o.slice([0, a, 0, 0], [N, n, G, G]), y.slice([0, a, 0, 0], [N, n, G, G])];
  const [o0, y0] = part(0, 1), pos = y0.squeeze([1]), x = o0.squeeze([1]);
  const bce = tf.relu(x).sub(x.mul(pos)).add(tf.log1p(tf.exp(x.abs().neg())));      // BCE with logits (안정한 식)
  let loss = bce.mul(pos.mul(1 - DET.noobj).add(DET.noobj)).sum();
  const [ob, yb] = part(1, 4);
  loss = loss.add(tf.sigmoid(ob).sub(yb).square().sum(1).mul(pos).sum().mul(DET.coord));
  if (A > 6) {
    const [oc, yc] = part(5, A - 5);
    loss = loss.add(yc.mul(oc.sub(tf.logSumExp(oc, 1, true))).sum(1).neg().mul(pos).sum());
  }
  return loss.div(N);
}
const sig = (v) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, v))));
function iou(a, b) {                                  // [x, y, w, h]
  const x0 = Math.max(a[0], b[0]), y0 = Math.max(a[1], b[1]);
  const x1 = Math.min(a[0] + a[2], b[0] + b[2]), y1 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0), union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}
function nms(cand) {
  const keep = [];
  cand.sort((a, b) => b[1] - a[1] || a[0] - b[0] || a[2] - b[2] || a[3] - b[3]);
  for (const c of cand) {
    if (keep.every((q) => c[0] !== q[0] || iou(c.slice(2), q.slice(2)) <= DET.nms)) keep.push(c);
    if (keep.length >= DET.maxDet) break;
  }
  return keep;
}
function detDecode(out, i, det, scoreMin = DET.scoreMin) {   // 출력 i번째 줄 → [[클래스 번호, 점수, x, y, w, h], …]
  const G = det.grid, A = det.per_cell, K = A - 5, GG = G * G, off = i * A * GG, cand = [];
  const at = (c, gy, gx) => out[off + c * GG + gy * G + gx];
  for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
    let k = 0, p = 1;
    if (K > 1) {
      let m = -Infinity;
      for (let j = 0; j < K; j++) m = Math.max(m, at(5 + j, gy, gx));
      let sum = 0, best = -1;
      for (let j = 0; j < K; j++) { const e = Math.exp(at(5 + j, gy, gx) - m); sum += e; if (e > best) { best = e; k = j; } }
      p = best / sum;
    }
    const s = sig(at(0, gy, gx)) * p;
    if (s < scoreMin) continue;
    const cx = (gx + sig(at(1, gy, gx))) / G, cy = (gy + sig(at(2, gy, gx))) / G;
    const w = sig(at(3, gy, gx)) ** 2, h = sig(at(4, gy, gx)) ** 2;
    const x0 = Math.max(0, cx - w / 2), y0 = Math.max(0, cy - h / 2), x1 = Math.min(1, cx + w / 2), y1 = Math.min(1, cy + h / 2);
    if (x1 > x0 && y1 > y0) cand.push([k, s, x0, y0, x1 - x0, y1 - y0]);
  }
  return nms(cand);
}
function detMatch(preds, gts, k) {                    // 그림 하나·클래스 k → [[점수, 맞음]]
  const used = gts.map(() => false), out = [];
  const mine = preds.filter((p) => p[0] === k).sort((a, b) => b[1] - a[1]);
  for (const p of mine) {
    let best = 0, j = -1;
    gts.forEach((g, gi) => { if (g[0] === k && !used[gi]) { const v = iou(p.slice(2), g.slice(1)); if (v > best) { best = v; j = gi; } } });
    const ok = j >= 0 && best >= DET.match;
    if (ok) used[j] = true;
    out.push([p[1], ok]);
  }
  return out;
}
function detAP(preds, gts, K) {                       // → [mAP, 클래스마다 AP (정답 없으면 null)]
  const aps = [];
  for (let k = 0; k < K; k++) {
    let nPos = 0;
    for (const g of gts) for (const b of g) if (b[0] === k) nPos++;
    if (!nPos) { aps.push(null); continue; }
    const hits = [];
    preds.forEach((p, i) => hits.push(...detMatch(p, gts[i], k)));
    hits.sort((a, b) => b[0] - a[0]);
    const rec = [0], prec = [1];
    let tp = 0, fp = 0;
    for (const [, ok] of hits) { if (ok) tp++; else fp++; rec.push(tp / nPos); prec.push(tp / Math.max(tp + fp, 1)); }
    if (!hits.length) rec.push(0);
    rec.push(1); prec.push(0);
    if (!hits.length) prec.splice(1, 0, 0);
    for (let i = prec.length - 2; i >= 0; i--) prec[i] = Math.max(prec[i], prec[i + 1]);
    let ap = 0;
    for (let i = 1; i < rec.length; i++) ap += (rec[i] - rec[i - 1]) * prec[i];
    aps.push(Math.round(ap * 1e6) / 1e6);
  }
  const have = aps.filter((a) => a !== null);
  return [have.length ? have.reduce((a, b) => a + b, 0) / have.length : 0, aps];
}
function detPR(preds, gts, K) {                       // 점수 0.5 이상만: 맞게 찾음·잘못 찾음·놓침, 정밀도·재현율
  let tp = 0, fp = 0, nGt = 0;
  preds.forEach((p, i) => {
    const shown = p.filter((q) => q[1] >= DET.show);
    for (let k = 0; k < K; k++) for (const [, ok] of detMatch(shown, gts[i], k)) { if (ok) tp++; else fp++; }
    nGt += gts[i].length;
  });
  return { tp, fp, fn: nGt - tp, precision: tp + fp ? tp / (tp + fp) : null, recall: nGt ? tp / nGt : null };
}
function detAll(out, n, det) { return Array.from({ length: n }, (_, i) => detDecode(out, i, det)); }
function detMetric(out, gts, det) { return detAP(detAll(out, gts.length, det), gts, det.per_cell - 5)[0]; }
function detResult(out, gts, det) {
  const preds = detAll(out, gts.length, det), K = det.per_cell - 5, [m, ap] = detAP(preds, gts, K);
  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  return { test_metric: m, ap, pr: detPR(preds, gts, K),
    det_pred: preds.map((ps) => ps.filter((p) => p[1] >= DET.keep).map((p) => [p[0]].concat(p.slice(1).map(r4)))) };
}

// fn을 CPU 백엔드에서 (이미 CPU거나 CPU가 없으면 그대로). 가중치는 TF.js가 알아서 옮김
// GPU로 예측하고 앞 몇 개만 CPU로 맞춰 봄 → {out, ok}. 맞지 않으면 전체를 CPU로 다시 (ok false)
// 한 번 틀리면 이 창(일꾼)에서는 그 뒤 예측을 모두 CPU로 (gpuBad). 일꾼이 잡은 것은 화면 쪽도 distrustGpu()로 따름
let gpuBad = false;
function distrustGpu() { gpuBad = true; }
async function onSafe(fn) { return gpuBad ? onCpu(fn) : fn(); }   // 샘플 따라가기처럼 맞춰 보지 않는 계산: GPU가 틀린 적 있으면 CPU로
function gpuWarn(r) {                                       // 탭이 뒤에 있을 때 GPU가 결과 일부를 가끔 틀리게 읽어 옴 (학습 자체는 같음 — 시드가 같으면 가중치가 똑같음)
  r.gpu_bad = true;
  r.warnings.push({ message: "이 브라우저의 GPU 계산이 맞지 않아 성적과 그 뒤 예측은 CPU로 계산합니다",
    hint: "다른 탭을 보는 동안 학습하면 생길 수 있습니다" });
}
const stopped = () => Object.assign(new Error("멈춤"), { name: "Stopped" });   // 학습을 시작하기 전(특징 뽑기)에 [멈추기]: 남길 모델 없이 '멈춤'
async function checkedPredict(net, X, n, k = 32) {
  if (gpuBad && n) return { out: await onCpu(() => net.predict(X)), ok: true };
  const out = net.predict(X);
  if (!n || tf.getBackend() === "cpu") return { out, ok: true };
  const B = 256, nb = Math.ceil(n / B), per = Math.max(1, Math.min(4, Math.floor(k / nb))), rows = [];
  for (let i = 0; i < n; i += B) {                         // 묶음(predict의 256개)마다 앞 몇 개와 마지막 하나: GPU가 한 묶음만 틀려도 잡음
    const e = Math.min(n, i + B);
    for (let j = i; j < Math.min(e, i + per); j++) rows.push(j);
    if (rows[rows.length - 1] !== e - 1) rows.push(e - 1);
  }
  const idx = tf.tensor1d(rows, "int32"), pick = tf.gather(X, idx);
  try {
    const cpu = await onCpu(() => net.predict(pick)), w = out.length / n;
    if (rows.every((r, t) => same(out.subarray(r * w, (r + 1) * w), cpu.subarray(t * w, (t + 1) * w)))) return { out, ok: true };
  } finally { idx.dispose(); pick.dispose(); }
  gpuBad = true;
  return { out: await onCpu(() => net.predict(X)), ok: false };
}
async function onCpu(fn) {
  const prev = tf.getBackend();
  if (prev === "cpu" || !tf.findBackend("cpu")) return fn();
  await tf.setBackend("cpu");
  try { return fn(); } finally { await tf.setBackend(prev); }
}
function same(a, b) {
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 1e-3 * (1 + Math.abs(b[i]))) return false;
  return true;
}

// 샘플 따라가기 값: (C, L)이 200점보다 길면 고르게 200점, 소수 다섯째 자리 (analysis._thin과 같음)
// 어텐션 가중치 (질문 T, 본 위치 S) → 화면용 (analysis.attn_view와 같은 꼴): 지도(줄여서)·위치마다 평균·첫 자리(CLS)가 본 곳
function attnView(a) {
  const T = a.length, S = a[0].length, r5 = (v) => Math.round(v * 1e5) / 1e5;
  const pick = (n, m) => (n > m ? Array.from({ length: m }, (_, i) => Math.round((i * (n - 1)) / (m - 1))) : Array.from({ length: n }, (_, i) => i));
  const rows = pick(T, 64), cols = pick(S, 128);
  const mean = Array.from({ length: S }, (_, j) => r5(a.reduce((t, row) => t + row[j], 0) / T));
  return { q: T, k: S, map: rows.map((i) => cols.map((j) => r5(a[i][j]))), mean, first: a[0].map(r5) };
}
function thin(v) {
  const r5 = (x) => Math.round(x * 1e5) / 1e5;
  if (!Array.isArray(v)) return r5(v);
  if (Array.isArray(v[0]) && !Array.isArray(v[0][0]) && v[0].length > 200) {
    const L = v[0].length, idx = Array.from({ length: 200 }, (_, i) => Math.round((i * (L - 1)) / 199));
    return v.map((row) => idx.map((j) => r5(row[j])));
  }
  return v.map(thin);
}

// 분류 출력(로짓) 한 줄 → softmax 확률 큰 순 k개 [{name, p}] (같으면 앞 클래스 먼저, 소수 여섯째 자리). predict.top_probs와 같은 식
function topProbs(out, classes, k = 5) {
  let m = -Infinity;
  for (const v of out) if (v > m) m = v;
  const e = Array.from(out, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map((v, j) => [j, v / s]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k)
    .map(([j, p]) => ({ name: String(classes[j]), p: Math.round(p * 1e6) / 1e6 }));
}

const API = { Net, train, fitDistance, segMetric, segCE, buildLoss, multiMetric, saliency, ensurePretrained, setPretrained, frozenHead, toInput, metric, confusion, regressionView, thin, attnView, topProbs, onCpu, checkedPredict, distrustGpu, onSafe, ACT, tf, fcMetric, aeScores, aeAuc, aeMetric,
  DET, detLoss, detDecode, detAP, detPR, detMetric, detResult, genMetric, optimConfig, optimStep, lrAt, OPT_MOMENTUM,
  SCHED, T_STEPS, genKind, condClasses, genPredict };
if (typeof module !== "undefined") module.exports = API;
else globalThis.DLEngine = API;                       // 브라우저 화면(window)·학습 일꾼(train-worker.js)
})();
