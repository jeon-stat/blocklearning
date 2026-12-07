// tests/test_losses.py가 부름: 출력·정답·손실 항으로 엔진의 손실(buildLoss)을 계산해 출력.
const fs = require("fs");
const path = require("path");
globalThis.tf = require("@tensorflow/tfjs");
const E = require(path.join(__dirname, "../../src/blocklearning/static/engine.js"));
const tf = E.tf;
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = [];
for (const c of cases) {
  const o = tf.tensor(c.out, c.out_shape), y = tf.tensor(c.y, c.y_shape);
  if (c.default_seg) {                                          // 구간 분할의 기본 손실 (조립하지 않았을 때, train의 segCE)
    const f = (oo) => E.segCE(y, oo.reshape([-1, c.seg.n_cls, c.seg.length]).transpose([0, 2, 1]));
    const ov = tf.variable(o), { value, grads } = tf.variableGrads(() => f(ov), [ov]);
    out.push({ total: value.dataSync()[0], parts: {}, grad: Array.from(grads[ov.name].dataSync()) });
    continue;
  }
  const L = E.buildLoss(c.spec, { seg: c.seg, det: null, cw: c.cw, reg: c.reg, heads: c.heads });
  const { total, parts } = L(o, y, { trainable: [] });
  const ov = tf.variable(o);                                    // 모든 항이 출력에 대해 기울기를 냄 (학습에 쓰임)
  const { grads } = tf.variableGrads(() => L(ov, y, { trainable: [] }).total, [ov]);
  const g = Array.from(grads[ov.name].dataSync());
  out.push({ total: total.dataSync()[0], parts: Object.fromEntries(parts.map(([k, v]) => [k, v.dataSync()[0]])), grad: g });
}
process.stdout.write(JSON.stringify(out));
