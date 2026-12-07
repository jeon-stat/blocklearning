// BlockLearning 데이터 준비의 표 다듬기: 원본 CSV·엑셀은 그대로 두고 단계(레시피)를 쌓아 새 CSV를 만든다.
// 계산은 tablework.py (설치형: 서버 /api/table/*, 웹: 같은 요청을 Pyodide가). 저장: 설치형은 결과 CSV + .dltable, 웹은 이 브라우저 보관함.
(function () {
"use strict";

// ------------------------------------------------------------ 순수 함수 (node 시험)
const KINDS = [["drop_cols", "열 빼기"], ["rename", "이름 바꾸기"], ["fill", "빈 칸 처리"], ["replace", "값 바꾸기"], ["filter", "행 거르기"], ["sort", "정렬"],
  ["formula", "식으로 새 열"], ["datetime", "날짜·시각"], ["summarize", "샘플마다 한 행으로"], ["join", "다른 표와 잇기"], ["stack", "다른 표 아래에 붙이기"],
  ["melt", "넓은 → 긴"], ["pivot", "긴 → 넓은"]];
const KIND_SEP = 6;                                      // ＋ 단계 격자: 칸·행을 고치는 것 | 표 모양을 바꾸는 것
const KIND = Object.fromEntries(KINDS);
const SUM_HOWS = [["mean", "평균"], ["std", "표준편차"], ["min", "최소"], ["max", "최대"], ["first", "처음"], ["last", "마지막"],
  ["median", "중앙값"], ["count", "개수"], ["blank", "빈 칸"], ["mode", "가장 많은 값"], ["nunique", "가짓수"]];   // tablework.SUMMARY_HOWS
const NUM_ONLY = new Set(["mean", "std", "min", "max", "median"]);
const PIVOT_AGGS = [["mean", "평균"], ["first", "처음"], ["last", "마지막"], ["sum", "합"], ["count", "개수"]];
const FN_CHIPS = ["abs(x)", "round(x, n)", "floor(x)", "ceil(x)", "sqrt(x)", "log(x)", "exp(x)", "min(a, b)", "max(a, b)", "if(c, a, b)",
  "isblank(x)", "num(x)", "text(x)", "len(x)"];
const SAMPLE_CHIPS = ["lag(x)", "lead(x)", "diff(x)", "cumsum(x)", "rolling_mean(x, w)", "rolling_std(x, w)", "rolling_max(x, w)", "rolling_min(x, w)",
  "row()", "count()", "sample_mean(x)", "sample_max(x)", "sample_min(x)", "sample_std(x)", "first(x)", "last(x)"];
const chipName = (c) => c.slice(0, c.indexOf("("));
const FUNC_NAMES = new Set(FN_CHIPS.concat(SAMPLE_CHIPS).map(chipName));   // tablexpr.FUNCS
const KEYWORDS = new Set(["and", "or", "not"]);
const DT_PARTS = [["year", "연"], ["month", "월"], ["day", "일"], ["hour", "시"], ["minute", "분"], ["second", "초"], ["weekday", "요일"],
  ["yday", "연중 날짜"], ["elapsed", "지난 초"]];                 // tablework.DT_PARTS
const DT_LABEL = Object.fromEntries(DT_PARTS);
const HOW = { prev: "앞 값", next: "뒤 값", interp: "보간", value: "정한 값", drop_rows: "행 빼기" };
const CMP = { "=": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥", empty: "빈 칸", not_empty: "빈 칸 아님" };
const PAGE = 50;
const STATE_COLORS = ["#4d7c0f", "#1f5fd1", "#14b8a6", "#f97316", "#e11d48", "#a855f7", "#22c55e", "#eab308", "#0ea5e9", "#78716c"];   // app.js SEG_COLORS (②·④의 구간 분할 색과 같음)
const LINE_COLORS = ["#111111", "#7f1d1d", "#1e3a8a", "#713f12", "#134e4a", "#581c87", "#52525b", "#365314"];   // 그래프 선: 상태 띠 색(STATE_COLORS, 밝은 색)과 겹치지 않게 어두운 색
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
  if (s.op === "formula") return `${s.to || ""} = ${String(s.expr || "").replace(/\s+/g, " ").trim()}`;
  if (s.op === "summarize") return `${s.by || "샘플"}마다 · ${(s.aggs || []).length + (s.counts || []).length}가지`;
  if (s.op === "join") {
    if (!s.file) return "";
    const L = s.left_on || [], R = s.right_on || [];
    return `${String(s.file).split(/[\\/]/).pop()} · ` + L.map((a, j) => (a === R[j] ? a : `${a}=${R[j] ?? ""}`)).join("·");
  }
  if (s.op === "melt") return `${(s.value_cols || []).length}열 → ${s.name_col || "열"}·${s.value_col || "값"}`;
  if (s.op === "pivot") return `열 이름: ${s.columns || ""} · 값: ${s.values || ""}`;
  if (s.op === "stack") return s.file ? String(s.file).split(/[\\/]/).pop() + (s.source ? ` · ${s.source}` : "") : "";
  if (s.op === "datetime") return [s.col || "", (s.parts || []).map((p) => DT_LABEL[p] || p).join("·"), s.minus ? `− ${s.minus}` : ""].filter(Boolean).join(" · ");
  return "";
}
const SHAPE = new Set(["formula", "datetime", "summarize", "join", "stack", "melt", "pivot"]);
function stepDelta(rep, prev) {                          // 단계가 바꾼 양 (목록 오른쪽): −1열 · −1,200행 · 빈 −1,440 · 바뀜 6 · +1열 · +120행
  if (!rep || rep.error) return rep && rep.error ? "!" : "";
  const out = [];
  if (SHAPE.has(rep.op)) {                                 // 모양을 바꾸는 단계: 열·행이 늘거나 줆
    if (prev && rep.n_cols !== prev.n_cols) out.push(`${rep.n_cols > prev.n_cols ? "+" : "−"}${num(Math.abs(rep.n_cols - prev.n_cols))}열`);
    if (prev && rep.n_rows !== prev.n_rows) out.push(`${rep.n_rows > prev.n_rows ? "+" : "−"}${num(Math.abs(rep.n_rows - prev.n_rows))}행`);
    if (rep.op === "formula" && rep.changed) out.push(`바뀜 ${num(rep.changed)}`);
    return out.join(" ");
  }
  if (prev && prev.n_cols > rep.n_cols) out.push(`−${num(prev.n_cols - rep.n_cols)}열`);
  if (rep.dropped) out.push(`−${num(rep.dropped)}행`);
  if (rep.op === "fill" && rep.changed) out.push(`빈 −${num(rep.changed)}`);
  if (rep.op === "replace" && rep.changed) out.push(`바뀜 ${num(rep.changed)}`);
  return out.join(" ");
}
const stepWarn = (rep) => !!(rep && !rep.error && rep.op === "join" && rep.grown > 0);   // 잇기로 행이 불어남 (.d.warn)

// ------------------------------------------------------------ 식 (tablexpr.py와 같은 낱말 나누기)
const NUM_RE = /(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/y;
const NAME_RE = /[\p{L}\p{M}_][\p{L}\p{M}\p{N}_]*/uy;
const OPS = ["**", "<=", ">=", "!=", "<>", "==", "+", "-", "*", "/", "%", "(", ")", "<", ">", "=", ",", "−", "×", "÷"];
function exprTokens(expr) {                              // [{k: num|str|col|name|op, v, a: 처음, b: 끝}] (UTF-16 자리), 못 읽으면 null
  const out = [], n = expr.length;
  let i = 0;
  while (i < n) {
    const ch = expr[i];
    if (/\s/.test(ch)) { i++; continue; }
    if (ch === "[") {
      const j = expr.indexOf("]", i + 1);
      if (j < 0 || !expr.slice(i + 1, j).trim()) return null;
      out.push({ k: "col", v: expr.slice(i + 1, j).trim(), a: i, b: j + 1 });
      i = j + 1; continue;
    }
    if (ch === "'" || ch === '"') {
      let j = i + 1, buf = "";
      for (;;) {
        const k = expr.indexOf(ch, j);
        if (k < 0) return null;
        buf += expr.slice(j, k);
        if (expr[k + 1] === ch) { buf += ch; j = k + 2; continue; }
        j = k + 1; break;
      }
      out.push({ k: "str", v: buf, a: i, b: j });
      i = j; continue;
    }
    NUM_RE.lastIndex = i;
    let m = NUM_RE.exec(expr);
    if (m) { out.push({ k: "num", v: m[0], a: i, b: i + m[0].length }); i += m[0].length; continue; }
    NAME_RE.lastIndex = i;
    m = NAME_RE.exec(expr);
    if (m) { out.push({ k: "name", v: m[0], a: i, b: i + m[0].length }); i += m[0].length; continue; }
    const op = OPS.find((o) => expr.startsWith(o, i));
    if (!op) return null;
    out.push({ k: "op", v: op, a: i, b: i + op.length });
    i += op.length;
  }
  return out;
}
function colText(name) {                                 // 식에 쓰는 열 이름 (tablexpr.col_text): 글자·숫자·_ 이름은 그대로, 아니면 [이름]
  NAME_RE.lastIndex = 0;
  const m = NAME_RE.exec(name);
  return m && m[0] === name && !KEYWORDS.has(name.toLowerCase()) && !FUNC_NAMES.has(name.toLowerCase()) ? name : `[${name}]`;
}
function exprRename(expr, from, to) {                    // 식 안의 열 이름 바꾸기 (tablexpr.rename)
  const toks = exprTokens(String(expr || ""));
  if (!toks) return expr;
  let out = "", last = 0;
  toks.forEach((t, j) => {
    const call = t.k === "name" && toks[j + 1] && toks[j + 1].k === "op" && toks[j + 1].v === "(";
    if ((t.k === "col" || (t.k === "name" && !call && !KEYWORDS.has(t.v.toLowerCase()))) && t.v === from) {
      out += expr.slice(last, t.a) + (t.k === "col" ? `[${to}]` : colText(to));   // 쓴 모양 그대로
      last = t.b;
    }
  });
  return out + expr.slice(last);
}
function cpToUnit(text, cp) {                            // Python 글자 자리(코드 포인트) → JS 자리(UTF-16)
  let u = 0;
  for (let c = 0; c < cp && u < text.length; c++) u += text.codePointAt(u) > 0xffff ? 2 : 1;
  return u;
}
function exprContext(text, caret) {                      // 커서 앞이 [ 안이면 열 이름, 두 글자 넘는 낱말이면 함수 이름 → {kind, start, query}
  const before = text.slice(0, caret);
  let open = -1, quote = null;
  for (let i = 0; i < before.length; i++) {
    const ch = before[i];
    if (open < 0 && (ch === "'" || ch === '"')) { quote = quote === ch ? null : quote || ch; continue; }
    if (quote) continue;
    if (ch === "[") open = i;
    else if (ch === "]") open = -1;
  }
  if (quote) return null;
  if (open >= 0) return { kind: "col", start: open, query: before.slice(open + 1) };
  const m = /[\p{L}_][\p{L}\p{N}_]*$/u.exec(before);
  if (m && m[0].length >= 2 && !/[\p{N}.]$/u.test(before.slice(0, m.index))) return { kind: "fn", start: m.index, query: m[0] };
  return null;
}
function popItems(ctx, cols, sample) {                   // 목록 줄 [{ins, label, kind}] (앞에서 맞는 것 먼저)
  if (!ctx) return [];
  const q = ctx.query.trim().toLowerCase();
  if (ctx.kind === "col") {
    const hit = cols.filter((c) => c.name.toLowerCase().includes(q));
    hit.sort((a, b) => Number(!a.name.toLowerCase().startsWith(q)) - Number(!b.name.toLowerCase().startsWith(q)));
    return hit.slice(0, 30).map((c) => ({ ins: c.name, label: c.name, kind: c.kind === "text" ? "글" : "수" }));
  }
  return FN_CHIPS.concat(sample ? SAMPLE_CHIPS : []).filter((f) => chipName(f).startsWith(q) && chipName(f) !== q)
    .map((f) => ({ ins: f, label: f, kind: "" }));
}
function popInsert(text, ctx, caret, item) {             // 목록에서 고른 것을 넣음 → {text, caret}
  if (ctx.kind === "col") {
    const end = text[caret] === "]" ? caret + 1 : caret;
    const ins = `[${item.ins}]`;
    return { text: text.slice(0, ctx.start) + ins + text.slice(end), caret: ctx.start + ins.length };
  }
  const name = chipName(item.ins), zero = item.ins.endsWith("()");
  const ins = `${name}()`;
  return { text: text.slice(0, ctx.start) + ins + text.slice(caret), caret: ctx.start + ins.length - (zero ? 0 : 1) };
}
function chipInsert(text, a, b, chip, isCol) {            // 넣기 칩: 고른 글이 있으면 열은 바꾸고 함수는 감쌈 → {text, caret}
  const sel = text.slice(a, b);
  if (isCol) { const ins = `[${chip}]`; return { text: text.slice(0, a) + ins + text.slice(b), caret: a + ins.length }; }
  const name = chipName(chip), zero = chip.endsWith("()");
  if (sel && !zero) { const ins = `${name}(${sel})`; return { text: text.slice(0, a) + ins + text.slice(b), caret: a + ins.length }; }
  const ins = `${name}()`;
  return { text: text.slice(0, a) + ins + text.slice(b), caret: a + ins.length - (zero ? 0 : 1) };
}
function roleGroups(cols, roles) {                       // 넓은 → 긴의 열 칩: 같은 역할의 숫자 열이 8개 넘게 이어지면 하나로 (app.js roleGroups와 같음)
  const out = [], isNum = (c) => (c.kind || "number") === "number";
  for (let i = 0; i < cols.length;) {
    let j = i;
    while (j + 1 < cols.length && roles[j + 1] === roles[i] && isNum(cols[j + 1]) && isNum(cols[i])) j++;
    if (j - i + 1 >= 8) { out.push([i, j]); i = j + 1; } else { out.push([i, i]); i++; }
  }
  return out;
}
function meltRoles(names, s) {                           // 열마다 keep(그대로)·melt(늘어놓기)·skip(뺌)
  const ids = new Set(s.id_cols || []);
  const vals = Array.isArray(s.value_cols) ? new Set(s.value_cols) : null;
  return names.map((n) => (ids.has(n) ? "keep" : !vals || vals.has(n) ? "melt" : "skip"));
}
const ROLE_NEXT = { keep: "melt", melt: "skip", skip: "keep" };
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
    out.push(renameInStep(s0, from, to, sw));
    if ((s0.op === "rename" && s0.col === from) || (s0.op === "formula" && s0.to === from)) live = false;   // 그 이름이 다른 열로 다시 생김
  }
  return out;
}
function renameInStep(s0, from, to, sw) {                // 단계 안의 열 from → to (tablework.rename_in_step과 같음: 식 안·요약·잇기·모양 바꾸기도)
  sw = sw || ((c) => (c === from ? to : c));
  const s = Object.assign({}, s0);
  for (const k of ["col", "columns", "values", "minus"]) if (typeof s[k] === "string") s[k] = sw(s[k]);
  for (const k of ["cols", "left_on", "id_cols", "value_cols", "index"]) if (Array.isArray(s[k])) s[k] = s[k].map(sw);
  if (typeof s.by === "string") s.by = sw(s.by);
  if (Array.isArray(s.by)) s.by = s.by.map((b) => Object.assign({}, b, { col: sw(b.col) }));
  for (const k of ["aggs", "counts"]) if (Array.isArray(s[k])) s[k] = s[k].map((a) => Object.assign({}, a, { col: sw(a.col) }));
  if (s.op === "formula" && typeof s.expr === "string") s.expr = exprRename(s.expr, from, to);
  return s;
}
function defaultStep(op, col, cols, group, melted) {     // 새 단계의 처음 값. cols = 그 자리의 열 [{name, kind, empty}], col = 고른 열, melted = 앞의 넓은 → 긴 단계
  const names = cols.map((c) => c.name);
  const pick = col && names.includes(col) ? col : null;
  const most = cols.filter((c) => c.empty > 0).sort((a, b) => b.empty - a.empty)[0];
  const first = names.find((n) => n !== group) || names[0] || "";
  if (op === "drop_cols") return { op, cols: [pick && pick !== group ? pick : first] };
  if (op === "rename") return { op, col: pick || first, to: pick || first };
  if (op === "fill") return { op, cols: [pick || (most ? most.name : first)], how: "prev", per_sample: !!group };
  if (op === "replace") return { op, cols: [pick || first], pairs: [["", ""]] };
  if (op === "filter") return { op, col: pick || (most ? most.name : first), cmp: "not_empty", keep: true };
  const isNum = (n) => (cols.find((c) => c.name === n) || {}).kind !== "text";
  const free = (base, k0) => { for (let k = k0; ; k++) { const n = `${base}${k}`; if (!names.includes(n)) return n; } };
  if (op === "formula") {
    if (pick) return { op, to: names.includes(`${pick}_2`) ? free(`${pick}_`, 3) : `${pick}_2`, expr: isNum(pick) ? `diff([${pick}])` : `[${pick}]` };
    return { op, to: free("열", 1), expr: first ? `[${first}]` : "1" };
  }
  if (op === "summarize") {
    const by = group || pick || names[0] || "";
    return { op, by, aggs: cols.filter((c) => c.name !== by && c.kind !== "text").map((c) => ({ col: c.name, how: "mean" })), counts: [] };
  }
  if (op === "join") return { op, file: "", left_on: [], right_on: [], how: "left" };
  if (op === "stack") return { op, file: "", source: "" };
  if (op === "datetime") {
    const text = cols.filter((c) => c.kind === "text" && c.name !== group);
    return { op, col: pick || (text[0] || {}).name || first, format: "", parts: group ? ["elapsed"] : ["year", "month", "day", "hour"], minus: null, unit: "s" };
  }
  if (op === "melt") {
    const ids = cols.filter((c) => c.kind === "text" || c.name === group || c.ident).map((c) => c.name);   // 글 열·샘플 번호 열·번호 열(정수, 행마다 다름)
    return { op, id_cols: ids, value_cols: names.filter((n) => !ids.includes(n)), name_col: "열", value_col: "값" };
  }
  if (op === "pivot") {
    if (melted && names.includes(melted.name_col || "열") && names.includes(melted.value_col || "값")) {    // 넓은 → 긴을 되돌리기
      const index = (melted.id_cols || []).filter((n) => names.includes(n));
      const vk = (cols.find((c) => c.name === (melted.value_col || "값")) || {}).kind;
      if (index.length) return { op, index, columns: melted.name_col || "열", values: melted.value_col || "값", agg: vk === "text" ? "first" : "mean" };
    }
    const index = [group || names[0] || ""];
    const rest = cols.filter((c) => !index.includes(c.name));
    const at = rest.find((c) => c.kind !== "text") || rest[0] || { name: "" };
    const val = rest.find((c) => c.name !== at.name && c.kind !== "text") || rest.find((c) => c.name !== at.name) || { name: "" };
    return { op, index, columns: at.name, values: val.name, agg: val.kind === "text" ? "first" : "mean" };
  }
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

const API = { KINDS, KIND, DT_PARTS, uniqueName, stepSummary, stepDelta, stepWarn, followName, originName, followRename, renameInStep, defaultStep, moveStep, stateOrder,
  sizeText, pairsOf, exprTokens, exprRename, colText, cpToUnit, exprContext, popItems, popInsert, chipInsert, roleGroups, meltRoles,
  FUNC_NAMES: [...FUNC_NAMES], SUM_HOWS };
if (typeof module !== "undefined") module.exports = API;
if (typeof document === "undefined") return;             // node: 화면 없음
if (!document.getElementById("tw-work")) { window.DLTable = API; return; }   // studio (⑤ 추론의 표 다듬기 목록): 순수 함수만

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
  sel: null, series: null, stateVals: null, showCols: null, hl: null, fold: false, seq: 0, timer: null, profiles: {}, base: null,
  rights: {}, pop: null, seen: null, extra: {}, joins: {}, waiting: false, meltLast: null };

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
  T.series = null; T.stateVals = null; T.showCols = null; T.hl = null; T.profiles = {}; T.rights = {}; T.pop = null; T.seen = null; T.extra = {};
  if (!opts.keepJoins) T.joins = {};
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
  T.rec = null; T.srcName = f.name; T.srcBytes = bytes; T.needData = true; T.joins = {};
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
    T.joins = {};
    for (const [j, bytes] of Object.entries(rec.joins || {})) { W().writeNear(path, j, bytes); T.joins[j] = bytes; }   // 잇는 표: 원본 옆 같은 자리에
    T.rec = { id: item.id, name: item.name }; T.srcName = name; T.srcBytes = rec.data; T.needData = false;
    await openPath(path, { name, recipe, sheet: recipe.sheet, keepJoins: true });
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
  if (!now && T.pop !== null) { T.timer = null; T.waiting = true; return; }   // 식의 열 이름 목록이 열린 동안은 미룸
  T.waiting = false;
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
  } catch (e) {
    if (seq !== T.seq) return;
    for (const el of document.querySelectorAll("#tw-edit-slot .tw-expr-err, #tw-edit-slot .tw-eff, #tw-edit-slot .tw-err")) el.hidden = true;   // 지난 계산의 오류·효과 줄은 지금 식의 것이 아님
    err(e);
  } finally {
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
      `<span class="d${stepWarn(rep) ? " warn" : ""}">${esc(stepDelta(rep, prevSize(i)))}</span><button class="x" data-x="${i}" aria-label="단계 지우기">×</button></li>`;
    if (PHONE() && i === T.k && !T.fold) h += `<li class="tw-edit-li"></li>`;
  });
  $("tw-steps").innerHTML = h;
  const li = keep && T.editK === T.k ? document.querySelector("#tw-steps .tw-edit-li") : null;
  if (li) li.appendChild(keep);
}
const isTyping = (a) => !!(a && ((a.tagName === "INPUT" && a.type !== "checkbox") || a.tagName === "TEXTAREA"));
function typingInEditor() {                              // 고치기 칸에 글을 쓰는 중 (그 칸을 다시 그리면 커서가 빠짐)
  const a = document.activeElement;
  return isTyping(a) && !!a.closest(".tw-edit");
}
function refreshRows() {                                 // 단계 줄의 글·클래스만 고침 (목록을 다시 그리지 않음: 폰은 고치기 칸이 목록 안)
  const rows = document.querySelectorAll("#tw-steps li.tw-step");
  if (rows.length !== T.recipe.steps.length + 1) return renderSteps();
  const v = T.v, errAt = v.error && v.error.step !== null ? v.error.step + 1 : -1;
  T.recipe.steps.forEach((s, j) => {
    const i = j + 1, li = rows[i];
    li.querySelector(".s").textContent = stepSummary(s);
    li.querySelector(".d").textContent = stepDelta(v.steps[j], prevSize(i));
    li.querySelector(".d").classList.toggle("warn", stepWarn(v.steps[j]));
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
  const typing = isTyping(document.activeElement);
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
  } else if (s.op === "formula") {
    const ingroup = !!stepGroup(i);
    body = `<label class="tw-fld">새 열<input id="tw-expr-to" data-f="to" value="${esc(s.to ?? "")}" autocomplete="off"${String(s.to ?? "").trim() ? "" : ' class="bad"'}></label>` +
      `<div class="tw-fld">식<div class="tw-expr-box"><textarea id="tw-expr" class="tw-expr" data-f="expr" rows="3" spellcheck="false" autocapitalize="off" autocomplete="off">${esc(s.expr ?? "")}</textarea>` +
      `<ul class="tw-pop" id="tw-expr-pop" hidden></ul></div><div class="tw-expr-err" hidden></div></div>` +
      `<div class="tw-ins" id="tw-ins"><span class="ik">열</span><span class="iv">${cols.map((c) => `<button type="button" class="c" data-ic="${esc(c.name)}">${esc(c.name)}</button>`).join("")}</span>` +
      `<span class="ik">함수</span><span class="iv">${FN_CHIPS.map((f) => `<button type="button" data-if="${esc(f)}">${esc(f)}</button>`).join("")}</span>` +
      `<span class="ik">샘플</span><span class="iv">${SAMPLE_CHIPS.map((f) => `<button type="button" data-if="${esc(f)}"${ingroup ? "" : " disabled"}>${esc(f)}</button>`).join("")}</span></div>`;
  } else if (s.op === "summarize") {
    const by = s.by || stepGroup(i) || "", vc = cols.filter((c) => c.name !== by);
    const on = new Set((s.aggs || []).map((a) => `${a.how}|${a.col}`));
    const cc = (s.counts || [])[0] ? s.counts[0].col : "", cvals = cc ? countValues(i, cc) : null, picked = new Set((s.counts || []).map((c) => String(c.value)));
    body = `<label class="tw-fld">샘플${colSelect(cols, by, 'data-f="by"', false)}</label>` +
      `<div class="tw-fld">요약<div class="tw-aggwrap"><table class="tw-agg" id="tw-agg"><thead><tr><th></th>` +
      vc.map((c) => `<th data-col="${esc(c.name)}">${esc(c.name)}</th>`).join("") + `</tr></thead><tbody>` +
      SUM_HOWS.map(([h, l]) => `<tr><th data-how="${h}">${l}</th>` + vc.map((c) => c.kind === "text" && NUM_ONLY.has(h) ? `<td class="no">·</td>` :
        `<td><input type="checkbox" data-agg="${h}" data-ac="${esc(c.name)}"${on.has(`${h}|${c.name}`) ? " checked" : ""}></td>`).join("") + `</tr>`).join("") +
      `</tbody></table></div></div>` +
      `<div class="tw-fld">값 세기<select data-f="count_col">${opt("", "(없음)", !cc)}${vc.map((c) => opt(c.name, c.name, c.name === cc)).join("")}</select>` +
      (cc ? `<div class="tw-checks" id="tw-counts">` + (cvals || []).map((x) => `<label class="tw-check"><input type="checkbox" data-cv="${esc(x)}"${picked.has(x) ? " checked" : ""}> <code>${esc(blank(x))}</code></label>`).join("") + `</div>` : "") + `</div>`;
  } else if (s.op === "join") {
    const r = joinInfo(i, s);
    body = `<div class="tw-fld">표<div class="tw-file">${fileName(s, r)}${filePick(s, r)}</div></div>`;
    if (s.file && r) {
      const L = s.left_on || [], R = s.right_on || [], keys = new Set(R), names = cols.map((c) => c.name);
      const taken = new Set(names), getCols = (s.cols && s.cols.length ? s.cols : r.names.filter((n) => !keys.has(n)));
      body += `<div class="tw-fld">키<div class="tw-pairs tw-pairs-x eq">` + L.map((a, j) =>
        `${colSelect(cols, a, `data-jl="${j}"`, false)}<span>=</span><select data-jr="${j}">${r.names.map((n) => opt(n, n, n === R[j])).join("")}</select>` +
        `<button type="button" class="x" data-jdel="${j}"${L.length < 2 ? " disabled" : ""} aria-label="짝 빼기">×</button>`).join("") + `</div></div>` +
        `<div class="row tw-row"><button type="button" data-jadd="1">＋ 키</button></div>` +
        `<div class="tw-fld">${seg('data-f="how"', [["left", "모두 남김"], ["inner", "둘 다 있는 것만"]], s.how || "left")}</div>` +
        `<div class="tw-fld">가져올 열<div class="tw-checks" data-f="cols">` + r.names.filter((n) => !keys.has(n)).map((n) => {
          let to = n;
          for (let k = 2; taken.has(to); k++) to = `${n}_${k}`;
          if (getCols.includes(n)) taken.add(to);
          return `<label class="tw-check"><input type="checkbox" data-jc="${esc(n)}"${getCols.includes(n) ? " checked" : ""}> <code>${esc(n)}</code>${to !== n && getCols.includes(n) ? `<span class="tw-new">→ ${esc(to)}</span>` : ""}</label>`;
        }).join("") + `</div></div>`;
    }
  } else if (s.op === "stack") {
    const r = joinInfo(i, s), on = !!s.source;
    body = `<div class="tw-fld">표<div class="tw-file">${fileName(s, r)}${filePick(s, r)}</div></div>` +
      `<div class="tw-fld"><label class="tw-check"><input type="checkbox" data-f="src_on"${on ? " checked" : ""}> 파일 이름 열</label>` +
      (on ? `<input data-f="source" value="${esc(s.source)}"${String(s.source).trim() ? "" : ' class="bad"'}>` : "") + `</div>`;
  } else if (s.op === "datetime") {
    const parts = new Set(s.parts || []), others = cols.filter((c) => c.name !== s.col);
    body = `<label class="tw-fld">열${colSelect(cols, s.col, 'data-f="col"', false)}</label>` +
      `<label class="tw-fld">형식<input data-f="format" value="${esc(s.format ?? "")}" placeholder="자동" spellcheck="false" autocomplete="off"></label>` +
      `<div class="tw-fld">새 열<div class="tw-checks">` + DT_PARTS.map(([p, l]) =>
        `<label class="tw-check"><input type="checkbox" data-dp="${p}"${parts.has(p) ? " checked" : ""}> ${l}</label>`).join("") + `</div></div>` +
      `<div class="tw-fld">빼기<div class="tw-cond"><select data-f="minus">${opt("", "(없음)", !s.minus)}${others.map((c) => opt(c.name, c.name, c.name === s.minus)).join("")}</select>` +
      (s.minus ? seg('data-f="unit"', [["s", "초"], ["d", "일"]], s.unit || "s") : "") + `</div></div>`;
  } else if (s.op === "melt") {
    const names = cols.map((c) => c.name), roles = meltRoles(names, s), left = names.filter((n, j) => roles[j] === "keep");
    const RN = { keep: "그대로", melt: "늘어놓기", skip: "뺌" };
    body = `<div class="tw-fld">열<div class="tw-roles" id="tw-roles">` + roleGroups(cols, roles).map(([a, b]) =>
      `<button type="button" class="role r-${roles[a]}" data-ma="${a}" data-mb="${b}"><span>${esc(b > a ? `${names[a]} … ${names[b]} · ${b - a + 1}열` : names[a])}</span> <b>${RN[roles[a]]}</b></button>`).join("") + `</div></div>` +
      `<div class="tw-two"><label class="tw-fld">이름 열<input data-f="name_col" value="${esc(s.name_col ?? "열")}"${left.includes(s.name_col || "열") ? ' class="bad"' : ""}></label>` +
      `<label class="tw-fld">값 열<input data-f="value_col" value="${esc(s.value_col ?? "값")}"${left.includes(s.value_col || "값") ? ' class="bad"' : ""}></label></div>`;
  } else if (s.op === "pivot") {
    const idx = new Set(s.index || []), vkind = (cols.find((c) => c.name === s.values) || {}).kind;
    body = `<div class="tw-fld">행<div class="tw-checks" data-f="index">` + cols.map((c) =>
      `<label class="tw-check"><input type="checkbox" data-pi="${esc(c.name)}"${idx.has(c.name) ? " checked" : ""}> <code>${esc(c.name)}</code></label>`).join("") + `</div></div>` +
      `<div class="tw-two"><label class="tw-fld">열 이름${colSelect(cols, s.columns, 'data-f="columns"', false)}</label>` +
      `<label class="tw-fld">값${colSelect(cols, s.values, 'data-f="values"', false)}</label></div>` +
      `<div class="tw-fld">겹치면${seg('data-f="agg"', PIVOT_AGGS.map(([k, l]) => [k, l, vkind === "text" && (k === "mean" || k === "sum")]), s.agg || "first")}</div>`;
  }
  slot.innerHTML = `<div class="tw-edit" id="tw-edit"><h3><span class="n">${i}</span>${KIND[s.op]}</h3><div class="tw-err" hidden></div>${body}` +
    `<div class="tw-eff" hidden></div><div class="tw-edit-foot"><button type="button" data-mv="-1" aria-label="위로"${i < 2 ? " disabled" : ""}>↑</button>` +
    `<button type="button" data-mv="1" aria-label="아래로"${i >= T.recipe.steps.length ? " disabled" : ""}>↓</button><span class="grow"></span>` +
    `<button type="button" class="ghost danger" data-del="1">단계 지우기</button></div></div>`;
  updateEff(slot.querySelector(".tw-edit"));
}
function fileName(s, r) {                                // 잇기·아래에 붙이기: 고른 표 이름 · 크기
  return s.file ? `<span class="fn">${esc(String(s.file).split(/[\\/]/).pop())}${r ? ` <i>· ${num(r.n_rows)}행 × ${num(r.names.length)}열</i>` : ""}</span>` : "";
}
function filePick(s, r) {
  return WEB ? `<button type="button" id="tw-join-pick">표 고르기</button>`
    : `<input id="tw-join-path" class="path" value="${esc(s.file && !r ? s.file : "")}" placeholder="C:\\data\\표.csv" spellcheck="false"><button type="button" id="tw-join-open">열기</button>`;
}
function updateEff(box) {                                // 고치기 칸의 오류 줄·효과 줄
  const v = T.v, i = T.k, s = T.recipe.steps[i - 1], rep = v.steps[i - 1], e = box.querySelector(".tw-err"), f = box.querySelector(".tw-eff");
  const bad = v.error && v.error.step === i - 1 ? v.error : null;
  const xe = box.querySelector(".tw-expr-err"), ta = box.querySelector("#tw-expr");
  const atExpr = !!(bad && xe && bad.pos !== undefined && bad.pos !== null && T.pop === null);
  e.hidden = !bad || atExpr || (!!xe && T.pop !== null);
  e.textContent = bad ? bad.message : "";
  if (xe) {                                              // 식: 틀린 자리에 물결 밑줄 (목록이 열린 동안은 미룸)
    xe.hidden = !atExpr;
    if (ta) ta.classList.toggle("bad", !!bad && T.pop === null);
    if (atExpr) {
      const ex = String(s.expr ?? ""), a = cpToUnit(ex, bad.pos), b = Math.max(a + 1, cpToUnit(ex, bad.end ?? bad.pos + 1));
      xe.innerHTML = esc(ex.slice(0, a)) + `<mark>${a >= ex.length ? "␣" : esc(ex.slice(a, b))}</mark>` + esc(ex.slice(b)) + `<b>${esc(bad.message)}</b>`;
    }
    const to = box.querySelector("#tw-expr-to");
    if (to) to.classList.toggle("bad", !String(s.to ?? "").trim());
  }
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
    else if (s.op === "formula") {
      const c = (v.cols || []).find((q) => q.name === s.to);
      t = rep.added && rep.added.length ? `새 열 <b>${esc(s.to)}</b>` : `${esc(s.to)} 바꿈 · 바뀐 칸 <b>${num(rep.changed)}</b>`;
      if (c) t += ` · ${c.kind === "number" ? "수" : "글"} · 빈 <b>${num(c.empty)}</b>`;
    } else if ((s.op === "join" || s.op === "stack") && !s.file) t = "";
    else if (s.op === "summarize") t = `샘플 ${num(rep.n_rows)} → <b>${num(rep.n_rows)}</b>행 · ${num(prev.n_cols)}열 → <b>${num(rep.n_cols)}</b>열`;
    else if (SHAPE.has(s.op)) {
      t = `${num(prev.n_rows)}행 → <b>${num(rep.n_rows)}</b>행 · ${num(prev.n_cols)}열 → <b>${num(rep.n_cols)}</b>열`;
      if (s.op === "pivot" && rep.n_cols - (s.index || []).length > 500) t += `<span class="tw-warn">새 열 ${num(rep.n_cols - (s.index || []).length)}</span>`;
    }
    for (const w of rep.warnings || []) t += `<span class="tw-warn">${esc(w)}</span>`;
  }
  f.hidden = !t;
  f.innerHTML = t;
}
function stepGroup(i) {                                  // i번 단계에 들어갈 때의 샘플 번호 열 (요약·모양 바꾸기 뒤는 없음)
  const g = T.v.groups;
  return g && i - 1 < g.length && T.v.steps[i - 2] !== null ? g[i - 1] : followName(T.recipe.group, T.recipe.steps.slice(0, i - 1));
}
function countValues(i, col) {                           // 값 세기: 그 열의 값 (빈 칸이 있으면 "" 포함, 50가지까지)
  const pk = JSON.stringify([T.recipe.steps.slice(0, i - 1), T.recipe.group, col]);
  const p = T.profiles[pk];
  if (p === undefined) {
    T.profiles[pk] = null;
    TA("profile", { k: i - 1, cols: [col] }).then((r) => { T.profiles[pk] = r; if (T.k === i) renderEditor(true); }).catch(() => {});
    return null;
  }
  const c = p && p.columns[0];
  if (!c || !c.values) return [];
  return c.values.map((x) => x[0]).slice(0, 50).concat(c.empty ? [""] : []);
}
async function countValuesNow(i, col) {                  // 값 세기 열을 바꿀 때: 값을 받아서
  const pk = JSON.stringify([T.recipe.steps.slice(0, i - 1), T.recipe.group, col]);
  if (!T.profiles[pk]) T.profiles[pk] = await TA("profile", { k: i - 1, cols: [col] });
  return countValues(i, col) || [];
}
function joinInfo(i, s) {                                // 붙일 표의 열 이름·행 수 (받아 둔 것, 없으면 받으러 감)
  if (!s.file) return null;
  const key = JSON.stringify([s.file, s.sheet || null]);
  const r = T.rights[key];
  if (r === undefined) {
    T.rights[key] = null;
    TA("right", { file: s.file, sheet: s.sheet || null }).then((x) => { T.rights[key] = x; if (T.k === i) renderEditor(); })
      .catch((e) => { delete T.rights[key]; if (T.k === i) { const el = document.querySelector("#tw-edit .tw-err"); if (el) { el.hidden = false; el.textContent = e.message || String(e); } } });
    return null;
  }
  return r;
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
function lineColor(n) {                                  // 색은 원본 열에 묶음 (식 등으로 새로 생긴 열은 그다음 색)
  const o = origin(n);
  let j = T.v.orig.names.indexOf(o);
  if (j < 0) { if (T.extra[o] === undefined) T.extra[o] = Object.keys(T.extra).length; j = T.v.orig.names.length + T.extra[o]; }
  return LINE_COLORS[j % LINE_COLORS.length];
}
function renderGraph() {
  const box = $("tw-graph-box"), v = T.v;
  if (!v.group || !v.samples.length) { box.innerHTML = ""; box.hidden = true; return; }
  box.hidden = false;
  const sr = T.series, idx = Math.max(0, v.samples.indexOf(T.key));
  const numCols = sr ? sr.columns.filter((c) => c.kind === "number" && c.name !== v.state).map((c) => c.name) : [];
  if (numCols.length && (!T.showCols || !numCols.some((n) => T.showCols.has(origin(n))))) T.showCols = new Set(numCols.slice(0, 3).map(origin));
  if (!T.showCols) T.showCols = new Set();
  if (T.seen && sr) for (const n of numCols) if (!T.seen.has(origin(n)) && !T.v.orig.names.includes(origin(n))) T.showCols.add(origin(n));   // 새로 만든 열: 처음부터 보임
  if (sr) { T.seen = T.seen || new Set(); for (const n of numCols) T.seen.add(origin(n)); }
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
const MAX_SHOW_COLS = 200;                               // 긴 → 넓은으로 열이 수천 개: 미리보기는 앞 200열만
function renderTable() {
  const v = T.v, p = v.page, kinds = {}, grp = v.group;
  for (const c of v.cols) kinds[c.name] = c;
  const rep = v.k > 0 ? v.steps[v.k - 1] : null, fresh = new Set(rep && rep.added ? rep.added : []);
  const shown = Math.min(p.names.length, MAX_SHOW_COLS), more = p.names.length - shown;
  $("tw-mode").hidden = !grp;
  if (grp) $("tw-mode").innerHTML = [["sample", `${grp} ${T.key ?? ""}`], ["all", "전체"]].map(([m, l]) =>
    `<button type="button" data-mode="${m}"${T.mode === m ? ' class="on"' : ""}>${esc(l)}</button>`).join("");
  $("tw-key").innerHTML = v.k > 0 && v.changed ? `<i style="background:var(--warn-bg);border:1px solid var(--warn)"></i>${v.k}단계에서 바뀜 ${num(v.changed)}` : "";
  const marks = new Set((p.marks || []).map(([r, c]) => r + "," + c));
  let h = `<thead><tr><th class="rn"></th>` + p.names.slice(0, shown).map((n) => {
    const c = kinds[n] || { kind: "text", empty: 0 };
    const badge = n === grp ? ` <span class="badge">샘플</span>` : n === v.state ? ` <span class="badge">상태</span>` : "";
    const cls = [n === T.sel ? "sel" : "", fresh.has(n) && v.steps[v.k - 1].op !== "pivot" ? "new" : ""].filter(Boolean).join(" ");
    return `<th data-col="${esc(n)}"${cls ? ` class="${cls}"` : ""}><span class="cn">${esc(n)}${badge}</span><span class="cm">${c.kind === "number" ? "수" : "글"} · ` +
      (c.empty ? `<span class="blank">빈 ${num(c.empty)}</span>` : "빈 0") + `</span></th>`;
  }).join("") + (more > 0 ? `<th class="tw-more">… ${num(more)}열</th>` : "") + `</tr></thead><tbody>`;
  if (!p.rows.length) h += `<tr><td class="tw-zero" colspan="${shown + 1}">0행</td></tr>`;
  p.rows.forEach((row, r) => {
    const hl = T.hl !== null && T.mode === "sample" && p.start + r === T.hl;
    h += `<tr${hl ? ' class="hl"' : ""}><td class="rn">${num(p.rn[r])}</td>` + row.slice(0, shown).map((x, j) => {
      const n = p.names[j], cls = [(kinds[n] || {}).kind === "number" ? "" : "txt", x === "" ? "na" : "", marks.has(r + "," + j) ? "chg" : "", n === T.sel ? "colsel" : ""].filter(Boolean).join(" ");
      return `<td${cls ? ` class="${cls}"` : ""}>${esc(x)}</td>`;
    }).join("") + (more > 0 ? `<td class="tw-more"></td>` : "") + `</tr>`;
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
        ["formula", "식으로 새 열"],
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
async function addStep(op, col) {
  const v = T.v, here = v.k === T.k ? v.cols : inCols(T.k + 1);
  const group = stepGroup(T.k + 1);
  const st = defaultStep(op, col, here, group, T.recipe.steps.slice(0, T.k).filter((x) => x.op === "melt").pop());
  if (op === "summarize" && v.k === T.k && v.state && here.some((c) => c.name === v.state) && v.state !== st.by) {   // 값 세기: 그래프 상태 열의 값마다
    try { st.counts = (await countValuesNow(T.k + 1, v.state)).filter((x) => x !== "").map((x) => ({ col: v.state, value: x })); } catch (e) { /* 값 세기 없이 */ }
  }
  remember();
  if (op === "melt" && !group && !T.recipe.group && st.id_cols.length && !T.recipe.steps.slice(0, T.k).some((x) => ["summarize", "melt", "pivot"].includes(x.op))) {   // 샘플 번호 열이 없으면 그대로 둘 첫 열로 (그래프가 바로 그려지게)
    const o = originName(st.id_cols[0], T.recipe.steps.slice(0, T.k));
    if (v.orig.names.includes(o)) T.recipe.group = o;
  }
  T.recipe.steps.splice(T.k, 0, st);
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
      if (f === "agg") return edit((x) => { x.agg = val; }, "", true);
      if (f === "unit") return edit((x) => { x.unit = val; }, "", true);
    }
    if (b.dataset.ic !== undefined || b.dataset.if !== undefined) return insertChip(b);
    if (b.id === "tw-join-pick") return pickJoin();
    if (b.id === "tw-join-open") return openJoinPath();
    if (b.dataset.jadd) return edit((x) => { x.left_on = (x.left_on || []).concat([inCols(T.k)[0].name]); x.right_on = (x.right_on || []).concat([(joinInfo(T.k, x) || { names: [""] }).names[0]]); }, "", true);
    if (b.dataset.jdel !== undefined) return edit((x) => { const j = Number(b.dataset.jdel); x.left_on = x.left_on.filter((_, q) => q !== j); x.right_on = x.right_on.filter((_, q) => q !== j); }, "", true);
    if (b.dataset.ma !== undefined) return cycleMelt(Number(b.dataset.ma), Number(b.dataset.mb), e.shiftKey);
    if (b.dataset.padd) return edit((x) => { x.pairs = pairsOf(x).concat([["", ""]]); delete x.from; delete x.to; }, "", true);
    if (b.dataset.pdel !== undefined) return edit((x) => { x.pairs = pairsOf(x).filter((_, j) => j !== Number(b.dataset.pdel)); delete x.from; delete x.to; }, "", true);
    if (b.dataset.sadd) return edit((x) => { const used = x.by.map((q) => q.col); const c = inCols(T.k).find((q) => !used.includes(q.name)); x.by.push({ col: c ? c.name : used[0], desc: false }); }, "", true);
    if (b.dataset.sdel !== undefined) return edit((x) => { x.by.splice(Number(b.dataset.sdel), 1); }, "", true);
    return;
  }
  if (e.type === "click") {
    const th = t.closest("#tw-agg th[data-col], #tw-agg th[data-how]");
    if (th) return toggleAgg(th);
    const li = t.closest("#tw-expr-pop li[data-pj]");
    if (li) return pickPop(Number(li.dataset.pj));
    return;
  }
  const f = t.dataset.f;
  const typing = isTyping(t);
  if (e.type === "input" && !typing) return;
  if (e.type === "change" && typing) return;
  if (t.dataset.drop !== undefined) return edit((x) => { const c = new Set(colsOf(x)); if (t.checked) c.add(t.dataset.drop); else c.delete(t.dataset.drop);
    x.cols = inCols(T.k).map((q) => q.name).filter((n) => c.has(n)); }, "", true);
  if (t.dataset.rn !== undefined) return editRename(t);
  if (f === "col") return edit((x) => { if (x.op === "filter" || x.op === "datetime") x.col = t.value; else x.cols = [t.value]; }, "", true);
  if (f === "format") return edit((x) => { x.format = t.value; }, "fmt" + T.k, false);
  if (t.dataset.dp !== undefined) return edit((x) => { const on = new Set(x.parts || []); if (t.checked) on.add(t.dataset.dp); else on.delete(t.dataset.dp);
    x.parts = DT_PARTS.map(([p]) => p).filter((p) => on.has(p)); }, "", true);
  if (f === "minus") return edit((x) => { x.minus = t.value || null; x.unit = x.unit || "s"; }, "", true);
  if (f === "src_on") return edit((x) => { x.source = t.checked ? x.source || "파일" : ""; }, "", true);
  if (f === "source") return edit((x) => { x.source = t.value; }, "src" + T.k, false);
  if (f === "value") return edit((x) => { x.value = t.value; }, "v" + T.k, false);
  if (f === "per_sample") return edit((x) => { x.per_sample = t.checked; }, "", true);
  if (f === "cmp") return edit((x) => { x.cmp = t.value; if (x.cmp !== "empty" && x.cmp !== "not_empty" && x.value === undefined) x.value = ""; }, "", true);
  if (t.dataset.pf !== undefined) return edit((x) => { const p = pairsOf(x); p[Number(t.dataset.pf)][0] = t.value; x.pairs = p; delete x.from; delete x.to; }, "pf" + T.k, !typing);
  if (t.dataset.pt !== undefined) return edit((x) => { const p = pairsOf(x); p[Number(t.dataset.pt)][1] = t.value; x.pairs = p; delete x.from; delete x.to; }, "pt" + T.k, false);
  if (t.dataset.sc !== undefined) return edit((x) => { x.by[Number(t.dataset.sc)].col = t.value; }, "", true);
  if (f === "to" && s.op === "formula") return edit((x) => { x.to = t.value; }, "to" + T.k, false);
  if (f === "expr") return editExpr(t);
  if (f === "by") return edit((x) => { x.by = t.value; x.aggs = (x.aggs || []).filter((a) => a.col !== t.value); x.counts = (x.counts || []).filter((c) => c.col !== t.value); }, "", true);
  if (t.dataset.agg !== undefined) return setAggs((on) => { const k = `${t.dataset.agg}|${t.dataset.ac}`; if (t.checked) on.add(k); else on.delete(k); });
  if (f === "count_col") return setCountCol(t.value);
  if (t.dataset.cv !== undefined) return edit((x) => {
    const col = x.counts[0].col, have = new Set(x.counts.map((c) => String(c.value)));
    if (t.checked) have.add(t.dataset.cv); else have.delete(t.dataset.cv);
    const order = countValues(T.k, col) || [...have];
    x.counts = order.filter((v) => have.has(v)).map((v) => ({ col, value: v }));
    if (!x.counts.length) x.counts = [{ col, value: t.dataset.cv }];
  }, "", true);
  if (t.dataset.jl !== undefined) return edit((x) => { x.left_on[Number(t.dataset.jl)] = t.value; }, "", true);
  if (t.dataset.jr !== undefined) return edit((x) => { x.right_on[Number(t.dataset.jr)] = t.value; delete x.cols; }, "", true);
  if (t.dataset.jc !== undefined) return edit((x) => {
    const r = joinInfo(T.k, x), keys = new Set(x.right_on || []);
    const all = r ? r.names.filter((n) => !keys.has(n)) : [], have = new Set(x.cols && x.cols.length ? x.cols : all);
    if (t.checked) have.add(t.dataset.jc); else if (have.size > 1) have.delete(t.dataset.jc);
    x.cols = all.filter((n) => have.has(n));
    if (x.cols.length === all.length) delete x.cols;
  }, "", true);
  if (f === "name_col" || f === "value_col") return edit((x) => { x[f] = t.value; }, f + T.k, false);
  if (t.dataset.pi !== undefined) return edit((x) => {
    const have = new Set(x.index || []);
    if (t.checked) have.add(t.dataset.pi); else if (have.size > 1) have.delete(t.dataset.pi);
    x.index = inCols(T.k).map((q) => q.name).filter((n) => have.has(n));
  }, "", true);
  if (f === "columns" || f === "values") return edit((x) => {
    x[f] = t.value;
    if (f === "values" && (inCols(T.k).find((q) => q.name === t.value) || {}).kind === "text" && (x.agg === "mean" || x.agg === "sum")) x.agg = "first";
  }, "", true);
}
function setAggs(fn) {                                   // 요약 격자: 켠 칸 → aggs (열 순서 · 방법 순서)
  edit((x) => {
    const on = new Set((x.aggs || []).map((a) => `${a.how}|${a.col}`));
    fn(on, x);
    const by = x.by || stepGroup(T.k);
    x.aggs = inCols(T.k).filter((c) => c.name !== by).flatMap((c) => SUM_HOWS.filter(([h]) => on.has(`${h}|${c.name}`) &&
      !(c.kind === "text" && NUM_ONLY.has(h))).map(([h]) => ({ col: c.name, how: h })));
  }, "", true);
}
function toggleAgg(th) {                                 // 열 이름·방법 이름: 그 칸·줄을 모두 켜기/끄기
  const sel = th.dataset.col !== undefined ? `#tw-agg input[data-ac="${CSS.escape(th.dataset.col)}"]` : `#tw-agg input[data-agg="${th.dataset.how}"]`;
  const boxes = [...document.querySelectorAll(sel)];
  if (!boxes.length) return;
  const all = boxes.every((b) => b.checked);
  setAggs((on) => { for (const b of boxes) { const k = `${b.dataset.agg}|${b.dataset.ac}`; if (all) on.delete(k); else on.add(k); } });
}
async function setCountCol(col) {
  const i = T.k;
  let vals = [];
  if (col) { try { vals = (await countValuesNow(i, col)).filter((x) => x !== ""); } catch (e) { return err(e); } }
  if (T.k !== i) return;
  edit((x) => { x.counts = col ? (vals.length ? vals : [""]).map((v) => ({ col, value: v })) : []; }, "", true);
}
function cycleMelt(a, z, range) {                        // 넓은 → 긴 칩: 그대로 → 늘어놓기 → 뺌 (Shift: 앞에 누른 칩부터)
  const names = inCols(T.k).map((c) => c.name);
  edit((x) => {
    const roles = meltRoles(names, x), next = ROLE_NEXT[roles[a]];
    let lo = a, hi = z;
    if (range && T.meltLast !== undefined && T.meltLast !== null) { lo = Math.min(lo, T.meltLast); hi = Math.max(hi, T.meltLast); }
    for (let j = lo; j <= hi; j++) roles[j] = next;
    x.id_cols = names.filter((_, j) => roles[j] === "keep");
    x.value_cols = names.filter((_, j) => roles[j] === "melt");
  }, "", true);
  T.meltLast = a;
}
function insertChip(b) {                                 // 넣기 칩: 커서 자리에 (식 칸 포커스는 그대로)
  const ta = $("tw-expr");
  if (!ta) return;
  const isCol = b.dataset.ic !== undefined;
  const r = chipInsert(ta.value, ta.selectionStart, ta.selectionEnd, isCol ? b.dataset.ic : b.dataset.if, isCol);
  ta.value = r.text;
  ta.focus();
  ta.setSelectionRange(r.caret, r.caret);
  closePop();
  editExpr(ta);
}
function editExpr(ta) {
  edit((x) => { x.expr = ta.value; }, "ex" + T.k, false);
  openPop(ta);
}
// 식 칸의 열 이름·함수 이름 목록 (`[` 뒤, 또는 두 글자 넘는 낱말)
function openPop(ta) {
  const pop = $("tw-expr-pop");
  if (!pop) return;
  const ctx = ta.selectionStart === ta.selectionEnd ? exprContext(ta.value, ta.selectionStart) : null;
  const items = popItems(ctx, inCols(T.k), !!stepGroup(T.k));
  if (!items.length) return closePop();
  const keep = T.pop !== null && T.pop.ctx.kind === ctx.kind;
  T.pop = { ctx, items, at: keep ? Math.min(T.pop.at, items.length - 1) : 0 };
  drawPop();
}
function drawPop() {
  const pop = $("tw-expr-pop");
  if (!pop || !T.pop) return;
  pop.innerHTML = T.pop.items.map((it, j) => `<li data-pj="${j}"${j === T.pop.at ? ' class="on"' : ""}>${esc(it.label)}${it.kind ? ` <i>${it.kind}</i>` : ""}</li>`).join("");
  pop.hidden = false;
  const on = pop.querySelector("li.on");
  if (on && on.scrollIntoView) on.scrollIntoView({ block: "nearest" });
}
function closePop() {
  const was = T.pop !== null;
  T.pop = null;
  const pop = $("tw-expr-pop");
  if (pop) { pop.hidden = true; pop.innerHTML = ""; }
  if (was && T.waiting) compute(false);                  // 미뤄 둔 계산
}
function pickPop(j) {
  const ta = $("tw-expr");
  if (!ta || !T.pop) return;
  const r = popInsert(ta.value, T.pop.ctx, ta.selectionStart, T.pop.items[j]);
  ta.value = r.text;
  ta.focus();
  ta.setSelectionRange(r.caret, r.caret);
  T.pop = null;
  $("tw-expr-pop").hidden = true;
  edit((x) => { x.expr = ta.value; }, "ex" + T.k, false);
  openPop(ta);                                           // 함수를 넣었으면 그 안에서 다시 [
  if (T.pop === null && T.waiting) compute(false);
}
function onExprKey(e) {
  const ta = e.target;
  if (ta.id !== "tw-expr") return;
  if (T.pop) {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      T.pop.at = (T.pop.at + (e.key === "ArrowDown" ? 1 : -1) + T.pop.items.length) % T.pop.items.length;
      return drawPop();
    }
    if (e.key === "Enter" || e.key === "Tab") { e.preventDefault(); return pickPop(T.pop.at); }
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); return closePop(); }
  }
  if (e.key === "Enter" && !e.shiftKey) e.preventDefault();   // 식은 한 줄 (Shift+Enter만 줄바꿈)
}
async function pickJoin() {                              // 웹: 붙일 표 → 원본과 같은 폴더의 j/ 아래 사본 (레시피에는 j/이름: 다시 열어도 같은 자리)
  const files = await W().pick({ accept: ".csv,.tsv,.txt,.xlsx,.xlsm" });
  const f = files && files[0];
  if (!f) return;
  if (!/\.(csv|tsv|txt|xlsx|xlsm)$/i.test(f.name)) return LB().showMessage(`표 파일이 아님: ${f.name}`, "CSV나 엑셀(.xlsx) 파일을 고르세요");
  const bytes = new Uint8Array(await f.arrayBuffer());
  const name = "j/" + f.name.replace(/[\\/]/g, "_");
  W().writeNear(T.v.path, name, bytes);
  T.joins[name] = bytes;
  setJoinFile(name);
}
function openJoinPath() {                                // 설치형: 경로 칸
  const p = ($("tw-join-path").value || "").trim().replace(/^["']|["']$/g, "");
  if (!p) return LB().showMessage("붙일 표 파일 경로를 넣으세요", "예: C:\\data\\정답.csv");
  setJoinFile(p);
}
async function setJoinFile(file) {                       // 고른 표의 열을 받아 키 짝 처음 값 (이쪽 샘플 번호 열 = 저쪽의 같은 이름 열)
  const i = T.k;
  let r;
  try { r = await TA("right", { file }); } catch (e) { return err(e); }
  T.rights[JSON.stringify([r.file, null])] = r;
  if (T.k !== i) return;
  if (T.recipe.steps[i - 1].op === "stack") return edit((x) => { x.file = r.file; delete x.sheet; delete x.file_rel; }, "", true);
  const names = inCols(i).map((c) => c.name);
  const left = stepGroup(i) || names[0];
  const same = names.filter((n) => r.names.includes(n));
  const lk = same.includes(left) ? left : same[0] || left;
  const rk = r.names.includes(lk) ? lk : r.names[0];
  edit((x) => { x.file = r.file; delete x.sheet; delete x.cols; delete x.file_rel; x.left_on = [lk]; x.right_on = [rk]; x.how = x.how || "left"; }, "", true);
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
  a.className = "btn-link"; a.href = href; a.target = "_blank"; a.textContent = "② 데이터에서 쓰기 ↗";
  return a;
}
function uniqueName(name, taken) {                     // 겹치면 'name (2)', 'name (3)'…
  const has = new Set(taken);
  if (!has.has(name)) return name;
  for (let k = 2; ; k++) if (!has.has(`${name} (${k})`)) return `${name} (${k})`;
}
async function saveWeb() {
  const ST = window.DLStore.labels, base = stem(T.srcName || T.v.name);
  const r = await TA("save", { out: W().tableFile(base + "_다듬음.csv") });
  const out = W().readFile(r.path);
  const meta = { kind: "tablework", steps: r.steps, rows: r.rows, cols: r.cols, samples: r.samples, group: r.group, state: r.state, file: T.srcName || T.v.name,
    task: r.task || null, target: r.target || null };
  if ($("lab-save")) $("lab-save").textContent = "저장 중…";
  if (T.rec && !(await ST.list()).some((x) => x.id === T.rec.id)) T.rec = null;   // 그 사이 '내 작업'에서 지움: 새로
  if (!T.rec) {                                          // 같은 원본으로 또 만들면 이름 뒤에 (2), (3)…
    const p = await ST.create(uniqueName(`${base} · 다듬기`, (await ST.list()).map((x) => x.name)));
    T.rec = { id: p.id, name: p.name }; T.needData = true;
  }
  const joins = {};                                      // 잇는 표 사본 (같은 표를 두 번 이어도 하나)
  for (const f of (await TA("attached")).files) if (f.exists && !joins[f.file]) joins[f.file] = W().readFile(f.path);
  const rec = { work: r.work, meta, out, joins };
  if (T.needData) rec.data = T.srcBytes;
  await ST.save(T.rec.id, rec);
  T.needData = false;
  T.dirty = false; T.savedAt = "저장됨 " + hhmm(); T.savedKey = recipeKey(T.recipe);
  if (window.DLLabels && window.DLLabels.render) window.DLLabels.render();
}
async function pandasCode() {                            // 레시피 → pandas 코드 (<원본 이름>_recipe.py)
  await flush();
  try {
    const r = await TA("pandas");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([r.code], { type: "text/x-python" }));
    a.download = r.name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
  } catch (e) { err(e); }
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
  $("tw-pandas").onclick = pandasCode;
  $("tw-group").onchange = () => { remember(); T.recipe.group = $("tw-group").value || null; T.key = null; compute(true); };
  $("tw-sheet").onchange = async () => {
    try { T.v = await TA("sheet", { sheet: $("tw-sheet").value, k: T.k, n: PAGE }); T.recipe = clone(T.v.recipe); T.dirty = true; T.profiles = {}; afterView(); }
    catch (e) { err(e); }
  };
  $("tw-add").onclick = () => { const k = $("tw-kinds"); k.hidden = !k.hidden; };
  $("tw-kinds").innerHTML = KINDS.map(([op, l], j) => (j === KIND_SEP ? `<span class="tw-kinds-sep"></span>` : "") +
    `<button type="button" data-op="${op}">${l}</button>`).join("");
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
    box.addEventListener("focusout", (e) => {
      if (e.target.dataset && e.target.dataset.rn !== undefined) T.base = null;
      if (e.target.id === "tw-expr") closePop();
    });
    box.addEventListener("keydown", onExprKey);
    box.addEventListener("pointerdown", (e) => {          // 넣기 칩·목록: 식 칸 포커스를 잃지 않게 (폰 자판이 내려가지 않게)
      if (e.target.closest("#tw-ins button, #tw-expr-pop li")) e.preventDefault();
    });
    box.addEventListener("click", (e) => { if (e.target.id === "tw-expr") openPop(e.target); });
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
    const field = tag === "INPUT" || tag === "TEXTAREA";
    if (ctrl && (e.key === "z" || e.key === "Z") && !field) { e.preventDefault(); return e.shiftKey ? redo() : undo(); }
    if (ctrl && (e.key === "y" || e.key === "Y") && !field) { e.preventDefault(); return redo(); }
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
