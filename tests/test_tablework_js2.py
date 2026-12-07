"""표 다듬기 2단계 화면(static/tablework.js)의 순수 함수를 Python(tablework.py·tablexpr.py)과 맞춤:
식 안의 이름 바꾸기, 오류 위치 단위(코드 포인트 → UTF-16), 단계 요약, 새 단계 기본값, 식 칸 돕기(목록·칩)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import blocklearning
from blocklearning import tablework as tw
from blocklearning import tablexpr as tx
from blocklearning.data import DataError

TW = Path(blocklearning.__file__).parent / "static" / "tablework.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")


def _run(js: str):
    code = f"const T = require({json.dumps(str(TW))});\nconst out = (() => {{ {js} }})();\nprocess.stdout.write(JSON.stringify(out));"
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


J = lambda x: json.dumps(x, ensure_ascii=False)


def test_function_names_match_python():
    assert set(_run("return T.FUNC_NAMES;")) == set(tx.FUNCS)
    assert [h for h, _ in _run("return T.SUM_HOWS;")] and {h for h, _ in _run("return T.SUM_HOWS;")} == set(tw.SUMMARY_HOWS)


@pytest.mark.parametrize("expr,old,new", [
    ("diff([sensor]) + sensor * 2", "sensor", "센서 값"),
    ("[온도] - lag(온도, 2)", "온도", "temp"),
    ("if(state = 'A', [run_id], 0)", "state", "상태"),
    ("count() + row() + [count]", "count", "n"),             # 함수 이름은 그대로, [count] 열만
    ("min(a, b) and not a", "a", "and"),                      # 키워드가 되는 새 이름은 [ ]로
    ("x +", "x", "y"),                                        # 덜 쓴 식도 이름은 바꿈
    ("[x", "x", "y"),                                         # 못 읽는 식은 그대로
])
def test_expr_rename_matches_python(expr, old, new):
    assert _run(f"return T.exprRename({J(expr)}, {J(old)}, {J(new)});") == tx.rename(expr, old, new)


@pytest.mark.parametrize("name", ["sensor", "센서", "a b", "and", "round", "x1", "1x", "온도_2"])
def test_col_text_matches_python(name):
    assert _run(f"return T.colText({J(name)});") == tx.col_text(name)


@pytest.mark.parametrize("names,expr", [
    (["온도 값"], "[온도 값] + [없는 열]"),
    (["😀a"], "[😀a] * 2 + [b😀]"),
    (["x"], "rolling_mean([x], 5) - lag([x]"),
    (["😀"], "[😀] + (1"),
])
def test_error_position_units_match(names, expr):
    """Python의 pos·end(코드 포인트)를 JS가 UTF-16 자리로 바꿔 같은 글자에 밑줄."""
    with pytest.raises(DataError) as e:
        tw.check(names, {"steps": [{"op": "formula", "to": "y", "expr": expr}]})
    err = tw._error(e.value)
    want = expr[err["pos"]:err["end"]]
    got = _run(f"const e = {J(expr)}; return e.slice(T.cpToUnit(e, {err['pos']}), T.cpToUnit(e, {err['end']}));")
    assert got == want and want


def test_follow_rename_inside_new_steps_like_python():
    steps = [{"op": "formula", "to": "d", "expr": "diff([temp]) + temp"},
             {"op": "summarize", "by": "run", "aggs": [{"col": "temp", "how": "mean"}], "counts": [{"col": "temp", "value": "1"}]},
             {"op": "join", "file": "x.csv", "left_on": ["temp"], "right_on": ["temp"]},
             {"op": "melt", "id_cols": ["temp"], "value_cols": ["d"]},
             {"op": "pivot", "index": ["temp"], "columns": "d", "values": "temp"}]
    out = _run(f"return T.followRename({J(steps)}, 'temp', '온도');")
    assert out == [tw.rename_in_step(s, "temp", "온도") for s in steps]
    assert out[2]["right_on"] == ["temp"]                                   # 저쪽 표의 열은 그대로
    stop = [{"op": "formula", "to": "temp", "expr": "[temp] + 1"}, {"op": "fill", "cols": ["temp"], "how": "prev"}]
    out = _run(f"return T.followRename({J(stop)}, 'temp', 't2');")          # 식이 같은 이름의 열을 새로 만들면 그 뒤는 그대로
    assert out[0]["expr"] == "[t2] + 1" and out[1]["cols"] == ["temp"]               # [ ]로 쓴 모양 그대로


def test_new_step_summaries_and_deltas():
    s = lambda step: _run(f"return T.stepSummary({J(step)});")
    assert s({"op": "formula", "to": "d", "expr": "diff([x])\n + 1"}) == "d = diff([x]) + 1"
    assert s({"op": "summarize", "by": "run_id", "aggs": [{}, {}], "counts": [{}]}) == "run_id마다 · 3가지"
    assert s({"op": "join", "file": "C:\\data\\info.csv", "left_on": ["run", "t"], "right_on": ["run_id", "t"]}) == "info.csv · run=run_id·t"
    assert s({"op": "join", "file": ""}) == ""
    assert s({"op": "melt", "id_cols": ["run"], "value_cols": ["a", "b"], "name_col": "시점", "value_col": "v"}) == "2열 → 시점·v"
    assert s({"op": "pivot", "index": ["run"], "columns": "phase", "values": "temp"}) == "열 이름: phase · 값: temp"
    d = lambda rep, prev: _run(f"return T.stepDelta({J(rep)}, {J(prev)});")
    assert d({"op": "formula", "n_rows": 10, "n_cols": 8, "changed": 0}, {"n_rows": 10, "n_cols": 7}) == "+1열"
    assert d({"op": "formula", "n_rows": 10, "n_cols": 7, "changed": 3}, {"n_rows": 10, "n_cols": 7}) == "바뀜 3"
    assert d({"op": "summarize", "n_rows": 240, "n_cols": 10, "dropped": 27360}, {"n_rows": 27600, "n_cols": 6}) == "+4열 −27,360행"
    assert d({"op": "join", "n_rows": 27720, "n_cols": 8, "grown": 120}, {"n_rows": 27600, "n_cols": 6}) == "+2열 +120행"
    assert _run("return T.stepWarn({op: 'join', grown: 3});") is True and _run("return T.stepWarn({op: 'join', grown: 0});") is False


def test_new_default_steps_pass_python_check():
    cols = [{"name": "run", "kind": "number", "empty": 0}, {"name": "t", "kind": "number", "empty": 0},
            {"name": "sensor", "kind": "number", "empty": 3}, {"name": "phase", "kind": "text", "empty": 0}]
    names = [c["name"] for c in cols]
    ds = lambda op, col=None: _run(f"return T.defaultStep({J(op)}, {J(col)}, {J(cols)}, 'run');")
    assert ds("formula", "sensor") == {"op": "formula", "to": "sensor_2", "expr": "diff([sensor])"}
    assert ds("formula", "phase")["expr"] == "[phase]" and ds("formula")["to"] == "열1"
    assert ds("summarize") == {"op": "summarize", "by": "run", "aggs": [{"col": "t", "how": "mean"}, {"col": "sensor", "how": "mean"}], "counts": []}
    assert ds("melt")["id_cols"] == ["run", "phase"] and ds("melt")["value_cols"] == ["t", "sensor"]
    assert ds("pivot") == {"op": "pivot", "index": ["run"], "columns": "t", "values": "sensor", "agg": "mean"}
    wide = [{"name": "run_id", "kind": "number", "empty": 0, "ident": True}, {"name": "label", "kind": "text", "empty": 0},
            {"name": "t0", "kind": "number", "empty": 0, "ident": False}, {"name": "t1", "kind": "number", "empty": 0, "ident": False}]
    m = _run(f"return T.defaultStep('melt', null, {J(wide)}, '');")                  # 넓은 표: 번호 열(정수, 행마다 다름)은 그대로
    assert m["id_cols"] == ["run_id", "label"] and m["value_cols"] == ["t0", "t1"]
    for op in ("formula", "summarize", "join", "melt", "pivot"):                # 막 넣은 잇기(파일 없음)도 오류 아님
        tw.check(names, tw.new_recipe(group="run", steps=[ds(op, "sensor" if op == "formula" else None)]))


def test_expr_helpers():
    assert _run("return T.exprContext('diff([te', 8);") == {"kind": "col", "start": 5, "query": "te"}
    assert _run("return T.exprContext('[a] + ro', 8);") == {"kind": "fn", "start": 6, "query": "ro"}
    assert _run("return T.exprContext(\"'[x\", 3);") is None                      # 따옴표 안
    assert _run("return T.exprContext('a + r', 5);") is None                      # 한 글자
    cols = [{"name": "temp_c", "kind": "number"}, {"name": "t", "kind": "number"}, {"name": "온도", "kind": "text"}]
    items = _run(f"return T.popItems({{kind: 'col', start: 0, query: 't'}}, {J(cols)}, true);")
    assert [i["ins"] for i in items] == ["temp_c", "t"] and items[0]["kind"] == "수"
    fn = _run("return T.popItems({kind: 'fn', start: 0, query: 'ro'}, [], false);")
    assert [i["ins"] for i in fn] == ["round(x, n)"]                              # 샘플 함수(row·rolling_*)는 샘플 번호 열이 있을 때만
    assert len(_run("return T.popItems({kind: 'fn', start: 0, query: 'ro'}, [], true);")) == 6
    assert _run("return T.popInsert('diff([te', {kind: 'col', start: 5, query: 'te'}, 8, {ins: 'temp_c'});") == {"text": "diff([temp_c]", "caret": 13}
    assert _run("return T.popInsert('[te] + 1', {kind: 'col', start: 0, query: 'te'}, 3, {ins: 'temp_c'});") == {"text": "[temp_c] + 1", "caret": 8}
    assert _run("return T.popInsert('1 + ro', {kind: 'fn', start: 4, query: 'ro'}, 6, {ins: 'round(x, n)'});") == {"text": "1 + round()", "caret": 10}
    assert _run("return T.chipInsert('a + b', 4, 5, 'abs(x)', false);") == {"text": "a + abs(b)", "caret": 10}
    assert _run("return T.chipInsert('a + ', 4, 4, 'row()', false);") == {"text": "a + row()", "caret": 9}
    assert _run("return T.chipInsert('1 + 2', 0, 1, '온도 값', true);") == {"text": "[온도 값] + 2", "caret": 6}


def test_melt_roles_and_groups():
    names = ["run", "line"] + [f"t{i}" for i in range(10)] + ["label"]
    roles = _run(f"return T.meltRoles({J(names)}, {{id_cols: ['run', 'label'], value_cols: {J([f't{i}' for i in range(10)])}}});")
    assert roles[:2] == ["keep", "skip"] and roles[2:12] == ["melt"] * 10 and roles[12] == "keep"
    cols = [{"name": n, "kind": "text" if n in ("line", "label") else "number"} for n in names]
    assert _run(f"return T.roleGroups({J(cols)}, {J(roles)});") == [[0, 0], [1, 1], [2, 11], [12, 12]]
    assert _run(f"return T.meltRoles({J(names[:3])}, {{id_cols: ['run']}});") == ["keep", "melt", "melt"]   # value_cols 없음 = 나머지 모두


def test_pivot_default_undoes_melt(tmp_path):
    p = tmp_path / "wide.csv"
    p.write_text("run_id,label,t0,t1,t2\n1,ok,1.5,2.5,3.5\n2,bad,4,5,6\n3,ok,7,8,9.5\n", encoding="utf-8")
    t = tw.read(p)
    wide = [{"name": "run_id", "kind": "number", "empty": 0, "ident": True}, {"name": "label", "kind": "text", "empty": 0}] + \
           [{"name": f"t{i}", "kind": "number", "empty": 0, "ident": False} for i in range(3)]
    m = _run(f"return T.defaultStep('melt', null, {J(wide)}, '');")
    long = [wide[0], wide[1], {"name": "열", "kind": "text", "empty": 0}, {"name": "값", "kind": "number", "empty": 0}]
    pv = _run(f"return T.defaultStep('pivot', null, {J(long)}, 'run_id', {J(m)});")
    assert pv == {"op": "pivot", "index": ["run_id", "label"], "columns": "열", "values": "값", "agg": "mean"}
    mid, rep1 = tw.apply(t, tw.new_recipe(group="run_id", steps=[m]))
    assert rep1["group"] == "run_id" and mid.n == 9                             # 긴 표: 샘플 번호 열이 남음
    out, rep = tw.apply(t, tw.new_recipe(group="run_id", steps=[m, pv]))
    assert out.names == t.names and out.n == t.n and rep["group"] is None       # 샘플마다 한 행: 보통 열로
    assert [[float(v) for v in out.col(c)] for c in ("t0", "t1", "t2")] == [[float(v) for v in t.col(c)] for c in ("t0", "t1", "t2")]


def test_unique_name():
    assert _run("return T.uniqueName('a · 다듬기', ['b']);") == "a · 다듬기"
    assert _run("return T.uniqueName('a · 다듬기', ['a · 다듬기', 'a · 다듬기 (2)']);") == "a · 다듬기 (3)"
