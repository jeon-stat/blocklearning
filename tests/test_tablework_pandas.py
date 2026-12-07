"""표 다듬기 3단계: 레시피 → pandas 코드 (tablepandas.to_pandas). 만든 코드를 pandas로 실제로 돌려 앱(tablework)과 같은 CSV가
나오는지 단계 종류마다 맞춘다 (작은 합성 표만 씀). 새 단계(아래에 붙이기·날짜·시각)도 여기서."""
import csv
import subprocess
import sys

import pytest

from blocklearning import tablepandas as tp
from blocklearning import tablework as tw

HEAD = ["run", "t", "sensor", "temp", "state", "ts", "memo"]
ROWS = [
    ["1", "0", "1.5", "1,200", "A", "2026-12-07 10:00", "x"],
    ["1", "1", "", "1,250", "", "2026-12-07 10:00:30", ""],
    ["1", "2", "3", "", "B", "2026/12/07 10:01", "y"],
    ["1", "3", "err", "1300", "", "2026-12-07 10:01:45.5", "y"],
    ["1", "4", "", "1310", "B", "bad", "z"],
    ["2", "0", "", "990", "", "20261208", "x"],
    ["2", "1", "10", "1,005", "A", "20261208 08:30", ""],
    ["2", "2", "12.25", "", "A", "2026.12.08 09:00:00", "x"],
    ["2", "3", "", "1010", "C", "2026-12-08 09:30", "q"],
    ["3", "0", "-4", "800", "", "", "w"],
    ["3", "1", "", "", "", "2026-02-30", "w"],
    ["3", "2", "7e-1", "820", "A", "2026-03-01", ""],
    ["3", "3", "8", "830", "A", "2026-03-01 00:00:10", "w"],
    ["3", "4", "9", "", "B", "2026-03-01 00:01", "v"],
    ["3", "5", "1,100", "850", "", "2026-03-02", ""],
    ["3", "6", "2", "860", "B", "2026-03-02 12:00", "v"],
    ["3", "7", "", "870", "", "2026-03-03", "u"],
    ["3", "8", "5", "880", "C", "2026-03-04", "u"],
]


def _write(path, head, rows, sep=",", enc="utf-8"):
    with open(path, "w", encoding=enc, newline="") as f:
        w = csv.writer(f, delimiter=sep)
        if head:
            w.writerow(head)
        w.writerows(rows)
    return path


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.reader(f)]


def _same(tmp_path, recipe, groups=None):
    """앱의 결과 CSV와 만든 pandas 코드의 결과 CSV가 같은지."""
    pytest.importorskip("pandas")
    t, _ = tw.run_recipe(recipe)
    want = tmp_path / "want.csv"
    tw.save_csv(want, t)
    code = tp.to_pandas(recipe, groups=groups)
    compile(code, "recipe.py", "exec")
    script = tmp_path / "recipe.py"
    script.write_text(code, encoding="utf-8")
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
                       timeout=120)
    assert r.returncode == 0, r.stderr + "\n" + code
    assert "Warning" not in r.stderr, r.stderr
    got = _read(tmp_path / (tw.Path(recipe["source"]).stem + "_다듬음.csv"))
    exp = _read(want)
    assert got[0] == exp[0], (got[0], exp[0])
    assert len(got) == len(exp), (len(got), len(exp))
    for i, (a, b) in enumerate(zip(got, exp)):
        assert a == b, (i, a, b)
    return code, t


@pytest.fixture
def src(tmp_path):
    return str(_write(tmp_path / "data.csv", HEAD, ROWS))


def _recipe(src, *steps, group="run"):
    return tw.new_recipe(src, None, group, list(steps))


def test_cells_and_rows_steps(tmp_path, src):
    code, t = _same(tmp_path, _recipe(src,
        {"op": "drop_cols", "cols": ["memo"]},
        {"op": "rename", "col": "temp", "to": "온도"},
        {"op": "fill", "cols": ["state"], "how": "prev", "per_sample": True},
        {"op": "fill", "cols": ["sensor"], "how": "interp"},
        {"op": "fill", "cols": ["온도"], "how": "next", "per_sample": False},
        {"op": "replace", "cols": ["state"], "pairs": [["", "없음"], ["A", "B"], ["B", "A"]]},
        {"op": "fill", "cols": ["ts"], "how": "value", "value": "2026-01-01"},
        {"op": "filter", "col": "온도", "cmp": ">=", "value": "1,000", "keep": True},
        {"op": "sort", "by": [{"col": "state", "desc": True}, {"col": "sensor", "desc": False}]}))
    assert "import pandas as pd" in code and "eval(" not in code
    assert t.n > 3


@pytest.mark.parametrize("flt", [
    {"col": "sensor", "cmp": "!=", "value": "3"}, {"col": "sensor", "cmp": "<", "value": "5"},
    {"col": "state", "cmp": ">", "value": "A"}, {"col": "state", "cmp": "!=", "value": "A"},
    {"col": "state", "cmp": "=", "value": ""}, {"col": "state", "cmp": "!=", "value": ""},
    {"col": "memo", "cmp": "<", "value": ""}, {"col": "memo", "cmp": "empty", "keep": False},
    {"col": "sensor", "cmp": "not_empty"},
])
def test_filter_rules(tmp_path, src, flt):
    _same(tmp_path, _recipe(src, dict({"op": "filter", "keep": True}, **flt)))


def test_sort_mixed_and_fill_drop_rows(tmp_path, src):
    _same(tmp_path, _recipe(src,
        {"op": "sort", "by": [{"col": "sensor", "desc": True}]},
        {"op": "sort", "by": [{"col": "memo"}, {"col": "temp", "desc": True}, {"col": "t"}]},
        {"op": "fill", "cols": ["state", "memo"], "how": "drop_rows"}))


FORMULAS = [
    "[sensor] * 2 + 1", "-sensor ** 2", "sensor / 0", "sensor % 4", "2 ** -1", "temp - sensor",
    "if(sensor > 2, 'big', 'small')", "if(isblank(state), 'none', state)", "min(sensor, t, '')", "max(sensor, temp)",
    "round(sensor, 1) + round(-2.5)", "abs(sensor) + floor(sensor) + ceil(sensor)", "sqrt(sensor)", "log(temp, 10)",
    "log(sensor)", "exp(t)", "num(temp) + 1", "text(sensor)", "len(memo)", "len(sensor)", "state = 'A' and t >= 1",
    "not state = 'A' or sensor < 2", "memo > 'x'", "sensor = '3.0'", "state != 1", "state + 1", "1 = 1.0",
    "lag(sensor)", "lead(state, 2)", "diff(temp)", "diff(sensor, 2)", "cumsum(sensor)", "rolling_mean(sensor, 2)",
    "rolling_std(temp, 3)", "rolling_max(sensor, 2)", "rolling_min(temp, 3)", "row()", "count()",
    "sample_mean(sensor)", "sample_max(temp)", "sample_min(sensor)", "sample_std(temp)", "first(state)", "last(memo)",
    "[sensor] - sample_mean([sensor])", "if(row() = 0, 'start', text(diff(t)))", "'it''s' ",
]


def test_formulas_every_function(tmp_path, src):
    steps = [{"op": "formula", "to": f"f{j}", "expr": e} for j, e in enumerate(FORMULAS)]
    steps.append({"op": "formula", "to": "sensor", "expr": "sensor * 10"})       # 있는 열을 덮어씀
    _same(tmp_path, _recipe(src, *steps))
    _same(tmp_path, _recipe(src, {"op": "formula", "to": "r", "expr": "row() + lag(t)"}, group=None))   # 샘플 번호 열 없음


def test_summarize_every_how(tmp_path, src):
    aggs = [{"col": c, "how": h} for c in ("sensor", "temp") for h in tw.SUMMARY_HOWS] + \
           [{"col": c, "how": h} for c in ("state", "memo") for h in tw.SUMMARY_HOWS if h not in tw.NUMERIC_HOWS]
    _same(tmp_path, _recipe(src, {"op": "summarize", "aggs": aggs,
                                  "counts": [{"col": "state", "value": "A"}, {"col": "state", "value": ""},
                                             {"col": "t", "value": "1.0", "as": "t1"}]}))


def test_join_left_inner_duplicates_and_number_keys(tmp_path, src):
    _write(tmp_path / "info.csv", ["run", "site", "state"], [["1.0", "서울", "s1"], ["2", "부산", "s2"], ["2", "대구", "s3"], ["", "x", "y"]])
    _write(tmp_path / "pair.csv", ["run", "t", "w"], [["1", "0", "a"], ["1", "2", "b"], ["3", "1", "c"]])
    for how in ("left", "inner"):
        _same(tmp_path, _recipe(src, {"op": "join", "file": "info.csv", "left_on": ["run"], "right_on": ["run"], "how": how}))
    _same(tmp_path, _recipe(src, {"op": "join", "file": "pair.csv", "left_on": ["run", "t"], "right_on": ["run", "t"],
                                  "how": "left", "cols": ["w"]},
                            {"op": "join", "file": "", "left_on": [], "right_on": []}))   # 파일을 아직 안 고른 잇기는 건너뜀


@pytest.mark.parametrize("agg", tw.PIVOT_AGGS)
def test_melt_then_pivot(tmp_path, src, agg):
    steps = [{"op": "melt", "id_cols": ["run", "t"], "value_cols": ["sensor", "temp"], "name_col": "kind", "value_col": "val"},
             {"op": "fill", "cols": ["val"], "how": "value", "value": "0"} if agg in ("mean", "sum") else
             {"op": "replace", "cols": ["val"], "pairs": [["err", ""]]},
             {"op": "pivot", "index": ["run"], "columns": "kind", "values": "val", "agg": agg}]
    _same(tmp_path, _recipe(src, *steps))


def test_melt_default_value_cols_and_pivot_name_clash(tmp_path, src):
    _same(tmp_path, _recipe(src, {"op": "drop_cols", "cols": ["ts", "memo"]},
                            {"op": "melt", "id_cols": ["run", "t"]},
                            {"op": "replace", "cols": ["열"], "pairs": [["sensor", "run"]]},
                            {"op": "pivot", "index": ["run", "t"], "columns": "열", "values": "값", "agg": "last"}))


# ---------------------------------------------------------------- 아래에 붙이기

def test_stack_rows_by_name_and_source_column(tmp_path, src):
    _write(tmp_path / "more.csv", ["run", "sensor", "extra"], [["4", "1", "e1"], ["1", "2", "e2"]])
    _write(tmp_path / "more2.csv", ["sensor", "파일"], [["9", "덮어씀"]])
    r = _recipe(src, {"op": "stack", "file": "more.csv", "source": "파일"},
                {"op": "stack", "file": "more2.csv", "source": "파일"},
                {"op": "stack", "file": ""})
    t, info = tw.run_recipe(r)
    assert t.names == HEAD + ["파일", "extra"]
    assert t.n == len(ROWS) + 3
    assert t.col("파일") == ["data.csv"] * len(ROWS) + ["more.csv"] * 2 + ["more2.csv"]
    assert t.col("extra")[:len(ROWS)] == [""] * len(ROWS) and t.col("memo")[-1] == ""
    assert any("같은 샘플 번호 1개" in w for w in info["steps"][0]["warnings"])
    assert info["steps"][0]["grown"] == 2 and "extra" in info["steps"][0]["added"]
    _same(tmp_path, r)
    _same(tmp_path, _recipe(src, {"op": "stack", "file": "more.csv"}))


def test_stack_attached_relink_roundtrip_and_skipped_in_inference(tmp_path, src):
    _write(tmp_path / "more.csv", HEAD, ROWS[:2])
    r = _recipe(src, {"op": "stack", "file": "more.csv", "source": "f"}, {"op": "formula", "to": "y", "expr": "sensor * 2"})
    assert [a["file"] for a in tw.attached(r)] == ["more.csv"]
    assert tw.relink(r, {"more.csv": "j/more.csv"})["steps"][0]["file"] == "j/more.csv"
    tw.save_recipe(tmp_path / "r.dltable", r)
    assert tw.load_recipe(tmp_path / "r.dltable")["steps"][0]["file_rel"] == "more.csv"
    new = _write(tmp_path / "new.csv", HEAD, ROWS[:3])
    t, info = tw.run_recipe_on(r, new)
    assert t.n == 3 and "f" not in t.names and t.col("y")[0] == "3"
    assert info["skipped"] == [{"step": 0, "op": "stack", "missing": ["more.csv"], "partial": False}]
    s = tw.Session(src, recipe=r)
    assert s.done() == 2 and s.table().n == len(ROWS) + 2
    (tmp_path / "more.csv").write_text("run,sensor\n9,9\n", encoding="utf-8")           # 붙일 파일이 바뀌면 다시 계산
    s.set(r)
    assert s.table().n == len(ROWS) + 1


def test_stack_missing_file_is_step_error(tmp_path, src):
    s = tw.Session(src, recipe=_recipe(src, {"op": "stack", "file": "none.csv"}))
    assert s.error and s.error["step"] == 0 and "찾을 수 없음" in s.error["message"]


# ---------------------------------------------------------------- 날짜·시각

def test_parse_dt_formats():
    p = tw.parse_dt
    assert p("2026-12-07") == tw._dt.datetime(2026, 12, 7)
    assert p("2026/1/2 3:04") == tw._dt.datetime(2026, 1, 2, 3, 4)
    assert p("2026.12.07T10:01:45.5") == tw._dt.datetime(2026, 12, 7, 10, 1, 45, 500000)
    assert p("20261207 08:30:15") == tw._dt.datetime(2026, 12, 7, 8, 30, 15)
    for bad in ("2026-02-30", "2026-12/07", "12/07/2026", "", "2026-12-07 25:00", "x"):
        assert p(bad) is None
    assert p("07.12.2026 10h", "%d.%m.%Y %Hh") == tw._dt.datetime(2026, 12, 7, 10)
    assert p("2026-12-07", "%d.%m.%Y") is None


def test_datetime_parts_elapsed_and_difference(tmp_path, src):
    _write(tmp_path / "ends.csv", ["run", "start", "end"],
           [["1", "2026-12-07 10:00", "2026-12-08 10:00"], ["1", "2026-12-07 10:00", "2026-12-07 22:00:30"],
            ["2", "x", "2026-12-07"], ["2", "2026-12-07 00:00:01", "2026-12-07"]])
    r = _recipe(src, {"op": "datetime", "col": "ts", "parts": list(tw.DT_PARTS)})
    t, info = tw.run_recipe(r)
    assert t.names[-len(tw.DT_PARTS):] == [f"ts_{p}" for p in tw.DT_PARTS]
    assert t.col("ts_elapsed")[:5] == ["0", "30", "60", "105.5", ""]                  # 샘플 안 첫 날짜부터
    assert t.col("ts_elapsed")[5:7] == ["0", "30600"]
    assert t.col("ts_weekday")[0] == "0" and t.col("ts_yday")[0] == "341"
    assert info["steps"][0]["warnings"] == ["날짜로 읽을 수 없는 칸 2개는 빈 칸"]        # bad · 2026-02-30 (빈 칸은 셈에 안 넣음)
    _same(tmp_path, r)
    r2 = tw.new_recipe(str(tmp_path / "ends.csv"), None, "run", [
        {"op": "datetime", "col": "end", "parts": ["day", "elapsed"], "minus": "start", "unit": "d"},
        {"op": "datetime", "col": "end", "parts": [], "minus": "start", "unit": "s"},
        {"op": "datetime", "col": "end", "parts": ["hour"]}, {"op": "datetime", "col": "end", "parts": ["hour"]}])
    t2, _ = tw.run_recipe(r2)
    assert t2.col("end-start_d") == ["1", "0.5003472222", "", "-1.157407407e-05"]
    assert t2.col("end-start_s") == ["86400", "43230", "", "-1"]
    assert t2.names.count("end_hour") == 1                                                # 같은 이름은 덮어씀
    _same(tmp_path, r2)
    _same(tmp_path, _recipe(src, {"op": "datetime", "col": "ts", "format": "%Y-%m-%d %H:%M", "parts": ["minute", "elapsed"]},
                            group=None))


def test_datetime_check_errors_and_inference(tmp_path, src):
    for step, part in [({"parts": []}, "만들 열을 고르지 않음"), ({"parts": ["week"]}, "모르는 날짜 부분"),
                       ({"parts": ["year"], "format": "YYYY"}, "%Y"), ({"parts": [], "minus": "nope"}, "없음"),
                       ({"parts": ["year"], "minus": "t", "unit": "h"}, "단위")]:
        s = tw.Session(src, recipe=_recipe(src, dict({"op": "datetime", "col": "ts"}, **step)))
        assert s.error and part in s.error["message"], (step, s.error)
    r = _recipe(src, {"op": "datetime", "col": "ts", "parts": ["year"], "minus": "memo"})
    new = _write(tmp_path / "new.csv", HEAD[:-1], [r[:-1] for r in ROWS[:2]])
    t, info = tw.run_recipe_on(r, new)
    assert "ts_year" in t.names and not any(n.startswith("ts-") for n in t.names)
    assert info["skipped"][0]["partial"] is True
    r3 = _recipe(src, {"op": "datetime", "col": "ts", "parts": ["year"]}, {"op": "rename", "col": "ts", "to": "when"})
    assert tw.rename_in_step(r3["steps"][0], "ts", "when")["col"] == "when"
    assert tw.rename_in_step({"op": "datetime", "col": "a", "minus": "ts"}, "ts", "b")["minus"] == "b"
    assert tw._sources("ts_year", r3["steps"]) == {"ts"}


# ---------------------------------------------------------------- 읽기 모양·화면 요청

def test_source_without_header_cp949_semicolon(tmp_path):
    p = _write(tmp_path / "raw.csv", None, [["1", "가", "2"], ["2", "나", ""], ["3", "다", "5"], ["", "", ""]], sep=";", enc="cp949")
    r = tw.new_recipe(str(p), None, None, [{"op": "fill", "cols": ["열 3"], "how": "interp"}, {"op": "rename", "col": "열 2", "to": "이름"}])
    code, t = _same(tmp_path, r)
    assert "header=False" in code and t.names == ["열 1", "이름", "열 3"]


def test_duplicate_header_names_and_ragged_rows(tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text("a,a,b\n1,2,3,4\n5\n\n6,7,8\n", encoding="utf-8")
    _same(tmp_path, tw.new_recipe(str(p), None, None, [{"op": "sort", "by": [{"col": "a (2)", "desc": True}]}]))


def test_session_and_api_give_code(tmp_path, src):
    from blocklearning.core import Studio
    st = Studio()
    st.api_table("open", {"path": src})
    st.api_table("set", {"recipe": {"group": "run", "steps": [{"op": "formula", "to": "y", "expr": "lag(sensor)"},
                                                              {"op": "summarize", "aggs": [{"col": "y", "how": "max"}]}]}})
    r = st.api_table("pandas", {})
    assert r["name"] == "data_recipe.py" and "members(df, 'run')" in r["code"]
    assert repr(str(tmp_path / "data.csv")) in r["code"]                                   # 설치형: 전체 경로
    st.api_table("set", {"recipe": {"steps": [{"op": "drop_cols", "cols": ["nope"]}]}})
    with pytest.raises(Exception):
        st.api_table("pandas", {})


def test_xlsx_source(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "메모"
    ws.append(["note"])
    ws2 = wb.create_sheet("data")
    ws2.append(["id", "v", "ok"])
    for i in range(20):
        ws2.append([i, i * 1.5 if i % 3 else None, i % 2 == 0])
    wb.save(tmp_path / "book.xlsx")
    r = tw.new_recipe(str(tmp_path / "book.xlsx"), "data", None, [{"op": "fill", "cols": ["v"], "how": "interp"}])
    code, _ = _same(tmp_path, r)
    assert "'data'" in code


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="node 없음")
def test_js_new_steps_match_python():
    import json
    from pathlib import Path
    import blocklearning
    js = Path(blocklearning.__file__).parent / "static" / "tablework.js"
    code = (f"const T = require({json.dumps(str(js))});\n"
            "process.stdout.write(JSON.stringify({parts: T.DT_PARTS.map((p) => p[0]), kinds: T.KINDS.map((k) => k[0]),"
            " a: T.stepSummary({op: 'stack', file: 'j/more.csv', source: '파일'}),"
            " b: T.stepSummary({op: 'datetime', col: 'ts', parts: ['year', 'elapsed'], minus: 'start'}),"
            " r: T.renameInStep({op: 'datetime', col: 'ts', minus: 'start'}, 'start', 's0'),"
            " d: T.defaultStep('datetime', null, [{name: 'run', kind: 'number'}, {name: 'ts', kind: 'text'}], null)}));")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["parts"] == list(tw.DT_PARTS)
    assert set(out["kinds"]) == set(tw.OPS)
    assert out["a"] == "more.csv · 파일" and out["b"] == "ts · 연·지난 초 · − start"
    assert out["r"]["minus"] == "s0" == tw.rename_in_step({"op": "datetime", "col": "ts", "minus": "start"}, "start", "s0")["minus"]
    d = out["d"]
    assert d["col"] == "ts" and d["parts"] == ["year", "month", "day", "hour"]
    tw.check(["run", "ts"], {"steps": [d]})
