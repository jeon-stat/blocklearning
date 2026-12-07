"""표 다듬기 2단계: 식(tablexpr)·요약·붙이기·넓은↔긴, 새 파일에 다시 적용(run_recipe_on), 과제 짐작."""
import json
import random
import time

import pytest

from blocklearning import tablework as tw
from blocklearning import tablexpr as tx
from blocklearning.data import DataError


def _t(rows, names=("run_id", "step", "sensor", "state")):
    return tw.Table.from_rows(list(names), [list(r) for r in rows])


ROWS = [["1", "0", "1", "A"], ["1", "1", "3", "A"], ["1", "2", "", "B"], ["2", "0", "10", "B"], ["2", "1", "12", "B"]]


def _apply(t, *steps, group="run_id"):
    return tw.apply(t, {"group": group, "steps": list(steps)})


def _f(expr, rows=ROWS, group="run_id", to="out"):
    out, rep = _apply(_t(rows), {"op": "formula", "to": to, "expr": expr}, group=group)
    return out.col(to), rep["steps"][0]


# ---------------------------------------------------------------- 식: 읽기

@pytest.mark.parametrize("expr,want", [
    ("1 + 2 * 3", "7"), ("(1 + 2) * 3", "9"), ("-2 ** 2", "-4"), ("2 ** 3 ** 2", "512"), ("2 ** -1", "0.5"),
    ("7 % 4 + 10 / 4", "5.5"), ("1 + 2 = 3", "1"), ("not 1 > 2 and 2 >= 2", "1"), ("1 > 2 or 0", "0"),
    ("round(2.5) + round(-2.5)", "0"), ("round(3.14159, 2)", "3.14"), ("abs(-3) + floor(2.7) + ceil(2.1)", "8"),
    ("min(3, '', 1)", "1"), ("max(2, 5)", "5"), ("if(1 = 1.0, 'yes', 'no')", "yes"), ("len('abc')", "3"),
    ("num('1,234') + 1", "1235"), ("text(2.0)", "2"), ("log(100, 10)", "2"), ("sqrt(16) - exp(0)", "3"),
    ("'it''s'", "it's"), ("3 − 1 × 2 ÷ 2", "2"), ("1 == 1", "1"), ("1 <> 1", "0"),
])
def test_formula_constants_and_precedence(expr, want):
    assert _f(expr)[0] == [want] * 5


@pytest.mark.parametrize("expr,pos,part", [
    ("(1 + 2", 1, "닫는 괄호가 없음"), ("foo(1)", 1, "모르는 함수 foo"), ("1 +", 4, "덜 끝남"), ("[sensor", 1, "]가 없음"),
    ("'abc", 1, "따옴표"), ("1 2", 3, "끝나야 함"), ("1 < 2 < 3", 7, "이어 쓸 수 없음"), ("lag(sensor, step)", 13, "정수"),
    ("rolling_mean(sensor, 0)", 22, "1 이상"), ("abs(1, 2)", 1, "1개"), ("1 + )", 5, "괄호"), ("sensor @ 2", 8, "알 수 없는 글자"),
])
def test_formula_errors_have_positions(expr, pos, part):
    with pytest.raises(tx.FormulaError) as e:
        tx.parse(expr)
    assert e.value.pos == pos - 1 and part in e.value.message
    assert e.value.text().startswith(f"{pos}번째 글자 근처: ")


def test_formula_missing_column_position_counts_korean_letters():
    t = _t(ROWS, ("run_id", "단계 번호", "압력 값", "state"))
    with pytest.raises(DataError) as e:
        tw.check(t.names, {"steps": [{"op": "formula", "to": "q", "expr": "[압력 값] + [온도 값]"}]})
    assert e.value.step == 0 and e.value.bare == "10번째 글자 근처: 없는 열 [온도 값]"
    out, _ = tw.apply(t, {"steps": [{"op": "formula", "to": "q", "expr": "[압력 값] * 2"}]})
    assert out.col("q") == ["2", "6", "", "20", "24"]


def test_formula_blanks_text_and_division():
    vals, rep = _f("sensor / (step - 1)")
    assert vals == ["-1", "", "", "-10", ""]                   # 빈 칸 → 빈 칸, 0으로 나누기 → 빈 칸
    assert any("0으로 나눈 칸 2개" in w for w in rep["warnings"])
    vals, rep = _f("state * 2")
    assert vals == [""] * 5 and any("숫자로 바꿀 수 없는 값 5개" in w for w in rep["warnings"])
    assert _f("sensor > 2")[0] == ["0", "1", "0", "1", "1"]   # 빈 칸 비교는 거짓
    assert _f("isblank(sensor)")[0] == ["0", "0", "1", "0", "0"]
    assert _f("state = 'B'")[0] == ["0", "0", "1", "1", "1"]
    assert _f("sqrt(sensor - 2)")[1]["warnings"]                # 음수의 제곱근


def test_formula_sample_functions_stay_inside_samples():
    assert _f("lag(sensor)")[0] == ["", "1", "3", "", "10"]
    assert _f("lead(sensor, 1)")[0] == ["3", "", "", "12", ""]
    assert _f("lag(sensor, -1)")[0] == _f("lead(sensor)")[0]
    assert _f("diff(sensor)")[0] == ["", "2", "", "", "2"]
    assert _f("cumsum(sensor)")[0] == ["1", "4", "", "10", "22"]
    assert _f("rolling_mean(sensor, 2)")[0] == ["1", "2", "3", "10", "11"]
    assert _f("rolling_max(sensor, 2)")[0] == ["1", "3", "3", "10", "12"]
    assert _f("rolling_min(sensor, 3)")[0] == ["1", "1", "1", "10", "10"]
    assert _f("rolling_std(sensor, 2)")[0] == ["0", "1", "0", "0", "1"]
    assert _f("row()")[0] == ["0", "1", "2", "0", "1"] and _f("count()")[0] == ["3", "3", "3", "2", "2"]
    assert _f("sample_mean(sensor)")[0] == ["2", "2", "2", "11", "11"]
    assert _f("sample_max(sensor) - sample_min(sensor)")[0] == ["2", "2", "2", "2", "2"]
    assert _f("sample_std(sensor)")[0] == ["1", "1", "1", "1", "1"]
    assert _f("first(state)")[0] == ["A", "A", "A", "B", "B"] and _f("last(sensor)")[0] == ["3", "3", "3", "12", "12"]
    whole = _f("lag(sensor)", group=None)[0]                   # 샘플 번호 열이 없으면 표 전체
    assert whole == ["", "1", "3", "", "10"]
    assert _f("row()", group=None)[0] == ["0", "1", "2", "3", "4"]


def test_formula_overwrites_and_marks_changed_cells():
    out, rep = _apply(_t(ROWS), {"op": "formula", "to": "sensor", "expr": "if(isblank(sensor), 0, sensor)"})
    assert out.names == ["run_id", "step", "sensor", "state"] and out.col("sensor") == ["1", "3", "0", "10", "12"]
    assert rep["steps"][0]["changed"] == 1
    out, rep = _apply(_t(ROWS), {"op": "formula", "to": "합", "expr": "step + 1"})
    assert out.names[-1] == "합" and rep["steps"][0]["n_cols"] == 5


def test_formula_rename_follows_inside_expression():
    assert tx.rename("[sensor] + sensor * 2 + lag(sensor) + sensors", "sensor", "압력 값") == \
        "[압력 값] + [압력 값] * 2 + lag([압력 값]) + sensors"
    assert tx.rename("[a b] + 1", "a b", "ab") == "[ab] + 1"                  # [ ]로 쓴 곳은 [ ] 그대로
    assert tx.rename("rolling_mean([T1], 5) + T1", "T1", "T2") == "rolling_mean([T2], 5) + T2"
    assert tx.rename("count() + count", "count", "n") == "count() + n"       # 함수 이름은 그대로
    s = tw.rename_in_step({"op": "summarize", "by": "run_id", "aggs": [{"col": "sensor", "how": "mean"}]}, "sensor", "v")
    assert s["aggs"][0]["col"] == "v"
    s = tw.rename_in_step({"op": "join", "file": "x.csv", "left_on": ["run_id"], "right_on": ["run_id"]}, "run_id", "id")
    assert s["left_on"] == ["id"] and s["right_on"] == ["run_id"]
    s = tw.rename_in_step({"op": "pivot", "index": ["run_id"], "columns": "c", "values": "v"}, "c", "k")
    assert s["columns"] == "k"
    t = _t(ROWS)
    out, _ = tw.apply(t, {"steps": [{"op": "rename", "col": "sensor", "to": "압력 값"},
                                    tw.rename_in_step({"op": "formula", "to": "q", "expr": "sensor + 1"}, "sensor", "압력 값")]})
    assert out.col("q") == ["2", "4", "", "11", "13"]


# ---------------------------------------------------------------- 요약·붙이기·넓은↔긴

def test_summarize_hows_counts_and_group_goes_away():
    rows = ROWS + [["2", "2", "13", "B"]]
    t = _t(rows)
    out, rep = _apply(t, {"op": "summarize", "aggs": [
        {"col": "sensor", "how": "mean"}, {"col": "sensor", "how": "max", "as": "top"}, {"col": "state", "how": "mode"},
        {"col": "sensor", "how": "blank"}, {"col": "sensor", "how": "count"}, {"col": "state", "how": "nunique"},
        {"col": "sensor", "how": "first"}, {"col": "sensor", "how": "last"}, {"col": "step", "how": "median"},
        {"col": "step", "how": "std"}, {"col": "state", "how": "min"}],
        "counts": [{"col": "state", "value": "B"}, {"col": "step", "value": 1.0, "as": "step1"}]})
    assert out.names == ["run_id", "sensor_mean", "top", "state_mode", "sensor_blank", "sensor_count", "state_nunique",
                         "sensor_first", "sensor_last", "step_median", "step_std", "state_min", "state_B", "step1"]
    assert out.rows() == [["1", "2", "3", "A", "1", "2", "2", "1", "3", "1", "0.8164965809", "A", "1", "1"],
                          ["2", "11.66666667", "13", "B", "0", "3", "1", "10", "13", "1", "0.8164965809", "B", "3", "1"]]
    assert rep["group"] is None and rep["steps"][0]["dropped"] == 4 and not rep["steps"][0]["warnings"]   # 요약은 경고 글 없음 (효과 줄이 행 변화를 보임)
    with pytest.raises(DataError) as e:
        _apply(t, {"op": "summarize", "aggs": [{"col": "state", "how": "mean"}]})
    assert "숫자 열이 아님" in e.value.bare
    with pytest.raises(DataError) as e:
        _apply(t, {"op": "summarize", "aggs": [{"col": "sensor", "how": "mean"}]}, group=None)
    assert "샘플 번호 열이 없음" in e.value.bare
    with pytest.raises(DataError) as e:
        _apply(t, {"op": "summarize", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "sensor", "how": "mean"}]})
    assert "겹침" in e.value.bare


def _labels(tmp_path, name="labels.csv", rows=(("1", "ok"), ("2.0", "bad"), ("3", "ok"))):
    p = tmp_path / name
    p.write_text("run_id,label\n" + "\n".join(",".join(r) for r in rows), encoding="utf-8")
    return p


def test_join_numeric_keys_duplicates_and_names(tmp_path):
    t = _t(ROWS)
    lab = _labels(tmp_path)
    out, rep = tw.apply(t, {"steps": [{"op": "join", "file": str(lab), "left_on": ["run_id"], "right_on": ["run_id"]}]})
    assert out.names == ["run_id", "step", "sensor", "state", "label"] and out.col("label") == ["ok", "ok", "ok", "bad", "bad"]
    dup = _labels(tmp_path, "dup.csv", (("1", "a"), ("1", "b")))
    out, rep = tw.apply(t, {"steps": [{"op": "join", "file": str(dup), "left_on": "run_id", "right_on": "run_id", "how": "inner"}]})
    assert out.n == 6 and out.col("label") == ["a", "b", "a", "b", "a", "b"] and out.rn == [1, 1, 2, 2, 3, 3]
    st = rep["steps"][0]
    assert st["grown"] == 3 and st["dropped"] == 2 and any("늘어남" in w for w in st["warnings"])
    clash = tmp_path / "clash.csv"
    clash.write_text("id,sensor\n1,9\n", encoding="utf-8")
    out, rep = tw.apply(t, {"steps": [{"op": "join", "file": str(clash), "left_on": ["run_id"], "right_on": ["id"]}]})
    assert out.names[-1] == "sensor_2" and out.col("sensor_2") == ["9", "9", "9", "", ""]
    with pytest.raises(DataError) as e:
        tw.check(t.names, {"steps": [{"op": "join", "file": str(tmp_path / "없음.csv"), "left_on": ["run_id"], "right_on": ["run_id"]}]})
    assert "찾을 수 없음" in e.value.bare
    with pytest.raises(DataError) as e:
        tw.check(t.names, {"steps": [{"op": "join", "file": str(lab), "left_on": ["run_id"], "right_on": ["id"]}]})
    assert "붙일 표에 열 'id'" in e.value.bare


def test_melt_and_pivot_roundtrip_and_later_steps_checked_at_run():
    t = _t([["1", "0", "1", "2"], ["1", "1", "3", "4"], ["2", "0", "5", "6"]], ("run_id", "step", "a", "b"))
    long, _ = _apply(t, {"op": "melt", "id_cols": ["run_id", "step"]})
    assert long.names == ["run_id", "step", "열", "값"] and long.n == 6
    assert long.rows()[:2] == [["1", "0", "a", "1"], ["1", "0", "b", "2"]] and long.rn[:2] == [1, 1]
    wide, rep = _apply(t, {"op": "melt", "id_cols": ["run_id", "step"], "name_col": "ch", "value_col": "v"},
                       {"op": "pivot", "index": ["run_id", "step"], "columns": "ch", "values": "v"},
                       {"op": "formula", "to": "s", "expr": "a + b"})
    assert wide.names == ["run_id", "step", "a", "b", "s"] and wide.col("s") == ["3", "7", "11"] and rep["group"] == "run_id"
    assert tw.check(t.names, {"steps": [{"op": "pivot", "index": ["run_id"], "columns": "step", "values": "a"},
                                        {"op": "drop_cols", "cols": ["없는 열"]}]})[1] is None
    with pytest.raises(DataError) as e:                         # 넓은 표 뒤의 단계는 계산할 때 검사
        _apply(t, {"op": "pivot", "index": ["run_id"], "columns": "step", "values": "a"}, {"op": "drop_cols", "cols": ["없는 열"]})
    assert e.value.step == 1
    wide, rep = _apply(t, {"op": "pivot", "index": ["run_id"], "columns": "step", "values": "a", "agg": "mean"})
    assert wide.names == ["run_id", "0", "1"] and wide.rows() == [["1", "1", "3"], ["2", "5", ""]]
    agg, rep = _apply(_t([["1", "x", "1"], ["1", "x", "2"]], ("run_id", "c", "v")),
                      {"op": "pivot", "index": ["run_id"], "columns": "c", "values": "v"})
    assert agg.rows() == [["1", "1"]] and any("첫 값" in w for w in rep["steps"][0]["warnings"])
    cnt, _ = _apply(_t([["1", "x", "1"], ["1", "x", "2"]], ("run_id", "c", "v")),
                    {"op": "pivot", "index": ["run_id"], "columns": "c", "values": "v", "agg": "sum"})
    assert cnt.rows() == [["1", "3"]]


# ---------------------------------------------------------------- 레시피 파일·새 파일에 다시 적용

def _long_csv(path, with_state=True, runs=4, n=6):
    head = "run_id,step,sensor" + (",state" if with_state else "")
    rows = [f"{r},{i},{r * 10 + i}" + (f",{'A' if i < 3 else 'B'}" if with_state else "") for r in range(1, runs + 1) for i in range(n)]
    path.write_text(head + "\n" + "\n".join(rows), encoding="utf-8")
    return path


def test_recipe_roundtrip_keeps_join_file_relative(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    src = _long_csv(d / "long.csv")
    _labels(d)
    s = tw.Session(src)
    s.set({"steps": [{"op": "join", "file": "labels.csv", "left_on": ["run_id"], "right_on": ["run_id"]},
                     {"op": "formula", "to": "d", "expr": "diff(sensor)"}], "state": "state"})
    assert s.error is None and s.table().names[-2:] == ["label", "d"]
    assert s.attached() == [{"step": 0, "file": "labels.csv", "sheet": None, "path": str(d / "labels.csv"), "exists": True}]
    r = s.save(d / "out.csv", d / "out.dltable")
    saved = json.loads((d / "out.dltable").read_text(encoding="utf-8"))
    assert saved["steps"][0]["file_rel"] == "labels.csv" and saved["result"]["task"] == "segmentation"
    assert r["names"] == ["run_id", "step", "sensor", "state", "label", "d"] and r["source_names"] == ["run_id", "step", "sensor", "state"]
    moved = tmp_path / "b"
    d.rename(moved)
    again = tw.Session.load(moved / "out.dltable")
    assert again.error is None and again.table().col("label")[:2] == ["ok", "ok"]
    assert tw.relink(saved, {"labels.csv": "/x/y.csv"})["steps"][0]["file"] == "/x/y.csv"


def test_session_cache_sees_changed_join_file(tmp_path):
    src = _long_csv(tmp_path / "long.csv")
    lab = _labels(tmp_path)
    s = tw.Session(src)
    s.set({"steps": [{"op": "join", "file": str(lab), "left_on": ["run_id"], "right_on": ["run_id"]}]})
    assert s.table().col("label")[0] == "ok"
    time.sleep(0.01)
    lab.write_text("run_id,label\n1,changed\n", encoding="utf-8")
    s.set({"steps": s.recipe["steps"]})
    assert s.table().col("label")[0] == "changed"


def test_run_recipe_on_skips_steps_using_missing_columns(tmp_path):
    src = _long_csv(tmp_path / "train.csv")
    recipe = tw.new_recipe(src, group="run_id", state="state", steps=[
        {"op": "fill", "cols": ["sensor", "state"], "how": "prev"},
        {"op": "replace", "col": "state", "from": ["A"], "to": "a"},
        {"op": "formula", "to": "d", "expr": "diff(sensor)"},
        {"op": "formula", "to": "is_b", "expr": "state = 'B'"},
        {"op": "rename", "col": "state", "to": "phase"},
        {"op": "filter", "col": "phase", "cmp": "not_empty"},
    ])
    new = _long_csv(tmp_path / "new.csv", with_state=False, runs=2)
    t, info = tw.run_recipe_on(recipe, new)
    assert t.names == ["run_id", "step", "sensor", "d"] and t.n == 12
    assert [(x["step"], x["partial"]) for x in info["skipped"]] == [(0, True), (1, False), (3, False), (4, False), (5, False)]
    assert info["skipped"][0]["missing"] == ["state"] and info["state"] is None and info["group"] == "run_id"
    with pytest.raises(DataError) as e:
        tw.run_recipe_on(recipe, new, skip_missing=False)
    assert e.value.step == 0
    summ = tw.new_recipe(src, group="run_id", steps=[{"op": "summarize", "aggs": [{"col": "sensor", "how": "mean"},
                                                                                 {"col": "state", "how": "mode"}]}])
    t, info = tw.run_recipe_on(summ, new)
    assert t.names == ["run_id", "sensor_mean"] and info["skipped"][0]["partial"]
    joined = tw.new_recipe(src, steps=[{"op": "join", "file": "x.csv", "left_on": ["state"], "right_on": ["state"]}])
    with pytest.raises(DataError) as e:
        tw.run_recipe_on(joined, new)
    assert e.value.step == 0 and "건너뛸 수 없음" in e.value.bare
    flat = (tmp_path / "flat2.csv")
    flat.write_text("step,sensor\n0,1\n1,2\n", encoding="utf-8")
    t, info = tw.run_recipe_on(tw.new_recipe(src, group="run_id", steps=[{"op": "formula", "to": "d", "expr": "diff(sensor)"}]), flat)
    assert t.col("d") == ["", "1"] and info["warnings"]


def test_needs_recipe_and_guess_task(tmp_path):
    src = _long_csv(tmp_path / "train.csv")
    s = tw.Session(src)
    s.set({"state": "state", "steps": [{"op": "formula", "to": "d", "expr": "diff(sensor)"}]})
    r = s.save(tmp_path / "out.csv")
    recipe = dict(s.recipe, result=r)
    assert r["task"] == "segmentation"
    assert tw.needs_recipe(recipe, ["run_id", "step", "sensor"])                      # 원본 모양 (상태 열 없음)
    assert tw.needs_recipe(recipe, ["run_id", "step", "sensor", "d"])                 # 원본 열도 다 있음 → 적용해도 같음
    only = tw.new_recipe(src, steps=[{"op": "drop_cols", "cols": ["step"]}])
    only["result"] = {"names": ["run_id", "sensor", "state"], "source_names": ["run_id", "step", "sensor", "state"], "state": "state"}
    assert not tw.needs_recipe(only, ["run_id", "sensor"])                             # 이미 결과 모양
    assert tw.needs_recipe(only, ["run_id", "step", "sensor"])
    assert tw.needs_recipe({"steps": []}, ["a"])
    t = _t(ROWS)
    assert tw.guess_task(t, "run_id", "state") == "segmentation"
    assert tw.guess_task(_t([["1", "0", "1", "A"], ["1", "1", "2", ""], ["2", "0", "3", "B"]]), "run_id", "state") == "classification"
    assert tw.guess_task(t, None, "state") is None


def test_table_job_reports_task(tmp_path):
    from blocklearning.core import Studio
    st = Studio()
    src = _long_csv(tmp_path / "long.csv")
    code, v = st.call("POST", "/api/table/open", {"path": str(src)})
    assert code == 200
    code, v = st.call("POST", "/api/table/set", {"recipe": {"group": "run_id", "state": "state", "steps": [
        {"op": "summarize", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "state", "how": "last"}]}]}})
    assert code == 200 and v["group"] is None and v["state"] is None
    code, v = st.call("POST", "/api/table/set", {"recipe": {"group": "run_id", "state": "state", "steps": []}})
    code, r = st.call("POST", "/api/table/save", {})
    assert code == 200 and r["task"] == "segmentation"
    code, j = st.call("POST", "/api/data/load", {"label_job": r["recipe"]})
    assert code == 200 and j["tablework"]["task"] == "segmentation"
    code, a = st.call("POST", "/api/table/attached", {})
    assert code == 200 and a == {"files": []}


def test_big_table_formula_and_summarize_speed():
    random.seed(0)
    n = 300_000
    rows = [[str(i // 300), str(i % 300), f"{random.random():.4f}", "AB"[(i % 300) > 150]] for i in range(n)]
    t = _t(rows)
    a = time.time()
    out, _ = _apply(t, {"op": "formula", "to": "d", "expr": "rolling_mean(sensor, 20) - lag(sensor)"})
    b = time.time()
    summ, _ = _apply(t, {"op": "summarize", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "state", "how": "mode"}],
                         "counts": [{"col": "state", "value": "A"}]})
    c = time.time()
    assert out.n == n and summ.n == 1000
    assert b - a < 5 and c - b < 5, (b - a, c - b)
