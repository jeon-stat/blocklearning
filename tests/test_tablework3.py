"""표 다듬기 2단계 화면이 쓰는 것: 식 오류 위치(pos·end), 덜 정한 붙이기, ⑤ 추론에서 원본 모양 파일에 같은 단계 (설치형 경로)."""
import csv

import numpy as np
import pytest

from blocklearning import tablework as tw
from blocklearning.data import DataError


def _write(path, names, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        w.writerows(rows)
    return path


def _err_of(names, step):
    with pytest.raises(DataError) as e:
        tw.check(names, {"steps": [step]})
    return tw._error(e.value)


def test_formula_error_has_position_in_code_points():
    e = _err_of(["sensor"], {"op": "formula", "to": "x", "expr": "lag([sensor]"})
    assert e["pos"] == 3 and e["end"] == 4 and e["message"].startswith("4번째 글자 근처")
    e = _err_of(["값 a"], {"op": "formula", "to": "x", "expr": "[값 a] + [온도 값]"})
    assert (e["pos"], e["end"]) == (8, 14) and e["message"] == "9번째 글자 근처: 없는 열 [온도 값]"
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": "a + b"})
    assert (e["pos"], e["end"]) == (4, 5)
    e = _err_of(["a"], {"op": "fill", "cols": ["zz"], "how": "prev"})
    assert "pos" not in e


def test_join_without_file_is_a_pass_through(tmp_path):
    t = tw.Table.from_rows(["run_id", "v"], [["1", "2"]])
    out, rep = tw.apply(t, {"steps": [{"op": "join", "file": "", "left_on": [], "right_on": []}]})
    assert out.names == ["run_id", "v"] and rep["error"] is None
    assert tw.attached({"steps": [{"op": "join", "file": ""}]}) == []


def test_melt_with_no_value_columns_is_an_error():
    with pytest.raises(DataError, match="펼칠 값 열이 없음"):
        tw.check(["run_id", "a"], {"steps": [{"op": "melt", "id_cols": ["run_id"], "value_cols": []}]})


def test_pivot_last():
    t = tw.Table.from_rows(["run_id", "k", "v"], [["1", "a", "1"], ["1", "a", "2"], ["2", "a", "5"]])
    out, rep = tw.apply(t, {"steps": [{"op": "pivot", "index": ["run_id"], "columns": "k", "values": "v", "agg": "last"}]})
    assert out.col("a") == ["2", "5"] and "마지막 값" in rep["steps"][0]["warnings"][0]


def _raw(path, runs, memo=True, label=True):
    names = ["run_id", "step", "sensor"] + (["memo"] if memo else []) + (["label"] if label else [])
    rows = []
    for r in runs:
        for s in range(4):
            rows.append([str(r), str(s), str(r * 1.5 + s)] + (["x"] if memo else []) + (["A" if r % 2 else "B"] if label else []))
    return _write(path, names, rows)


def test_predict_applies_recipe_to_raw_shaped_file(tmp_path):
    from blocklearning import predict
    from blocklearning.core import Studio
    st = Studio()
    raw = _raw(tmp_path / "raw.csv", range(1, 13))
    assert st.call("POST", "/api/table/open", {"path": str(raw)})[0] == 200
    steps = [{"op": "drop_cols", "cols": ["memo"]}, {"op": "formula", "to": "s2", "expr": "[sensor] * 2"},
             {"op": "summarize", "by": "run_id", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "s2", "how": "max"},
                                                          {"col": "label", "how": "last"}]}]
    code, v = st.call("POST", "/api/table/set", {"recipe": {"group": "run_id", "steps": steps}})
    assert code == 200 and v["error"] is None and v["groups"] == ["run_id", "run_id", "run_id"]
    code, r = st.call("POST", "/api/table/save", {})
    assert code == 200
    code, j = st.call("POST", "/api/data/load", {"label_job": r["recipe"]})
    rec = j["tablework"]["recipe"]
    assert rec["steps"] == steps and rec["result"]["names"] == ["run_id", "sensor_mean", "s2_max", "label_last"]
    code, j = st.call("POST", "/api/data/load", {"path": j["tablework"]["path"], "targets": [3], "skip": [0], "tablework": rec,
                                                 "test_ratio": 0.25})
    assert code == 200, j
    d = st.data
    assert d.source["tablework"]["steps"] == steps
    new = _raw(tmp_path / "new.csv", [3, 4], memo=False, label=False)
    got = predict.read_new(d, {"path": str(new)})
    info = got["recipe"]
    assert info["total"] == 3 and info["applied"] == 2 and info["n_rows"] == 2 and info["source_rows"] == 8
    assert [x["skipped"] for x in info["steps"]] == [True, False, False] and info["steps"][2]["partial"]
    shaped = _write(tmp_path / "shaped.csv", ["run_id", "sensor_mean", "s2_max"], [["3", "6", "15"], ["4", "7.5", "18"]])
    plain = predict.read_new(d, {"path": str(shaped)})
    assert "recipe" not in plain and np.allclose(got["X"], plain["X"])
    again = st.load_source(d.source)                         # 프로젝트 다시 열기: 레시피가 출처에 남음
    assert again and st.data.source["tablework"]["steps"] == steps


def test_predict_recipe_errors_name_the_step(tmp_path):
    from blocklearning import predict
    from blocklearning.core import Studio
    st = Studio()
    raw = _raw(tmp_path / "raw.csv", range(1, 13))
    st.call("POST", "/api/table/open", {"path": str(raw)})
    steps = [{"op": "summarize", "by": "run_id", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "label", "how": "last"}]}]
    st.call("POST", "/api/table/set", {"recipe": {"group": "run_id", "steps": steps}})
    r = st.call("POST", "/api/table/save", {})[1]
    rec = st.call("POST", "/api/data/load", {"label_job": r["recipe"]})[1]["tablework"]["recipe"]
    code, j = st.call("POST", "/api/data/load", {"path": r["path"], "targets": [2], "skip": [0], "tablework": rec, "test_ratio": 0.25})
    assert code == 200, j
    bad = _write(tmp_path / "bad.csv", ["step", "sensor", "memo"], [["0", "1", "x"]])
    with pytest.raises(DataError, match="표 다듬기 1번째 단계"):
        predict.read_new(st.data, {"path": str(bad)})


def test_run_recipe_on_skips_join_whose_file_is_gone(tmp_path):
    lab = _write(tmp_path / "labels.csv", ["run_id", "label"], [["1", "A"]])
    raw = _write(tmp_path / "raw.csv", ["run_id", "v"], [["1", "2"]])
    recipe = tw.new_recipe(str(raw), steps=[{"op": "join", "file": "labels.csv", "left_on": ["run_id"], "right_on": ["run_id"]}])
    t, info = tw.run_recipe_on(recipe, raw)
    assert t.names == ["run_id", "v", "label"]
    lab.unlink()
    t, info = tw.run_recipe_on(recipe, raw)
    assert t.names == ["run_id", "v"] and info["skipped"] == [{"step": 0, "op": "join", "missing": ["labels.csv"], "partial": False}]


def test_view_marks_number_columns(tmp_path):
    p = _write(tmp_path / "wide.csv", ["run_id", "label", "t0", "t1"],
               [[i, "ok" if i % 2 else "bad", i % 3, 1.5 * i] for i in range(1, 9)])
    c = {d["name"]: d for d in tw.Session(p).view()["cols"]}
    assert c["run_id"]["ident"] is True                       # 정수이고 행마다 다름
    assert c["t0"]["ident"] is False and c["t1"]["ident"] is False and c["label"]["ident"] is False


def test_formula_limits_are_korean_errors_not_recursion():
    from blocklearning import tablexpr as X
    deep = "(" * (X.MAX_NEST + 5) + "[a]" + ")" * (X.MAX_NEST + 5)
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": deep})
    assert f"괄호가 너무 깊음 (최대 {X.MAX_NEST}겹)" in e["message"] and (e["pos"], e["end"]) == (X.MAX_NEST, X.MAX_NEST + 1)
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": "abs(" * 30 + "[a]" + ")" * 30})
    assert "괄호가 너무 깊음" in e["message"]
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": "-" * 40 + "[a]"})
    assert "부호가 너무 깊음" in e["message"]
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": "+".join(["a"] * 300)})
    assert "식이 너무 길게 이어짐" in e["message"] and e["pos"] is not None
    e = _err_of(["a"], {"op": "formula", "to": "x", "expr": "[a]" + " " * 3000})
    assert "식이 너무 김" in e["message"]
    ok = " + ".join(["[a]"] * 100)                                    # 한도 안은 계산됨
    t = tw.Table(["a"], [["1", "2"]], 2)
    out, _ = tw.apply(t, tw.new_recipe(steps=[{"op": "formula", "to": "x", "expr": ok}]))
    assert out.col("x") == ["100", "200"]


def test_formula_error_spans_point_at_the_wrong_part():
    e = _err_of(["x"], {"op": "formula", "to": "y", "expr": "round([x], 1.5)"})
    assert (e["pos"], e["end"]) == (11, 14)                            # 1.5
    e = _err_of(["x"], {"op": "formula", "to": "y", "expr": "1 + if(1, 2)"})
    assert (e["pos"], e["end"]) == (4, 6)                              # if
    e = _err_of(["x"], {"op": "formula", "to": "y", "expr": "rolling_mean([x], 0)"})
    assert (e["pos"], e["end"]) == (18, 19)
    e = _err_of(["x"], {"op": "formula", "to": "y", "expr": "foo([x])"})
    assert (e["pos"], e["end"]) == (0, 3)


def test_state_can_be_a_column_made_by_a_step(tmp_path):
    p = _write(tmp_path / "long.csv", ["run_id", "step", "sensor"],
               [[r, s, s * (2 if r % 2 else 1)] for r in (1, 2, 3) for s in range(6)])
    ses = tw.Session(p)
    ses.set({"group": "run_id", "state": "phase", "steps": [
        {"op": "formula", "to": "phase", "expr": "if([step] < 3, 'a', 'b')"},
        {"op": "rename", "col": "phase", "to": "단계"}]})
    assert ses.recipe["state"] == "phase"
    assert ses.names_at(0)["state"] is None and ses.names_at(1)["state"] == "phase" and ses.names_at(2)["state"] == "단계"
    v = ses.view()
    assert v["state"] == "단계"
    ses.set({"steps": ses.recipe["steps"] + [{"op": "drop_cols", "cols": ["단계"]}]})
    assert ses.view()["state"] is None


def _trained(tmp_path, steps, inputs_skip=(0,)):
    from blocklearning.core import Studio
    st = Studio()
    raw = _raw(tmp_path / "raw.csv", range(1, 13))
    st.call("POST", "/api/table/open", {"path": str(raw)})
    code, v = st.call("POST", "/api/table/set", {"recipe": {"group": "run_id", "steps": steps}})
    assert code == 200 and v["error"] is None, v
    code, r = st.call("POST", "/api/table/save", {})
    code, j = st.call("POST", "/api/data/load", {"label_job": r["recipe"]})
    rec, names = j["tablework"]["recipe"], j["tablework"]["recipe"]["result"]["names"]
    code, j = st.call("POST", "/api/data/load", {"path": j["tablework"]["path"], "targets": [len(names) - 1],
                                                 "skip": list(inputs_skip), "tablework": rec, "test_ratio": 0.25})
    assert code == 200, j
    return st.data


def test_predict_names_the_missing_source_column(tmp_path):
    from blocklearning import predict
    steps = [{"op": "formula", "to": "m", "expr": "len([memo])"},
             {"op": "summarize", "by": "run_id", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "m", "how": "max"},
                                                          {"col": "label", "how": "last"}]}]
    d = _trained(tmp_path, steps)
    new = _raw(tmp_path / "new.csv", [3, 4], memo=False, label=False)      # memo가 없음: 식을 건너뛰어 m_max가 안 생김
    with pytest.raises(DataError) as e:
        predict.read_new(d, {"path": str(new)})
    assert e.value.issues[0].message == "원본 열 'memo'이(가) 없음 (표 다듬기 1단계가 씀)"


def test_predict_long_result_names_rows_by_sample(tmp_path):
    from blocklearning import predict
    steps = [{"op": "summarize", "by": "run_id", "aggs": [{"col": "sensor", "how": "mean"}, {"col": "label", "how": "last"}]}]
    d = _trained(tmp_path, steps)
    got = predict.read_new(d, {"path": str(_raw(tmp_path / "new.csv", [7, 8, 9], memo=False, label=False))})
    assert got["names"] == ["7", "8", "9"]
