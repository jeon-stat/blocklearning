"""표 다듬기 (tablework): 단계마다의 계산, 샘플 경계, 레시피 JSON 왕복, 저장한 CSV를 ②의 읽기로 다시 읽기."""
import csv
import json

import pytest

from blocklearning import tablework as tw
from blocklearning.data import DataError, load_csv
from blocklearning.segment import load_segment_csv


def _long(tmp_path, n_samples=6, length=20, name="long.csv"):
    """가짜 긴 표: 샘플마다 length행, Stage는 앞 몇 행과 중간에 빈 칸, 값 열 하나는 빈 칸, 글자 열(장비)."""
    lines = ["run_id,step,sensor,Stage,Tool"]
    for s in range(1, n_samples + 1):
        for t in range(length):
            stage = "" if t in (0, 7, 8) else ("0" if t < 10 else "1")
            val = "" if t == 5 else f"{(s * 0.1 + t * 0.5):.3f}"
            lines.append(f"{s},{t},{val},{stage},{'A' if s % 2 else 'B'}")
    f = tmp_path / name
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f


def _t(rows, names=("g", "x", "s")):
    return tw.Table.from_rows(list(names), [list(r) for r in rows])


def _steps(*steps, group=None):
    return tw.new_recipe(group=group, steps=list(steps))


# ---------------------------------------------------------------- 읽기·표

def test_read_and_table_shape(tmp_path):
    t = tw.read(_long(tmp_path))
    assert t.names == ["run_id", "step", "sensor", "Stage", "Tool"]
    assert t.n == 120 and t.rows(0, 2)[0] == ["1", "0", "0.100", "", "A"] and t.rn[:2] == [1, 2]   # 데이터 행 번호 (머리글 다음 행 = 1)


def test_from_rows_pads_dedupes_and_strips():
    t = tw.Table.from_rows(["a", "a", "b"], [["1", " 2 "], ["3", "4", "   ", "6"]])
    assert t.names == ["a", "a (2)", "b", "열 4"]
    assert t.rows() == [["1", "2", "", ""], ["3", "4", "", "6"]]          # 공백뿐인 칸 = 빈 칸


# ---------------------------------------------------------------- 단계

def test_drop_and_rename():
    t = _t([["1", "2", "a"]])
    out, rep = tw.apply(t, _steps({"op": "drop_cols", "cols": ["x"]}, {"op": "rename", "col": "s", "to": "state"}))
    assert out.names == ["g", "state"] and out.rows() == [["1", "a"]]
    assert t.names == ["g", "x", "s"]                         # 원본은 그대로
    with pytest.raises(DataError) as e:
        tw.apply(t, _steps({"op": "rename", "col": "x", "to": "s"}))
    assert "이미 있음" in str(e.value) and e.value.step == 0


def test_fill_prev_next_stay_inside_group():
    rows = [["1", "", ""], ["1", "", "a"], ["1", "", ""], ["2", "", ""], ["2", "", "b"], ["2", "", ""]]
    t = _t(rows)
    out, rep = tw.apply(t, _steps({"op": "fill", "col": "s", "how": "prev"}, group="g"))
    assert out.col("s") == ["", "a", "a", "", "b", "b"]          # 샘플 2의 첫 칸은 샘플 1의 'a'를 받지 않음
    assert rep["steps"][0]["changed"] == 2 and rep["steps"][0]["warnings"]
    out, _ = tw.apply(t, _steps({"op": "fill", "col": "s", "how": "next"}, group="g"))
    assert out.col("s") == ["a", "a", "", "b", "b", ""]
    out, _ = tw.apply(t, _steps({"op": "fill", "col": "s", "how": "prev"}))       # 샘플 번호 열이 없으면 표 전체
    assert out.col("s") == ["", "a", "a", "a", "b", "b"]
    assert t.col("s") == ["", "a", "", "", "b", ""]


def test_fill_whitespace_is_empty_and_value():
    t = _t([["1", "2", "  "], ["1", "3", "x"]])
    out, rep = tw.apply(t, _steps({"op": "fill", "cols": ["s"], "how": "value", "value": "없음"}))
    assert out.col("s") == ["없음", "x"] and rep["steps"][0]["changed"] == 1


def test_fill_interp_numeric_group_ends():
    rows = [["1", "", ""], ["1", "1", ""], ["1", "", ""], ["1", "3", ""], ["1", "", ""],
            ["2", "10", ""], ["2", "", ""], ["2", "", ""], ["2", "16", ""]]
    out, rep = tw.apply(_t(rows), _steps({"op": "fill", "col": "x", "how": "interp"}, group="g"))
    assert out.col("x") == ["1", "1", "2", "3", "3", "10", "12", "14", "16"]
    out, _ = tw.apply(_t([["1", "1.5", ""], ["1", "", ""], ["1", "2", ""]]), _steps({"op": "fill", "col": "x", "how": "interp"}))
    assert out.col("x")[1] == "1.75"
    with pytest.raises(DataError) as e:
        tw.apply(_t([["1", "a", "b"], ["1", "", "c"]]), _steps({"op": "fill", "col": "x", "how": "interp"}))
    assert "숫자 열이 아님" in str(e.value)


def test_fill_drop_rows():
    out, rep = tw.apply(_t([["1", "", "a"], ["1", "2", ""], ["1", "3", "c"]]),
                        _steps({"op": "fill", "cols": ["x", "s"], "how": "drop_rows"}))
    assert out.rows() == [["1", "3", "c"]] and rep["steps"][0]["dropped"] == 2


def test_replace_exact_and_blank():
    t = _t([["1", "NA", "a"], ["1", "NAN", "ab"], ["1", "", "a"]])
    out, rep = tw.apply(t, _steps({"op": "replace", "col": "x", "from": ["NA", ""], "to": "0"},
                                  {"op": "replace", "col": "s", "from": "a", "to": "b"}))
    assert out.col("x") == ["0", "NAN", "0"] and out.col("s") == ["b", "ab", "b"]
    assert [s["changed"] for s in rep["steps"]] == [2, 2]


def test_filter_numeric_text_and_empty():
    t = _t([["1", "10", "a"], ["1", "9", "b"], ["1", "", "c"], ["1", "x", "a"]])
    keep = lambda st: tw.apply(t, _steps(st))[0].col("s")
    assert keep({"op": "filter", "col": "x", "cmp": "<", "value": "10"}) == ["b"]          # 숫자로: 9 < 10 (글자면 "9" > "10")
    assert keep({"op": "filter", "col": "x", "cmp": ">=", "value": 9.5}) == ["a"]
    assert keep({"op": "filter", "col": "x", "cmp": "empty"}) == ["c"]
    assert keep({"op": "filter", "col": "x", "cmp": "not_empty", "keep": False}) == ["c"]
    assert keep({"op": "filter", "col": "s", "cmp": "=", "value": "a", "keep": False}) == ["b", "c"]
    assert keep({"op": "filter", "col": "x", "cmp": "!=", "value": "10"}) == ["b", "c", "a"]
    _, rep = tw.apply(t, _steps({"op": "filter", "col": "x", "cmp": "=", "value": "1.0e1"}))
    assert rep["steps"][0]["dropped"] == 3
    with pytest.raises(DataError) as e:                                                 # 숫자 열에 글자로 크기 비교: 0행 대신 오류
        tw.apply(t.take([0, 1, 2]), _steps({"op": "filter", "col": "x", "cmp": ">=", "value": "abc"}))
    assert e.value.step == 0 and "숫자" in e.value.bare
    assert keep({"op": "filter", "col": "s", "cmp": ">=", "value": "b"}) == ["b", "c"]   # 글자 열은 글자로


def test_sort_stable_numeric_desc_empty_last_and_group_warning():
    t = _t([["1", "10", "a"], ["1", "9", "b"], ["2", "", "c"], ["2", "10", "d"], ["3", "x", "e"]])
    out, rep = tw.apply(t, _steps({"op": "sort", "by": [{"col": "x"}]}, group="g"))
    assert out.col("s") == ["b", "a", "d", "e", "c"]          # 9 < 10 (숫자), 같은 10은 원래 순서, 글자 → 빈 칸
    assert rep["steps"][0]["warnings"]                         # 샘플 1·2가 섞임
    out, rep = tw.apply(t, _steps({"op": "sort", "by": [{"col": "x", "desc": True}]}))
    assert out.col("s") == ["a", "d", "b", "e", "c"]          # 내림차순에서도 같은 값은 원래 순서, 빈 칸은 맨 뒤
    out, rep = tw.apply(t, _steps({"op": "sort", "by": [{"col": "g", "desc": True}, {"col": "x"}]}, group="g"))
    assert out.col("s") == ["e", "d", "c", "b", "a"] and not rep["steps"][0]["warnings"]


def test_group_follows_rename_and_drop():
    t = _t([["1", "", "a"], ["2", "", "b"]])
    _, rep = tw.apply(t, _steps({"op": "rename", "col": "g", "to": "id"}, group="g"))
    assert rep["group"] == "id"
    _, rep = tw.apply(t, _steps({"op": "drop_cols", "cols": ["g"]}, group="g"))
    assert rep["group"] is None and rep["steps"][0]["warnings"]


def test_check_errors_name_step():
    t = _t([["1", "2", "3"]])
    for steps, word in [([{"op": "nope"}], "모르는 단계"), ([{"op": "drop_cols", "cols": ["zz"]}], "'zz'"),
                        ([{"op": "drop_cols", "cols": ["x"]}, {"op": "fill", "col": "x", "how": "prev"}], "'x'"),
                        ([{"op": "fill", "col": "x", "how": "zero"}], "방법"),
                        ([{"op": "filter", "col": "x", "cmp": "<"}], "비교할 값")]:
        with pytest.raises(DataError) as e:
            tw.apply(t, _steps(*steps))
        assert word in e.value.issues[0].message and e.value.issues[0].hint
        assert e.value.step == len(steps) - 1
    with pytest.raises(DataError):
        tw.apply(t, tw.new_recipe(group="없는열"))


def test_fill_per_sample_off_and_state_follows():
    rows = [["1", "", "a"], ["2", "", ""], ["2", "", "b"]]
    r = _steps({"op": "fill", "col": "s", "how": "prev", "per_sample": False}, group="g")
    assert tw.apply(_t(rows), r)[0].col("s") == ["a", "a", "b"]
    r = tw.new_recipe(group="g", state="s", steps=[{"op": "rename", "col": "s", "to": "phase"}])
    _, rep = tw.apply(_t(rows), r)
    assert rep["state"] == "phase" and rep["steps"][0]["n_cols"] == 3
    assert tw.apply(_t(rows), tw.new_recipe(state="없음"))[1]["state"] is None    # 없는 상태 열은 없는 것으로 (식·잇기로 생길 열일 수 있음)


def test_apply_until_stops_before_bad_step():
    t = _t([["1", "a", ""], ["1", "", "x"]])
    r = _steps({"op": "fill", "col": "s", "how": "value", "value": "0"}, {"op": "drop_cols", "cols": ["s"]},
               {"op": "fill", "col": "s", "how": "prev"}, {"op": "sort", "by": [{"col": "x"}]})
    out, rep, ch = tw.apply_until(t, r, 4)                       # 3번째 단계가 뺀 열을 씀
    assert rep["error"]["step"] == 2 and rep["error"]["message"] == "열 's'이(가) 없음" and rep["error"]["hint"]
    assert out.names == ["g", "x"] and len(rep["steps"]) == 2 and ch["cells"] == {}
    r = _steps({"op": "fill", "col": "x", "how": "interp"})         # 칸을 봐야 아는 오류 (글자 열 보간)
    out, rep, _ = tw.apply_until(t, r, 1)
    assert rep["error"]["step"] == 0 and out is t
    with pytest.raises(DataError):
        tw.apply_until(t, r, 1, stop=False)


# ---------------------------------------------------------------- 미리보기·살펴보기

def test_apply_until_and_preview_marks():
    t = _t([["1", "", str(i)] for i in range(10)])
    r = _steps({"op": "fill", "col": "x", "how": "value", "value": "0"}, {"op": "filter", "col": "s", "cmp": ">=", "value": 4})
    t1, rep, ch = tw.apply_until(t, r, 1)
    assert len(rep["steps"]) == 1 and ch["cells"]["x"] == list(range(10)) and rep["steps"][0]["first"] == 0
    p = tw.preview(t1, 3, 4, ch)
    assert p["start"] == 3 and p["total"] == 10 and len(p["rows"]) == 4
    assert p["marks"] == [[0, 1], [1, 1], [2, 1], [3, 1]] and p["rn"] == [4, 5, 6, 7]
    t2, rep, ch = tw.apply_until(t, r, 2)
    assert t2.n == 6 and ch["cells"] == {} and tw.preview(t2, 0, 2)["rn"] == [5, 6]     # 원본 행 번호는 행을 빼도 따라감
    t0, rep, ch = tw.apply_until(t, r, 0)
    assert t0 is t and rep["steps"] == []


def test_profile_and_series(tmp_path):
    t = tw.read(_long(tmp_path, n_samples=3, length=12))
    p = tw.profile(t, "run_id")
    c = {d["name"]: d for d in p["columns"]}
    assert c["sensor"]["kind"] == "number" and c["sensor"]["empty"] == 3
    assert c["Stage"]["values"] == [["0", 21], ["1", 6]] and c["Stage"]["empty"] == 9
    assert c["Tool"]["kind"] == "text" and c["step"]["min"] == 0 and c["step"]["max"] == 11
    assert c["step"]["mean"] == pytest.approx(5.5) and c["Tool"]["top"] == ["A", 24] and c["Stage"]["top"] == ["0", 21]
    assert p["group"] == {"name": "run_id", "samples": 3, "contiguous": True, "length": {"min": 12, "max": 12, "median": 12}}
    assert tw.sample_keys(t, "run_id") == ["1", "2", "3"]
    s = tw.sample_series(t, "run_id", 2)
    assert s["rows"] == list(range(12, 24)) and "run_id" not in s["values"]
    assert s["values"]["sensor"][5] is None and s["values"]["sensor"][0] == pytest.approx(0.2)
    assert s["values"]["Tool"][0] == "B" and {d["name"]: d["kind"] for d in s["columns"]}["Tool"] == "text"
    with pytest.raises(DataError):
        tw.sample_series(t, "run_id", 99)
    assert tw.sample_series(t, None)["rows"] == list(range(36))


# ---------------------------------------------------------------- 레시피·저장·다시 읽기

def test_recipe_json_roundtrip(tmp_path):
    src = _long(tmp_path)
    r = tw.new_recipe(src, None, "run_id", [{"op": "drop_cols", "cols": ["step"]},
                                              {"op": "fill", "col": "Stage", "how": "prev"},
                                              {"op": "sort", "by": [{"col": "run_id", "desc": False}]}])
    f = tmp_path / "r.json"
    tw.save_recipe(f, r)
    back = tw.load_recipe(f)
    assert back["source_rel"] == "long.csv" and back["version"] == 1
    assert {k: v for k, v in back.items() if k != "source_rel"} == json.loads(json.dumps(r))
    a, _ = tw.run_recipe(back)
    b, _ = tw.apply(tw.read(src), r)
    assert a.rows() == b.rows()
    moved = tmp_path / "옮김"                                    # 폴더째 옮김: 원본은 레시피 파일 기준 상대 경로로 찾음
    moved.mkdir()
    src.rename(moved / src.name)
    f.rename(moved / "r.dltable")
    again = tw.load_recipe(moved / "r.dltable")
    assert again["source"] == str((moved / src.name).resolve()) and tw.run_recipe(again)[0].rows() == b.rows()
    with pytest.raises(DataError):
        tw.parse_recipe('{"version": 1, "steps": [{"op": "transpose"}]}')
    with pytest.raises(DataError):
        tw.parse_recipe('{"version": 99, "steps": []}')
    with pytest.raises(DataError):
        tw.parse_recipe("not json")


def test_saved_csv_reads_back_with_loaders(tmp_path):
    src = _long(tmp_path, n_samples=12, length=20)
    r = tw.new_recipe(src, None, "run_id", [{"op": "drop_cols", "cols": ["step", "Tool"]},
                                              {"op": "fill", "col": "sensor", "how": "interp"},
                                              {"op": "fill", "col": "Stage", "how": "prev"}])
    t, rep = tw.run_recipe(r)
    out = tmp_path / "out.csv"
    assert tw.save_csv(out, t) == 240
    assert out.read_bytes()[:3] == b"\xef\xbb\xbf"              # UTF-8 BOM
    with open(out, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["run_id", "sensor", "Stage"] and len(rows) == 241
    assert rows[1] == ["1", "0.100", ""] and rows[6][1] == "2.6"          # 샘플 첫 칸은 앞 값이 없어 빈 칸, 5번 칸은 보간
    d = load_segment_csv(str(out), group=0, length=10)                    # 상태 = 마지막 열(Stage), 기록마다 창 2개
    assert d.X_train.shape[1] == 10 and 12 <= len(d.X_train) + len(d.X_test) <= 24   # 첫 행의 빈 상태: 창을 빼거나 그 시점만 뺌
    t2, _ = tw.run_recipe(tw.new_recipe(src, None, "run_id", [{"op": "drop_cols", "cols": ["step", "Stage"]},
                                                                 {"op": "fill", "col": "sensor", "how": "interp"}]))
    tw.save_csv(out, t2)
    d = load_csv(str(out), group=0, label_col=2)                          # ②의 '샘플 번호' 읽기: 샘플 하나 = 행 20개, 정답 = Tool
    assert len(d.X_train) + len(d.X_test) == 12 and sorted(d.classes) == ["A", "B"]


def test_long_table_speed():
    """수십만 행: 단계 적용이 몇 초 안 (웹은 이보다 몇 배 느리므로 넉넉히 잡지 않음)."""
    import time
    n = 200_000
    rows = [[str(i // 200), str(i % 200), "" if i % 7 == 0 else f"{i * 0.001:.3f}", "" if i % 5 == 0 else str(i % 3), "A"]
            for i in range(n)]
    t = tw.Table.from_rows(["g", "t", "v", "s", "k"], rows)
    r = _steps({"op": "drop_cols", "cols": ["t"]}, {"op": "fill", "col": "s", "how": "prev"},
               {"op": "fill", "col": "v", "how": "interp"}, {"op": "replace", "col": "k", "from": ["A"], "to": "B"},
               {"op": "filter", "col": "v", "cmp": ">", "value": "1"}, {"op": "sort", "by": [{"col": "g", "desc": True}]},
               group="g")
    t0 = time.perf_counter()
    out, rep = tw.apply(t, r)
    tw.profile(out, "g")
    assert time.perf_counter() - t0 < 6 and out.n > 0


# ---------------------------------------------------------------- 작업 (Session)·API (/api/table/*)

def test_session_caches_steps_before_the_edited_one(tmp_path):
    s = tw.Session(_long(tmp_path))
    assert s.recipe["group"] == "run_id" and s.done() == 0                 # 샘플 번호 열 짐작
    drop = {"op": "drop_cols", "cols": ["step"]}
    s.set({"steps": [drop, {"op": "fill", "cols": ["Stage"], "how": "prev", "per_sample": True}], "state": "Stage"})
    first = s._cache[1][1]
    v = s.view()
    assert v["done"] == 2 and v["n_cols"] == 4 and v["state"] == "Stage" and v["n_samples"] == 6
    assert v["steps"][1]["changed"] == 6 * 2 and v["changed"] == 12                # 샘플마다 7·8행 (0행은 앞 값이 없음)
    s.set({"steps": [drop, {"op": "fill", "cols": ["Stage"], "how": "next", "per_sample": True}]})
    assert s._cache[1][1] is first                                               # 앞 단계는 다시 계산하지 않음
    assert s.view(1)["n_cols"] == 4 and s.view(0)["n_cols"] == 5
    p = s.page(2, 0, 3, key="2")
    assert p["total"] == 20 and p["rows"][0][0] == "2" and p["rn"][0] == 21
    sr = s.series(2, "3")
    assert sr["key"] == "3" and len(sr["rows"]) == 20 and len(sr["state"]) == 20
    assert s.profile(2, ["Stage"])["columns"][0]["name"] == "Stage"


def test_session_error_step_and_rename_follow(tmp_path):
    s = tw.Session(_long(tmp_path))
    s.set({"steps": [{"op": "rename", "col": "Stage", "to": "phase"}, {"op": "fill", "cols": ["Stage"], "how": "prev"}],
           "state": "Stage"})
    v = s.view()
    assert s.done() == 1 and v["error"]["step"] == 1 and v["steps"][1] == {"error": v["error"]}
    assert v["state"] == "phase" and v["inputs"][1][3] == "phase"                # 상태 열은 이름 바꾸기를 따라감
    with pytest.raises(DataError):
        s.save(tmp_path / "x.csv")


def test_api_table_open_set_save_and_studio_job(tmp_path):
    from blocklearning.core import Studio
    st = Studio()
    src = _long(tmp_path)
    code, v = st.call("POST", "/api/table/open", {"path": str(src)})
    assert code == 200 and v["group"] == "run_id" and v["out"].endswith("long_다듬음.csv")
    recipe = {"steps": [{"op": "drop_cols", "cols": ["step", "Tool"]},
                        {"op": "fill", "cols": ["Stage"], "how": "prev", "per_sample": True},
                        {"op": "fill", "cols": ["Stage", "sensor"], "how": "next", "per_sample": True}],
              "state": "Stage"}
    code, v = st.call("POST", "/api/table/set", {"recipe": recipe, "k": 1, "key": "4"})
    assert code == 200 and v["k"] == 1 and v["page"]["key"] == "4" and v["page"]["total"] == 20
    code, r = st.call("POST", "/api/table/save", {})
    assert code == 200 and r["rows"] == 120 and r["cols"] == 3 and r["samples"] == 6
    rf = tmp_path / "long_다듬음.dltable"
    assert r["recipe"] == str(rf) and json.loads(rf.read_text(encoding="utf-8"))["result"]["group"] == "run_id"
    code, v = st.call("POST", "/api/table/load", {"file": str(rf)})                 # 다시 열기
    assert code == 200 and v["done"] == 3 and v["saved"]["rows"] == 120 and v["file"] == str(rf)
    code, j = st.call("POST", "/api/data/load", {"label_job": str(rf)})               # studio ?label=<.dltable>
    assert code == 200 and j["tablework"]["path"].endswith("long_다듬음.csv") and j["tablework"]["group"] == "run_id"
    assert j["tablework"]["state"] == "Stage" and j["label_name"] == "long_다듬음"
    d = load_segment_csv(j["tablework"]["path"], state_col=2, group=0, length=10)
    assert len(d.y_train) + len(d.y_test) >= 12
    code, e = st.call("POST", "/api/table/open", {"path": str(tmp_path / "없음.csv")})
    assert code == 400


def test_session_load_missing_source(tmp_path):
    src = _long(tmp_path)
    s = tw.Session(src)
    rf = tmp_path / "r.dltable"
    s.save(tmp_path / "out.csv", rf)
    src.unlink()
    with pytest.raises(DataError, match="원본 표를 찾을 수 없음"):
        tw.Session.load(rf)


def test_replace_pairs():
    t = _t([["1", "a", ""], ["1", "b", "x"], ["2", "", "y"]])
    out, rep = tw.apply(t, _steps({"op": "replace", "cols": ["x"], "pairs": [["a", "b"], ["b", "a"], ["", "z"]]}))
    assert out.col("x") == ["b", "a", "z"] and rep["steps"][0]["changed"] == 3       # 짝마다 따로 (a↔b 맞바꿈)
    with pytest.raises(DataError, match="두 번"):
        tw.check(t.names, _steps({"op": "replace", "cols": ["x"], "pairs": [["a", "b"], ["a", "c"]]}))
    with pytest.raises(DataError, match="바꿀 값"):
        tw.check(t.names, _steps({"op": "replace", "cols": ["x"], "pairs": []}))


def test_session_refuses_to_overwrite_the_source(tmp_path):
    """원본은 그대로: 결과를 원본 경로에 저장하면 오류 (단계를 다시 적용할 원본을 잃지 않게)."""
    src = _long(tmp_path)
    s = tw.Session(src)
    with pytest.raises(DataError):
        s.save(src)
    out = tmp_path / "out.csv"
    s.save(out)
    assert out.exists()
