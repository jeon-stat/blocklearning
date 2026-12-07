"""표 다듬기 화면(static/tablework.js)의 순수 함수: 단계 요약·바뀐 양, 이름 바꾸기 따라가기, 새 단계 기본값, 순서 바꾸기.
화면 파일 연결(label.html·boot.js·web.js·labels.js·app.js)도. node가 있으면 실행."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import blocklearning
from blocklearning import tablework as tw

STATIC = Path(blocklearning.__file__).parent / "static"
TW = STATIC / "tablework.js"
node = pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")


def _run(js: str):
    code = f"const T = require({json.dumps(str(TW))});\nconst out = (() => {{ {js} }})();\nprocess.stdout.write(JSON.stringify(out));"
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@node
def test_step_summary_and_delta():
    s = lambda step: _run(f"return T.stepSummary({json.dumps(step, ensure_ascii=False)});")
    assert s({"op": "drop_cols", "cols": ["memo"]}) == "memo"
    assert s({"op": "drop_cols", "cols": ["a", "b", "c"]}) == "a 외 2"
    assert s({"op": "rename", "col": "temp", "to": "temp_c"}) == "temp → temp_c"
    assert s({"op": "fill", "cols": ["phase"], "how": "prev", "per_sample": True}) == "phase · 앞 값 · 샘플 안"
    assert s({"op": "fill", "cols": ["x"], "how": "value", "value": "0", "per_sample": False}) == "x · 정한 값 0"
    assert s({"op": "replace", "cols": ["phase"], "pairs": [["", "전환"]]}) == "phase · (빈 칸)→전환"
    assert s({"op": "replace", "cols": ["p"], "from": ["a", "b"], "to": "c"}) == "p · a→c, b→c"         # 예전 모양(from·to)도
    assert s({"op": "filter", "col": "t", "cmp": ">=", "value": "5", "keep": True}) == "t ≥ 5 남기기"
    assert s({"op": "filter", "col": "x", "cmp": "empty", "keep": False}) == "x 빈 칸 빼기"
    assert s({"op": "sort", "by": [{"col": "run"}, {"col": "t", "desc": True}]}) == "run ↑ · t ↓"
    d = lambda rep, prev: _run(f"return T.stepDelta({json.dumps(rep)}, {json.dumps(prev)});")
    assert d({"op": "drop_cols", "n_rows": 10, "n_cols": 6, "dropped": 0, "changed": 0}, {"n_rows": 10, "n_cols": 7}) == "−1열"
    assert d({"op": "filter", "n_rows": 8, "n_cols": 7, "dropped": 1200, "changed": 0}, {"n_rows": 10, "n_cols": 7}) == "−1,200행"
    assert d({"op": "fill", "n_rows": 10, "n_cols": 7, "dropped": 0, "changed": 1440}, {"n_rows": 10, "n_cols": 7}) == "빈 −1,440"
    assert d({"error": {"message": "x"}}, None) == "!" and d(None, None) == ""


@node
def test_names_follow_like_python():
    """followName은 tablework._follow와 같게, originName은 그 거꾸로."""
    steps = [{"op": "rename", "col": "temp", "to": "temp_c"}, {"op": "drop_cols", "cols": ["memo"]},
             {"op": "rename", "col": "temp_c", "to": "t2"}]
    for name in ("temp", "memo", "run", None):
        assert _run(f"return T.followName({json.dumps(name)}, {json.dumps(steps)});") == tw._follow(name, steps)
    assert _run(f"return T.originName('t2', {json.dumps(steps)});") == "temp"
    assert _run(f"return T.originName('run', {json.dumps(steps)});") == "run"


@node
def test_follow_rename_changes_later_steps():
    later = [{"op": "fill", "cols": ["temp"], "how": "prev"}, {"op": "filter", "col": "temp", "cmp": ">", "value": "1"},
             {"op": "sort", "by": [{"col": "temp", "desc": False}, {"col": "run"}]},
             {"op": "rename", "col": "x", "to": "temp"}, {"op": "fill", "cols": ["temp"], "how": "next"}]
    out = _run(f"return T.followRename({json.dumps(later)}, 'temp', 'temp_c');")
    assert out[0]["cols"] == ["temp_c"] and out[1]["col"] == "temp_c" and out[2]["by"][0]["col"] == "temp_c" and out[2]["by"][1]["col"] == "run"
    assert out[3] == later[3] and out[4]["cols"] == ["temp"]                        # 그 이름이 다시 생기면 멈춤
    names = ["run", "temp", "x"]                                                    # 따라 바꾼 레시피는 Python 검사도 통과
    tw.check(names, tw.new_recipe(steps=[{"op": "rename", "col": "temp", "to": "temp_c"}] + out[:3]))


@node
def test_default_step_and_move():
    cols = [{"name": "run", "kind": "number", "empty": 0}, {"name": "t", "kind": "number", "empty": 0},
            {"name": "phase", "kind": "text", "empty": 40}]
    ds = lambda op, col=None: _run(f"return T.defaultStep({json.dumps(op)}, {json.dumps(col)}, {json.dumps(cols)}, 'run');")
    assert ds("fill") == {"op": "fill", "cols": ["phase"], "how": "prev", "per_sample": True}    # 빈 칸이 가장 많은 열
    assert ds("filter") == {"op": "filter", "col": "phase", "cmp": "not_empty", "keep": True}
    assert ds("drop_cols") == {"op": "drop_cols", "cols": ["t"]}                                 # 샘플 번호 열은 빼지 않음
    assert ds("drop_cols", "run") == {"op": "drop_cols", "cols": ["t"]}
    assert ds("rename", "t") == {"op": "rename", "col": "t", "to": "t"}
    assert ds("sort") == {"op": "sort", "by": [{"col": "run", "desc": False}]}
    assert ds("replace", "phase") == {"op": "replace", "cols": ["phase"], "pairs": [["", ""]]}
    names = [c["name"] for c in cols]
    for op in ("fill", "filter", "drop_cols", "rename", "sort", "replace"):                     # 기본값은 그대로 검사를 통과
        tw.check(names, tw.new_recipe(group="run", steps=[ds(op)]))
    steps = [{"op": "a"}, {"op": "b"}, {"op": "c"}]
    assert _run(f"return T.moveStep({json.dumps(steps)}, 1, 1);") == {"steps": [{"op": "b"}, {"op": "a"}, {"op": "c"}], "at": 2}
    assert _run(f"return T.moveStep({json.dumps(steps)}, 1, -1);") is None
    assert _run(f"return T.moveStep({json.dumps(steps)}, 3, 1);") is None
    assert _run("return T.stateOrder(['2', '10', '', '1', '2']);") == ["1", "2", "10"]
    assert _run("return T.stateOrder(['b', 'a', 'b']);") == ["a", "b"]


@node
def test_tablework_js_compiles_with_label_scripts():
    srcs = [STATIC / "label.js", TW, STATIC / "labels.js", STATIC / "app.js"]
    code = ("const vm = require('vm'); const fs = require('fs');"
            f"const src = {json.dumps([str(s) for s in srcs])}.map((p) => fs.readFileSync(p, 'utf8')).join(String.fromCharCode(10));"
            "try { new vm.Script(src); } catch (e) { console.error(e.message); process.exit(3); }")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr


def test_page_wiring():
    html = (STATIC / "label.html").read_text(encoding="utf-8")
    assert html.index("/static/label.js") < html.index("/static/tablework.js")
    for el in ("tw-start-title", "tw-start-row", "tw-drop", "tw-path", "tw-pick", "tw-work", "tw-tools", "tw-group", "tw-save",
               "tw-steps", "tw-add", "tw-kinds", "tw-graph-box", "tw-table-wrap", "tw-colmenu"):
        assert f'id="{el}"' in html, el
    assert 'class="row tw-tools"' in html and "lab-tools" not in html[html.index('id="tw-work"'):]   # 폰에서 [저장]이 밀려 숨지 않게
    start = html[html.index('id="lab-start"'):html.index('id="lab-work"')]                  # 처음 화면 세 칸: 내 작업(작업 파일 열기) / 새 작업 / 표 다듬기
    assert start.index('id="lab-sec-open"') < start.index('id="lab-sec-new"') < start.index('id="lab-sec-tw"') < start.index('id="tw-start-title"')
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert '"label.js", "tablework.js", "labels.js"' in boot
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    assert '"tablework.py"' in web and "tableFile" in web and 'kind === "tablework"' in web
    store = (STATIC / "store.js").read_text(encoding="utf-8")
    assert '"/out"' in store and store.count('"/out"') == 3                      # 결과 CSV: 저장·읽기·지우기
    assert store.count('"/joins"') == 3                                             # 잇는 표 사본: 저장·읽기·지우기
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "r.tablework" in app and "openPick(t.path, null, { group: t.group, state: t.state || t.target || null, task: t.task || null, recipe: t.recipe || null })" in app
    assert "o.tablework = tw.recipe" in app and 'id="predict-recipe"' in (STATIC / "index.html").read_text(encoding="utf-8")
    assert '"graph.js", "tablework.js", "audio.js"' in boot
    js = TW.read_text(encoding="utf-8")
    assert "title=" not in js and 'title="' not in html[html.index('id="tw-work"'):html.index("</main>")]   # 툴팁 없음
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert ".tw-layout" in css and "#tw-start-row" in css
