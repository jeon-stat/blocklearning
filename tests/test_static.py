"""화면 파일: 필요한 파일이 있고, index.html이 레포 안의 Blockly와 화면 스크립트를 부르며, 외부 주소를 쓰지 않는다."""
import re
from pathlib import Path

import blocklearning

STATIC = Path(blocklearning.__file__).parent / "static"
FILES = ["index.html", "app.js", "graph.js", "style.css"]


def test_files_exist():
    for f in FILES:
        assert (STATIC / f).is_file(), f


def test_index_loads_local_scripts_in_order():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    order = [html.find(s) for s in ("/static/graph.js", "/static/app.js")]
    assert "flow.js" not in html and not (STATIC / "flow.js").exists()
    assert all(i >= 0 for i in order) and order == sorted(order)
    assert "/static/style.css" in html


def test_no_external_urls():
    for f in ("index.html", "app.js", "graph.js", "style.css"):
        text = (STATIC / f).read_text(encoding="utf-8")
        assert not re.search(r"https?://", text), f


def test_all_layer_types_in_palette():
    """검사가 아는 층은 모두 왼쪽 목록에 (Input·Repeat·옛 블록 묶음 빼고)."""
    from blocklearning.graph import LAYER_TYPES
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    for t in LAYER_TYPES:
        if t in ("input", "repeat", "branch", "residual"):
            continue
        assert f'type: "{t}"' in js, t


def test_graph_editing_help_is_folded():
    """조작 설명은 단계 첫머리 줄글이 아니라 오른쪽 [조작 방법] (접힘) 안에만."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    model = html[html.find('id="step-model"'):html.find('id="step-train"')]
    assert '<p class="lead">' not in model
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert '<details class="keys"><summary>조작 방법</summary>' in js and "동그라미" in js


def test_graph_editor_has_ports_and_edge_picking():
    """선 잇기(상자 아래 출력 손잡이)와 선 고르기(data-edge)가 화면에 있음."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert 'class="port"' in js and "data-edge=" in js and "function mount(" in js
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "StudioGraph" in app and "StudioFlow" not in app and "blocks" not in app


def test_no_third_party_editor():
    """흐름도 편집기는 직접 그림 (Blockly 등 외부 라이브러리 없음)."""
    assert not (STATIC / "vendor").exists()
    assert "Blockly" not in (STATIC / "app.js").read_text(encoding="utf-8")


def test_four_steps_start_with_task():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="step-remote"' not in html
    pos = [html.find(f'id="step-{s}"') for s in ("task", "data", "model", "train")]
    assert all(i >= 0 for i in pos) and pos == sorted(pos)


def test_image_inputs_exist():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for i in ("folder-path", "folder-size", "btn-folder", "image-width"):
        assert f'id="{i}"' in html, i


def test_hidden_attribute_always_hides():
    """display: flex 같은 스타일이 hidden 속성을 덮어쓰면 숨긴 칸(예: 이미지 폴더 칸)이 다른 과제에서도 보임."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", css)


def test_series_folder_inputs_exist():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for i in ("series-row", "series-path", "btn-series-scan", "series-box", "series-columns", "series-length",
              "series-resample", "series-label-file", "btn-series-load", "series-guide"):
        assert f'id="{i}"' in html, i


def test_series_label_file_is_reachable_before_scan():
    """정답 표 칸이 살펴보기 결과 칸(처음엔 숨김) 안에 있으면, 살펴보기가 실패할 때 넣을 방법이 없음."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    row = html[html.find('id="series-row"'):]
    assert row.find('id="series-label-file"') < row.find('id="series-box"')


def test_label_page_can_go_back_to_start():
    """열린 작업이 있어도 시작 화면(데이터 종류·정답 종류 고르기)으로 돌아갈 수 있어야 한다."""
    html = (STATIC / "label.html").read_text(encoding="utf-8")
    js = (STATIC / "label.js").read_text(encoding="utf-8")
    header = html[html.find('<header'):html.find('</header>')]
    assert 'id="lab-switch"' in header                       # 위쪽 줄에 늘 보이는 버튼
    assert 'id="lab-back"' in html                           # 시작 화면에서 지금 작업으로 돌아가기
    assert '$("lab-switch").onclick' in js and '$("lab-back").onclick' in js


def test_label_start_text_names_every_data_kind():
    """데이터 준비 처음 화면: 설명 문단 없이 (설명서로), 데이터 고르기 칸이 모든 종류를 보여 줌. 화면 이름은 '데이터 준비'."""
    html = (STATIC / "label.html").read_text(encoding="utf-8")
    assert 'class="lead"' not in html and "<h2>데이터 준비</h2>" in html and "<title>BlockLearning · 데이터 준비</title>" in html
    kinds = html[html.find('<select id="lab-kind">'):]
    kinds = kinds[:kinds.find("</select>")]
    for word in ("시계열", "이미지", "표", "소리"):
        assert word in kinds, word
    for v in ("series_folder", "image_folder", "table", "audio_folder"):
        assert f'value="{v}"' in kinds, v
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<button id="btn-label">데이터 준비 ↗</button>' in index and "라벨링" not in index
    assert html.index("/static/audio.js") < html.index("/static/label.js")
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert '"audio.js", "label.js"' in boot


def test_label_use_opens_studio_like_web():
    """[학습 데이터로 쓰기]: 설치형도 웹처럼 studio 새 탭(?label=)이 ② 불러오기로 받아 작업 이름·자동 과제로 새 프로젝트를 만듦."""
    js = (STATIC / "label.js").read_text(encoding="utf-8")
    use = js[js.index('$("lab-use").onclick'):]
    use = use[:use.index("\n};")]
    assert 'window.open("/?label=" + encodeURIComponent(S.state.file)' in use and '"&confirmed=1"' in use and "/api/label/use" not in use
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    init = projects[projects.index("async function init()"):projects.index("async function resume()")]
    assert init.index('get("label")') < init.index("if (PC()) return resume();")           # 설치형도 ?label= 을 먼저 봄
    assert "WEBB().reset()" in init and 'confirmed_only: q.get("confirmed") === "1"' in init
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "st.dataName = r.label_name" in app and "autoName" in projects


def test_welcome_once_with_guide_button():
    """탭을 새로 열 때마다 한 번 (새로 고침에는 안 뜸) 인사 창: 주 단추 [바로 써 보기](첫 학습된 모델) · 사용 설명서 바로가기.
    다른 할 일(?label=, 새로 고친 뒤 할 일)이 있으면 띄우지 않음."""
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    w = projects[projects.index("function welcome()"):projects.index("async function render()")]
    assert 'sessionStorage.getItem(WELCOMED)' in w and 'sessionStorage.setItem(WELCOMED, "1")' in w and "localStorage" not in w
    assert 'id="welcome-guide"' in w and '$("home-guide").click()' in w and 'e.key === "Escape"' in w
    assert '<button class="primary" id="welcome-try">바로 써 보기</button><button id="welcome-guide">' in w   # 주황은 바로 써 보기 하나
    assert w.count('class="primary"') == 1 and "openSample(list[0])" in w and '$("welcome-try").focus()' in w
    init = projects[projects.index("async function init()"):]
    init = init[:init.index("\n}\n")]
    assert init.endswith("home();\n  welcome();")                                              # 웹: 첫 화면으로 갈 때만 (맨 끝)
    assert "welcome();" in projects[projects.index("async function resume()"):]               # 설치형: 첫 화면으로 갈 때만
    assert ".welcome-box" in (STATIC / "style.css").read_text(encoding="utf-8")


def test_audio_job_hides_team_filters_and_keeps_record_bar_still():
    """소리 작업: 묶기·나눠 하기가 없으니 묶음·작업자·충돌 거르기와 작업자 표시를 숨김. 녹음 중 도구 줄이 밀리지 않게
    단추 최소 폭과 소리 크기 막대 자리(보이지 않게)를 늘 둠. 재생선은 흰 테두리로 어떤 바탕에서도 보임."""
    js = (STATIC / "label.js").read_text(encoding="utf-8")
    assert 'for (const id of ["lab-f-cluster", "lab-f-who", "lab-f-conflict"]) $(id).closest("label").hidden = au;' in js
    assert '$("lab-who-show").hidden = au;' in js and "scrollIntoView({ block: \"nearest\" })" in js
    assert '"lab-rec-meter").hidden' not in js and '$("lab-rec-meter").classList.add("on")' in js
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert '"rec-meter").hidden' not in app and '$("rec-meter").classList.add("on")' in app
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert re.search(r"\.rec-meter \{[^}]*visibility: hidden", css) and ".rec-meter.on { visibility: visible; }" in css
    assert re.search(r"#lab-rec \{[^}]*min-width", css) and re.search(r"#btn-predict-rec \{[^}]*min-width", css)
    assert re.search(r"\.spec \.playhead \{[^}]*box-shadow: 0 0 0 1px #fff", css)


def test_label_page_stays_on_start_when_coming_from_studio():
    """studio에서 ?folder= 로 넘어오면 남은 작업으로 건너뛰지 않는다."""
    js = (STATIC / "label.js").read_text(encoding="utf-8")
    tail = js[js.rfind("// 새로 고쳐도"):]
    assert "folder" in tail


def test_drag_overlays_do_not_catch_the_mouse():
    """끄는 동안 보이는 선(wire)·놓을 자리 표시·네모가 마우스를 가로채면, 놓는 순간 상자 대신 그것이 눌려 선이 안 이어짐."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    sel = " ".join(re.findall(r"([^{}]*)\{\s*pointer-events:\s*none", css))
    for name in (".wire", ".drop", ".band"):
        assert name in sel, name


def test_studio_page_fits_window_and_scrolls_inside():
    """studio 화면은 창에 딱 맞고(페이지 스크롤 없음), 안쪽 칸만 스크롤. 판은 남는 공간을 다 씀."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert '<body class="app">' in html
    assert re.search(r"body\.app\s*\{[^}]*height:\s*100vh[^}]*overflow:\s*hidden", css)
    assert re.search(r"body\.app\s*>\s*main\s*\{[^}]*overflow:\s*auto", css)
    assert "max-height: 680px" not in css.split("@media")[0]
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert "clientWidth" in js and "clientHeight" in js          # 판(SVG)이 보이는 칸을 다 채움


def test_edge_style_control_exists():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="edge-style"' in html and 'value="ortho"' in html and 'value="curve"' in html


def test_messages_float_and_do_not_push_layout():
    """안내 메시지가 뜰 때 화면이 아래로 밀리면 누르려던 곳이 바뀜: 떠 있는 알림으로, 성공 알림은 잠시 뒤 사라짐."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert re.search(r"body\.app\s*>\s*\.message\s*\{[^}]*position:\s*fixed", css)
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "setTimeout" in app.split("function showMessage")[1].split("\n}\n")[0]


def test_click_after_drag_is_not_swallowed_later():
    """끌기 뒤 따라오는 click을 버리는 표시는 바로 풀려야 함 (안 그러면 다음 진짜 클릭이 무시됨)."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert js.count("skipClick = true;") == 1 and js.count("ignoreNextClick()") >= 3   # 표시는 도우미 한 곳에서만 켬


def test_late_check_result_is_dropped():
    """바뀌기 전 그래프의 검사 결과가 늦게 와도 그리지 않음: 바꿀 때마다 검사 번호를 올림."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    body = app.split("function scheduleCheck()")[1].split("\n}\n")[0]
    assert "st.checkSeq++" in body


def test_mouse_first_editing():
    """키보드 없이: 입력·출력 소켓을 늘 보여 주고, 오른쪽 클릭 메뉴와 층 고르기 메뉴가 있음."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "data-inport=" in js and '"contextmenu"' in js and "ctx-menu" in js
    assert not re.search(r"\.port\s*\{[^}]*opacity:\s*0", css)       # 소켓이 숨어 있지 않음


def test_unconnected_box_is_gentle_not_error():
    """막 놓아서 아직 안 이은 상자는 빨간 오류가 아니라 '선을 이어 주세요' (회색 점선)."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "loose" in js and "선을 이어 주세요" in js
    assert re.search(r"\.fb\.loose[^{]*\{[^}]*stroke-dasharray", css)


def test_canvas_scrolls_instead_of_shrinking():
    """그림이 판보다 넓어지면 줄어들지 않고 스크롤 (판이 flex면 SVG가 줄어듦)."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    canvas = re.search(r"\n\.canvas\s*\{([^}]*)\}", css).group(1)
    assert "display: flex" not in canvas
    assert re.search(r"\.flow-svg\s*\{[^}]*flex:\s*none", css)


def test_direction_and_size_controls():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert 'id="flow-dir"' in html and 'value="v"' in html and 'value="h"' in html
    assert "data-size=" in js and 'class="rsz"' in js and "stripView" in (STATIC / "app.js").read_text(encoding="utf-8")


def test_wrap_controls():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert 'id="auto-wrap"' in html and "여기서 줄바꿈" in js and "줄바꿈 풀기" in js and "setWrap" in js


def test_no_old_api_on_screen():
    """화면 파일에 예전 원격 실행·모드 전환 주소가 없음."""
    for f in ("index.html", "app.js", "graph.js", "label.html", "label.js"):
        text = (STATIC / f).read_text(encoding="utf-8")
        for w in ("/api/remote", "/api/mode\""):
            assert w not in text, (f, w)


def test_code_dialog_exists():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for i in ('id="btn-code"', 'id="btn-code-train"', 'id="code-dialog"', 'data-fw="pytorch"', 'data-fw="tensorflow"',
              'id="code-copy"', 'id="code-save"'):
        assert i in html, i
    assert '"/api/code"' in js and '"/api/code/save"' in js


def test_web_version_files():
    """웹 버전(GitHub Pages): 저장소 맨 위 index.html이 화면을 불러 Pyodide·TF.js·엔진·다리·화면 순서로 부름."""
    root = STATIC.parents[2]
    assert (root / ".nojekyll").exists()
    assert 'src/blocklearning/static/boot.js' in (root / "index.html").read_text(encoding="utf-8")
    html = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert 'index.html' in html and "pyodide" in html and "tfjs@" in html
    order = [html.find(f'"{f}"') for f in ("engine.js", "web.js", "graph.js", "app.js")]
    assert all(i >= 0 for i in order) and order == sorted(order)
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    for f in ("core.py", "web.py", "codegen.py", "data.py", "graph.py", "blocks.py", "tasks.py"):
        assert f'"{f}"' in web, f
    src = STATIC.parent
    listed = set(re.findall(r'"(\w+\.py)"', web))
    assert {p.name for p in src.glob("*.py")} - {"server.py", "cli.py", "__main__.py", "devices.py", "myprojects.py"} <= listed   # 웹에서 쓰는 모듈은 모두 불러옴
    assert "window.DLS_WEB" in (STATIC / "app.js").read_text(encoding="utf-8")


def test_web_storage_and_security():
    """웹 버전 보관·보안: drive.file 권한만, 출입증은 저장소에 안 남김, CSP·SRI, 개인정보처리방침."""
    root = STATIC.parents[2]
    store = (STATIC / "store.js").read_text(encoding="utf-8")
    scopes = set(re.findall(r"https://www\.googleapis\.com/auth/[\w.]+", store))
    assert scopes == {"https://www.googleapis.com/auth/drive.file"}
    assert "localStorage" not in store and "sessionStorage" not in store          # 토큰을 남기지 않음
    html = (root / "index.html").read_text(encoding="utf-8")
    csp = re.search(r'Content-Security-Policy" content="([^"]+)"', html).group(1)
    connect = re.search(r"connect-src ([^;]+)", csp).group(1).split()
    assert set(connect) <= {"'self'", "https://cdn.jsdelivr.net", "https://www.googleapis.com", "https://oauth2.googleapis.com",
                            "https://accounts.google.com"}
    assert "<script>" not in html                                                # 인라인 스크립트 없음
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert boot.count("sha384-") == 2 and "integrity" in boot
    for f in ("engine.js", "store.js", "web.js", "graph.js", "app.js", "projects.js"):
        assert f'"{f}"' in boot, f
    assert (root / "privacy.html").exists() and "drive.file" in (root / "privacy.html").read_text(encoding="utf-8")


def test_guide_page():
    """사용 설명서(guide.html): 그림·스크립트가 저장소에 있고, 인라인 스크립트 없이 CSP, README·첫 화면에서 이어짐."""
    root = STATIC.parent.parent.parent
    html = (root / "guide.html").read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html and "<script>" not in html
    for src in re.findall(r'(?:src|href)="(docs/[^"]+)"', html):
        assert (root / src).exists(), src
    for sec in ("install", "gpu", "server", "use", "faq"):
        assert f'id="{sec}"' in html, sec
    assert "guide.html" in (root / "README.md").read_text(encoding="utf-8")
    assert "guide.html" in (STATIC / "projects.js").read_text(encoding="utf-8")


def test_lesson_page():
    """50분 수업 자료(lesson.html): 설명서와 같은 CSP·스크립트, 그림이 저장소에 있고, 설명서·sitemap에서 이어지며 활동지는 인쇄 때 새 쪽."""
    root = STATIC.parent.parent.parent
    html = (root / "lesson.html").read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html and "<script>" not in html
    for src in re.findall(r'(?:src|href)="(docs/[^"]+)"', html):
        assert (root / src).exists(), src
    for sec in ("overview", "before", "flow", "steps", "words", "experiment", "trouble", "sheet"):
        assert f'id="{sec}"' in html, sec
    assert "<!--" not in html.split("<body>")[1]                                   # 채우지 않은 자리 없음
    assert ".sheet { break-before: page; }" in html
    # 의견 창: 구글 Apps Script로만 보내고(CSP), 보낼 곳이 정해지기 전에는 숨김, 개인정보처리방침에 받는 것을 적음
    assert "connect-src https://script.google.com https://script.googleusercontent.com;" in html
    assert '<section id="feedback" hidden>' in html and '<script src="docs/guide/lesson.js"></script>' in html
    js = (root / "docs/guide/lesson.js").read_text(encoding="utf-8")
    assert r"script\.google\.com\/macros\/s\/" in js and 'mode: "no-cors"' in js
    assert 'id="feedback"' in (root / "privacy.html").read_text(encoding="utf-8")
    gs = (root / "docs/feedback-apps-script.gs").read_text(encoding="utf-8")
    assert "if (d.website)" in gs and "/^[=+\\-@]/" in gs                          # 자동 프로그램 거르기, 시트 수식 막기
    assert 'href="lesson.html"' in (root / "guide.html").read_text(encoding="utf-8")
    assert "lesson.html" in (root / "sitemap.xml").read_text(encoding="utf-8")


def test_web_training_runs_in_worker():
    """웹 학습은 학습 일꾼(train-worker.js)에서: 화면 스레드가 버벅이지 않게. TF.js는 일꾼도 내용 해시(SRI)를 확인하고 받음."""
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    worker = (STATIC / "train-worker.js").read_text(encoding="utf-8")
    assert "E().train(" not in web.replace("return E().train(plan, d, s, onEpoch, isCancelled)", "")   # 일꾼을 못 쓸 때만 화면 스레드
    assert web.count("trainOffMain(") == 3                                         # 정의 + ④ 학습 + 라벨링 딥러닝 제안
    assert "integrity: tf[1]" in worker and "net.state()" in worker
    assert "globalThis.DLEngine = API" in (STATIC / "engine.js").read_text(encoding="utf-8")


def test_stop_skips_slow_final_checks():
    """[멈추기] 뒤에는 CPU로 맞춰 보기(무거운 모델은 몇 분)를 건너뛰고, 사전학습 특징을 뽑는 중에도 바로 멈춤."""
    eng = (STATIC / "engine.js").read_text(encoding="utf-8")
    assert "const chk = (n) => (halted ? 0 : n);" in eng and "checkedPredict(net, Fte, chk(d.n_test))" in eng
    assert "headFeatures(net, Xtr, MNV3S_B, isCancelled)" in eng and "throw stopped();" in eng


def test_gpu_mismatch_sticks_to_cpu():
    """GPU가 한 번 틀린 값을 내면 그 창(일꾼)의 뒤 예측도 CPU로, 일꾼이 잡은 것은 화면 쪽도 따름.
    샘플 따라가기(맞춰 보지 않는 한 개 예측)도 그때는 CPU로: 혼동행렬과 '샘플 따라가기'가 다르게 말하지 않게."""
    eng = (STATIC / "engine.js").read_text(encoding="utf-8")
    cp = eng[eng.index("async function checkedPredict("):eng.index("async function onCpu(")]
    assert "if (gpuBad && n) return { out: await onCpu(() => net.predict(X)), ok: true };" in cp
    assert cp.index("gpuBad = true;") < cp.index("return { out: await onCpu(() => net.predict(X)), ok: false };")
    assert "async function onSafe(fn) { return gpuBad ? onCpu(fn) : fn(); }" in eng and "distrustGpu, onSafe," in eng
    assert eng.count("gpuWarn(") == 3 and "r.gpu_bad = true;" in eng            # 정의 + 학습 + 정상과의 거리
    fd = eng[eng.index("async function fitDistance("):eng.index("async function fitDistance(") + 2000]
    assert "net.predict(Fte)" not in fd and "checkedPredict(net, Fte, d.n_test)" in fd
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    act = web[web.index("async function activations(body)"):web.index("const r = { index: isNew")]
    assert "await E().onSafe(() =>" in act and act.count("net.predict(") == 1 and act.count("saliency(") == 1
    assert 'return await activations(body);' in web
    assert "if (result.gpu_bad) E().distrustGpu();" in web and "delete result.gpu_bad;" in web


def test_boot_steps_and_retry():
    """첫 로딩: '준비 중…'만이 아니라 지금 받는 것의 이름, 실패하면 [다시 시도]."""
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert "준비 중" not in boot and '"Python 실행기", "학습 엔진(TensorFlow.js)"' in boot and 'b.textContent = "다시 시도"' in boot
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    for t in ("Python 받는 중… 1/3", "numpy 받는 중… 2/3", "BlockLearning 코드 받는 중… 3/3"):
        assert f'bootMessage("{t}")' in web
    assert 'bootMessage("준비하지 못함: " + e.message, true)' in web and "location.reload()" in web
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert ".web-boot.failed {" in css


def test_score_labels_and_phone_toolbar():
    """홈 카드의 큰 숫자 위에 무엇의 숫자인지 (test 정확도 · test R² …). 폰 ③ 도구 줄은 잘리지 않게 접힘."""
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    assert "${scoreHtml(scoreText(x), scoreLabel(x))}" in projects and "${scoreHtml(m.score, m.label)}" in projects
    assert '(x.metric === "r2" ? "test R²" : "test 정확도")' in projects
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "#home-list .pv i, #home-samples .pv i {" in css
    assert "#step-model .row.toolbar { flex-wrap: nowrap" not in css                   # 도구 줄을 옆으로 밀게 하지 않음 (단추가 잘려 보임)
    phone = css[css.index("폰: 블록 편집기 (2026-12-03)"):]
    # 폰 도구 줄 한 줄: [대표 모델 칸][↶][↷][더 보기], 나머지 단추는 '더 보기' 판에서 PC 단추를 누름
    assert "#step-model .toolbars > .row.toolbar { display: contents; }" in phone
    assert "#step-model .row.toolbar > .tpl-select { display: block; order: 1; flex: 1 1 0;" in phone
    assert "#check-status:not(.bad) { display: none; }" in phone and ".tpl-select, .tool-more { display: none; }" in css
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    more = index[index.index('<div id="model-more"'):index.index('<div class="model-layout">')]
    for b in ("btn-clear", "btn-autolayout", "zoom-fit", "btn-code"):
        assert f'data-do="{b}"' in more, b
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert '$("tpl-select").onchange' in app and app.count("pickTemplate(") == 3 and '<option value="__empty">빈 모델</option>' in app
    assert '$("check-status").classList.toggle("bad", !c.ok);' in app


def test_phone_sizes_and_inline_more():
    """폰(2026-12-04): 누르는 것 36px로 작게, '더 보기'(③·④)는 창 없이 그 자리에서 펼침. ④ 위 줄은 [Epochs][학습 시작|멈추기][더 보기] 한 줄.
    PC는 그대로 (④ 설정은 펼쳐 둠, '더 보기' 단추 없음)."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    phone = css[css.index("폰: 크기 (2026-12-04)"):]
    assert ":root { --tap: 36px; }" in phone
    assert "@media (min-width: 641px) { .more-btn, .more-acts, #model-more { display: none; } }" in phone
    assert ".train-more:not(.open) { display: none; }" in phone and "#model-more:not(.open) { display: none; }" in phone
    assert "#train-run:not(.training) #btn-train-stop, #train-run.training #btn-train { display: none; }" in phone
    assert "#btn-train-more, #btn-code-train { display: none; }" in phone
    assert "table.cm th { white-space: nowrap; }" in phone
    assert "position: fixed" not in css[css.index("#step-model .viewopt-box {", css.index("폰: 크기 (2026-12-04)")):][:200]
    assert "tool-more-box { position: fixed" not in css                                 # 아래에서 올라오는 판이 아님
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<button type="button" class="more-btn" aria-controls="train-more" aria-expanded="false">더 보기</button>' in index
    more = index[index.index('<div id="train-more"'):index.index('<div class="train-layout">')]
    assert '<div class="train-opts">' in more and 'data-do="btn-train-more"' in more and 'data-do="btn-code-train"' in more
    assert "<details" not in more                                                       # PC에서는 접히지 않음 (CSS로만 숨김)
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'function setMore(btn, on)' in app and '$("train-run").classList.toggle("training", on);' in app
    assert 'observe($("btn-train-more"), { attributes: true, attributeFilter: ["hidden", "disabled"] })' in app


def test_runs_above_curve_and_row_pick():
    """④: 학습 기록이 학습 곡선 위. 기록의 줄을 누르면 그 학습의 모델로 (곡선·결과·샘플이 모두 그 학습 것으로)."""
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    train = index[index.index('<section id="step-train"'):index.index('<section id="step-predict"')]
    assert train.index('id="runs-box"') < train.index('<div class="train-layout">')
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert '${!r.current && r.data_ok && r.weights ? ` data-pick="${r.n}"` : ""}' in app
    assert 'e.target.closest("tr[data-pick]")' in app
    fn = app[app.index("function applyTrained("):app.index("// ------------------------------------------------------------ ⑤ 추론")]
    assert "renderTrainResult(results)" in fn and "showSample()" in fn                 # 결과·혼동 행렬·곡선(r.curve)·샘플


def test_phone_block_quick_place_and_dock_bar():
    """폰 ③ (2026-12-04): 목록에서 블록을 누르면 곧장 (고른 상자 바로 뒤, 없으면 Output 바로 앞) — 놓을 자리를 따로 누르지 않음.
    상자를 누르면 설정 판 대신 아래 막대가 [＋ 블록][이름][설정]으로, 설정 판은 [설정]·이름을 눌러야 올라옴."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    assert "if (it && touchy()) return quickPlace(it.dataset.t);" in js
    fn = js[js.index("function quickPlace(type)"):js.index("function placed()")]
    assert "users(f.list, id)[0]" in fn and 'f.node.type === "output"' in fn and "outputNode()" in fn and "placeFromPalette(type, null, edge, true)" in fn
    assert "function picked() { if (opts.onSelect) opts.onSelect(selIds(), selEdge); }" in js
    assert "if (newSel !== undefined) picked();" in js                                  # 넣기·지우기 뒤에도 아래 막대가 맞게
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    sel = app[app.index("onSelect: (ids, edge) =>"):app.index("onPlaced:")]
    assert "dockSel(on);" in sel and 'sheet("side", !!(ids.length || edge))' not in sel   # 누르자마자 판을 올리지 않음
    assert '$("dock-sel").onclick = () => sheet("side", true);' in app
    assert '$("dock-side").textContent = on ? "설정" : "정보";' in app
    top = app[app.index("function sideTop()"):app.index("function sideTop()") + 400]   # 숨은 판은 스크롤을 못 바꿈: 보일 때 맨 위로
    assert 'classList.contains("sheet-side")' in top and "sideEl().scrollTop = 0;" in top
    assert "  sideTop();\n  sideTitle();" in app and "dockSel(on);\n          sideTop();" in app
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<button id="dock-sel" type="button" class="dock-sel" hidden></button>' in index
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert ".model-dock.sel .grow, .model-dock.sel .go { display: none; }" in css


def test_phone_moves_to_next_choice():
    """①에서 고르면 다음에 고를 곳(데이터 종류 → 대표 모델 → [다음])이 화면 아래에 있을 때 그리로 (PC·폰 모두, 2026-12-07)."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    fn = app[app.index("function bringUp("):app.index('$("families").onclick')]
    assert "matchMedia" not in fn and "scrollIntoView" in fn
    assert 'bringUp($("subtask-box"));' in app
    assert '.then(() => bringUp($("template-box")))' in app
    assert '.then(() => bringUp($("template-box").querySelector(".next"), "center"))' in app
    assert 'el.scrollIntoView({ behavior: "smooth", block: "start" })' in app      # ② 데이터를 불러오면 불러온 데이터로


def test_old_name_data_still_opens():
    """이름을 BlockLearning으로 바꿔도 예전(DL studio) 데이터가 그대로: 브라우저 보관함·설정 이름, 드라이브 폴더, .dlstudio 파일."""
    store = (STATIC / "store.js").read_text(encoding="utf-8")
    assert 'indexedDB.open("dlstudio"' in store and '"project.dlstudio"' in store
    assert 'OLD_ROOT_NAME = "DL studio"' in store and "find(OLD_ROOT_NAME)" in store       # 예전 드라이브 폴더는 새 이름으로 바꿔 씀
    projects, web = (STATIC / "projects.js").read_text(encoding="utf-8"), (STATIC / "web.js").read_text(encoding="utf-8")
    assert '"dlstudio-current"' in projects and "(blocklearning|dlstudio)" in projects
    assert '".blocklearning,.dlstudio,.zip"' in web


def test_web_label_page_and_python_files():
    """웹 라벨링 페이지: 첫 페이지와 같은 보안 정책, 라벨링 스크립트, 그리고 Pyodide가 받는 파이썬 파일이 패키지와 맞음."""
    root = STATIC.parents[2]
    index, label = (root / "index.html").read_text(encoding="utf-8"), (root / "label.html").read_text(encoding="utf-8")
    csp = lambda h: re.search(r'Content-Security-Policy" content="([^"]+)"', h).group(1)
    assert csp(index) == csp(label) and 'data-page="label"' in label and "<script>" not in label
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert '"labels.js"' in boot and '"label.js"' in boot
    web = (STATIC / "web.js").read_text(encoding="utf-8")
    listed = set(re.findall(r'"(\w+\.py)"', web[web.index("PY_FILES"):web.index("];", web.index("PY_FILES"))]))
    have = {p.name for p in STATIC.parent.glob("*.py")} - {"__main__.py", "cli.py", "server.py", "devices.py", "myprojects.py"}
    assert listed == have, (have - listed, listed - have)


def test_every_step_has_previous_button_and_history():
    """② 데이터부터 단계 맨 아래에 [← 이전] (바로 앞 단계로), 단계 이동은 브라우저 기록에도 (뒤로 가기가 사이트를 떠나지 않게)."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    prev = {"data": "task", "model": "data", "train": "model", "predict": "train"}
    for step, back in prev.items():
        sec = html[html.index(f'<section id="step-{step}"'):]
        sec = sec[:sec.index("</section>")]
        assert f'class="primary go back" data-go="{back}"' in sec, step   # 색은 [다음]과 같게
    assert 'go back"' not in html[html.index('<section id="step-task"'):html.index('<section id="step-data"')]
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "history.pushState({ dls: step }" in js and 'addEventListener("popstate"' in js


def test_inference_step_name_and_view():
    """⑤는 모든 과제에서 '추론' (생성 과제도), 입력 형식 설명 문단은 없음. 새 데이터 한 샘플의 추론 과정은 ④ 샘플 따라가기와 같은 그림(flowHtml)."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert '<span class="sl">추론<small>학습한 모델 쓰기</small></span>' in html and "<h2>⑤ 추론</h2>" in html
    assert 'data-go="predict">다음: 추론 →</button>' in html
    sec = html[html.index('<section id="step-predict"'):]
    sec = sec[:sec.index("</section>")]
    assert "예측" not in sec.replace("예측 결과", "")                        # 단추·제목은 모두 '추론'
    assert "predict-format" not in html and "PREDICT_FORMAT" not in js
    assert "GEN_LABEL" not in js and "labelPredictStep" not in js
    for i in ("infer-split", "infer-list", "infer-detail", "infer-panel", "predict-table-wrap"):
        assert f'id="{i}"' in html, i
    show = js[js.index("async function showSample()"):]
    assert "flowHtml(a, { fold: true })" in show[:show.index("\n}\n")] and "function flowHtml(" in js   # ④: 블록마다의 값은 접어 둠 (입력·어디를 봤나·출력은 그대로)
    assert '"/api/activations", { new_index: i }' in js and '"/api/activations", { rows: vals }' in js
    assert "▶ 재생" in js and "원래 값" in js


def test_phone_editor_touch_is_separate_from_mouse():
    """③ 폰(손가락): 손가락 동작은 pointerType이 mouse가 아닐 때만 갈라지고, 마우스 끌기·오른쪽 클릭은 그대로.
    폰 배치·손가락 크기 CSS는 미디어 쿼리 안에만 (PC 화면 그대로)."""
    js = (STATIC / "graph.js").read_text(encoding="utf-8")
    for ev in ('"mousedown"', '"mousemove"', '"mouseup"', '"contextmenu"', '"dblclick"', '"wheel"'):
        assert ev in js, ev                                           # 마우스 동작은 그대로 남음
    assert js.count('if (e.pointerType === "mouse"') >= 2 and '"pointercancel"' in js
    assert "setPointerCapture" in js and "touchstart" not in js       # 두 손가락 집기는 포인터 이벤트로
    assert '"선 잇기"' in js and '"함께 고르기"' in js and "startPlace" in js and "port-hit" in js
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    tail = css[css.rindex("/*", 0, css.index("폰: 블록 편집기")):]
    body, depth, start = re.sub(r"/\*.*?\*/", "", tail, flags=re.S), 0, 0
    for i, ch in enumerate(body):                                      # 새 규칙은 모두 @media 안 (맨 바깥 { 앞은 늘 @media)
        if ch == "{":
            if depth == 0:
                assert body[start:i].strip().startswith("@media"), body[start:i]
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                start = i + 1
    assert re.search(r"@media \(any-pointer: coarse\) \{\s*\.canvas \{ touch-action: none", tail)
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    model = html[html.index('id="step-model"'):html.index('id="step-train"')]
    assert 'id="dock-palette"' in model and 'id="dock-side"' in model and 'data-go="train"' in model


def test_phone_layout_and_data_prep_touch():
    """폰 배치·데이터 준비 손가락: 마우스 동작은 그대로, 손가락은 pointerType이 mouse가 아닐 때만. 사진 찍기는 photo.js 하나로."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "= 폰: 배치 (" in css and "= 폰: 데이터 준비 (" in css
    assert css.index("폰: 블록 편집기") < css.index("= 폰: 배치 (") < css.index("= 폰: 데이터 준비 (")   # 미디어 쿼리 안 검사(위 시험) 범위
    assert "#train-run { display: contents" in css                    # PC: 시작·멈추기 줄은 예전 그대로
    js = (STATIC / "label.js").read_text(encoding="utf-8")
    for ev in ("svg.onmousedown", "svg.ondblclick", '$("lab-classes").ondblclick', '$("lab-grid").onclick'):
        assert ev in js, ev                                           # 마우스 동작은 그대로
    assert js.count('e.pointerType === "mouse"') >= 4 and "longPress(" in js and "swipeDir(" in js
    assert "DLS_WEB.unzipFiles" in js                                  # 폰: 소리 폴더 대신 zip
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="train-run"' in html and 'id="btn-predict-photo"' in html
    lab = (STATIC / "label.html").read_text(encoding="utf-8")
    for i in ("lab-photo-start", "lab-cam", "lab-add-photo", "lab-photo-class"):
        assert f'id="{i}"' in lab, i
    assert '/static/photo.js' in lab
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert boot.count('"photo.js"') == 2                               # studio·데이터 준비 둘 다
    photo = (STATIC / "photo.js").read_text(encoding="utf-8")
    assert '"from-image"' in photo and "image/jpeg" in photo and 'capture' in photo


def test_home_samples_row_and_draw_pad():
    """홈 '바로 써 보기': [＋ 새 프로젝트] 줄과 '내 프로젝트' 사이, 프로젝트 카드 모양 (한 번 누르면 엶). 목록·파일은 samples/
    (웹은 카드를 누를 때 받음, 설치형은 /samples/). ⑤ 그림판: draw.js (studio에만), 손가락으로 그려도 화면이 밀리지 않음."""
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    home = projects[projects.index("function ensureHome()"):]
    home = home[:home.index("\n}\n")]
    assert home.index('id="home-samples"') < home.index("내 프로젝트") and "바로 써 보기" in home
    assert "selectCard" not in projects[projects.index("function renderSamples()"):projects.index("function renderSamples()") + 1500]
    assert 'samples + "index.json"' in projects and "WEBB().openSample(item)" in projects
    assert "sig(st.graph) === sample.sig" in projects                       # 열기만 하면 내 프로젝트에 넣지 않음
    own = projects[projects.index("function ownStart()"):projects.index("async function importFile()")]
    assert "graph: sample.graph" in own and "Math.min(settings.epochs, 5)" in own    # 같은 블록·설정, 폰은 epoch 5까지
    after = projects[projects.index("async function afterStart(then)"):projects.index("function ownStart()")]
    assert "setGraph(o.graph)" in after and "applySettings(o.settings)" in after
    for f in ("web.js", "pc.js"):
        assert "openSample" in (STATIC / f).read_text(encoding="utf-8"), f
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert re.search(r"#home-samples \{[^}]*grid-template-columns: repeat\(3", css)          # PC 한 줄에 셋 (카드 셋)
    assert re.search(r"\.draw-pad \{[^}]*touch-action: none", css)
    html = (STATIC / "index.html").read_text(encoding="utf-8")                # 그림판 옆: 이 모델이 아는 이름 (무엇을 그릴지), 1위는 검게
    row = html[html.index('class="row draw-row"'):]
    row = row[:row.index('<div class="row', 10)]
    assert row.index('id="draw-pad"') < row.index('id="draw-classes"')
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    dc = app[app.index("function drawClasses(best)"):]
    dc = dc[:dc.index("\n}\n")]
    assert "st.summary.classes" in dc and "names.length <= 40" in dc and 'class="on"' in dc
    assert "drawClasses(top && top[0] && top[0].name)" in app and 'if (kinds.includes("draw")) drawClasses();' in app
    assert re.search(r"\.draw-classes \{ order: -1;[^}]*contain: inline-size;[^}]*overflow-x: auto", css)   # 폰: 그림판 위 한 줄 (줄이 넓어지지 않게)
    sam = css[css.index("= 홈 '바로 써 보기'"):]
    sam = sam[:sam.index("/* ====")]
    assert "#home-samples" in sam and ".draw-pad" in sam
    assert "gradient" not in sam and "box-shadow" not in sam and "border-radius" not in sam and "translateY" not in sam
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<canvas id="draw-pad" class="draw-pad"' in index and '<button id="btn-draw-clear">지우기</button>' in index
    assert '<button id="btn-own" hidden>이 데이터로 직접 만들기</button>' in index
    assert index.index("/static/draw.js") < index.index("/static/app.js")
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert '"audio.js", "draw.js", "app.js"' in boot and boot.count('"draw.js"') == 1   # 데이터 준비 페이지에는 필요 없음
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "DLDraw.pad(" in app and "runPredict({ images: [img] })" in app and "DLDraw.preset(st.summary.example)" in app
    dj = (STATIC / "draw.js").read_text(encoding="utf-8")                     # 폰: 손가락 끌기가 스크롤로 넘어가지 않게, 끝을 놓친 획이 다음 획을 막지 않게
    assert 'for (const t of ["touchstart", "touchmove"]) canvas.addEventListener(t, stop, { passive: false });' in dj
    assert "if (cur && e.isPrimary && e.pointerId !== who) finish();" in dj and '"lostpointercapture", end' in dj
    # 그림판 바로 옆(폰은 바로 아래)에 지금 1·2·3위: 아래 목록·추론 과정과 같은 막대 (설명 글 없이 결과만)
    row = index[index.index('<canvas id="draw-pad"'):index.index('id="draw-classes"')]
    assert '<div id="draw-top" class="pbars draw-top"' in row
    assert '$("draw-top").innerHTML = `<div class="pbars-k">확률</div>` + probRows(top)' in app   # 숫자가 무엇인지 이름표
    clear = app[app.index("function clearPredictView()"):]
    clear = clear[:clear.index("\n}\n")]
    assert '$("draw-top").innerHTML = ""' in clear                                     # 모델이 바뀌거나 지우면 함께 비움
    assert "draw-top" in sam and re.search(r"\.draw-row \{[^}]*flex-direction: column", sam)   # 폰: 그림판 → 지우기 → 1·2·3위
    # 그림판 바로 밑에 [지우기], 빈 그림판에만 안내 글 (2026-12-03 사용자 결정: 처음 손을 대면 사라지고, 지우면 다시)
    box = index[index.index('<div id="draw-box" class="draw-box">'):index.index('<div class="draw-side">')]
    assert box.index('id="draw-pad"') < box.index('class="draw-hint"') < box.index('id="btn-draw-clear"')
    assert '$("draw-box").classList.add("inked")' in app and '$("draw-box").classList.remove("inked")' in clear
    assert re.search(r"\.draw-box\.inked \.draw-hint \{ display: none", sam) and re.search(r"\.draw-hint \{[^}]*pointer-events: none", sam)
    # 그림판이 있는 모델은 다른 입력(예시·CSV·그림 폴더·사진)을 접어 둠: 모든 다른 입력 줄이 접는 칸 안에
    other = index[index.index('<details id="predict-other"'):]
    assert index.index('class="row draw-row"') < index.index('<details id="predict-other"')
    for k in ("example", "csv", "folder", "mic", "audio", "series", "rows"):
        assert f'data-kind="{k}"' in other, k
    assert 'other.classList.toggle("fold", fold); other.open = !fold;' in app
    # 바로 써 보기 카드: 받는 동안 그 카드에 받는 중 줄, 다른 카드는 막음 (폰은 '여는 중…' 글이 숨어 있음)
    op = projects[projects.index("async function openSample(item)"):projects.index("async function openSampleNow(item)")]
    assert 'card.classList.add("opening")' in op and "if (sampleOpening) return;" in op and "finally" in op
    assert re.search(r"#home-samples\.busy \.proj-card:not\(\.opening\) \{[^}]*pointer-events: none", sam)
    assert "#home-samples .proj-card.opening::after" in sam
    kf = sam[sam.index("@keyframes sample-load"):]
    kf = kf[:kf.index("} }") + 3]
    assert "transform: translateX(" in kf and "left" not in kf                  # 화면 스레드가 바빠도 멈추지 않게 (합성기 애니메이션)
    assert "requestAnimationFrame(() => setTimeout(ok, 0))" in op
    new = [l for l in index.splitlines() if "draw" in l or "btn-own" in l] + [projects[projects.index("function renderSamples()"):][:1500]]
    assert not any(" title=" in l for l in new)                              # 툴팁 없음


def test_view_fixes_2026_12_07():
    """화면 검토 반영 (2026-12-07): ④ 위 줄의 [다음: 추론], 블록별 값 접기, 웹 경로 칸, 기계 패널 색·모양, 이름 날짜, 판 가운데."""
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    graph = (STATIC / "graph.js").read_text(encoding="utf-8")
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    run = index[index.index('<div id="train-run">'):index.index('<div id="train-more"')]
    assert '<button id="btn-train-next" class="primary go" data-go="predict" hidden>' in run          # 학습이 끝나면 위 줄에도
    marks = app[app.index("function markSteps()"):]
    marks = marks[:marks.index("\n}\n")]
    assert '$("btn-train-next").hidden = !st.trained || !!st.training;' in marks
    assert '$("btn-train").classList.toggle("primary", !st.trained);' in marks                         # 학습 뒤 '학습 시작'은 흰 단추
    assert "#btn-train-next .nx { display: none; }" in css                                             # 폰: 한 줄에 들어가게
    assert '<details class="flow-fold"' in app and "opts.fold && n" in app                              # 블록마다의 값은 접어 둠
    assert re.search(r"\.train-layout \{ display: grid;[^}]*align-items: start; \}", css)              # 곡선 칸은 내용 높이
    side = index[index.index('<div class="draw-side">'):]
    assert side.index('id="draw-top"') < side.index('id="draw-classes"') < side.index("</div></div>")   # 클래스 줄은 확률 칸 안
    assert "body.web input.path[readonly]:placeholder-shown { display: none; }" in css                 # 웹: 고르기 전엔 숨김
    ui = "\n".join(l for l in app.splitlines() if not l.startswith(("const DET_COLORS", "const SEG_COLORS", "const CH_COLORS")))   # 데이터 범주 색은 그대로
    assert "#16a34a" not in ui and "#7f77dd" not in ui and "#2f5aa8" not in ui                        # 초록·보라·옛 파랑 없음
    assert 'rx="10"' not in graph and 'rx="15"' not in graph and 'rx="12"' not in graph               # 직각 상자
    assert ".flow-svg .c-teal { fill: #e1f5ee; stroke: #1d9e75; }" in css and ".p-conv { --cc: #1d9e75; }" in css   # ③ 블록은 종류별 색 (2026-12-07 사용자 결정)
    assert "table.cm td.diag { background: var(--ok-bg)" not in css
    assert 'content: "✓"; font-size: 13px; color: var(--ink); }' in css
    assert "body.app #btn-export:disabled { display: none; }" in css
    assert "const READ = 0.93;" in graph and 'viewBox="0 0 ${W} ${H}"' in graph and "let ox = 0" not in graph   # 판: 12px 아래로 작아지지 않게, 왼쪽 맞춤 (가운데로 옮기면 왼쪽 빈 곳에 놓은 블록이 놓은 자리에 가지 않음)
    assert 'return base ? `${base} (${mmdd(new Date())})` : defaultName();' in projects                  # 이름 꼬리 "(12-07)"
    sfx = re.search(r"const AUTO_SUFFIX = /(.*)/;", projects).group(1)
    for name in ("손글씨 (12-07)", "손글씨 (12-07) 2", "손글씨 (11. 26.)"):
        assert re.search(sfx, name), name
    assert ".dialog-box:not(.welcome-box) { width: 100%; height: 100vh;" in css                        # 폰: 환영 창만 내용 높이


def test_review_fixes_2026_12_07_b():
    """검증 뒤 고친 것: 프로젝트를 열면 ③ 되돌리기 기록을 비움, 설치형 자동 이름에 경로를 넣지 않음, 녹음은 누른 순간 소리 장치를 깨움."""
    graph = (STATIC / "graph.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    projects = (STATIC / "projects.js").read_text(encoding="utf-8")
    audio = (STATIC / "audio.js").read_text(encoding="utf-8")
    assert "reset() { back.length = 0; fwd.length = 0; }" in graph and "if (fresh) hist.reset();" in graph
    opened = app[app.index("function applyOpened(r)"):]
    assert "setGraph(r.graph, true);" in opened[:opened.index("\n}\n")]
    assert r'.split(/[\\/]/).pop()' in projects
    for fn in ("function record(", "function listen("):
        body = audio[audio.index(fn):]
        assert body.index("wake = c.state") < body.index("await openMic()")


def test_review_fixes_2026_12_08():
    """실사용 평가 뒤 고친 것: 스크립트를 한꺼번에 받기(실행은 차례대로), ② [다음]은 늘 보이고 데이터 전엔 못 누름,
    다시 학습하면 지난 결과는 흐리게·곡선은 비움(멈추거나 실패하면 되돌림), 보관함 오류는 한국어, 읽기 좋은 글자."""
    boot = (STATIC / "boot.js").read_text(encoding="utf-8")
    assert "s.async = false;" in boot and "await Promise.all(all.map(" in boot and "for (const f of" not in boot
    assert boot.index("css.after(fresh)") < boot.index("await Promise.all(all.map(")              # 새 CSS를 먼저
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<button id="btn-next-data" class="primary go" data-go="model" disabled>' in index
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    empty = app[app.index("function renderEmpty()"):]
    assert '$("btn-next-data").disabled = none;' in empty[:empty.index("\n}\n")]
    run = app[app.index("async function runTrain("):]
    run = run[:run.index("\n  st.training = false;")]
    assert run.index('classList.add("old-result")') < run.index('api("/api/train"')
    assert run.count("keepOld();") == 3 and 'classList.remove("old-result")' in run
    store = (STATIC / "store.js").read_text(encoding="utf-8")
    assert "no(new Error(IDB_BLOCKED))" in store and "r.error ||" not in store
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    tail = css[css.index("/* ---- 읽기 (2026-12-08"):]
    for rule in ("body { word-break: keep-all; overflow-wrap: anywhere; }", ".use-note { color: var(--muted); }",
                 ".step.locked:not(.active) { opacity: 1; }", "#step-train.old-result #train-result"):
        assert rule in tail, rule
