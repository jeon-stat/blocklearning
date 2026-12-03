"""홈 '바로 써 보기': 목록(samples/index.json)과 학습된 모델 파일이 있고, 설치형·웹이 그대로 열어 ⑤ 추론까지 됨.
그림 바이트(base64, ⑤ 그림판) 추론은 그림 폴더와 같은 값."""
import base64
import io
import json

import numpy as np
import pytest

from blocklearning import web
from blocklearning.core import Studio, UserError
from blocklearning.data import DataError, example_new
from blocklearning.myprojects import SAMPLES_DIR, Library, sample_files
from blocklearning.predict import MAX_B64_IMAGES

INDEX = json.loads((SAMPLES_DIR / "index.json").read_text(encoding="utf-8"))["samples"]
KEYS = {"id", "name", "task", "input", "metric", "score", "file", "bytes"}


def _open(file):
    s = Studio()
    r = s.api_project_open({"path": str(SAMPLES_DIR / file)})
    return s, r


def _png(values, H, W):
    from PIL import Image
    im = Image.fromarray(np.round(np.asarray(values, dtype=np.float64).reshape(H, W) * 255).astype(np.uint8), "L")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_index_lists_files_that_exist():
    assert [x["id"] for x in INDEX] == ["doodles", "digits", "speech_words"]   # 첫 카드 = 환영 창 [바로 써 보기]
    for x in INDEX:
        assert set(x) == KEYS, x
        f = SAMPLES_DIR / x["file"]
        assert f.is_file() and f.suffix == ".blocklearning" and f.stat().st_size == x["bytes"]
        assert x["bytes"] < 1_000_000, x                              # 카드를 누를 때 받는 파일: 1MB 아래
        assert x["input"] in ("그리기", "마이크", "카메라", "예시") and 0.5 < x["score"] <= 1
    assert sample_files() == {x["file"] for x in INDEX}
    assert not list(SAMPLES_DIR.glob("*.npz"))                        # 데이터는 넣지 않음 (예시 데이터는 data/에서)
    assert set(p.name for p in SAMPLES_DIR.glob("*.blocklearning")) == sample_files()   # 목록에 없는 파일이 남지 않음


def test_sample_files_are_not_git_ignored():
    """*.blocklearning은 .gitignore에 있으므로 samples/만 예외여야 사이트·패키지에 올라감."""
    import shutil
    import subprocess
    root = SAMPLES_DIR.parents[2]
    if not shutil.which("git") or not (root / ".git").exists():
        pytest.skip("git 저장소가 아님")
    for f in sample_files():
        r = subprocess.run(["git", "check-ignore", "-q", str((SAMPLES_DIR / f).relative_to(root))], cwd=root)
        assert r.returncode == 1, f                                    # 1 = 무시되지 않음


@pytest.mark.parametrize("item", INDEX, ids=[x["id"] for x in INDEX])
def test_sample_opens_trained_with_one_run_and_predicts_example(item):
    s, r = _open(item["file"])
    assert s.model is not None and s.results and s.results["test_metric"] == pytest.approx(item["score"], abs=1e-4)
    assert len(s.runs) == 1 and s.current_run == s.runs[0]["n"]      # ④ 곡선이 보이는 학습 기록 하나
    out = s.api_predict({"example_new": True})
    assert len(out["rows"]) == 10


@pytest.mark.parametrize("item", INDEX, ids=[x["id"] for x in INDEX])
def test_web_opens_sample_with_same_plan(item):
    """웹: 카드를 누르면 받은 파일 그대로 record_open (가중치가 계획의 모양과 맞음)."""
    s = web.WebStudio()
    out = json.loads(web.record_open(s, str(SAMPLES_DIR / item["file"]), ""))
    assert out["status"] == 200, out
    r = out["body"]
    assert r["name"] == item["name"] and r["state"] and r["plan"] and s.results
    assert r["response"]["trained"] is True and r["response"]["notice"] == "" and len(r["response"]["runs"]) == 1


def test_library_sample_does_not_become_my_project(tmp_path):
    s = Studio()
    lib = Library(s, tmp_path / "projects")
    lib.current = "pabcdef"
    r = lib.call("sample", {"file": INDEX[0]["file"]})
    assert lib.current is None and s.model is not None and r
    assert not (tmp_path / "projects").exists() or not list((tmp_path / "projects").iterdir())
    for bad in ("../index.json", "nope.blocklearning", "", None):
        with pytest.raises(UserError):
            lib.call("sample", {"file": bad})


def test_b64_images_match_folder_and_example(tmp_path):
    """⑤ 그림판: base64 그림(png·pgm)이 그림 폴더와 같은 값 → 같은 예측. digits 예시(검은 바탕 0, 글자 1) 그대로 넣으면 예시 추론과 같음."""
    from PIL import Image
    s, _ = _open("digits.blocklearning")
    H, W = s.data.image
    e = example_new(s.data)
    raw = np.asarray(e["X"], dtype=np.float64)[:5]
    ex = s.api_predict({"example_new": True})
    imgs = [{"name": f"g{i}", "data": _png(v, H, W)} for i, v in enumerate(raw)]
    r = s.api_predict({"images": imgs})
    assert [x["name"] for x in r["rows"]] == ["g0", "g1", "g2", "g3", "g4"]
    assert [x["pred"] for x in r["rows"]] == [x["pred"] for x in ex["rows"][:5]]
    folder = tmp_path / "imgs"
    folder.mkdir()
    for i, v in enumerate(raw):
        Image.open(io.BytesIO(base64.b64decode(imgs[i]["data"]))).save(folder / f"g{i}.png")
    f = s.api_predict({"folder": str(folder)})
    assert sorted(x["pred"] for x in f["rows"]) == sorted(x["pred"] for x in r["rows"])
    pgm = b"P5\n%d %d\n255\n" % (W, H) + np.round(raw[0] * 255).astype(np.uint8).tobytes()   # draw.js가 보내는 모양
    p = s.api_predict({"images": [{"name": "그림", "data": base64.b64encode(pgm).decode()}]})
    assert p["rows"][0]["pred"] == r["rows"][0]["pred"]


def test_b64_images_errors():
    s, _ = _open("digits.blocklearning")
    for bad in ([], [{"name": "x", "data": "!!!"}], [{"name": "x", "data": base64.b64encode(b"not an image").decode()}],
                [{"name": "x", "data": ""}], [{"data": _png(np.zeros(4), 2, 2)}] * (MAX_B64_IMAGES + 1)):
        with pytest.raises(DataError):
            s.api_predict({"images": bad})
    a, _ = _open("speech_words.blocklearning")
    with pytest.raises(DataError):                                    # 그림으로 학습하지 않은 모델
        a.api_predict({"images": [{"data": _png(np.zeros(4), 2, 2)}]})


def test_draw_is_offered_for_image_classification_only():
    from blocklearning.predict import new_data_kinds
    kinds = {x["id"]: new_data_kinds(_open(x["file"])[0].data) for x in INDEX}
    assert "draw" in kinds["doodles"] and "draw" in kinds["digits"] and "draw" not in kinds["speech_words"]


def test_doodles_example_classes_follow_source():
    """낙서 20종: 클래스 이름 차례 = npz의 y 번호 = SOURCE의 주제 차례. ② 이미지 분류 예시 목록에 있음."""
    from blocklearning import tasks
    from blocklearning.data import DOODLES, EXAMPLES, example_files
    src = (SAMPLES_DIR.parent / "data" / "doodles.SOURCE.txt").read_text(encoding="utf-8")
    order = src.split("클래스 번호 차례의 한국어 이름): ")[1].splitlines()[0].split(", ")
    assert len(order) == len(DOODLES) and all(x.endswith(" " + ko) for x, ko in zip(order, DOODLES))
    assert len(DOODLES) == 20 and EXAMPLES["doodles"][2] == DOODLES and example_files("doodles") == ["doodles.npz"]
    s = Studio()
    s.api_data_load({"example": "doodles", "test_ratio": 0.2, "seed": 0})
    assert s.data.image == (28, 28) and s.data.classes == DOODLES
    raw = np.asarray(example_new(s.data)["X"])                        # 원래 값: 잉크 1 · 바탕 0 (그림판과 같은 방향)
    assert raw.shape == (10, 784) and raw.max() == 1.0 and np.median(raw) == 0.0
    sub = tasks.find("classification", "cls_img", "cnn2d")[1]
    assert "doodles" in [k for k, _ in sub["example_data"]]
