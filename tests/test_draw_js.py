"""⑤ 그림판 전처리(static/draw.js)의 순수 함수: 정규화(긴 변 255) → (256 + 2·pad + line) 정사각형 가운데 → 둥근 선 → 8×8 평균.
같은 획에 대해 numpy 기준 구현(아래 raster)과 같은 값인지, Python(predict.read_new의 images)이 그대로 읽는지,
학습된 모델이 그린 그림을 맞히는지. node가 있으면 실행."""
import base64
import io
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

import blocklearning

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
DRAW = (blocklearning.__file__.replace("\\", "/").rsplit("/", 1)[0]) + "/static/draw.js"
DOODLES = {"side": 28, "line": 16, "pad": 16}
DIGITS = {"side": 32, "line": 48, "pad": 0}


def raster(strokes, side=28, line=16.0, pad=16.0, ss=8):
    """기준 구현 (numpy): 획 [[[x, y], …], …] 화면 좌표 → (side, side), 잉크 1 · 바탕 0."""
    st = [np.asarray(s, float).reshape(-1, 2) for s in strokes if len(s)]
    allp = np.concatenate(st)
    x0, y0 = allp.min(0)
    span = max(allp[:, 0].max() - x0, allp[:, 1].max() - y0)
    k = 255.0 / span if span > 0 else 0.0
    st = [(s - [x0, y0]) * k for s in st]                       # 1) 왼쪽 위 0, 긴 변 255
    allp = np.concatenate(st)
    ox, oy = (256.0 - allp[:, 0].max()) / 2, (256.0 - allp[:, 1].max()) / 2
    tot = 2 * pad + line
    sc = side / (256.0 + tot)
    r = line * sc / 2
    n = side * ss
    g = (np.arange(n) + 0.5) / ss
    gx, gy = np.meshgrid(g, g)
    ink = np.zeros((n, n), bool)
    for s in st:
        px, py = (s[:, 0] + ox + tot / 2) * sc, (s[:, 1] + oy + tot / 2) * sc
        if len(px) == 1:
            px, py = np.r_[px, px], np.r_[py, py]
        for ax, ay, bx, by in zip(px[:-1], py[:-1], px[1:], py[1:]):
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / L2, 0, 1) if L2 > 0 else 0.0
            ink |= (gx - ax - t * dx) ** 2 + (gy - ay - t * dy) ** 2 <= r * r
    return ink.reshape(side, ss, side, ss).mean((1, 3))


def _node(body: str):
    code = f"const D = require({json.dumps(DRAW)});\nconst out = (() => {{ {body} }})();\nprocess.stdout.write(JSON.stringify(out));"
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _ring(cx, cy, rx, ry, n=40, a0=0.0, a1=2 * math.pi):
    return [[cx + rx * math.cos(a0 + (a1 - a0) * i / n), cy + ry * math.sin(a0 + (a1 - a0) * i / n)] for i in range(n + 1)]


SHAPES = {                                                       # 화면 좌표 (그림판 560칸 기준), 일부러 크기·자리를 제각각
    "house": [[[120, 300], [120, 480], [400, 480], [400, 300], [120, 300]], [[100, 310], [260, 150], [420, 310]],
              [[230, 480], [230, 390], [290, 390], [290, 480]]],
    "sun": [_ring(280, 280, 80, 80)] + [[[280 + 110 * math.cos(a), 280 + 110 * math.sin(a)],
                                         [280 + 170 * math.cos(a), 280 + 170 * math.sin(a)]]
                                        for a in np.linspace(0, 2 * math.pi, 9)[:-1]],
    "ladder": [[[200, 60], [200, 500]], [[330, 60], [330, 500]]] + [[[200, y], [330, y]] for y in range(110, 500, 80)],
    "apple": [_ring(280, 320, 150, 140), [[280, 180], [290, 110]], [[292, 140], [350, 120]]],
    "one": [[[300, 80], [296, 480]]],
    "zero": [_ring(280, 280, 110, 190)],
    "seven": [[[160, 90], [420, 90], [250, 480]]],
    "dot": [[[100, 100]]],
    "wide": [[[10, 200], [900, 210]]],
}


def _js(shapes, H, W, opts):
    return _node(f"""const S = {json.dumps(shapes)}, o = {json.dumps(opts)};
      const r = {{}}; for (const k of Object.keys(S)) r[k] = Array.from(D.coverage(S[k], {H}, {W}, o)); return r;""")


@pytest.mark.parametrize("spec", [DOODLES, DIGITS], ids=["doodles", "digits"])
def test_js_matches_numpy_reference(spec):
    """연구 명세 그대로: 같은 획이면 JS와 numpy 기준 구현이 같은 값 (평균 절대 차이 ≤ 0.01)."""
    side = spec["side"]
    js = _js(SHAPES, side, side, {"line": spec["line"], "pad": spec["pad"], "ink": 1})
    for name, s in SHAPES.items():
        a = np.array(js[name]).reshape(side, side)
        b = raster(s, side, spec["line"], spec["pad"])
        assert np.abs(a - b).mean() <= 0.01, name
        assert np.abs(a - b).max() <= 0.05, name
        assert a.max() > 0.3, name                              # 점 하나도 그려짐 (가운데라 네 칸에 나뉨)


def test_bbox_presets_and_empty():
    r = _node("return [D.bbox([[[3, 4], [10, 1]], [[5, 9]]]), D.bbox([]), D.pixels([], 8, 8, D.preset('digits')), D.image([], 8, 8),"
              " D.preset('doodles'), D.preset('digits'), D.preset('nope'), D.preset(undefined)];")
    assert r[:4] == [[3, 1, 10, 9], None, None, None]
    assert r[4] == {"line": 16, "pad": 16, "ink": 1} and r[5] == {"line": 48, "pad": 0, "ink": 1}
    assert r[6] == r[7] == {"line": 16, "pad": 16, "ink": 0}


def test_polarity_gray_and_position_invariant():
    """낙서·숫자: 검은 바탕(0)에 흰 잉크, 가장자리는 회색 그대로 (이진화 없음). 모르는 그림 데이터는 흰 바탕(1).
    크기·자리가 달라도 같은 그림. 숫자(pad 0)는 긴 변이 칸을 채움."""
    s = SHAPES["house"]
    t = [[[x * 0.3 + 50, y * 0.3 + 200] for x, y in k] for k in s]
    r = _node(f"""const s = {json.dumps(s)}, t = {json.dumps(t)};
      return [Array.from(D.pixels(s, 28, 28, D.preset('doodles'))), Array.from(D.pixels(t, 28, 28, D.preset('doodles'))),
              Array.from(D.pixels(s, 28, 28, D.preset('nope'))), Array.from(D.pixels({json.dumps(SHAPES['one'])}, 32, 32, D.preset('digits')))];""")
    a, b, w, one = np.array(r[0]).reshape(28, 28), np.array(r[1]).reshape(28, 28), np.array(r[2]).reshape(28, 28), np.array(r[3]).reshape(32, 32)
    assert np.abs(a - b).max() < 1e-6
    assert a[0, 0] == 0 and a.max() == 1 and ((a > 0) & (a < 1)).any()
    assert np.allclose(w, 1 - a)
    ys = np.nonzero(one.max(1) > 0)[0]
    assert ys.min() == 0 and ys.max() == 31


def test_pgm_reads_in_python_with_same_values():
    from PIL import Image
    s = SHAPES["sun"]
    r = _node(f"""const v = D.pixels({json.dumps(s)}, 12, 20, D.preset('nope'));
      const img = D.image({json.dumps(s)}, 12, 20, D.preset('nope'), 'a');
      const p = D.pgm(v, 12, 20);
      return {{v: Array.from(v), img, head: String.fromCharCode(...p.slice(0, 13)), n: p.length}};""")
    assert r["head"] == "P5\n20 12\n255\n" and r["n"] == 13 + 240 and r["img"]["name"] == "a"
    with Image.open(io.BytesIO(base64.b64decode(r["img"]["data"]))) as im:
        assert im.size == (20, 12) and im.mode == "L"
        got = np.asarray(im, dtype=np.float64).reshape(-1)
    assert np.array_equal(got, np.round(np.clip(np.array(r["v"]), 0, 1) * 255))


def _predict(file, names):
    from blocklearning.core import Studio
    from blocklearning.myprojects import SAMPLES_DIR
    s = Studio()
    s.api_project_open({"path": str(SAMPLES_DIR / file)})
    H, W = s.data.image
    imgs = _node(f"""const S = {json.dumps({k: SHAPES[k] for k in names})};
      return Object.keys(S).map((k) => D.image(S[k], {H}, {W}, D.preset({json.dumps(s.data.source["example"])}), k));""")
    return {x["name"]: str(x["pred"]) for x in s.api_predict({"images": imgs})["rows"]}


def test_models_read_drawn_strokes():
    """그림판 → draw.js(예시마다 설정) → Python images → 학습된 모델: 또렷하게 그린 그림을 맞힘."""
    assert _predict("doodles.blocklearning", ["house", "sun", "ladder"]) == {"house": "집", "sun": "해", "ladder": "사다리"}
    assert _predict("digits.blocklearning", ["one", "zero", "seven"]) == {"one": "1", "zero": "0", "seven": "7"}
