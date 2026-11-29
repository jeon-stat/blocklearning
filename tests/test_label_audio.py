"""데이터 준비의 소리 작업(audio_folder): 토막 넣기·녹음·지우기와 되돌리기·듣기·클래스 폴더로 내보내기,
학습 데이터로 쓰기 → 학습 (설치형·웹), 화면 audio.js의 자르기(split) 규칙."""
import io
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

import blocklearning
from blocklearning import audio as A
from blocklearning import web, weblabel
from blocklearning.core import Studio

AUDIO_JS = Path(blocklearning.__file__).parent / "static" / "audio.js"


def _tone(f, sec=0.8, sr=8000, amp=0.3, seed=0):
    t = np.arange(int(sr * sec)) / sr
    return amp * np.sin(2 * np.pi * f * t) + 0.005 * np.random.default_rng(seed).normal(size=len(t))


def _clips(n=12):
    """화면이 보내는 모양: 하위 폴더 이름 = 처음 정답 (가져옴). 표본화율이 다른 것도 섞음."""
    out = []
    for k, (c, f) in enumerate((("낮음", 300), ("높음", 2500))):
        for i in range(n):
            sr = 8000 if i % 3 else 16000
            out.append({"name": f"{c}/s{i}.wav", "rate": sr, "pcm": A.b64(A.to_int16(_tone(f, 0.6 + 0.1 * (i % 4), sr, seed=i))), "label": c})
    return out


def _ok(r):
    code, body = r
    assert code == 200, body
    return body


def test_new_add_record_remove_export(tmp_path):
    s = Studio()
    work = tmp_path / "공장.dllabel"
    st = _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "schema": "class", "classes": ["낮음", "높음"],
                                               "file": str(work), "seconds": 1}))
    folder = tmp_path / "공장_소리"
    assert folder.is_dir() and st["source"] == {"kind": "audio_folder", "path": str(folder), "seconds": 1.0}
    assert st["counts"]["total"] == 0 and st["stat_names"] == ["seconds", "peak_db", "rms_db", "quiet"]

    st = _ok(s.call("POST", "/api/label/add_audio", {"clips": _clips()}))
    assert st["counts"]["total"] == 24 and st["counts"]["import"] == 24 and st["counts"]["unconfirmed"] == 24
    assert st["added"][:2] == ["낮음/s0.wav", "낮음/s1.wav"]
    x, sr = A.read_wav(folder / "낮음" / "s0.wav")                 # 16 kHz → 8 kHz, 길이 그대로 (통째로)
    assert sr == 8000 and len(x) == 4800
    it = _ok(s.call("POST", "/api/label/items", {"sort": {"key": "seconds", "desc": True}, "size": 5}))["items"][0]
    assert it["stats"]["seconds"] == 0.9 and len(it["thumb"]) == A.THUMB_MELS * A.THUMB_FRAMES and it["label"] in ("낮음", "높음")
    d = _ok(s.call("POST", "/api/label/item", {"name": "높음/s3.wav"}))
    assert d["audio"] and d["spec_shape"] == [32, 29] and len(d["spec"]) == 32 * 29 and len(d["env"]) == A.ENV_POINTS
    assert d["fmax"] == 4000 and d["label"] == "높음"
    assert len(A.from_b64(_ok(s.call("POST", "/api/label/clip", {"name": "높음/s3.wav"}))["pcm"])) == int(0.9 * 8000)

    rec = {"name": "높음/rec.wav", "number": True, "fit": True, "rate": 48000, "label": "높음", "by": "manual",
           "pcm": A.b64(A.to_int16(np.r_[np.zeros(24000), _tone(2500, 0.4, 48000), np.zeros(24000)]))}
    st = _ok(s.call("POST", "/api/label/add_audio", {"clips": [rec, dict(rec, label="새 클래스")]}))   # 녹음: 1초로 맞춤, 사람·확인됨
    assert st["added"] == ["높음/rec_0001.wav", "높음/rec_0002.wav"] and st["counts"]["manual"] == 2 and st["counts"]["unconfirmed"] == 24
    assert [c["name"] for c in st["classes"]] == ["낮음", "높음", "새 클래스"]
    assert len(A.read_wav(folder / "높음" / "rec_0001.wav")[0]) == 8000
    assert _ok(s.call("POST", "/api/label/items", {"find": "높음/rec_0002.wav", "size": 10}))["page"] == 1
    big = A.b64(A.to_int16(_tone(300, 0.2)))
    st = _ok(s.call("POST", "/api/label/add_audio", {"clips": [{"name": "../../밖/s0.wav", "rate": 8000, "pcm": big}]}))
    assert st["added"] == ["밖/s0.wav"] and (folder / "밖" / "s0.wav").is_file()     # 폴더 밖으로 못 나감
    assert s.call("POST", "/api/label/add_audio", {"clips": [{"name": "a", "rate": 10, "pcm": big}]})[0] == 400
    assert s.call("POST", "/api/label/add_audio", {"clips": []})[0] == 400

    st = _ok(s.call("POST", "/api/label/remove", {"names": ["낮음/s0.wav", "높음/rec_0002.wav"]}))
    assert st["changed"] == 2 and st["counts"]["total"] == 25 and st["can_undo"] and (folder / "낮음" / "s0.wav").is_file()
    assert s.call("POST", "/api/label/clip", {"name": "낮음/s0.wav"})[0] == 400
    assert _ok(s.call("POST", "/api/label/undo", {}))["counts"]["total"] == 27
    assert _ok(s.call("POST", "/api/label/redo", {}))["counts"]["total"] == 25
    s2 = Studio()                                                   # 다시 열어도 지운 토막은 숨은 채 (사라진 샘플로 세지 않음)
    st2 = _ok(s2.call("POST", "/api/label/open", {"file": str(work)}))
    assert st2["counts"]["total"] == 25 and st2["missing"] == 0
    assert _ok(s2.call("POST", "/api/label/set", {"names": ["낮음/s1.wav"], "label": "낮음"}))["counts"]["manual"] == 2

    out = tmp_path / "내보내기"
    r = _ok(s2.call("POST", "/api/label/export_wavs", {"folder": str(out)}))
    assert r["files"] == 25
    assert sorted(p.name for p in out.iterdir()) == ["_정답없음", "낮음", "높음"]          # 지운 '새 클래스' 녹음은 빠짐
    assert len(list((out / "낮음").glob("*.wav"))) == 11 and len(list((out / "높음").glob("*.wav"))) == 13
    r = _ok(s2.call("POST", "/api/label/export_wavs", {"folder": str(tmp_path / "e2"), "confirmed_only": True}))
    assert r["files"] == 2 and sorted(p.name for p in (tmp_path / "e2").iterdir()) == ["낮음", "높음"]
    r = _ok(s2.call("POST", "/api/label/export_wavs", {"folder": str(tmp_path / "e3")}))
    assert (tmp_path / "e3" / "_정답없음" / "s0.wav").is_file()
    assert s2.call("POST", "/api/label/export_wavs", {"folder": str(folder / "x")})[0] == 400    # 토막 폴더 안에는 못 씀


def test_new_errors_and_default_file(tmp_path, monkeypatch):
    s = Studio()
    f = str(tmp_path / "a.dllabel")
    for body, msg in (({"schema": "number"}, "소리 작업은 클래스 정답만"), ({"seconds": 3}, "길이 3초는 쓸 수 없음"),
                      ({"classes": []}, "클래스가 없음")):
        c, r = s.call("POST", "/api/label/new", dict({"kind": "audio_folder", "classes": ["a", "b"], "file": f, "seconds": 1}, **body))
        assert c == 400 and r["error"]["message"].startswith(msg), r
    (tmp_path / "b_소리").mkdir()
    (tmp_path / "b_소리" / "x.wav").write_bytes(b"x")
    c, r = s.call("POST", "/api/label/new", {"kind": "audio_folder", "classes": ["a"], "file": str(tmp_path / "b.dllabel")})
    assert c == 400 and r["error"]["message"].startswith("소리 폴더가 이미 있음")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    st = _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "classes": ["a"], "name": "공장: 소리"}))
    assert st["file"] == str(tmp_path / "home" / "BlockLearning" / "데이터 준비" / "공장_ 소리.dllabel")
    st = _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "classes": ["a"], "name": "공장: 소리"}))
    assert st["file"].endswith("공장_ 소리 2.dllabel")


def _train(s, epochs=2):
    from blocklearning import tasks
    sub = next(x for f in tasks.catalog_view()["families"] for x in f["subtasks"] if x["id"] == "cls_audio")
    g = next(t for t in sub["templates"] if t["id"] == "resnet1d")["graph"]
    assert s.call("POST", "/api/model/check", {"graph": g})[0] == 200
    c, r = s.call("POST", "/api/train", {"graph": g, "settings": {"epochs": epochs, "lr": 0.003}})
    assert c == 200, r
    for _ in range(1200):
        st = s.call("GET", f"/api/jobs/{r['id']}")[1]
        if st["state"] != "running":
            assert st["state"] == "done", st
            return st["result"]
        time.sleep(0.1)
    raise AssertionError("학습이 끝나지 않음")


def test_use_in_studio_and_train(tmp_path):
    pytest.importorskip("torch")
    s = Studio()
    work = tmp_path / "w.dllabel"
    _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "classes": ["낮음", "높음"], "file": str(work), "seconds": 0.5}))
    st = _ok(s.call("POST", "/api/label/add_audio", {"clips": _clips() + [{"name": "x.wav", "rate": 8000, "pcm": A.b64(A.to_int16(_tone(900)))}]}))
    assert st["counts"]["unlabeled"] == 1
    c, r = s.call("POST", "/api/label/use", {"confirmed_only": True})              # 확인된 정답이 없음
    assert c == 400
    r = _ok(s.call("POST", "/api/label/use", {}))
    a = r["summary"]["audio"]
    assert a["seconds"] == 0.5 and a["frames"] == 16 and r["summary"]["n_train"] + r["summary"]["n_test"] == 24
    assert sorted(r["summary"]["classes"]) == ["낮음", "높음"] and r["label_file"] == str(tmp_path / "w_학습소리")
    _ok(s.call("POST", "/api/label/remove", {"names": ["낮음/s0.wav"]}))
    r = _ok(s.call("POST", "/api/label/use", {}))                                  # 다시 쓰면 예전 토막은 지우고 새로
    assert r["summary"]["n_train"] + r["summary"]["n_test"] == 23
    assert len(list((tmp_path / "w_학습소리" / "낮음").glob("*.wav"))) == 11
    res = _train(s, 3)
    assert res["test_metric"] is not None


def test_studio_loads_label_job_with_its_name(tmp_path):
    """설치형 [학습 데이터로 쓰기] → studio ?label=<작업 파일>: 웹처럼 ② 불러오기에서 정답을 쓰고 작업 이름(프로젝트 이름에)을 줌."""
    s = Studio()
    work = tmp_path / "공장 소리.dllabel"
    _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "classes": ["낮음", "높음"], "file": str(work), "seconds": 0.5}))
    _ok(s.call("POST", "/api/label/add_audio", {"clips": _clips()}))
    c, r = s.call("POST", "/api/data/load", {"label_job": str(work), "confirmed_only": True})   # 확인된 정답이 없음
    assert c == 400
    r = _ok(s.call("POST", "/api/data/load", {"label_job": str(work), "normalize": True}))
    assert r["label_name"] == "공장 소리" and r["summary"]["n_train"] + r["summary"]["n_test"] == 24
    assert sorted(r["summary"]["classes"]) == ["낮음", "높음"] and r["summary"]["audio"]["seconds"] == 0.5
    s2 = Studio()                                                   # 데이터 준비 작업이 열려 있지 않은 서버: 작업 파일을 열어서
    r = _ok(s2.call("POST", "/api/data/load", {"label_job": str(work)}))
    assert r["label_name"] == "공장 소리" and s2.data is not None
    c, r = s2.call("POST", "/api/data/load", {"label_job": str(tmp_path / "없음.dllabel")})
    assert c == 400 and r["error"]["message"].startswith("데이터 준비 작업을 찾을 수 없음")


@pytest.fixture()
def fs(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "DATA_DIR", str(tmp_path / "data").replace("\\", "/"))
    monkeypatch.setattr(weblabel, "OUT", str(tmp_path / "out").replace("\\", "/"))
    return tmp_path


def _wrapped(s):
    r = json.loads(s)
    assert r["status"] == 200, r
    return r["body"]


def test_web_job_save_reopen_export_use(fs):
    s = web.WebStudio()
    st = _wrapped(weblabel.new_job(s, json.dumps({"kind": "audio_folder", "classes": ["낮음", "높음"], "seconds": 1, "name": "공장 소리"})))
    assert st["source"]["path"].endswith("/L1/공장 소리") and st["file"].endswith("/L1/_work.dllabel")
    empty = weblabel.data_bytes(s)                                  # 녹음으로 시작: 토막 없이 저장·다시 열기
    s0 = web.WebStudio()
    (fs / "e.zip").write_bytes(empty)
    assert _wrapped(weblabel.open_job(s0, str(fs / "e.zip"), weblabel.work_text(s)))["counts"]["total"] == 0
    _ok(s.call("POST", "/api/label/add_audio", {"clips": _clips()}))
    assert json.loads(weblabel.summary(s))["text"] == "소리 · 클래스 정답"
    work, data = weblabel.work_text(s), weblabel.data_bytes(s)
    assert json.loads(work)["source"]["path"] == "@data/L1/공장 소리"
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert len(names) == 24 and all(n.startswith("공장 소리/") for n in names)
    dz = fs / "d.zip"
    dz.write_bytes(data)
    s2 = web.WebStudio()
    st = _wrapped(weblabel.open_job(s2, str(dz), work))
    assert st["counts"]["total"] == 24 and st["source"]["seconds"] == 1.0
    r = _wrapped(weblabel.export_file(s2, "export_wavs", json.dumps({"name": "공장"})))
    (name, path), = r["files"]
    z = zipfile.ZipFile(path)
    assert name == "공장_wav.zip" and r["rows"] == 24 and z.infolist()[0].compress_type == zipfile.ZIP_STORED
    assert sorted({n.split("/")[0] for n in z.namelist()}) == ["낮음", "높음"]
    s3 = web.WebStudio()                                            # studio ② 준비한 데이터
    r = _wrapped(weblabel.use_job(s3, str(dz), work, False))
    assert r["summary"]["audio"]["seconds"] == 1.0 and r["summary"]["n_train"] + r["summary"]["n_test"] == 24
    src = s3.data.source
    assert web._data_roots(src) and web._portable_source(src)["audio_folder"].startswith("@data/L")
    assert len(zipfile.ZipFile(io.BytesIO(web.data_zip(s3))).namelist()) >= 24        # 프로젝트 데이터 사본에 토막이 들어감


# ------------------------------------------------------------------ 화면 audio.js: 자르기 (node)
def _js(code: str):
    js = f"const A = require({json.dumps(str(AUDIO_JS))});\nprocess.stdout.write(JSON.stringify((() => {{ {code} }})()));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_split_rules():
    # 고정 길이 (1초 = 10칸으로 보려고 rate 10): 25칸 → 0–10, 10–20, 20–30 (마지막 5칸은 절반이라 남김), 24칸 → 마지막 4칸은 버림
    assert _js("return A.ranges(new Float32Array(25).fill(0.1), 10, 'fixed', 1);") == [[0, 10], [10, 20], [20, 30]]
    assert _js("return A.ranges(new Float32Array(24).fill(0.1), 10, 'fixed', 1);") == [[0, 10], [10, 20]]
    assert _js("return A.ranges(new Float32Array(3).fill(0.1), 10, 'fixed', 1);") == [[0, 10]]      # 짧은 파일도 하나는
    assert _js("return A.split(Float32Array.from([1, 2, 3]), 10, 'fixed', 0.5).map((c) => Array.from(c));") == [[1, 2, 3, 0, 0]]
    assert _js("return A.ranges(new Float32Array(7), 10, 'whole', 1);") == [[0, 7]] and _js("return A.ranges([], 10, 'whole', 1);") == []
    # 조용한 곳에서 나누기 (8 kHz, 10 ms 칸): 소리 0.3초 · 조용 0.1초 · 소리 0.2초 (→ 하나로 이음) · 조용 1초 · 소리 0.05초 (버림) · 조용 · 소리 0.4초
    code = """
      const r = 8000, segs = [[0.5, 0.3], [0.9, 0.2], [2.1, 0.05], [3, 0.4]], x = new Float32Array(r * 5);
      for (let i = 0; i < x.length; i++) x[i] = 0.001 * Math.sin(i * 1.7);
      for (const [a, d] of segs) for (let i = Math.round(a * r); i < Math.round((a + d) * r); i++) x[i] = 0.5 * Math.sin(i * 0.3);
      return { snd: A.sounds(x, r), rs: A.ranges(x, r, 'quiet', 1), long: A.ranges(x, r, 'quiet', 0.5), quiet: A.ranges(new Float32Array(r), r, 'quiet', 1) };"""
    got = _js(code)
    assert got["snd"] == [[4000, 8800], [24000, 27200]]
    assert got["rs"] == [[2400, 10400], [21600, 29600]]           # 1초 창: 찾은 소리의 가운데를 중심으로 원래 소리에서
    s0 = got["long"][0][0]                                          # 0.6초 소리 > 0.5초: 그 안에서 가장 큰 구간 (fit)
    assert got["long"][0][1] - s0 == 4000 and 4000 <= s0 <= 8800 - 4000 and got["long"][1] == [23600, 27600]
    assert got["quiet"] == []                                       # 조용하기만 한 파일
    # fit과 같은 창: 짧은 파일은 가운데 두고 앞뒤를 0으로
    assert _js("return A.ranges(new Float32Array(3000).fill(0.2), 8000, 'quiet', 1);") == [[-2500, 5500]]
    # 조용히 녹음한 짧은 박수 4번 (배경 약 −63 dB, 박수 봉우리 약 −26 dB) → 4토막, 세기가 오르내리는 이어진 소리 → 하나
    code = """
      let s = 7; const R = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
      const r = 8000, clap = new Float32Array(r * 6), cont = new Float32Array(r * 6);
      for (let i = 0; i < clap.length; i++) { clap[i] = 0.0012 * R(); cont[i] = clap[i] + 0.1 * Math.sin(i * 0.4) * (0.6 + 0.4 * Math.sin(i / 4000)); }
      for (const a of [0.8, 2.1, 3.4, 4.7]) for (let i = 0; i < r * 0.25; i++) clap[Math.round(a * r) + i] += 0.05 * R() * Math.exp(-i / (r * 0.03));
      return { clap: A.sounds(clap, r).map(([a, b]) => [a / r, b / r]), cont: A.sounds(cont, r).length };"""
    got = _js(code)
    assert [round(a, 1) for a, _ in got["clap"]] == [0.8, 2.1, 3.4, 4.7] and all(b - a < 0.2 for a, b in got["clap"])
    assert got["cont"] == 1


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_listen_detector():
    # ⑤ 계속 듣기 (48 kHz, 4096씩 들어옴): 1초·2초·5초에 0.4초 소리, 2.6초 소리는 앞 토막(1.8–3.2초) 안이라 따로 잡지 않음
    code = """
      let s = 7; const R = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
      const r = 48000, x = new Float32Array(r * 8);
      for (let i = 0; i < x.length; i++) x[i] = 0.002 * R();
      for (const a of [1.0, 2.0, 2.6, 5.0]) for (let i = 0; i < r * 0.4; i++) x[Math.round(a * r) + i] += 0.3 * Math.sin(i * 0.05) * Math.sin(Math.PI * i / (r * 0.4));
      const d = A.detector(r, 1), got = [];
      for (let o = 0; o < x.length; o += 4096) for (const c of d.push(x.subarray(o, o + 4096))) got.push(c);
      const quiet = A.detector(r, 1);
      let n = 0;
      for (let o = 0; o < r * 3; o += 4096) n += quiet.push(x.subarray(0, 4096).map((v) => v * 0.5)).length;
      const run = (y) => { const e = A.detector(r, 1); let m = 0; for (let o = 0; o < y.length; o += 4096) m += e.push(y.subarray(o, o + 4096)).length; return m; };
      const zeros = new Float32Array(r * 4);                      // 마이크가 막 열릴 때의 0.5초 0 → 배경
      for (let i = r / 2; i < zeros.length; i++) zeros[i] = 0.01 * R();
      const jump = new Float32Array(r * 12);                      // 배경이 2초에 20 dB 커짐 (헛토막 하나는 어쩔 수 없음) → 9초 단어도 잡음
      for (let i = 0; i < jump.length; i++) jump[i] = (i < r * 2 ? 0.002 : 0.02) * R();
      for (let i = 0; i < r * 0.4; i++) jump[r * 9 + i] += 0.5 * Math.sin(i * 0.05) * Math.sin(Math.PI * i / (r * 0.4));
      return { lens: got.map((c) => c.length), heads: got.map((c) => { let k = 0; while (Math.abs(c[k]) < 0.02) k++; return k / r; }), quiet: n,
               zeros: run(zeros), jump: run(jump) };"""
    got = _js(code)
    assert got["lens"] == [67200] * 3                                # (1초 + 0.4초) × 48000
    assert all(0.19 <= h <= 0.23 for h in got["heads"])             # 소리 시작 0.2초 앞부터
    assert got["quiet"] == 0 and got["zeros"] == 0                  # 배경 소음만으로는 잡지 않음
    assert got["jump"] == 2


def test_move_clip_inside_original(tmp_path):
    # 자른 토막은 원본(.원본/, 목록에는 안 잡힘)을 남기고, 크게 보기에서 그 안의 자리를 옮겨 다시 자름 (길이 그대로)
    s = Studio()
    _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "schema": "class", "classes": ["박수"], "file": str(tmp_path / "j.dllabel"), "seconds": 1}))
    orig = np.zeros(8000 * 4)
    orig[8000 * 2:8000 * 2 + 400] = 0.5                         # 2초에 짧은 소리
    clip = lambda a: A.b64(A.to_int16(orig[a:a + 8000]))
    clips = [{"name": "박수/f_001.wav", "rate": 8000, "pcm": clip(12000), "orig": "박수/f", "start": 12000,
              "orig_pcm": A.b64(A.to_int16(orig)), "orig_rate": 8000, "label": "박수"},
             {"name": "박수/f_002.wav", "rate": 8000, "pcm": clip(0), "orig": "박수/f", "start": 0}]
    st = _ok(s.call("POST", "/api/label/add_audio", {"clips": clips}))
    folder = tmp_path / "j_소리"
    assert st["counts"]["total"] == 2 and (folder / ".원본" / "박수_f.wav").is_file()
    d = _ok(s.call("POST", "/api/label/item", {"name": "박수/f_001.wav"}))
    assert d["cut"]["start"] == 12000 and d["cut"]["len"] == 8000 and d["cut"]["total"] == 32000 and len(d["cut"]["env"]) == A.ENV_POINTS
    st = _ok(s.call("POST", "/api/label/move_clip", {"name": "박수/f_002.wav", "start": 15000}))
    assert st["start"] == 15000
    x, _ = A.read_wav(folder / "박수" / "f_002.wav")
    assert len(x) == 8000 and abs(np.argmax(np.abs(x)) - (16000 - 15000)) < 5          # 2초 소리가 토막 안 1000번째로
    assert _ok(s.call("POST", "/api/label/move_clip", {"name": "박수/f_002.wav", "start": 99999}))["start"] == 24000   # 원본 끝까지만
    assert _ok(s.call("POST", "/api/label/item", {"name": "박수/f_002.wav"}))["cut"]["start"] == 24000
    rec = {"name": "박수/rec.wav", "number": True, "fit": True, "rate": 8000, "pcm": clip(12000)}
    name = _ok(s.call("POST", "/api/label/add_audio", {"clips": [rec]}))["added"][0]
    assert "cut" not in _ok(s.call("POST", "/api/label/item", {"name": name}))       # 녹음은 원본 없음 → 못 옮김
    assert s.call("POST", "/api/label/move_clip", {"name": name, "start": 0})[0] == 400


def test_clip_cut_survives_reopen_and_label_clear(tmp_path):
    # 원본 자리(cut)는 작업을 다시 열어도, 정답을 붙였다 지워도 남음
    s = Studio()
    work = tmp_path / "j.dllabel"
    _ok(s.call("POST", "/api/label/new", {"kind": "audio_folder", "schema": "class", "classes": ["a"], "file": str(work), "seconds": 1}))
    orig = A.b64(A.to_int16(_tone(400, 3.0)))
    _ok(s.call("POST", "/api/label/add_audio", {"clips": [{"name": "x_001.wav", "rate": 8000, "pcm": A.b64(A.to_int16(_tone(400, 1.0))),
                                                           "orig": "x", "start": 4000, "orig_pcm": orig, "orig_rate": 8000}]}))
    _ok(s.call("POST", "/api/label/set", {"names": ["x_001.wav"], "label": "a"}))
    _ok(s.call("POST", "/api/label/set", {"names": ["x_001.wav"], "label": None}))
    assert _ok(s.call("POST", "/api/label/item", {"name": "x_001.wav"}))["cut"]["start"] == 4000
    s2 = Studio()
    _ok(s2.call("POST", "/api/label/open", {"file": str(work)}))
    assert _ok(s2.call("POST", "/api/label/item", {"name": "x_001.wav"}))["cut"]["start"] == 4000
    assert _ok(s2.call("POST", "/api/label/items", {"size": 10}))["total"] == 1                  # 원본은 목록에 안 잡힘
