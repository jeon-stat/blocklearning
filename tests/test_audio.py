"""소리 분류: wav 읽기·리샘플·길이 맞추기·로그 멜 (모델연구팀 기준 함수와 같은 값), 화면 audio.js의 fit과 같은 결과,
소리 폴더 불러오기·오류, 학습 → 듣기·샘플 따라가기·추론(예시·녹음 토막·폴더), 내보낸 코드 실행."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import blocklearning
from blocklearning import audio as A
from blocklearning.core import Studio

AUDIO_JS = Path(blocklearning.__file__).parent / "static" / "audio.js"
HAS_NODE = shutil.which("node") is not None


def _sig(sr, sec):
    t = np.arange(int(sr * sec)) / sr
    return 0.4 * np.sin(2 * np.pi * (300 + 900 * t) * t) * np.exp(-((t - 0.55 * sec) / (0.12 * sec)) ** 2) + 0.02 * np.sin(2 * np.pi * 2500 * t)


# 기준 함수(모델연구팀 logmel.py)로 잰 값: (표본화율, 초, 시간 칸) → (합, [(멜 칸, 시간 칸, dB)])
REF = [((16000, 1.3, 32), -56894.578, [(26, 3, -31.5092), (5, 16, -60.0)]),
       ((44100, 0.6, 32), -58604.863, [(10, 12, -31.0641), (26, 3, -60.0)]),
       ((8000, 2.5, 64), -115180.109, [(26, 3, -31.5949), (8, 60, -60.0)])]


@pytest.mark.parametrize("case", REF, ids=lambda c: f"{c[0][0]}Hz-{c[0][1]}s")
def test_log_mel_matches_reference(case):
    (sr, sec, fr), total, cells = case
    m = A.log_mel(_sig(sr, sec), sr, fr / 32)
    assert m.shape == (32, fr) and m.dtype == np.float32
    assert abs(float(m.sum()) - total) < 0.05
    for i, j, v in cells:
        assert abs(float(m[i, j]) - v) < 1e-3
    assert m.max() == 0 and m.min() >= -60


def test_fit_rule_and_mel_bins():
    x = np.r_[np.zeros(3000), np.sin(np.arange(2000) * 0.3), np.zeros(500), 0.5 * np.sin(np.arange(2500) * 0.2), np.zeros(9000)]
    nz = np.flatnonzero(A.fit(x, 8000))
    assert (nz[0], nz[-1]) == (1488, 6486)                                   # 기준 함수와 같은 구간
    assert list(np.flatnonzero(A.fit(np.ones(2400), 8000))[[0, -1]]) == [2800, 5199]          # 짧으면 가운데
    assert list(np.flatnonzero(A.fit(np.r_[np.zeros(12000), np.ones(4000), np.zeros(8000)], 8000))[[0, -1]]) == [2000, 5999]
    for f0, k in ((200, 3), (1000, 14), (3000, 28)):                          # 사인 → 가장 큰 멜 칸 (채널 0 = 가장 낮은 소리)
        m = A.log_mel(0.5 * np.sin(2 * np.pi * f0 * np.arange(8000) / 8000), 8000)
        assert int(m.mean(1).argmax()) == k


def test_wav_formats_give_same_features():
    x = A.resample(_sig(16000, 1.0), 16000, 16000)
    base = A.log_mel(x, 16000)
    for b in (A.write_wav(A.resample(x, 16000, 44100), 44100, channels=2, float_=True),
              A.write_wav(A.resample(x, 16000, 48000), 48000, bits=24, channels=2)):
        y, sr = A.read_wav(b)
        assert np.abs(A.log_mel(y, sr) - base).max() < 0.05
    y, sr = A.read_wav(A.write_wav(x, 16000))                                # 16비트: 양자화만큼만
    assert sr == 16000 and np.abs(y - x).max() < 1 / 32768 + 1e-9
    with pytest.raises(ValueError):
        A.read_wav(b"RIFF\x00\x00\x00\x00WAVEjunk")
    t = np.arange(44100) / 44100                                             # 리샘플: 6 kHz는 8 kHz로 내리면 사라짐 (접히지 않음)
    y = A.resample(0.5 * np.sin(2 * np.pi * 1000 * t) + 0.5 * np.sin(2 * np.pi * 6000 * t), 44100, 8000)
    S, fr = np.abs(np.fft.rfft(y * A.hann(len(y)))), np.fft.rfftfreq(len(y), 1 / 8000)
    assert S[np.argmin(abs(fr - 2000))] < 1e-6 * S[np.argmin(abs(fr - 1000))]


def test_batch_features_equal_single():
    rng = np.random.default_rng(0)
    clips = np.stack([A.prepare(rng.normal(size=n) * 0.1, 16000, 1.0) for n in (9000, 16000, 30000)])
    f = A.features(clips, 1.0).reshape(3, 32, 32)
    for k in range(3):
        assert np.array_equal(f[k], A.log_mel_fitted(clips[k], 32))
    pcm = A.to_int16(clips[0])
    assert np.array_equal(A.from_b64(A.b64(pcm)), pcm)
    env = A.envelope(pcm)
    assert len(env) == A.ENV_POINTS and max(env) <= 1


@pytest.mark.skipif(not HAS_NODE, reason="node 없음")
def test_js_fit_matches_python(tmp_path):
    rng = np.random.default_rng(3)
    cases = [(rng.normal(size=500) * 0.1).astype(np.float32), (rng.normal(size=48000 * 2) * 0.01).astype(np.float32),
             np.r_[np.zeros(20000), np.ones(3000), np.zeros(30000), 0.5 * np.ones(6000), np.zeros(7000)].astype(np.float32),
             np.zeros(60000, np.float32), np.r_[np.ones(100), np.zeros(60000)].astype(np.float32)]
    rates = [8000, 48000, 44100, 16000, 22050]
    f = tmp_path / "cases.json"
    f.write_text(json.dumps([c.tolist() for c in cases]), encoding="utf-8")
    js = (f"const A = require({json.dumps(str(AUDIO_JS))});\nconst cs = JSON.parse(require('fs').readFileSync({json.dumps(str(f))}, 'utf8')), rs = {json.dumps(rates)};\n"
          "const out = cs.map((c, i) => Array.from(A.fit(Float32Array.from(c), rs[i], 1)));\n"
          "const b = A.b64(Float32Array.from([0, 0.5, -1, 0.999, -0.25]));\n"
          "process.stdout.write(JSON.stringify({fit: out, b64: b, back: Array.from(A.fromB64(b, 8000).pcm)}));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for c, rate, g in zip(cases, rates, got["fit"]):
        want = A.fit(c.astype(np.float64), int(round(rate * 1.0)))
        assert np.array_equal(np.asarray(g, np.float32), want.astype(np.float32))
    assert list(A.from_b64(got["b64"])) == [0, 16384, -32768, 32735, -8192]
    assert np.allclose(got["back"], [0, 0.5, -1, 32735 / 32768, -0.25])


# ------------------------------------------------------------------ 폴더·학습·추론
def _wav_folder(root: Path, n=12, classes=("low", "high"), extras=True):
    rng = np.random.default_rng(1)
    for k, c in enumerate(classes):
        (root / c).mkdir(parents=True)
        for i in range(n):
            sr = (8000, 16000, 44100)[i % 3]
            t = np.arange(int(sr * (0.6 + 0.3 * (i % 4)))) / sr
            x = 0.3 * np.sin(2 * np.pi * (300 if k == 0 else 2500) * t) + 0.01 * rng.normal(size=len(t))
            (root / c / f"{c}_{i}.wav").write_bytes(A.write_wav(x, sr, bits=(16, 24, 16)[i % 3], float_=i % 5 == 4))
    if extras:
        (root / classes[0] / "talk.mp3").write_bytes(b"ID3")
        (root / classes[1] / "broken.wav").write_bytes(b"RIFF1234WAVEnothing")
        (root / classes[1] / "Thumbs.db").write_bytes(b"x")
    return root


def test_audio_folder_load_and_errors(tmp_path):
    s = Studio()
    c, r = s.call("POST", "/api/data/load", {"audio_folder": str(_wav_folder(tmp_path / "snd")), "audio_seconds": 1})
    assert c == 200, r
    a = r["summary"]["audio"]
    assert a["n_mels"] == 32 and a["frames"] == 32 and a["rate"] == 8000 and a["seconds"] == 1.0
    assert a["non_wav"] == 1 and a["non_wav_exts"] == ["mp3"] and a["skipped"] == 1 and a["skipped_names"] == ["high/broken.wav"]
    assert a["fitted"] == 24 and r["summary"]["classes"] == ["high", "low"] and r["summary"]["predict_kinds"] == ["mic", "audio"]
    assert r["summary"]["channels"] == 32 and r["summary"]["length"] == 32 and r["summary"]["image"] is None
    pv = r["summary"]["preview"]
    assert [p["key"] for p in pv] == ["preview/0", "preview/1"] and len(pv[0]["values"]) == 32 * 32
    got = s.call("POST", "/api/audio", {"key": "preview/1"})[1]
    assert got["rate"] == 8000 and len(A.from_b64(got["pcm"])) == 8000
    assert s.call("POST", "/api/audio", {"key": "test/999"})[1]["pcm"] is None
    assert s.call("POST", "/api/audio", {"key": "nope"})[1]["pcm"] is None
    c, r = s.call("POST", "/api/data/load", {"audio_folder": str(tmp_path / "snd"), "audio_seconds": 2})
    assert c == 200 and r["summary"]["audio"]["frames"] == 64 and r["summary"]["length"] == 64

    (tmp_path / "flat").mkdir()
    (tmp_path / "flat" / "a.wav").write_bytes(A.write_wav(np.zeros(800), 8000))
    (tmp_path / "mp3" / "x").mkdir(parents=True)
    (tmp_path / "mp3" / "x" / "a.mp3").write_bytes(b"ID3")
    one = _wav_folder(tmp_path / "one", 3, ("only",), extras=False)
    for path, msg in ((tmp_path / "flat", "클래스 하위 폴더가 없습니다"), (tmp_path / "mp3", "wav 파일이 없습니다"),
                      (one, "클래스가 하나뿐입니다"), (tmp_path / "none", "폴더를 찾을 수 없음")):
        c, r = s.call("POST", "/api/data/load", {"audio_folder": str(path)})
        assert c == 400 and r["error"]["message"].startswith(msg), r
    c, r = s.call("POST", "/api/data/load", {"audio_folder": str(tmp_path / "snd"), "audio_seconds": 3})
    assert c == 400 and "3" in r["error"]["message"]


def _train(s, graph, epochs=2):
    c, r = s.call("POST", "/api/train", {"graph": graph, "settings": {"epochs": epochs, "lr": 0.003}})
    assert c == 200, r
    for _ in range(1200):
        st = s.call("GET", f"/api/jobs/{r['id']}")[1]
        if st["state"] != "running":
            assert st["state"] == "done", st
            return st["result"]
        time.sleep(0.1)
    raise AssertionError("학습이 끝나지 않음")


@pytest.fixture(scope="module")
def trained():
    pytest.importorskip("torch")
    from blocklearning import tasks
    s = Studio()
    assert s.call("POST", "/api/task/select", {"family": "classification", "subtask": "cls_audio", "template": "resnet1d"})[0] == 200
    c, r = s.call("POST", "/api/data/load", {"example": "speech_words", "audio_seconds": 1})
    assert c == 200, r
    sub = next(x for f in tasks.catalog_view()["families"] for x in f["subtasks"] if x["id"] == "cls_audio")
    g = next(t for t in sub["templates"] if t["id"] == "resnet1d")["graph"]
    _train(s, g, 2)
    return s, g


def test_example_summary_and_task():
    from blocklearning.tasks import find
    fam, sub, t = find("classification", "cls_audio", "resnet1d")
    assert sub["input"] == "audio" and [x["id"] for x in sub["templates"]] == ["resnet1d", "transformer", "cnn"]
    assert sub["example_data"][0][0] == "speech_words"
    s = Studio()
    r = s.call("POST", "/api/data/load", {"example": "speech_words"})[1]["summary"]
    assert r["classes"] == ["yes", "no", "left", "right"] and r["n_train"] + r["n_test"] == 430
    assert r["predict_kinds"] == ["example", "mic", "audio"] and len(r["preview"]) == 4
    assert r["audio"]["fitted"] == 0                                        # 원본 1초 그대로 (0으로 채운 무음 없음)
    z = np.load(Path(A.__file__).parent / "data" / "speech_words.npz")
    assert z["X"].shape == (430, 8000) and z["X_new"].shape == (10, 8000) and int(z["sr"]) == 8000


def test_train_listen_follow_and_predict(trained, tmp_path):
    s, g = trained
    a = s.call("POST", "/api/activations", {"sample_index": 3})[1]
    assert a["audio"]["key"] == "test/3" and len(a["audio"]["env"]) == A.ENV_POINTS
    assert len(a["input"]) == 32 * 32 and len(a["saliency"]) == 32 * 32       # 어디를 봤나: 칸마다 (멜 칸 × 시간 칸)
    assert len(A.from_b64(s.call("POST", "/api/audio", {"key": "test/3"})[1]["pcm"])) == 8000
    pred = np.asarray(s.results["pred"])
    cell = [int(s.data.y_test[0]), int(pred[0])]
    it = s.call("POST", "/api/samples", {"cell": cell})[1]["items"]
    assert it and len(it[0]["input"]) == 32 * 32                              # 혼동 행렬 칸: 스펙트로그램 전부

    r = s.call("POST", "/api/predict", {"example_new": True})[1]
    assert r["summary"]["n"] == 10 and "accuracy" in r["summary"] and r["rows"][0]["input_hw"] == [32, 32]
    assert len(A.from_b64(s.call("POST", "/api/audio", {"key": "new/9"})[1]["pcm"])) == 8000
    a = s.call("POST", "/api/activations", {"new_index": 2})[1]
    assert a["audio"]["key"] == "new/2" and a["probs"]

    rec = 0.3 * np.sin(2 * np.pi * 440 * np.arange(72000) / 48000)           # 녹음 (48 kHz, 1.5초) → 화면처럼 1초로 맞춰 보냄
    clip = {"name": "녹음 1", "rate": 48000, "pcm": A.b64(A.to_int16(A.fit(rec, 48000)))}
    c, r = s.call("POST", "/api/predict", {"clips": [clip, dict(clip, name="녹음 0")]})
    assert c == 200, r
    assert [x["name"] for x in r["rows"]] == ["녹음 1", "녹음 0"] and not r["has_label"]
    assert len(A.from_b64(s.call("POST", "/api/audio", {"key": "new/1"})[1]["pcm"])) == 8000
    c, r = s.call("POST", "/api/predict", {"clips": [{"name": "x", "rate": 5, "pcm": ""}]})
    assert c == 400

    root = tmp_path / "new"
    for w in ("yes", "left"):
        (root / w).mkdir(parents=True)
        (root / w / "a.wav").write_bytes(A.write_wav(0.2 * np.sin(np.arange(9000) * 0.1), 16000))
    c, r = s.call("POST", "/api/predict", {"audio_folder": str(root)})
    assert c == 200 and r["summary"]["n"] == 2 and r["has_label"]           # 하위 폴더 이름 = 클래스 이름이면 정답

    path = tmp_path / "p.blocklearning"                                      # 프로젝트: 다시 열어도 들을 수 있음 (출처에서 다시 만듦)
    assert s.call("POST", "/api/project/save", {"path": str(path)})[0] == 200
    s2 = Studio()
    c, r = s2.call("POST", "/api/project/open", {"path": str(path)})
    assert c == 200 and r["summary"]["audio"]["seconds"] == 1.0 and r["trained"]
    assert s2.call("POST", "/api/audio", {"key": "test/0"})[1]["pcm"]


def test_exported_code_runs_on_wav(trained, tmp_path):
    s, g = trained
    c, r = s.call("POST", "/api/code/save", {"graph": g, "framework": "pytorch", "path": str(tmp_path / "model.py")})
    assert c == 200 and len(r["files"]) == 2, r
    code = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert "def wav_features" in code and "def read_wav" in code
    wavs = []
    for k, sr in enumerate((16000, 44100)):
        f = tmp_path / f"w{k}.wav"
        f.write_bytes(A.write_wav(0.3 * np.sin(np.arange(sr) * 0.05), sr))
        wavs.append(str(f))
    p = subprocess.run([sys.executable, "model.py"] + wavs, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert p.returncode == 0, p.stderr[-2000:]
    got = eval(p.stdout.strip().splitlines()[-1])
    want = s.call("POST", "/api/predict", {"audio_folder": str(_one_class(tmp_path / "pf", wavs))})[1]["rows"]
    assert got == [x["pred"] for x in want]                                  # 내보낸 코드 = BlockLearning 추론

    c, r = s.call("POST", "/api/code", {"graph": g, "framework": "pytorch"})   # 학습 전 코드: 소리 폴더로 학습
    ns = {"__name__": "studio_code"}
    exec(compile(r["code"], "<audio>", "exec"), ns)
    X, y, classes = ns["load_wav_folder"](str(_wav_folder(tmp_path / "fold", 4, extras=False)))
    assert X.shape == (8, 32, 32) and classes == ["high", "low"]
    assert np.array_equal(X[0], A.log_mel(*A.read_wav(Path(tmp_path / "fold" / "high" / "high_0.wav")), 1.0))
    ns["train"](ns["StudioModel"](), (X - X.mean(0)) / (X.std(0) + 1e-6), y, epochs=1)


def _one_class(root: Path, wavs: list) -> Path:
    (root / "x").mkdir(parents=True)
    for w in wavs:
        shutil.copy(w, root / "x" / Path(w).name)
    return root


def test_torch_export_info(trained, tmp_path):
    import torch
    s, g = trained
    c, r = s.call("POST", "/api/project/export", {"path": str(tmp_path / "m.pt")})
    assert c == 200, r
    assert r["info"]["audio"]["n_mels"] == 32 and "로그 멜" in r["info"]["input"]
    m = torch.jit.load(str(tmp_path / "m.pt"))
    d = s.data
    out = m(torch.as_tensor(d.raw(d.X_test[:3]), dtype=torch.float32))
    assert out.shape == (3, 4)


def test_web_payload_and_sample(trained):
    from blocklearning import web
    s, g = trained
    w = web.WebStudio()
    assert w.call("POST", "/api/data/load", {"example": "speech_words"})[0] == 200
    meta = json.loads(web.data_payload(w)["meta"])
    assert meta["audio"] is True and meta["channels"] == 32
    w.model_graph = g
    r = json.loads(web.sample(w, 1))["body"]
    assert r["audio"]["key"] == "test/1" and len(r["audio"]["env"]) == A.ENV_POINTS
