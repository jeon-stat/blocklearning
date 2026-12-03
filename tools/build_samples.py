"""'바로 써 보기' 학습된 모델 만들기: 예시 데이터를 제품의 Python 코드(core.Studio, torch)로 학습해 프로젝트 파일로 저장.

    python tools/build_samples.py [이름 …]          (이름을 안 주면 모두)

나오는 것 (src/blocklearning/samples/):
    <이름>.blocklearning   프로젝트 파일 (그래프·데이터 출처(예시)·학습 설정·결과·학습 기록·가중치). 홈의 카드를 누르면 웹·설치형이 그대로 엶
    index.json             카드 목록 (차례 = 홈에 보이는 차례): 이름 · 과제 · 입력 방법 · 시험 성적 · 파일 이름 · 크기
데이터는 넣지 않는다 (예시 데이터라 여는 쪽이 data/의 npz를 씀). 학습 기록은 마지막 하나만 둬 파일을 작게.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "src" / "blocklearning" / "samples"

# 홈 '바로 써 보기' 카드 (이 차례로 보임). 첫 카드는 환영 창의 [바로 써 보기]가 여는 모델.
# input: 카드의 입력 방법 이름표 (그리기 · 마이크 · 카메라 · 예시) — ⑤에서 바로 쓸 수 있는 방법
# selection: ① 과제 (큰 틀, 세부 과제, 템플릿) · blocks: ③ 블록 (None이면 템플릿 그대로) · settings: ④ 학습 설정
# 블록·설정은 모델연구 결과 (2026-12-03): 낙서 95.9% · 숫자 98.8~99.0% · 말소리 평균 90.4% (시험 86개라 seed마다 87~93%) · 심전도 98.0%
# ⑤ 그림판의 전처리 상수(선 굵기·여백)는 static/draw.js의 PRESET
SMALL_CNN = [{"type": "conv2d", "channels": 16, "kernel": 3, "stride": 1}, {"type": "act", "kind": "relu"}, {"type": "pool2d", "size": 2},
             {"type": "conv2d", "channels": 32, "kernel": 3, "stride": 1}, {"type": "act", "kind": "relu"}, {"type": "pool2d", "size": 2},
             {"type": "conv2d", "channels": 64, "kernel": 3, "stride": 1}, {"type": "act", "kind": "relu"}, {"type": "pool2d", "size": 2},
             {"type": "flatten"}, {"type": "dropout", "rate": 0.3}, {"type": "dense", "units": 64}, {"type": "act", "kind": "relu"},
             {"type": "output"}]
SAMPLES = [
    {"id": "doodles", "name": "낙서 맞히기", "input": "그리기", "example": "doodles",
     "selection": ("classification", "cls_img", "cnn2d"), "blocks": SMALL_CNN,
     "settings": {"epochs": 15, "lr": 0.003, "batch_size": 128, "seed": 0}},
    {"id": "digits", "name": "손글씨 숫자", "input": "그리기", "example": "digits",
     "selection": ("classification", "cls_img", "cnn2d"), "blocks": SMALL_CNN,
     "settings": {"epochs": 30, "lr": 0.003, "batch_size": 128, "seed": 0}},
    {"id": "speech_words", "name": "말소리 4단어", "input": "마이크", "example": "speech_words",
     "selection": ("classification", "cls_audio", "resnet1d"), "blocks": None,
     "settings": {"epochs": 50, "lr": 0.001, "batch_size": 32, "keep_best": True, "seed": 0}},
    {"id": "ecg", "name": "심전도 정상·이상", "input": "예시", "example": "ecg",
     "selection": ("classification", "cls_ts", "transformer"), "blocks": None,
     "settings": {"epochs": 20, "lr": 0.001, "batch_size": 32, "seed": 0}},
]
DATA = {"normalize": True, "test_ratio": 0.2, "seed": 0}


def build(spec: dict) -> dict:
    from blocklearning import tasks
    from blocklearning.core import Studio
    from blocklearning.graph import from_blocks
    from blocklearning.project import save_project

    s = Studio()
    load = dict(DATA, example=spec["example"])
    if spec["example"] in ("speech_words",):
        load["audio_seconds"] = 1.0
    s.api_data_load(load)
    fam, sub, tpl = spec["selection"]
    s.api_task_select({"family": fam, "subtask": sub, "template": tpl})
    graph = from_blocks(spec["blocks"] or tasks.find(fam, sub, tpl)[2]["blocks"])
    c = s.api_model_check({"graph": graph})
    assert c["ok"], c["issues"]
    t0 = time.time()
    job = s.api_train({"graph": graph, "settings": dict(spec["settings"], device="cpu")})["id"]
    while (st := s.jobs.get(job))["state"] == "running":
        time.sleep(0.2)
    assert st["state"] == "done", st.get("error")
    r = s.results
    name = spec["name"]
    path = OUT / f"{spec['id']}.blocklearning"
    run = s.runs[-1]                                       # 학습 기록은 이번 한 번만 (같은 가중치를 두 번 넣지 않게 model.npz와 겹치는 기록 하나)
    save_project(path, s.model_graph, s.data.source, s.train_settings, s.strip_frozen(s.model_graph, s.model.state_dict()),
                 s.results, s.selection, name=name, runs=[run], run_weights={run["n"]: s.run_weights[run["n"]]},
                 current_run=run["n"])
    sub_name = tasks.find(fam, sub, tpl)[1]["name"]
    print(f"{spec['id']}: {r['metric_name']} {r['test_metric']:.4f} · {path.stat().st_size / 1e6:.2f} MB · {time.time() - t0:.0f}초")
    return {"id": spec["id"], "name": name, "task": sub_name, "input": spec["input"], "metric": r["metric_name"],
            "score": round(float(r["test_metric"]), 4), "file": path.name, "bytes": path.stat().st_size}


def main(names: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / "index.json"
    old = {x["id"]: x for x in json.loads(idx_path.read_text(encoding="utf-8"))["samples"]} if idx_path.is_file() else {}
    items = []
    for spec in SAMPLES:
        if not names or spec["id"] in names:
            items.append(build(spec))
        elif spec["id"] in old:
            items.append(old[spec["id"]])
    idx_path.write_text(json.dumps({"samples": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
