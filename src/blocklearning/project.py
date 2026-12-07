"""프로젝트 파일(.blocklearning, zip): 모델 그래프, 데이터 출처·설정, 학습 설정, 결과 요약, 학습된 가중치.
내보내기: torch만으로 읽는 모델 파일(TorchScript .pt)."""
from __future__ import annotations

import io
import json
import warnings
import zipfile
from pathlib import Path
from typing import Optional

FORMAT, VERSION = "dlstudio", 1


def save_project(path, graph: dict, data_source: dict, train_settings: dict, model, results: dict,
                 selection: dict = None, extra_files: Optional[dict] = None, name: str = "",
                 runs: Optional[list] = None, run_weights: Optional[dict] = None, current_run=None,
                 draft: Optional[dict] = None) -> None:
    """path: 파일 경로 또는 쓸 수 있는 파일(BytesIO). model: torch 모델, 또는 가중치 dict(이름 → 배열, 웹 버전).
    extra_files: zip에 함께 넣을 {이름: 바이트} (웹 버전의 데이터 사본 data/...). name: 프로젝트 이름.
    runs: 학습 기록 목록, run_weights: 기록 번호 → 가중치 dict (runs/<번호>.npz).
    draft: 학습한 뒤 ③에서 고친 그래프 (graph = 가중치와 맞는 학습한 그래프와 다를 때만)."""
    if isinstance(path, (str, Path)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "version": VERSION, "name": name, "graph": graph, "data_source": data_source,
            "train_settings": train_settings, "results": results, "selection": selection,
            "runs": runs or [], "current_run": current_run}
    if draft and draft != graph:
        meta["draft"] = draft
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(meta, ensure_ascii=False, indent=1))
        for arc, raw in (extra_files or {}).items():
            z.writestr(arc, raw)
        if model is not None:                        # 가중치: PyTorch state_dict 이름 그대로 .npz (torch 없이도 읽음)
            from blocklearning.codegen import save_npz
            buf = io.BytesIO()
            save_npz(model if isinstance(model, dict) else model.state_dict(), buf)
            z.writestr("model.npz", buf.getvalue())
        from blocklearning.codegen import save_npz
        for n, w in (run_weights or {}).items():
            if any(r.get("n") == n for r in runs or []):
                buf = io.BytesIO()
                save_npz(w, buf)
                z.writestr(f"runs/{int(n)}.npz", buf.getvalue())


def open_project(path: str) -> dict:
    try:
        with zipfile.ZipFile(Path(path)) as z:
            names = set(z.namelist())
            meta = json.loads(z.read("project.json")) if "project.json" in names else {}
            if meta.get("format") != FORMAT or meta.get("version") != VERSION:
                raise ValueError("BlockLearning 프로젝트 파일이 아님")
            state: Optional[dict] = None
            if "model.npz" in names:
                import numpy as np
                with np.load(io.BytesIO(z.read("model.npz"))) as npz:
                    state = {k: npz[k] for k in npz.files}
            run_weights = {}
            for nm in names:
                if nm.startswith("runs/") and nm.endswith(".npz") and nm[5:-4].isdigit():
                    import numpy as np
                    with np.load(io.BytesIO(z.read(nm))) as npz:
                        run_weights[int(nm[5:-4])] = {k: npz[k] for k in npz.files}
    except zipfile.BadZipFile:
        raise ValueError("BlockLearning 프로젝트 파일이 아님 (zip이 아님)") from None
    return {"graph": meta["graph"], "data_source": meta["data_source"], "train_settings": meta["train_settings"],
            "name": meta.get("name", ""),
            "results": meta.get("results", {}), "selection": meta.get("selection"), "state_dict": state,
            "runs": meta.get("runs") or [], "run_weights": run_weights, "current_run": meta.get("current_run"),
            "draft": meta.get("draft") if state is not None else None}


def _export_module(model, data):
    """원래 값 한 행(CSV 그대로) → 정규화 → 모델 입력 모양 → 모델. studio 없이 torch만으로 돌아가게 TorchScript로 굳힐 모듈."""
    import numpy as np
    import torch
    from torch import nn

    class StudioExport(nn.Module):
        def __init__(self, net, mean, std, kind: str, image, channels: int = 1):
            super().__init__()
            self.channels = int(channels)
            self.net = net
            self.register_buffer("mean", torch.as_tensor(np.asarray(mean), dtype=torch.float32))
            self.register_buffer("std", torch.as_tensor(np.asarray(std), dtype=torch.float32))
            self.kind, self.image = kind, image

        def forward(self, x):                                  # x: (샘플 수, 특징 수) 원래 값
            z = (x - self.mean) / self.std
            if self.kind == "image":
                return self.net(z.reshape(-1, self.channels, self.image[0], self.image[1]))
            if self.channels > 1:                              # 여러 채널 시계열·소리: 채널이 먼저 이어 붙은 값 → (샘플 수, 채널, 길이)
                z = z.reshape(z.shape[0], self.channels, -1)
                return self.net(z if self.kind == "cnn" else z.transpose(1, 2))
            return self.net(z.unsqueeze(1) if self.kind == "cnn" else z.unsqueeze(2))

    return StudioExport(model, data.mean, data.std, model.kind, data.image, getattr(data.length, "channels", 1)).eval()


def export_torch(model, data, path: str) -> dict:
    """학습된 모델 → 평문 모델 파일(TorchScript .pt). 받는 쪽은 BlockLearning 없이 torch.jit.load로 읽어
    원래 값 행(샘플 수, 특징 수)을 넣으면 (샘플 수, 클래스 수) 점수 또는 (샘플 수, 1) 예측값이 나온다.
    과제·클래스 이름·입력 설명은 파일 안의 studio.json (torch.jit.load(..., _extra_files={"studio.json": ""}))."""
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    m = _export_module(model.eval(), data)
    example = torch.as_tensor(data.raw(data.X_train[:2]), dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(m, example, check_trace=False)
    cls, det = data.task == "classification", data.task == "detection"
    info = {"format": "dlstudio-model", "task": data.task, "classes": [str(c) for c in data.classes] if cls or det else [],
            "n_features": int(data.X_train.shape[1]), "features": list(data.features or []),
            "image": list(data.image) if data.image else None,
            "input": ("행 하나 = 그림 하나를 흑백 0–1 값으로 펼친 픽셀 (높이×너비)" if data.image
                      else "행 하나 = 샘플 하나. 학습 CSV와 같은 열 순서의 원래 값 (정답 열 빼고)"),
            "output": "클래스마다 점수 (가장 큰 것이 예측, 순서는 classes)" if cls else
            (f"격자 {data.n_out.grid}×{data.n_out.grid} 칸마다 값 {data.n_out.per_cell}개 (있음·가운데 x·y·너비·높이의 제곱근·클래스 점수)를 "
             "(값, 세로, 가로) 순서로 펼친 것 — BlockLearning의 blocklearning.detect.decode로 상자를 풂") if det else "예측값 (원래 단위)"}
    if det:
        info["grid"], info["per_cell"] = data.n_out.grid, data.n_out.per_cell
    inputs = (data.source or {}).get("inputs") or []
    if any(c.get("kind") == "cat" for c in inputs):        # 글자 열: 값마다 0/1 칸 (features의 '열=값'), 빈 숫자 칸은 fill
        info["inputs"] = inputs
        info["input"] = "행 하나 = 샘플 하나. 학습 CSV의 입력 열을 숫자로 바꾼 값: 숫자 열은 원래 값(빈 칸은 inputs의 fill), 글자 열은 inputs의 cats마다 0/1 칸"
    if data.audio:                                          # 소리: 입력은 로그 멜 (wav → 같은 전처리는 blocklearning.audio.log_mel)
        au = {k: v for k, v in data.audio.items() if k not in ("train", "test", "skipped_names", "non_wav_exts")}
        info["audio"] = au
        info["input"] = (f"행 하나 = 소리 한 토막의 로그 멜 스펙트로그램 (멜 {au['n_mels']}칸 × 시간 {au['frames']}칸, 멜 칸이 먼저 펼친 dB 값). "
                         f"wav → {au['rate']} Hz 모노 → 길이 {au['seconds']:g}초로 맞춤 → 로그 멜: "
                         "BlockLearning의 blocklearning.audio.log_mel(파형, 표본화율, 초) 또는 [코드로 보기]의 wav_features()")
    if data.task == "multi":
        info["heads"] = data.n_out.heads
        info["output"] = "정답마다 머리를 이어 붙인 한 줄 (heads의 start·size): 분류 머리는 클래스 점수, 값 머리는 예측값 (원래 단위)"
    with warnings.catch_warnings():                          # 새 torch는 TorchScript를 낡았다고 알리지만 가장 널리 읽힘
        warnings.simplefilter("ignore")
        torch.jit.save(traced, str(path), _extra_files={"studio.json": json.dumps(info, ensure_ascii=False)})
    return info
