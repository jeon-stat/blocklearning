"""데이터: CSV(한 행 = 샘플 하나, 열 = 시점·특징, 정답 열 하나) 또는 합성 예시 데이터 → Dataset.

오류는 DataError(issues)로 모아서 알린다. 각 Issue는 파일 기준 행·열(1부터)과 쉬운 말 설명·고칠 방법을 가진다.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

MAX_CLASSES = 20          # 정답이 정수이고 종류가 이 이하면 분류로 봄
MIN_SAMPLES = 10
MAX_ISSUES = 20           # 오류는 이만큼만 보여 줌
IMAGE_SIZES = (8, 16, 28, 32, 48, 64, 96, 128, 160, 224)   # 폴더 이미지를 맞출 크기 (정사각형)
MAX_IMAGE_BYTES = 6 * 1024 ** 3   # 그림 폴더를 메모리에 올릴 때 한도 (그림 수 × 채널 × 크기² × 4바이트)
BIG_FLOAT32 = 512 * 1024 ** 2    # 데이터가 이보다 크면 실수 32비트로 보관 (메모리 절반)
MAX_IMAGES = 20000        # 폴더 이미지 한도 (메모리에 한 번에 올림)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp")   # gif는 첫 장면
XLSX_EXTS = (".xlsx", ".xlsm")                 # 엑셀 (첫 시트를 CSV처럼 읽음)
SERIES_EXTS = (".csv",) + XLSX_EXTS     # 시계열 폴더: 샘플마다 CSV 또는 엑셀 하나
SERIES_MAX_FILES = 20000  # 시계열 폴더: 파일(샘플) 한도
SERIES_MAX_ROWS = 200000  # 시계열 폴더: 한 파일 행 한도
SERIES_MAX_LEN = 65536    # 맞출 길이 한도 (채널 하나 한도와 같음)


@dataclass
class Issue:
    row: Optional[int]
    col: Optional[int]
    message: str
    hint: str

    def to_dict(self) -> dict:
        return {"row": self.row, "col": self.col, "message": self.message, "hint": self.hint}


class DataError(Exception):
    def __init__(self, issues: list):
        self.issues = issues
        super().__init__("; ".join(i.message for i in issues[:3]))


class SeqLength(int):
    """여러 채널 시계열의 길이 L (int처럼 쓰임)에 채널 수 C를 함께 지님 → 모델 입력 모양 (C, L).
    X는 (샘플, C·L)로 채널이 먼저 (채널 1의 L개, 채널 2의 L개, …)."""

    def __new__(cls, length: int, channels: int):
        o = super().__new__(cls, int(length))
        o.channels = int(channels)
        return o

    def __getnewargs__(self):
        return (int(self), self.channels)

    def __reduce__(self):
        return (SeqLength, (int(self), self.channels))


def channels_of(length) -> int:
    return getattr(length, "channels", 1)


def seq_length(length: int, channels: int = 1):
    """채널이 하나면 그냥 int (지금까지와 똑같음)."""
    return SeqLength(length, channels) if channels > 1 else int(length)


@dataclass
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    task: str
    classes: list
    length: int
    mean: np.ndarray
    std: np.ndarray
    source: dict = field(default_factory=dict)
    features: list = field(default_factory=list)      # 열 이름 (머리글이 없으면 빈 목록)
    image: Optional[tuple] = None                      # 이미지면 (H, W): X는 H·W로 펼친 픽셀
    det: Optional[dict] = None                         # 탐지면 {"grid": 격자, "train"·"test": 그림마다 [[클래스 번호, x, y, w, h], …]}
    extra: Optional[dict] = None                       # 예측: {"horizon", "stride", "column", …} · 이상 탐지: {"normal", "others", …}

    @property
    def n_out(self) -> int:
        """모델 출력 크기: 분류면 클래스 수, 회귀면 1, 탐지면 격자² × (5 + 클래스 수) (DetOut: 격자를 함께 지님),
        예측이면 다음 H개, 이상 탐지면 입력 값 수 (입력을 되살림)."""
        if self.task == "detection":
            from blocklearning.detect import DetOut
            return DetOut(self.det["grid"], len(self.classes))
        if self.task == "forecast":
            return int(self.y_train.shape[1])
        if self.task in ("anomaly", "generation"):
            return int(self.X_train.shape[1])
        if self.task == "segmentation":
            from blocklearning.segment import SegOut
            return SegOut(len(self.classes), self.length)
        if self.task == "multi":
            from blocklearning.multi import MultiOut
            return MultiOut(self.extra["targets"])
        return len(self.classes) if self.task == "classification" else 1

    @property
    def target_train(self) -> np.ndarray:
        """학습의 맞힐 값: 이상 탐지는 입력 그대로 (정규화한 값), 나머지는 정답."""
        return self.X_train if self.task in ("anomaly", "generation") else self.y_train

    def label_text(self, part: str, i: int):
        """샘플 i의 정답 (화면용): 분류·이상 탐지는 클래스 이름, 회귀는 값, 탐지는 상자 수, 예측은 다음 값들."""
        if self.task == "detection":
            return f"상자 {len(self.det[part][i])}개"
        y = self.y_train if part == "train" else self.y_test
        if self.task == "forecast":
            return f"다음 {y.shape[1]}개 (첫 값 {float(y[i][0]):.4g})"
        if self.task == "anomaly":
            return self.classes[int(y[i])]
        if self.task == "generation":
            return "-"
        if self.task == "segmentation":
            from blocklearning.segment import states_text
            return states_text(y[i], self.classes)
        if self.task == "multi":
            from blocklearning.multi import label_text
            return label_text(y[i], self.n_out.heads)
        return self.classes[int(y[i])] if self.task == "classification" else float(y[i])

    @property
    def audio(self) -> Optional[dict]:
        """소리 데이터면 {rate, seconds, n_mels, frames, …, train·test: 듣기용 PCM int16} (audio.py), 아니면 None."""
        return self.extra.get("audio") if isinstance(self.extra, dict) else None

    def audio_picks(self) -> list:
        """소리 미리보기: 클래스마다 첫 학습 샘플 하나 (최대 12개). summary.preview[i].key = 'preview/i'."""
        out = []
        for k in range(len(self.classes)):
            idx = np.flatnonzero(self.y_train == k)
            if len(idx):
                out.append(int(idx[0]))
        return out[:12]

    def raw(self, X: np.ndarray) -> np.ndarray:
        """정규화를 되돌린 값 (그림용)."""
        return X * self.std + self.mean

    def _predict_kinds(self) -> list:
        from blocklearning.predict import new_data_kinds
        return new_data_kinds(self)

    def _losses(self) -> dict:
        from blocklearning import losses
        heads = self.n_out.heads if self.task == "multi" else None
        r = {"allowed": losses.allowed(self.task), "names": losses.NAMES, "default": losses.default(self.task, heads),
             "options": {k: {o: list(v) for o, v in opts.items()} for k, opts in losses.OPTIONS.items()}}
        if heads:                                           # 정답마다 칩 줄 (그 정답 종류의 항만)
            r["heads"] = [{"name": h["name"], "kind": h["kind"], "allowed": losses.TERMS[h["kind"]]} for h in heads]
        return r

    def summary(self) -> dict:
        s = self._summary()
        s.setdefault("losses", self._losses())
        src = self.source or {}
        if src.get("columns") and not self.image:              # CSV: 열마다 역할 (② 역할 표)
            tg, sk, gr = set(src.get("targets") or [src.get("label_col")]), set(src.get("skip") or []), src.get("group")
            s["columns"] = [{"name": n, "role": "group" if j == gr else "target" if j in tg else "skip" if j in sk else "input"}
                            for j, n in enumerate(src["columns"])]
            s["csv_channels"] = int(src.get("channels") or 1)
        if src.get("dropped_rows"):
            s["dropped_rows"] = int(src["dropped_rows"])
        if src.get("filled_cells"):
            s["filled_cells"] = int(src["filled_cells"])
            if src.get("inputs") and not self.image:          # 미리보기 행마다 채운 칸 (원래 열 번호): 화면이 그 칸을 따로 칠함
                for p in s.get("preview") or []:
                    f = filled_cols(p.get("values") or [], src["inputs"])
                    if f:
                        p["filled"] = f
        if has_text(src.get("inputs")) and not self.image:     # 글자 열이 있으면: 원래 열마다 (화면이 0/1 칸을 다시 묶어 보이고, ⑤ 직접 넣기는 고르기 칸)
            s["input_columns"] = [{"name": c["name"], "kind": c["kind"], **({"cats": c["cats"], "mode": c.get("mode", c["cats"][0])} if c["kind"] == "cat" else {"mean": c["fill"]})}
                                  for c in src["inputs"]]
        return s

    def _summary(self) -> dict:
        if self.task == "detection":
            return self._det_summary()
        if self.task == "forecast":
            return self._fc_summary()
        if self.task == "segmentation":
            return self._seg_summary()
        if self.task == "multi":
            return self._multi_summary()
        y_all = np.concatenate([self.y_train, self.y_test])
        if self.task in ("classification", "anomaly"):
            counts = {name: int((y_all == k).sum()) for k, name in enumerate(self.classes)}
            order, seen = [], set()
            for k in range(len(self.classes)):                 # 클래스마다 돌아가며 최대 6개
                idx = np.flatnonzero(self.y_train == k)[:3]
                order.append(list(idx))
            picks = [i for grp in zip(*[g + [None] * (3 - len(g)) for g in order]) for i in grp if i is not None]
            picks = [i for i in picks if not (i in seen or seen.add(i))][:6]
            label = lambda i: self.classes[int(self.y_train[i])]
            if self.audio:
                return self._audio_summary(counts)
            if self.task == "anomaly":                          # 학습에는 정상만: 미리보기는 시험의 이상도 함께
                return self._ae_summary(counts)
        elif self.task == "generation" and (self.extra or {}).get("labels"):   # 생성 (클래스 있음): 클래스 조건 블록이 씀
            names = self.extra["labels"]
            counts = {name: int((y_all == k).sum()) for k, name in enumerate(names)}
            picks = list(range(min(6, len(self.y_train))))
            label = lambda i: names[int(self.y_train[i])]
        else:
            counts = {}
            picks = list(range(min(6, len(self.y_train))))
            label = (lambda i: "") if self.task == "generation" else (lambda i: f"{float(self.y_train[i]):.4g}")
        raw = self.raw(self.X_train)
        y_range = None if self.task in ("classification", "generation") else [float(np.min(y_all)), float(np.max(y_all))]
        return {**self._channel_info(), "n_train": int(len(self.y_train)), "n_test": int(len(self.y_test)), "length": int(self.length),
                "task": self.task, "classes": list(self.classes), "class_counts": counts, "target_range": y_range,
                "features": [] if self.image else (list(self.features) or [f"열 {i}" for i in range(1, self.length + 1)]),
                "image": list(self.image) if self.image else None,
                "example": (self.source or {}).get("example"),            # 예시 데이터면 그 이름 (화면에서 ✓ 표시)
                "predict_kinds": self._predict_kinds(),
                "feature_means": None if self.image or self.length > 40 else
                [round(float(v), 4) for v in self.raw(self.X_train).mean(0)],    # ⑤ 직접 넣기 칸의 처음 값
                "preview": [{"label": label(i), "values": [round(float(v), 5) for v in raw[i]]} for i in picks],
                **({"gen_labels": list((self.extra or {}).get("labels") or [])} if self.task == "generation" else {})}

    def _audio_summary(self, counts: dict) -> dict:
        """소리: 스펙트로그램 미리보기 (클래스마다 하나, 듣기 키 preview/i) + summary.audio."""
        picks = self.audio_picks()
        raw = self.raw(self.X_train[picks]) if picks else np.zeros((0, self.X_train.shape[1]))
        a = {k: v for k, v in self.audio.items() if k not in ("train", "test")}
        return dict(self._base_summary(), class_counts=counts, target_range=None, features=[], feature_means=None, audio=a,
                    preview=[{"label": self.classes[int(self.y_train[i])], "key": f"preview/{j}",
                              "values": np.round(raw[j], 2).tolist()} for j, i in enumerate(picks)])

    def _channel_info(self) -> dict:
        C = channels_of(self.length)
        return {"channels": C, "channel_names": list((self.source or {}).get("channel_names") or [])[:C]} if C > 1 else {}

    def _base_summary(self) -> dict:
        return {**self._channel_info(), "n_train": int(len(self.X_train)), "n_test": int(len(self.X_test)), "length": int(self.length), "losses": self._losses(),
                "task": self.task, "classes": list(self.classes), "image": list(self.image) if self.image else None,
                "features": [] if self.image else (list(self.features) or [f"열 {i}" for i in range(1, self.length + 1)]),
                "example": (self.source or {}).get("example"), "predict_kinds": self._predict_kinds()}

    def _fc_summary(self) -> dict:
        e, y = self.extra, np.concatenate([self.y_train, self.y_test])
        from blocklearning.forecast import history
        raw = history(self, self.X_train)
        picks = sorted({int(round(i)) for i in np.linspace(0, len(raw) - 1, 6)})
        return dict(self._base_summary(), class_counts={}, feature_means=None, features=[],
                    target_range=[float(y.min()), float(y.max())],
                    forecast={**{k: e[k] for k in ("horizon", "stride", "column", "columns", "n_points")},
                              "has_times": bool(e.get("has_times")), "calendar": list(e.get("calendar") or []),
                              "time_column": e.get("time_column")},
                    preview=[{"label": f"→ 다음 {e['horizon']}개", "values": [round(float(v), 5) for v in raw[i]],
                              "future": [round(float(v), 5) for v in self.y_train[i]]} for i in picks])

    def _seg_summary(self) -> dict:
        """구간 분할: 상태마다 시점 수, 미리보기는 상태가 많이 바뀌는 학습 창 (신호 + 시점마다 상태)."""
        from blocklearning.segment import runs, states_text
        y = np.concatenate([self.y_train, self.y_test])
        counts = {name: int((y == k).sum()) for k, name in enumerate(self.classes)}
        picks = np.argsort([-len(runs(r)) for r in self.y_train[:400]], kind="stable")[:6]
        raw = self.raw(self.X_train)
        return dict(self._base_summary(), class_counts=counts, target_range=None, feature_means=None, features=[],
                    segment={"n_classes": len(self.classes), "length": int(self.length)},
                    preview=[{"label": states_text(self.y_train[i], self.classes), "values": [round(float(v), 5) for v in raw[i]],
                              "states": [int(v) for v in self.y_train[i]]} for i in picks])

    def _multi_summary(self) -> dict:
        """정답 여러 개: 정답마다 클래스 수·값 범위, 미리보기 이름은 정답들을 이어 쓴 것."""
        from blocklearning.multi import label_text
        heads = self.n_out.heads
        Y = np.concatenate([self.y_train, self.y_test])
        tg = []
        for j, h in enumerate(heads):
            if h["kind"] == "class":
                tg.append({"name": h["name"], "kind": "class", "classes": h["classes"],
                           "counts": {c: int((Y[:, j] == k).sum()) for k, c in enumerate(h["classes"])}})
            else:
                tg.append({"name": h["name"], "kind": "value", "range": [float(Y[:, j].min()), float(Y[:, j].max())]})
        raw = self.raw(self.X_train)
        return dict(self._base_summary(), class_counts={}, target_range=None, targets=tg,
                    feature_means=None if self.length > 40 else [round(float(v), 4) for v in raw.mean(0)],
                    preview=[{"label": label_text(self.y_train[i], heads), "values": [round(float(v), 5) for v in raw[i]]}
                             for i in range(min(6, len(raw)))])

    def _ae_summary(self, counts: dict) -> dict:
        raw_tr, raw_te = self.raw(self.X_train), self.raw(self.X_test)
        ab = [int(i) for i in np.flatnonzero(self.y_test == 1)[:3]]
        items = [(raw_tr[i], self.classes[0]) for i in range(min(6 - len(ab), len(raw_tr)))] + [(raw_te[i], "이상") for i in ab]
        e = self.extra
        return dict(self._base_summary(), class_counts=counts, target_range=None,
                    feature_means=None if self.image or self.length > 40 else [round(float(v), 4) for v in raw_tr.mean(0)],
                    anomaly={"normal": e["normal"], "others": e["others"], "n_anomaly": e["n_anomaly"],
                             "train_normal": int(len(self.X_train))},
                    preview=[{"label": lab, "values": [round(float(v), 5) for v in x]} for x, lab in items])

    def _det_summary(self) -> dict:
        boxes = self.det["train"] + self.det["test"]
        counts = {name: sum(1 for bs in boxes for b in bs if b[0] == k) for k, name in enumerate(self.classes)}
        raw = self.raw(self.X_train[:6])
        return {"n_train": int(len(self.X_train)), "n_test": int(len(self.X_test)), "length": int(self.length),
                "task": "detection", "classes": list(self.classes), "class_counts": counts, "target_range": None,
                "features": [], "image": list(self.image), "example": (self.source or {}).get("example"),
                "predict_kinds": self._predict_kinds(), "feature_means": None,
                "detection": {"grid": int(self.det["grid"]), "n_boxes": sum(len(b) for b in boxes),
                              "no_box": sum(1 for b in boxes if not b)},
                "preview": [{"label": self.label_text("train", i), "values": [round(float(v), 5) for v in raw[i]],
                             "boxes": self.det["train"][i]} for i in range(len(raw))]}


def _num(s: str) -> Optional[float]:
    """숫자 칸: 1234 · 1.5 · -2e3, 천 단위 쉼표 1,234 · 1,234.5 (엑셀에서 흔함)."""
    try:
        v = float(s)
    except ValueError:
        t = str(s).strip()
        if not _THOUSANDS.fullmatch(t):
            return None
        v = float(t.replace(",", ""))
    except TypeError:
        return None
    return v if np.isfinite(v) else None


_THOUSANDS = re.compile(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?")


MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "-", "#n/a"}   # 빈 칸으로 보는 값 (Excel·R·pandas가 흔히 씀)
MAX_CATS = 100            # 글자 열을 입력으로 쓸 때 값 종류의 상한 (넘으면 이름·번호 같은 열이라 안 씀)
GUESS_CATS = 50           # 역할을 짐작할 때 글자 열을 입력으로 두는 값 종류 상한


def _missing(c) -> bool:
    return str(c).strip().lower() in MISSING


def _has_header(numbered: list) -> bool:
    """첫 줄이 머리글인지: 첫 줄은 글자인데 그 아래(앞 50행)는 숫자인 열이 있거나, 첫 줄이 모두 글자이고 그 값이
    아래 같은 열에 한 번도 안 나오거나, pandas 기본 머리글처럼 0, 1, 2, … (또는 1, 2, …)로 이어지는 정수.
    (날짜·등급 같은 글자 열은 아래도 글자라 증거가 아님 — 머리글 없는 파일의 첫 행을 잃지 않게.)"""
    first, rest = numbered[0][1], [r for _, r in numbered[1:51]]
    text = [j for j, c in enumerate(first) if c and not _missing(c) and _num(c) is None]
    if not rest:
        return bool(text)
    for j in text:
        below = [r[j] for r in rest if j < len(r) and not _missing(r[j])]
        if below and sum(_num(c) is not None for c in below) >= 0.9 * len(below):
            return True
    if first and len(text) == len(first) and all(c not in {r[j] for r in rest if j < len(r)} for j, c in enumerate(first)):
        return True
    vals = [_num(c) for c in first]
    if len(vals) >= 3 and all(v is not None and float(v).is_integer() for v in vals):
        ints = [int(v) for v in vals]
        if ints == list(range(ints[0], ints[0] + len(ints))) and ints[0] in (0, 1):
            return True
    return False


def _text_column(cells: list) -> bool:
    """값이 글자인 열 (빈 칸 빼고 90% 넘게 숫자가 아님)."""
    cells = [c for c in cells if not _missing(c)]
    return bool(cells) and sum(_num(c) is not None for c in cells) < 0.9 * len(cells)


def _few_kinds(cells: list, limit: int = GUESS_CATS) -> bool:
    """글자 열을 입력(범주)으로 둘 만한지: 값 종류가 limit 이하이고 행 수의 절반보다 적음 (이름·번호·날짜는 아님)."""
    vals = [c for c in cells if not _missing(c)]
    k = len(set(vals))
    return 0 < k <= limit and k < 0.5 * len(vals)


def input_spec(rows: list, feats: list, names: list, allow_text: bool = True) -> list:
    """입력 열마다 바꾸는 법 [{"col", "name", "kind": "num", "fill": 평균} | {"col", "name", "kind": "cat", "cats": [...]}].
    숫자 열의 빈 칸은 그 열의 평균으로 채우고, 글자 열은 값마다 0/1 칸 하나 (원-핫). 추론할 때도 같은 것을 씀."""
    spec, issues = [], []
    for j in feats:
        cells = [r[j] for r in rows if j < len(r) and not _missing(r[j])]
        if not cells:
            issues.append(Issue(None, j + 1, f"'{names[j]}' 열이 모두 비어 있음", "역할 표에서 이 열을 '안 씀'으로 두세요"))
            continue
        if allow_text and _text_column(cells):
            cats = sorted(set(cells))
            if len(cats) > MAX_CATS:
                issues.append(Issue(None, j + 1, f"'{names[j]}' 열은 글자 값이 {len(cats):,}가지라 입력으로 쓸 수 없음",
                                    f"역할 표에서 이 열을 '안 씀'으로 두세요 (글자 열은 값이 {MAX_CATS}가지 이하일 때 입력으로 씀)"))
                continue
            spec.append({"col": j, "name": names[j], "kind": "cat", "cats": cats, "mode": max(cats, key=cells.count)})
        else:
            v = [x for x in (_num(c) for c in cells) if x is not None]
            spec.append({"col": j, "name": names[j], "kind": "num", "fill": round(float(np.mean(v)), 6) if v else 0.0})
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    return spec


def spec_names(spec: list) -> list:
    """입력 칸 이름 (글자 열은 '열=값'마다 한 칸)."""
    return [n for s in spec for n in ([s["name"]] if s["kind"] == "num" else [f"{s['name']}={c}" for c in s["cats"]])]


def filled_cols(values: list, spec: list) -> list:
    """미리보기 한 행(숫자 칸) → 빈 칸을 채운 원래 열 번호. 숫자 열은 값이 채움값(평균)과 같으면, 글자 열은 0/1 칸이 모두 0이면."""
    out, k = [], 0
    for j, sp in enumerate(spec):
        if sp["kind"] == "num":
            if k < len(values) and abs(float(values[k]) - float(sp["fill"])) <= 2e-5 * max(1.0, abs(float(sp["fill"]))):
                out.append(j)
            k += 1
        else:
            n = len(sp["cats"])
            if k + n <= len(values) and not any(values[k:k + n]):
                out.append(j)
            k += n
    return out


def has_text(spec) -> bool:
    return any(s.get("kind") == "cat" for s in spec or [])


def encode_row(cells: list, spec: list, rn=None) -> tuple:
    """한 행의 원래 칸 → (숫자 값들, 채운 칸 수, 오류 Issue 또는 None). cells[i]는 spec[i]의 열 (이미 골라 둔 칸).
    빈 숫자 칸은 평균, 빈 글자 칸·처음 보는 글자 값은 0/1 칸이 모두 0."""
    vals, filled = [], 0
    for s, c in zip(spec, cells):
        c = "" if c is None else str(c).strip()
        if s["kind"] == "num":
            if _missing(c):
                vals.append(s["fill"])
                filled += 1
                continue
            v = _num(c)
            if v is None:
                where = f"{rn}행 " if rn else ""
                return None, filled, Issue(rn, s["col"] + 1, f"{where}'{s['name']}' 열의 '{c[:20]}'은(는) 숫자가 아님",
                                           "숫자 열에는 숫자만 있어야 합니다 (빈 칸은 평균으로 채움)")
            vals.append(v)
        else:
            one = [0.0] * len(s["cats"])
            if _missing(c):
                filled += 1
            elif c in s["cats"]:
                one[s["cats"].index(c)] = 1.0
            vals.extend(one)
    return vals, filled, None


def _delimiter(first_line: str) -> str:
    for d in (",", ";", "\t"):
        if d in first_line:
            return d
    return ","


_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_XL_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _excel_date(serial: float, with_time: bool) -> str:
    """엑셀 날짜 일련번호 → 'YYYY-MM-DD' (시각 서식이면 'YYYY-MM-DD HH:MM:SS', 한 열 안에서 모양이 같게)."""
    import datetime
    t = datetime.datetime(1899, 12, 30) + datetime.timedelta(seconds=round(serial * 86400))   # 초 단위로 반올림 (01:00이 00:59:59로 되지 않게)
    return t.strftime("%Y-%m-%d %H:%M:%S" if with_time else "%Y-%m-%d")


def _xlsx_sheets(z, names: set) -> list:
    """통합 문서의 시트 → [(이름, 압축 안 XML 경로)] (엑셀에 보이는 순서)."""
    import xml.etree.ElementTree as ET
    if "xl/workbook.xml" not in names:
        return [("Sheet1", "xl/worksheets/sheet1.xml")] if "xl/worksheets/sheet1.xml" in names else []
    rels = {}
    if "xl/_rels/workbook.xml.rels" in names:
        for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")):
            t = r.get("Target", "").lstrip("/")
            rels[r.get("Id")] = t if t.startswith("xl/") else "xl/" + t
    out = []
    for k, sh in enumerate(ET.fromstring(z.read("xl/workbook.xml")).iter(_XL + "sheet")):
        target = rels.get(sh.get(_XL_REL + "id"), f"xl/worksheets/sheet{k + 1}.xml")
        if target in names:
            out.append((sh.get("name") or f"Sheet{k + 1}", target))
    return out


def xlsx_sheet_names(path) -> tuple:
    """엑셀 → (시트 이름들, 저절로 고르는 시트). 시트가 여럿이면 내용이 가장 큰 시트 (앞의 표지·설명 시트를 건너뜀)."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            sheets = _xlsx_sheets(z, names)
            sizes = [z.getinfo(t).file_size for _, t in sheets]
    except (zipfile.BadZipFile, OSError, KeyError):
        return [], None
    if not sheets:
        return [], None
    return [n for n, _ in sheets], sheets[max(range(len(sheets)), key=lambda i: (sizes[i], -i))][0]


def _xlsx_rows(path, sheet: Optional[str] = None) -> list:
    """엑셀(.xlsx) 시트 하나 → [(행 번호, [칸 글자...])]. 추가 패키지 없이 압축 안의 XML을 읽음 (설치형·웹이 같게).
    sheet = 시트 이름 (없거나 그 시트가 없으면 xlsx_sheet_names가 고르는 시트: 내용이 가장 큰 시트).
    날짜 서식 칸은 'YYYY-MM-DD …' 글자로, 수식 칸은 엑셀이 저장해 둔 값으로. 행마다 칸 수는 가장 긴 행에 맞춤."""
    import re
    import zipfile
    import xml.etree.ElementTree as ET
    name = Path(path).name
    bad = lambda why: DataError([Issue(None, None, f"{name}: {why}",
                                       "암호가 걸렸거나 손상된 파일인지 확인하세요. 안 되면 엑셀에서 'CSV UTF-8 (쉼표로 분리)'로 저장해 넣으세요")])
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise bad("엑셀 파일을 열 수 없음") from None
    with z:
        names = set(z.namelist())
        try:
            shared = [("".join(t.text or "" for t in si.iter(_XL + "t")))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_XL + "si")] if "xl/sharedStrings.xml" in names else []
            dates = {}                                          # 날짜 서식을 쓰는 칸 모양 번호 → 시각도 있는지
            if "xl/styles.xml" in names:
                st = ET.fromstring(z.read("xl/styles.xml"))
                custom = {int(n.get("numFmtId", -1)): n.get("formatCode", "") for n in st.iter(_XL + "numFmt")}
                xfs = st.find(_XL + "cellXfs")
                for i, xf in enumerate(list(xfs) if xfs is not None else []):
                    fid = int(xf.get("numFmtId", 0))
                    code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", custom.get(fid, "")).lower()
                    if 14 <= fid <= 22 or 45 <= fid <= 47 or (fid in custom and re.search(r"[dyhs]|m{1,4}(?!\w)", code)):
                        dates[i] = 18 <= fid <= 22 or 45 <= fid <= 47 or bool(re.search(r"[hs]", code))
            sheets = _xlsx_sheets(z, names)
            if not sheets:
                raise bad("시트를 찾을 수 없음")
            pick = dict(sheets).get(sheet) if sheet else None
            if pick is None:                                    # 내용이 가장 큰 시트 (같으면 앞의 것)
                pick = max(sheets, key=lambda t: (z.getinfo(t[1]).file_size, -sheets.index(t)))[1]
            sheet = pick
            out = []
            for k, row in enumerate(ET.fromstring(z.read(sheet)).iter(_XL + "row")):
                cells = {}
                for c in row.iter(_XL + "c"):
                    col = 0
                    for ch in c.get("r", ""):
                        if not ch.isalpha():
                            break
                        col = col * 26 + ord(ch.upper()) - 64
                    col = col - 1 if col else (max(cells) + 1 if cells else 0)
                    t, v = c.get("t"), c.find(_XL + "v")
                    text = v.text if v is not None and v.text is not None else ""
                    if t == "s":
                        val = shared[int(text)] if text else ""
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(_XL + "t"))
                    elif t == "b":
                        val = "TRUE" if text == "1" else "FALSE"
                    elif t == "e":
                        val = ""                                # #N/A 같은 오류 칸은 빈 칸으로
                    else:
                        val = text
                        if val and t != "str" and int(c.get("s", 0)) in dates:
                            try:
                                val = _excel_date(float(val), dates[int(c.get("s", 0))])
                            except (ValueError, OverflowError):
                                pass
                    cells[col] = val.strip()
                if any(cells.values()):
                    out.append((int(row.get("r", k + 1)), [cells.get(j, "") for j in range(max(cells) + 1)]))
        except (KeyError, ValueError, ET.ParseError):
            raise bad("엑셀 파일 안을 읽을 수 없음") from None
    width = max((len(r) for _, r in out), default=0)            # 끝의 빈 칸은 엑셀이 저장하지 않으므로 채움
    while width and all(len(r) < width or not r[width - 1] for _, r in out):   # 모든 행이 빈 맨 끝 열은 뺌 (서식만 남은 열 등)
        width -= 1
    return [(i, (r + [""] * (width - len(r)))[:width]) for i, r in out]


def _read_rows(path, sheet: Optional[str] = None) -> list:
    """CSV·엑셀 → [(행 번호, [칸...])] (빈 줄 제외). CSV 인코딩은 UTF-8 → cp949 순서, 구분자는 첫 줄에서.
    엑셀은 sheet (없으면 내용이 가장 큰 시트)."""
    suffix = Path(path).suffix.lower()
    if suffix in XLSX_EXTS:
        return _xlsx_rows(path, sheet)
    if suffix == ".xls":
        raise DataError([Issue(None, None, f"{Path(path).name}: 예전 엑셀 형식(.xls)은 읽을 수 없음",
                               "엑셀에서 '다른 이름으로 저장' → 'Excel 통합 문서(.xlsx)'나 'CSV UTF-8 (쉼표로 분리)'로 저장해 넣으세요")])
    raw = Path(path).read_bytes()
    text = None
    for enc in ("utf-8-sig", "cp949"):                     # 한국어 Excel의 "CSV (쉼표로 분리)"는 cp949
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DataError([Issue(None, None, f"{Path(path).name}: 파일의 글자 인코딩을 읽을 수 없음",
                               "Excel이면 'CSV UTF-8 (쉼표로 분리)'로 다시 저장하세요")])
    lines = text.splitlines()
    if not lines:
        return []
    rows = csv.reader(lines, delimiter=_delimiter(lines[0]))
    return [(i + 1, [c.strip() for c in r]) for i, r in enumerate(rows) if any(c.strip() for c in r)]


def _read_table(path, sheet: Optional[str] = None) -> tuple:
    """CSV → (열 이름, 값 행). 머리글 판단: 첫 줄은 글자인데 그 아래(앞 20행)는 숫자인 열이 있으면 머리글.
    (시각 같은 글자 열은 아래도 글자라 증거가 아님.) 머리글이 없으면 열 이름은 '열 1, 열 2, …'."""
    rows = _read_rows(path, sheet)
    if not rows:
        return [], []
    first, rest = rows[0][1], [r for _, r in rows[1:21]]
    if rest:
        def numeric_below(j):
            cells = [r[j] for r in rest if j < len(r) and r[j]]
            return bool(cells) and sum(_num(c) is not None for c in cells) >= 0.9 * len(cells)
        header = any(c and _num(c) is None and numeric_below(j) for j, c in enumerate(first))
    else:
        header = any(c and _num(c) is None for c in first)
    if header:
        return [c or f"열 {j + 1}" for j, c in enumerate(first)], rows[1:]
    return [f"열 {j + 1}" for j in range(len(first))], rows


def _is_row_number(cells: list) -> bool:
    """행 번호(ID) 열: 0이나 1부터 정수가 1씩 늘어남 (측정값이 우연히 1씩 느는 것과 가르려고 시작을 봄). 특징이 아니라 빼는 게 맞음."""
    v = [_num(c) for c in cells]
    if len(v) < 3 or any(x is None or not float(x).is_integer() for x in v) or v[0] not in (0, 1):
        return False
    return all(b - a == 1 for a, b in zip(v, v[1:]))


TARGET_NAMES = {"target", "label", "labels", "class", "y", "outcome", "result", "survived", "species", "diagnosis",
                "정답", "라벨", "레이블", "클래스", "결과"}        # 이 이름의 열이 있으면 정답으로 짐작 (없으면 마지막 열)


def csv_columns(path: str, sheet: Optional[str] = None) -> dict:
    """불러오기 전에 CSV의 열마다 이름·종류(숫자·글자)·값 몇 개와 짐작한 역할 (② 열 고르기: 사용자가 확인하고 불러옴).
    짐작: 정답 = 이름이 target·label·class 같은 열 (없으면 마지막 열), 0이나 1부터 1씩 느는 번호 열 = 안 씀,
    글자 열은 값 종류가 적으면(성별·지역 등) 입력, 많으면(이름·날짜·번호) 안 씀, 나머지 = 입력.
    엑셀이면 시트 이름들과 고른 시트도 (sheets, sheet)."""
    numbered = _read_rows(path, sheet)
    if not numbered:
        raise DataError([Issue(None, None, "파일이 비어 있음", "샘플이 한 행에 하나씩 있는 CSV를 고르세요")])
    ncol = len(numbered[0][1])
    if ncol < 2:
        raise DataError([Issue(1, None, "열이 하나뿐임 (값 열과 정답 열이 모두 있어야 함)", "쉼표로 나뉜 CSV인지, 정답 열이 있는지 확인하세요")])
    first = numbered[0][1]
    header = _has_header(numbered)
    names = [(first[j] if j < len(first) else "") or f"열 {j + 1}" for j in range(ncol)] if header else [f"열 {j + 1}" for j in range(ncol)]
    rows = [r for _, r in (numbered[1:] if header else numbered)]
    lc = next((j for j in range(ncol) if header and names[j].strip().lower() in TARGET_NAMES), ncol - 1)
    full = [[r[j] if j < len(r) else "" for r in rows] for j in range(ncol)]
    text = [_text_column(full[j][:200]) for j in range(ncol)]
    n_num = sum(1 for j in range(ncol) if j != lc and not text[j])
    cols = []
    for j in range(ncol):
        cells = [c for c in full[j][:50] if not _missing(c)]
        if j == lc:
            role = "target"
        elif _is_row_number(full[j]):
            role = "skip"
        elif not text[j]:
            role = "input"
        else:                                                     # 글자 열: 종류가 적고 표 데이터(숫자 열이 적음)일 때만 입력
            role = "input" if n_num < 50 and _few_kinds(full[j]) else "skip"
        cols.append({"name": names[j], "kind": "text" if text[j] else "number", "sample": cells[:3], "role": role})
    if not any(c["role"] == "input" for c in cols):             # 모두 안 씀으로 짐작: 짐작을 버리고 나머지를 입력으로 (불러올 때 오류로 알려 줌)
        for c in cols:
            if c["role"] != "target":
                c["role"] = "input"
    g = _guess_group(names, full, lc)
    out = {"columns": cols, "n_rows": len(rows), "header": header, "group": g,
           "group_skip": _step_columns(full, g) if g is not None else []}
    if Path(path).suffix.lower() in XLSX_EXTS:
        sheets, auto = xlsx_sheet_names(path)
        out.update(sheets=sheets, sheet=sheet if sheet in sheets else auto)
    return out


def _step_columns(full: list, g: int) -> list:
    """샘플 번호로 묶을 때 안 쓸 순번 열: 샘플마다 0이나 1부터 1씩 다시 세는 열 (t = 0, 1, 2, …). 행 순서와 같은 정보라 입력이 아님."""
    out, ids = [], full[g]
    for j, cells in enumerate(full):
        if j == g:
            continue
        ok, k = True, 0
        while ok and k < len(cells):
            e = k
            while e + 1 < len(cells) and ids[e + 1] == ids[k]:
                e += 1
            v = [_num(c) for c in cells[k:e + 1]]
            ok = None not in v and v[0] in (0, 1) and all(b - a == 1 for a, b in zip(v, v[1:]))
            k = e + 1
        if ok:
            out.append(j)
    return out


GROUP_NAMES = {"id", "sample", "sample_id", "series", "series_id", "unit", "unit_id", "cycle", "run", "run_id", "patient", "subject",
               "file", "trial", "샘플", "샘플번호", "샘플 번호", "번호", "사이클", "환자", "묶음", "시료"}


def _guess_group(names: list, full: list, lc: int) -> Optional[int]:
    """세로로 긴 시계열의 샘플 번호 열 짐작: 값이 덩어리로 이어지고(같은 값은 한 덩어리) 한 덩어리가 4행 이상인 열.
    정답 열도 덩어리지만 종류가 적으므로 종류가 가장 많은 열을, 이름이 id·sample·번호 같으면 그 열을 고름. 없으면 None."""
    best = None
    for j, cells in enumerate(full):
        if j == lc or len(cells) < 8:
            continue
        runs, seen, ok = 0, set(), True
        for k, c in enumerate(cells):
            if k and c == cells[k - 1]:
                continue
            if c in seen or _missing(c):
                ok = False
                break
            seen.add(c)
            runs += 1
        if not ok or runs < 2 or len(cells) / runs < 4:
            continue
        named = names[j].strip().lower() in GROUP_NAMES or names[j].strip().lower().endswith("_id")
        score = (named, runs)
        if best is None or score > best[0]:
            best = (score, j)
    return best[1] if best else None


def load_csv(path: str, label_col: Optional[int] = None, task: str = "auto", normalize: bool = True,
             test_ratio: float = 0.2, seed: int = 0, image_width: Optional[int] = None, targets: Optional[list] = None,
             skip: Optional[list] = None, channels: int = 1, group: Optional[int] = None,
             length: Optional[int] = None, sheet: Optional[str] = None) -> Dataset:
    """CSV → Dataset. label_col은 0부터 (None이면 마지막 열). 머리글 판단은 _has_header.
    입력 열은 input_spec대로 숫자로: 빈 칸은 열 평균, 글자 열(성별·지역 등)은 값마다 0/1 칸. 정답이 빈 행은 뺌.
    image_width: None이면 이미지가 아님. 0이면 픽셀 수가 제곱수일 때 정사각형, 아니면 그 너비 (높이 = 픽셀 수 ÷ 너비).
    역할 표 (② 데이터): targets = 정답 열 번호들 (둘 이상이면 정답 여러 개 — 열마다 분류·값을 스스로 정함),
    skip = 쓰지 않을 열, channels = 값 열을 채널 몇 개로 나눌지 (시계열: 채널 1의 값들, 채널 2의 값들, … 순서).
    group = 샘플 번호 열: 세로로 긴 시계열 (한 행 = 한 시점). 같은 번호의 행을 샘플 하나로, 숫자 입력 열마다 채널 하나 (long_samples).
    sheet = 엑셀 시트 이름 (없으면 내용이 가장 큰 시트)."""
    numbered = _read_rows(path, sheet)
    if not numbered:
        raise DataError([Issue(None, None, "파일이 비어 있음", "샘플이 한 행에 하나씩 있는 CSV를 고르세요")])
    ncol = len(numbered[0][1])
    if ncol < 2:
        raise DataError([Issue(1, None, "열이 하나뿐임 (값 열과 정답 열이 모두 있어야 함)",
                               "쉼표로 나뉜 CSV인지, 정답 열이 있는지 확인하세요")])
    lcs = [int(j) for j in targets] if targets else [ncol - 1 if label_col is None else int(label_col)]
    skips = {int(j) for j in skip or []}
    for lc in lcs + sorted(skips):
        if not 0 <= lc < ncol:
            raise DataError([Issue(None, None, f"열 번호 {lc + 1}이(가) 없음 (열 {ncol}개)", "정답·안 쓸 열을 다시 고르세요")])
    lc = lcs[0]
    feats = [j for j in range(ncol) if j not in lcs and j not in skips]
    if not feats:
        raise DataError([Issue(None, None, "입력으로 쓸 열이 없음", "역할 표에서 입력 열을 하나 이상 두세요")])
    first = numbered[0][1]
    header = _has_header(numbered)
    all_names = [(first[j] if j < len(first) else "") or f"열 {j + 1}" for j in range(ncol)] if header else [f"열 {j + 1}" for j in range(ncol)]
    if header:
        numbered = numbered[1:]
    if group is not None:
        d = _load_long_csv(path, numbered, all_names, int(group), lcs, feats, bool(targets or skip), task, normalize,
                           test_ratio, seed, length, image_width)
        if sheet:
            d.source["sheet"] = sheet
        return d
    allow_text = image_width is None and channels <= 1           # 그림·여러 채널 시계열은 숫자만
    if not targets and not skip and image_width is None:      # 역할을 안 정했으면 csv_columns의 짐작대로: 번호 열·종류가 많은 글자 열은 안 씀
        full = {j: [r[j] if j < len(r) else "" for _, r in numbered] for j in feats}
        text = {j: _text_column(full[j][:200]) for j in feats}
        n_num = sum(1 for j in feats if not text[j])
        drop = {j for j in feats if _is_row_number(full[j]) or
                (text[j] and not (allow_text and n_num < 50 and _few_kinds(full[j])))}
        if drop and len(drop) < len(feats):
            skips |= drop
            feats = [j for j in feats if j not in skips]

    issues, good, dropped = [], [], 0
    for rn, r in numbered:
        if len(r) != ncol:
            issues.append(Issue(rn, None, f"{rn}행: 칸 수가 {len(r)}개 (다른 행은 {ncol}개)",
                                "빠지거나 남는 쉼표가 있는지 확인하세요"))
            if len(issues) >= MAX_ISSUES:
                break
            continue
        if any(_missing(r[t]) for t in lcs):                   # 정답이 빈 행은 빼고 읽음 (몇 행인지 화면에 알림)
            dropped += 1
            continue
        good.append((rn, r))
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    if not good:
        raise DataError([Issue(None, None, f"모든 행({dropped}개)의 정답 칸이 비어 있음", "정답 열을 다시 고르세요")])
    spec = input_spec([r for _, r in good], feats, all_names, allow_text)
    X, labels, filled = [], [], 0
    for rn, r in good:
        vals, f, bad = encode_row([r[s["col"]] for s in spec], spec, rn)
        if bad:
            issues.append(bad)
            if len(issues) >= MAX_ISSUES:
                break
            continue
        filled += f
        X.append(vals)
        labels.append([r[t] for t in lcs])
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    names = spec_names(spec) if header or has_text(spec) else []
    src = {"path": str(path), "label_col": lc, "normalize": normalize, "test_ratio": test_ratio, "seed": seed, "task": task,
           "columns": all_names, "inputs": spec, **({"sheet": sheet} if sheet else {})}
    if dropped:
        src["dropped_rows"] = dropped
    if filled:
        src["filled_cells"] = filled
    if targets:
        src["targets"] = lcs
    if skips:
        src["skip"] = sorted(skips)
    if channels > 1:
        src["channels"] = int(channels)
    X = np.asarray(X, dtype=np.float64)
    if len(lcs) > 1:                                      # 정답 여러 개: 열마다 분류(글자·정수 20종류 이하)·값
        from blocklearning.multi import make_multi_dataset
        cols, tg = [], []
        for k, t in enumerate(lcs):
            kind, cls, yv = _labels(np.asarray([row[k] for row in labels], dtype=object), "auto", None)
            cols.append(yv.astype(np.float64))
            tg.append({"name": all_names[t], "kind": "class" if kind == "classification" else "value", "classes": cls})
        return make_multi_dataset(X, np.stack(cols, 1), tg, test_ratio=test_ratio, seed=seed, normalize=normalize,
                                  source=src, features=names)
    labels = [row[0] for row in labels]
    image = None
    if image_width is not None:
        image = _csv_image_shape(X.shape[1], int(image_width))
        if X.max() > 1:                                    # 0–255 같은 픽셀 → 0–1
            X = X / X.max()
        src["image_width"] = int(image_width)
        names = []
    return make_dataset(X, np.asarray(labels, dtype=object), task=task, normalize=normalize, test_ratio=test_ratio, seed=seed,
                        source=src, features=[] if channels > 1 else names, image=image, channels=1 if image else int(channels))


def long_samples(rows: list, names: list, group: int, values: list, target: Optional[int] = None,
                 length: Optional[int] = None) -> tuple:
    """세로로 긴 표 (한 행 = 한 시점, 샘플 번호 열로 묶음) → (샘플 번호들, X (샘플, 채널×길이 — 채널이 먼저), 정답들 또는 None, 길이).
    샘플은 처음 나온 순서, 샘플 안은 행 순서. 빈 값은 앞뒤 값으로 메우고(30%까지), 길이가 다르면 length(없으면 중앙값)로
    늘이거나 줄임 — 시계열 폴더(샘플마다 CSV 하나)와 같은 규칙. 같은 샘플의 정답이 여러 가지면 오류."""
    groups: dict = {}
    for rn, r in rows:
        k = r[group].strip() if group < len(r) else ""
        if not _missing(k):
            groups.setdefault(k, []).append((rn, r))
    if not groups:
        raise DataError([Issue(None, group + 1, f"샘플 번호 열 '{names[group]}'이(가) 모두 비어 있음", "샘플 번호 열을 다시 고르세요")])
    if len(groups) > SERIES_MAX_FILES:
        raise DataError([Issue(None, None, f"샘플이 {len(groups):,}개 (한도 {SERIES_MAX_FILES:,}개)", "샘플 번호 열이 맞는지 확인하세요")])
    L = int(length) if length else int(np.median([len(v) for v in groups.values()]))
    L = min(max(L, 2), SERIES_MAX_LEN)
    X, labels, issues = [], [], []
    for k, rs in groups.items():
        try:
            X.append(np.concatenate([_fit_length(_column_values(f"샘플 '{k}'", names, rs, names[j]), L, "interp") for j in values]))
        except DataError as e:
            issues += e.issues
            if len(issues) >= MAX_ISSUES:
                break
            continue
        if target is not None:
            ys = sorted({r[target].strip() for _, r in rs if target < len(r) and not _missing(r[target])})
            if len(ys) > 1:
                issues.append(Issue(None, target + 1, f"샘플 '{k}'의 정답이 {len(ys)}가지 ({', '.join(ys[:3])})",
                                    "같은 샘플 번호의 행은 정답이 모두 같아야 합니다. 샘플 번호 열이 맞는지 확인하세요"))
            labels.append(ys[0] if ys else "")
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    return list(groups), np.asarray(X, dtype=np.float64), (labels if target is not None else None), L


def _load_long_csv(path, numbered, all_names, group, lcs, feats, chosen, task, normalize, test_ratio, seed, length, image_width):
    """load_csv의 세로로 긴 시계열 쪽: 숫자 입력 열마다 채널 하나, 샘플 번호마다 샘플 하나."""
    if not 0 <= group < len(all_names):
        raise DataError([Issue(None, None, f"열 번호 {group + 1}이(가) 없음", "샘플 번호 열을 다시 고르세요")])
    if image_width is not None or len(lcs) > 1:
        raise DataError([Issue(None, None, "샘플 번호로 묶을 때는 정답 열 하나만 쓸 수 있음", "정답 열을 하나만 고르세요")])
    if group in lcs:
        raise DataError([Issue(None, None, "샘플 번호 열과 정답 열이 같음", "정답 열을 다시 고르세요")])
    cand = [j for j in feats if j != group]
    text = [j for j in cand if _text_column([r[j] for _, r in numbered[:200] if j < len(r)])]
    if text and chosen:                                    # 역할 표에서 고른 입력 열에 글자가 있음
        raise DataError([Issue(None, text[0] + 1, f"글자 열 '{all_names[text[0]]}'은(는) 입력으로 쓸 수 없음 (샘플 번호로 묶을 때는 숫자 열만)",
                               "그 열을 '안 씀'으로 두세요 (날짜·시각 열은 행 순서로 대신함)")])
    values = [j for j in cand if j not in text]
    if not values:
        raise DataError([Issue(None, None, "입력으로 쓸 숫자 열이 없음", "측정값이 숫자로 든 열을 입력으로 두세요")])
    lc = lcs[0]
    ids, X, labels, L = long_samples(numbered, all_names, group, values, lc, length)
    keep = [i for i, y in enumerate(labels) if y != ""]
    src = {"path": str(path), "label_col": lc, "targets": [lc], "group": group, "length": L, "normalize": normalize,
           "test_ratio": test_ratio, "seed": seed, "task": task, "columns": all_names, "values": [all_names[j] for j in values],
           "skip": sorted(set(range(len(all_names))) - set(values) - {group, lc})}
    if len(keep) < len(ids):
        src["dropped_rows"] = len(ids) - len(keep)        # 정답이 빈 샘플
    if not keep:
        raise DataError([Issue(None, None, "모든 샘플의 정답 칸이 비어 있음", "정답 열을 다시 고르세요")])
    return make_dataset(X[keep], np.asarray([labels[i] for i in keep], dtype=object), task=task, normalize=normalize,
                        test_ratio=test_ratio, seed=seed, source=src, features=[], channels=len(values))


def _csv_image_shape(n: int, width: int) -> tuple:
    if width == 0:
        side = int(round(n ** 0.5))
        if side * side != n:
            raise DataError([Issue(None, None, f"픽셀 {n}개는 정사각형이 아님", "이미지 너비(가로 픽셀 수)를 넣으세요. 그림 픽셀 CSV가 아니면 ① 과제에서 표·시계열 과제를 고르세요")])
        return side, side
    if width < 1 or n % width:
        raise DataError([Issue(None, None, f"픽셀 {n}개를 너비 {width}로 나눌 수 없음",
                               "이미지 너비(가로 픽셀 수)를 확인하세요. 비우면 정사각형으로 봅니다")])
    return n // width, width


def _pixels01(im, size: int, Image, color: bool = False) -> np.ndarray:
    """그림 → 펼친 0–1 값: 흑백이면 (size²), 컬러면 채널이 먼저 (R 전체, G 전체, B 전체 = 3·size²)."""
    if not color:
        return _gray01(im, size, Image).reshape(-1)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):          # 흑백 고비트 그림: 세 채널에 같은 값
        return np.tile(_gray01(im, size, Image).reshape(-1), 3)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    a = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1).reshape(-1)


def _check_image_memory(n: int, size: int, color: bool) -> None:
    need = n * (3 if color else 1) * size * size * 4
    if need > MAX_IMAGE_BYTES:
        raise DataError([Issue(None, None, f"그림 {n:,}장을 {size}×{size}{' 컬러' if color else ''}로 올리면 메모리가 약 {need / 1024 ** 3:.1f}GB 필요 "
                               f"(한도 {MAX_IMAGE_BYTES / 1024 ** 3:.0f}GB)", "크기를 줄이거나 흑백으로 하거나 그림 수를 줄이세요")])


def _gray01(im, size: int, Image) -> np.ndarray:
    """그림 → 흑백 0–1 (size×size). 16비트·실수 그림은 비트 수에 맞춰 나누고, 투명한 곳은 흰 배경으로."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        top = 65535.0 if im.mode.startswith("I;16") or a.max() > 255 else 255.0
        if im.mode == "F" and a.max() <= 1:
            top = 1.0
        g = Image.fromarray((np.clip(a / top, 0, 1)).astype(np.float32), "F")
        return np.asarray(g.resize((size, size)), dtype=np.float64)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, rgba)
    return np.asarray(im.convert("L").resize((size, size)), dtype=np.float64) / 255.0


# ---------------------------------------------------------------- 클래스 폴더 찾기 (이미지·소리·시계열 공통)

SPLIT_NAMES = {"train", "training", "test", "testing", "val", "valid", "validation", "dev", "eval",
               "학습", "훈련", "시험", "검증", "테스트"}


def _junk_name(name: str) -> bool:
    return name.startswith(".") or name == "__MACOSX" or name.lower() in ("thumbs.db", "desktop.ini")


def class_folders(path, keep) -> tuple:
    """폴더 → (기준 폴더, {클래스 이름: [파일...]}, 나눔 폴더만 있음, 안내 글).
    클래스 = 기준 폴더 바로 아래의 하위 폴더 이름, 그 안의 파일은 더 깊은 폴더까지 모두 (keep(파일)이 참인 것만).
    흔한 모양도 받음: ① 껍데기 폴더 하나뿐이면 그 안으로 (압축을 풀면 생기는 data/data/…)
    ② train·test·val 같은 나눔 폴더 아래에 클래스 폴더가 있으면 클래스끼리 합침 (학습·시험은 studio가 다시 나눔).
    나눔 폴더 아래에 클래스 폴더가 없으면 (train/*.csv) 나눔 폴더 이름을 클래스로 오해하지 않게 클래스 없음으로."""
    root, notes = Path(path), []
    dirs = lambda p: sorted((d for d in p.iterdir() if d.is_dir() and not _junk_name(d.name)), key=lambda d: d.name)
    here = lambda p: [f for f in p.iterdir() if f.is_file() and not _junk_name(f.name) and keep(f)]
    for _ in range(3):
        ds = dirs(root)
        if len(ds) == 1 and not here(root) and dirs(ds[0]) and ds[0].name.lower() not in SPLIT_NAMES:
            root = ds[0]
            notes.append(f"'{root.name}' 폴더 안을 읽음")
        else:
            break
    ds = dirs(root)
    split_only = False
    if ds and all(d.name.lower() in SPLIT_NAMES for d in ds):
        inner = {d.name: dirs(d) for d in ds}
        if any(inner.values()):
            groups: dict = {}
            for d in ds:
                for c in inner[d.name]:
                    groups.setdefault(c.name, []).append(c)
            notes.append(f"{'·'.join(d.name for d in ds)} 폴더의 클래스를 합침 (train·test는 여기서 다시 나눔)")
        else:
            groups, split_only = {}, True
    else:
        groups = {d.name: [d] for d in ds}
    out = {}
    for c, roots in groups.items():
        fs = [f for r in roots for f in r.rglob("*")
              if f.is_file() and keep(f) and not any(_junk_name(p) for p in f.relative_to(r).parts)]
        if fs:
            out[c] = sorted(fs, key=lambda f: str(f).lower())
    return root, out, split_only, notes


def files_under(base: Path, keep) -> list:
    """기준 폴더 아래의 모든 파일 (깊은 폴더까지, 숨김·__MACOSX 제외) → [(상대 이름 'a/b/파일', 경로)]."""
    out = [(f.relative_to(base).as_posix(), f) for f in base.rglob("*")
           if f.is_file() and keep(f) and not any(_junk_name(p) for p in f.relative_to(base).parts)]
    return sorted(out, key=lambda t: t[0].lower())


# ---------------------------------------------------------------- 샘플마다 CSV 하나인 폴더 (시계열)

def _series_files(path: str, label_file: Optional[str] = None) -> tuple:
    """폴더 → ([(이름, 파일, 클래스 또는 None)], 방식 "folders"|"file"|"none", 건너뛴 것 설명)."""
    root = Path(path)
    if not root.is_dir():
        raise DataError([Issue(None, None, f"폴더를 찾을 수 없음: {path}", "샘플마다 CSV 하나가 든 폴더의 전체 경로를 넣으세요")])
    if label_file and not Path(label_file).is_file():
        raise DataError([Issue(None, None, f"정답 표를 찾을 수 없음: {label_file}", "정답 표 CSV(파일이름, 정답)의 전체 경로를 넣으세요")])
    lab = Path(label_file).resolve() if label_file else None
    is_csv = lambda f: f.suffix.lower() in SERIES_EXTS and f.resolve() != lab
    every = files_under(root, lambda f: f.resolve() != lab)
    others = sum(1 for _, f in every if not is_csv(f))
    skipped = [f"CSV·엑셀이 아닌 파일 {others}개는 건너뜀"] if others else []
    base, groups, split_only, notes = class_folders(root, is_csv)
    skipped += notes
    if label_file:                                         # 정답 표: 깊은 폴더까지 모든 CSV (이름 = 고른 폴더에서의 상대 경로)
        mode = "file"
        files = [(n, f, None) for n, f in every if is_csv(f)]
    elif len(groups) >= 2:                                 # 클래스 폴더 (안쪽 폴더까지, train·test 나눔은 합침)
        mode = "folders"
        files = [(f.relative_to(base).as_posix(), f, c) for c, fs in groups.items() for f in fs]
        top = [f for f in base.iterdir() if f.is_file() and is_csv(f)]
        if top:
            skipped.append(f"맨 위의 CSV {len(top)}개는 쓰지 않음 (클래스 하위 폴더 방식)")
    else:
        mode = "none"
        files = [(n, f, None) for n, f in every if is_csv(f)]
        if split_only:
            skipped.append("train·test 같은 나눔 폴더 이름은 정답이 아님: 클래스 폴더로 나누거나 정답 표를 넣으세요")
    if not files:
        more = f" ({skipped[0]})" if skipped else ""
        raise DataError([Issue(None, None, f"CSV 파일이 없음{more}", "샘플(사이클·환자 등)마다 CSV 하나가 든 폴더를 고르세요")])
    if len(files) > SERIES_MAX_FILES:
        raise DataError([Issue(None, None, f"CSV가 {len(files):,}개 (한도 {SERIES_MAX_FILES:,}개)", "파일 수를 줄이거나 나눠서 쓰세요")])
    return files, mode, skipped


def _numeric_columns(names: list, rows: list) -> list:
    """앞 20행 중 숫자로 읽히는 칸이 90% 이상인 열."""
    head = rows[:20]
    out = []
    for j, n in enumerate(names):
        cells = [r[j] for _, r in head if j < len(r)]
        if cells and sum(_num(c) is not None for c in cells) >= 0.9 * len(head):
            out.append(n)
    return out


def scan_series_folder(path: str, label_file: Optional[str] = None) -> dict:
    """폴더 살펴보기: 파일 수, 길이(행 수) [최소, 중앙값, 최대], 숫자 열 후보, 기본 열·길이, 정답 방식."""
    files, mode, skipped = _series_files(path, label_file)
    tables = [(n, _read_table(f)) for n, f, _ in files]    # 파일마다 한 번만 읽음
    with_nums = [(n, t) for n, t in tables if _numeric_columns(*t)]
    no_nums = [n for n, t in tables if not _numeric_columns(*t)]
    if not with_nums:
        raise DataError([Issue(None, None, f"숫자 열이 있는 CSV가 없음 ({files[0][0]} 등)", "값(측정값)이 숫자로 든 열이 있어야 합니다")])
    if no_nums:
        shown = ", ".join(no_nums[:3]) + (" …" if len(no_nums) > 3 else "")
        skipped.append(f"숫자 열이 없는 CSV {len(no_nums)}개: {shown} (정답 표라면 '정답 표 CSV' 칸에 넣으세요)")
    names, rows = with_nums[0][1]
    cols = _numeric_columns(names, rows)
    lengths = [len(t[1]) for _, t in with_nums]
    med = float(np.median(lengths))
    head = rows[:20]                                       # 기본 값 열: 값이 변하는 숫자 열 중 마지막 (번호·ID 열은 건너뜀)
    varying = [c for c in cols if len({r[names.index(c)] for _, r in head if names.index(c) < len(r)}) > 1]
    return {"n_files": len(files), "lengths": [int(min(lengths)), med, int(max(lengths))], "columns": cols,
            "default_column": (varying or cols)[-1], "default_length": min(SERIES_MAX_LEN, max(8, int(med) // 8 * 8)), "mode": mode,
            "classes": sorted({c for _, _, c in files}) if mode == "folders" else None, "skipped": skipped}


def _series_values(name: str, path, column: str) -> np.ndarray:
    return _series_matrix(name, path, [column])[0]


def _series_matrix(name: str, path, columns: list) -> np.ndarray:
    """CSV 한 번 읽어 여러 값 열 → (열 수, 길이). 빈 칸은 앞뒤 값으로 메움."""
    names, rows = _read_table(path)
    for column in columns:
        if column not in names:
            raise DataError([Issue(None, None, f"{name}에 열 '{column}'이(가) 없음", "모든 파일의 머리글(열 이름)을 같게 하세요")])
    if not rows:
        raise DataError([Issue(None, None, f"{name}: 값이 없음", "빈 파일을 지우세요")])
    if len(rows) > SERIES_MAX_ROWS:
        raise DataError([Issue(None, None, f"{name}: {len(rows):,}행 (한도 {SERIES_MAX_ROWS:,}행)", "파일을 나누거나 줄이세요")])
    return np.stack([_column_values(name, names, rows, c) for c in columns])


def _column_values(name: str, names: list, rows: list, column: str) -> np.ndarray:
    j = names.index(column)
    v = np.empty(len(rows))
    for k, (rn, r) in enumerate(rows):
        cell = r[j] if j < len(r) else ""
        if cell == "":
            v[k] = np.nan
            continue
        x = _num(cell)
        if x is None:
            raise DataError([Issue(rn, j + 1, f"{name} {rn}행 '{cell[:20]}'은(는) 숫자가 아님", "값 열을 다시 고르거나 그 행을 고치세요")])
        v[k] = x
    bad = np.isnan(v)
    if bad.mean() > 0.3:
        raise DataError([Issue(None, None, f"{name}: 값의 {bad.mean():.0%}가 비어 있음", "빈 칸이 30% 이하여야 합니다")])
    if bad.any():                                          # 빈 칸은 앞뒤 값으로 메움
        idx = np.arange(len(v))
        v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


def _fit_length(v: np.ndarray, length: int, resample: str) -> np.ndarray:
    if resample == "crop":                                 # 앞에서 자르고 모자라면 마지막 값으로 채움
        return np.concatenate([v[:length], np.full(max(0, length - len(v)), v[-1])])
    if len(v) == 1:
        return np.full(length, v[0])
    return np.interp(np.linspace(0, len(v) - 1, length), np.arange(len(v)), v)


def _series_key(s: str) -> str:
    """정답 표와 파일 이름 맞추기: 앞뒤 공백·대소문자·끝의 .csv를 무시."""
    s = s.strip().lower()
    return s[:-4] if s.endswith(".csv") else s


def _label_table(label_file: str, keys: set, key=None) -> dict:
    """정답 표 → {파일 키: 정답}. 첫 행의 첫 칸이 폴더 안 파일이면 데이터, 아니면 머리글.
    정답 칸이 비었거나 같은 파일에 정답이 둘이면 행 번호와 함께 오류."""
    key = key or _series_key
    rows = _read_rows(label_file)
    name = Path(label_file).name
    if rows and key(rows[0][1][0]) not in keys:
        rows = rows[1:]
    if not rows or max(len(r) for _, r in rows) < 2:
        raise DataError([Issue(None, None, f"정답 표 {name}에 열이 2개 이상 있어야 함", "첫 열 = 파일 이름, 둘째 열 = 정답")])
    table, where = {}, {}
    for rn, r in rows:
        if not r[0].strip():
            continue
        k = key(r[0])
        v = r[1].strip() if len(r) > 1 else ""
        if not v:
            raise DataError([Issue(rn, 2, f"정답 표 {name} {rn}행: '{r[0].strip()}'의 정답 칸이 비어 있음", "정답을 채우거나 그 행을 지우세요")])
        if k in table and table[k] != v:
            raise DataError([Issue(rn, 2, f"정답 표 {name}에 '{r[0].strip()}'의 정답이 두 가지 ({table[k]}, {v}): {where[k]}행, {rn}행",
                                   "한 파일에는 정답 하나만 두세요")])
        table[k], where[k] = v, rn
    return table


def _columns(column) -> list:
    """값 열: 이름 하나 또는 여러 개 (여러 채널)."""
    cols = [str(c) for c in column] if isinstance(column, (list, tuple)) else [str(column)]
    if not cols or not all(cols):
        raise DataError([Issue(None, None, "값 열을 고르지 않음", "값 열을 하나 이상 고르세요")])
    return cols


def read_series_folder(path: str, column, length: int, resample: str = "interp",
                       label_file: Optional[str] = None, only_labeled: bool = False) -> tuple:
    """폴더 → (샘플 이름, X (n, 채널 수 × length), 정답 문자열 배열 또는 None, 방식). 정답이 없어도 읽음 (라벨링 작업실용).
    column: 값 열 이름 또는 이름 목록 (여러 채널: 채널이 먼저 이어 붙임)."""
    cols = _columns(column)
    if not isinstance(length, int) or not 8 <= length <= SERIES_MAX_LEN:
        raise DataError([Issue(None, None, f"길이 {length}는 쓸 수 없음", f"8–{SERIES_MAX_LEN:,} 사이로 정하세요")])
    if resample not in ("interp", "crop"):
        raise DataError([Issue(None, None, f"길이 맞추기 방식 {resample!r}을(를) 모름", "interp(다시 뽑기) 또는 crop(자르기·채우기)")])
    files, mode, _ = _series_files(path, label_file)
    labels = None
    if mode == "folders":
        labels = np.asarray([c for _, _, c in files], dtype=object)
    elif mode == "file":
        key = _series_key                                  # 이름 맞추기: "폴더/파일"이 먼저, 없으면 파일 이름만
        table = _label_table(label_file, {key(n) for n, _, _ in files} | {key(f.name) for _, f, _ in files})
        pick = lambda n, f: table.get(key(n), table.get(key(f.name)))
        # 하위 폴더 CSV는 표에 있을 때만 씀 (관계없는 backup/ 등). only_labeled면 맨 위도 표에 있는 것만
        files = [(n, f, c) for n, f, c in files if pick(n, f) is not None or ("/" not in n and not only_labeled)]
        if not files:
            raise DataError([Issue(None, None, "정답 표와 맞는 파일이 없음", "정답 표의 첫 열이 파일 이름인지 확인하세요")])
        missing = [n for n, f, _ in files if pick(n, f) is None]
        if missing:
            shown = ", ".join(Path(n).stem for n in missing[:5]) + (" …" if len(missing) > 5 else "")
            raise DataError([Issue(None, None, f"정답 표에 없는 파일 {len(missing)}개: {shown}", "정답 표에 그 파일들의 행을 더하세요")])
        labels = np.asarray([pick(n, f) for n, f, _ in files], dtype=object)
    X = np.stack([np.concatenate([_fit_length(v, length, resample) for v in _series_matrix(n, f, cols)]) for n, f, _ in files])
    return [n for n, _, _ in files], X, labels, mode


def load_series_folder(path: str, column: str, length: int, resample: str = "interp", label_file: Optional[str] = None,
                       task: str = "auto", normalize: bool = True, test_ratio: float = 0.2, seed: int = 0,
                       only_labeled: bool = False) -> Dataset:
    """샘플마다 CSV 하나인 폴더 → 시계열 Dataset (값 열 하나, 길이 length로 맞춤)."""
    names, X, labels, mode = read_series_folder(path, column, length, resample, label_file, only_labeled)
    if mode == "none":
        raise DataError([Issue(None, None, f"정답이 없음 (CSV {len(names)}개)",
                               "클래스마다 하위 폴더(예: 정상/, 이상/)로 나누거나, 정답 표 CSV(파일이름, 정답)를 지정하세요. "
                               "라벨링 작업실은 준비 중입니다")])
    cols = _columns(column)
    src = {"series_folder": str(path), "column": column, "length": length, "resample": resample,
           "label_file": label_file, "normalize": normalize, "test_ratio": test_ratio, "seed": seed, "task": task,
           "only_labeled": only_labeled, "channel_names": cols}
    return make_dataset(X, labels, task=task, normalize=normalize, test_ratio=test_ratio, seed=seed, source=src,
                        channels=len(cols))


def image_files(path: str) -> list:
    """폴더(깊은 폴더까지)의 그림 → [(이름 = 고른 폴더에서의 상대 경로 'a/b/파일' 또는 '파일', 경로, 맨 위 하위 폴더 이름 또는 None)]."""
    root = Path(path)
    if not root.is_dir():
        raise DataError([Issue(None, None, f"폴더를 찾을 수 없음: {path}", "그림이 든 폴더의 전체 경로를 넣으세요")])
    out = files_under(root, lambda f: f.suffix.lower() in IMAGE_EXTS)
    return [(n, f, n.split("/")[0] if "/" in n else None) for n, f in out]


def load_image_folder(path: str, size: int = 28, normalize: bool = True, test_ratio: float = 0.2,
                      seed: int = 0, label_file: Optional[str] = None, only_labeled: bool = False,
                      task: str = "auto", color: bool = False) -> Dataset:
    """이미지 폴더 → Dataset. 폴더/클래스이름/*.png·jpg·jpeg·bmp. 흑백(color면 RGB 3채널)으로 size×size에 맞춤, 픽셀 0–1.
    클래스는 하위 폴더 이름 순서. 이미지가 아닌 파일(Thumbs.db 등)은 건너뜀.
    label_file(정답 표: 파일 이름, 정답)을 주면 하위 폴더 대신 표의 정답을 씀 (라벨링 작업실). only_labeled면 표에 있는 그림만."""
    if label_file:
        return _load_image_folder_table(path, size, normalize, test_ratio, seed, label_file, only_labeled, task, color)
    if size not in IMAGE_SIZES:
        raise DataError([Issue(None, None, f"크기 {size}는 쓸 수 없음", f"{', '.join(map(str, IMAGE_SIZES))} 중에서 고르세요")])
    try:
        from PIL import Image
    except ImportError:
        raise DataError([Issue(None, None, "이미지 폴더를 읽으려면 Pillow가 필요함",
                               "명령창에서 pip install pillow 를 실행한 뒤 다시 불러오세요 (CSV·예시는 그대로 됨)")])
    root = Path(path)
    if not root.is_dir():
        raise DataError([Issue(None, None, f"폴더를 찾을 수 없음: {path}", "그림이 든 폴더의 전체 경로를 넣으세요")])
    is_img = lambda f: f.suffix.lower() in IMAGE_EXTS
    base, files, split_only, notes = class_folders(root, is_img)   # 클래스 폴더 안은 더 깊은 폴더까지, train·test 나눔은 합침
    classes = list(files)
    single = task in ("anomaly", "generation")           # 정답이 필요 없는 과제: 클래스 폴더 하나, 또는 그림만 든 폴더도
    if single and not classes:
        flat = [f for _, f in files_under(base, is_img)]
        if flat:
            classes, files = ["전체"], {"전체": flat}
    if len(classes) < (1 if single else 2):
        loose = len(files_under(base, is_img))
        why = (f"train·test 폴더 안에 클래스 폴더가 없음 (그림 {loose:,}장)" if split_only
               else f"이미지가 든 클래스 폴더가 {len(classes)}개뿐임" + (f" (폴더 밖 그림 {loose:,}장)" if loose and not classes else ""))
        raise DataError([Issue(None, None, why,
                               "폴더 안에 클래스마다 하위 폴더(예: 양품, 불량)를 두고 그림을 넣거나, 그림 이름과 정답을 적은 정답 표(CSV·엑셀)를 함께 고르세요")])
    few = [c for c in classes if len(files[c]) < 2]
    if few:
        raise DataError([Issue(None, None, f"클래스 '{few[0]}'에 그림이 1장뿐임", "클래스마다 2장 이상 넣으세요")])
    total = sum(len(v) for v in files.values())
    if total > MAX_IMAGES:
        raise DataError([Issue(None, None, f"그림이 {total:,}장 (한도 {MAX_IMAGES:,}장)", "그림 수를 줄이거나 나눠서 쓰세요")])
    _check_image_memory(total, size, color)
    X, y, issues = [], [], []
    for k, c in enumerate(classes):
        for f in files[c]:
            try:
                with Image.open(f) as im:
                    X.append(_pixels01(im, size, Image, color))
                    y.append(k)
            except Exception:
                issues.append(Issue(None, None, f"그림을 읽을 수 없음: {f.relative_to(base).as_posix()}", "깨진 파일이면 지우거나 png·jpg로 다시 저장하세요"))
                if len(issues) >= MAX_ISSUES:
                    raise DataError(issues)
    if issues:
        raise DataError(issues)
    src = {"folder": str(path), "size": size, "normalize": normalize, "test_ratio": test_ratio, "seed": seed, **({"color": True} if color else {}),
           **({"notes": notes} if notes else {})}
    return make_dataset(np.asarray(X), np.asarray(y), task="anomaly" if single else "classification", normalize=normalize,
                        test_ratio=test_ratio, seed=seed, classes=classes, source=src, image=(size, size), channels=3 if color else 1)


def _load_image_folder_table(path, size, normalize, test_ratio, seed, label_file, only_labeled, task="auto", color=False) -> Dataset:
    if size not in IMAGE_SIZES:
        raise DataError([Issue(None, None, f"크기 {size}는 쓸 수 없음", f"{', '.join(map(str, IMAGE_SIZES))} 중에서 고르세요")])
    try:
        from PIL import Image
    except ImportError:
        raise DataError([Issue(None, None, "이미지 폴더를 읽으려면 Pillow가 필요함", "명령창에서 pip install pillow 를 실행하세요")])
    if not Path(label_file).is_file():
        raise DataError([Issue(None, None, f"정답 표를 찾을 수 없음: {label_file}", "정답 표 CSV(파일이름, 정답)의 전체 경로를 넣으세요")])
    files = image_files(path)
    key = _series_key_img
    seen: dict = {}                                        # 확장자만 다른 같은 이름은 정답이 섞이므로 거절
    for n, _, _ in files:
        seen.setdefault(key(n), []).append(n)
    dup = [v for v in seen.values() if len(v) > 1]
    if dup:
        raise DataError([Issue(None, None, f"확장자만 다른 같은 이름의 그림: {', '.join(dup[0])}", "그림 이름을 다르게 바꾸세요")])
    table = _label_table(label_file, {key(n) for n, _, _ in files} | {key(f.name) for _, f, _ in files}, key)
    pick = lambda n, f: table.get(key(n), table.get(key(f.name)))
    files = [(n, f) for n, f, _ in files if pick(n, f) is not None or not only_labeled]
    missing = [n for n, f in files if pick(n, f) is None]
    if missing:
        shown = ", ".join(missing[:5]) + (" …" if len(missing) > 5 else "")
        raise DataError([Issue(None, None, f"정답 표에 없는 그림 {len(missing)}개: {shown}", "정답 표에 그 그림들의 행을 더하세요")])
    if len(files) > MAX_IMAGES:
        raise DataError([Issue(None, None, f"그림이 {len(files):,}장 (한도 {MAX_IMAGES:,}장)", "그림 수를 줄이거나 나눠서 쓰세요")])
    _check_image_memory(len(files), size, color)
    X, y = [], []
    for n, f in files:
        try:
            with Image.open(f) as im:
                X.append(_pixels01(im, size, Image, color))
                y.append(pick(n, f))
        except Exception:
            raise DataError([Issue(None, None, f"그림을 읽을 수 없음: {n}", "깨진 파일이면 지우거나 정답 표에서 빼세요")])
    src = {"folder": str(path), "size": size, "normalize": normalize, "test_ratio": test_ratio, "seed": seed,
           "label_file": label_file, "only_labeled": only_labeled, "task": task, **({"color": True} if color else {})}
    return make_dataset(np.asarray(X), np.asarray(y, dtype=object), task=task, normalize=normalize,
                        test_ratio=test_ratio, seed=seed, source=src, image=(size, size), channels=3 if color else 1)


def make_det_dataset(X: np.ndarray, boxes: list, classes: list, size: int, normalize: bool = True,
                     test_ratio: float = 0.2, seed: int = 0, source: Optional[dict] = None) -> Dataset:
    """탐지 데이터: 그림 (n, size²) 픽셀 0–1 + 그림마다 상자 [[클래스 번호, x, y, w, h], …] → Dataset (task "detection").
    정답(y)은 모델 출력과 같은 자리의 목표값 (detect.encode). 시험 데이터는 무작위로 test_ratio만큼."""
    from blocklearning.detect import encode, grid_of
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n < MIN_SAMPLES:
        raise DataError([Issue(None, None, f"그림이 {n}장뿐임 (최소 {MIN_SAMPLES}장)", "그림을 더 모아 라벨링하세요")])
    if len(classes) < 1 or not any(boxes):
        raise DataError([Issue(None, None, "상자가 하나도 없음", "라벨링에서 사물에 상자(또는 다각형·원)를 그리세요")])
    G, K = grid_of(size), len(classes)
    Y = np.stack([encode(b, G, K) for b in boxes])
    test = np.sort(np.random.default_rng(seed).permutation(n)[:max(1, int(round(n * test_ratio)))])
    train = np.setdiff1d(np.arange(n), test)
    Xtr, Xte = X[train], X[test]
    m, s = (float(Xtr.mean()), float(Xtr.std()) or 1.0) if normalize else (0.0, 1.0)
    mean, std = np.full(X.shape[1], m), np.full(X.shape[1], s)
    src = dict(source or {}, normalize=normalize, test_ratio=test_ratio, seed=seed)
    return Dataset((Xtr - mean) / std, (Xte - mean) / std, Y[train], Y[test], "detection", list(classes), X.shape[1],
                   mean, std, src, [], (size, size),
                   {"grid": G, "train": [boxes[i] for i in train], "test": [boxes[i] for i in test]})


def read_det_file(det_file: str) -> tuple:
    """탐지 정답 파일 (라벨링에서 만듦, JSON) → (클래스 이름 목록, {그림 이름: [[클래스 번호, x, y, w, h], …]})."""
    import json
    try:
        d = json.loads(Path(det_file).read_text(encoding="utf-8"))
        classes = [str(c) for c in d["classes"]]
        items = {str(it["name"]): [[int(b[0])] + [float(v) for v in b[1:5]] for b in it["boxes"]] for it in d["items"]}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise DataError([Issue(None, None, f"탐지 정답 파일을 읽을 수 없음: {det_file}", "라벨링에서 [학습 데이터로 쓰기]를 다시 누르세요")])
    return classes, items


def load_detection_folder(path: str, det_file: str, size: int = 64, normalize: bool = True, test_ratio: float = 0.2,
                          seed: int = 0) -> Dataset:
    """그림 폴더 + 탐지 정답 파일 → 탐지 Dataset. 그림은 흑백 size×size로 (상자는 0–1 비율이라 그대로)."""
    from blocklearning.detect import DET_SIZES
    if size not in DET_SIZES:
        raise DataError([Issue(None, None, f"크기 {size}는 탐지에 쓸 수 없음", f"{', '.join(map(str, DET_SIZES))} 중에서 고르세요")])
    try:
        from PIL import Image
    except ImportError:
        raise DataError([Issue(None, None, "이미지 폴더를 읽으려면 Pillow가 필요함", "명령창에서 pip install pillow 를 실행하세요")])
    classes, items = read_det_file(det_file)
    files = {n: f for n, f, _ in image_files(path)}
    missing = [n for n in items if n not in files]
    if missing:
        raise DataError([Issue(None, None, f"폴더에 없는 그림 {len(missing)}개: {', '.join(missing[:5])}",
                               "라벨링할 때와 같은 폴더를 고르세요")])
    if len(items) > MAX_IMAGES:
        raise DataError([Issue(None, None, f"그림이 {len(items):,}장 (한도 {MAX_IMAGES:,}장)", "그림 수를 줄이세요")])
    X, boxes = [], []
    for n in sorted(items):
        try:
            with Image.open(files[n]) as im:
                X.append(_gray01(im, size, Image).reshape(-1))
        except Exception:
            raise DataError([Issue(None, None, f"그림을 읽을 수 없음: {n}", "깨진 파일이면 라벨링에서 빼세요")])
        boxes.append(items[n])
    src = {"folder": str(path), "size": size, "det_file": str(det_file)}
    return make_det_dataset(np.asarray(X), boxes, classes, size, normalize, test_ratio, seed, src)


def _series_key_img(s: str) -> str:
    """정답 표와 그림 이름 맞추기: 공백·대소문자·확장자 무시."""
    s = s.strip().lower()
    for ext in IMAGE_EXTS:
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def _labels(y: np.ndarray, task: str, classes: Optional[list]):
    """정답 → (task, classes, y 숫자)."""
    if classes is not None:                                     # 이미 0..K-1 정수 (예시 데이터)
        return "classification", list(classes), np.asarray(y, dtype=np.int64)
    as_num = [_num(str(v)) for v in y]
    numeric = all(v is not None for v in as_num)
    if task == "auto":
        if numeric:
            vals = np.asarray(as_num)
            task = "classification" if np.all(vals == np.round(vals)) and len(np.unique(vals)) <= MAX_CLASSES \
                else "regression"
        else:
            task = "classification"
    if task == "regression":
        if not numeric:
            raise DataError([Issue(None, None, "회귀인데 정답에 숫자가 아닌 값이 있음", "과제를 분류로 바꾸거나 정답 열을 확인하세요")])
        return task, [], np.asarray(as_num, dtype=np.float64)
    if task != "classification":
        raise ValueError(f"task는 auto, classification, regression 중 하나: {task}")
    if numeric:
        uniq = sorted(set(as_num))
        names = [str(int(v)) if float(v).is_integer() else str(v) for v in uniq]
        index = {v: k for k, v in enumerate(uniq)}
        return task, names, np.asarray([index[v] for v in as_num], dtype=np.int64)
    names = sorted({str(v) for v in y})
    index = {n: k for k, n in enumerate(names)}
    return task, names, np.asarray([index[str(v)] for v in y], dtype=np.int64)


def make_dataset(X: np.ndarray, y: np.ndarray, task: str = "auto", normalize: bool = True, test_ratio: float = 0.2,
                 seed: int = 0, classes: Optional[list] = None, source: Optional[dict] = None,
                 features: Optional[list] = None, image: Optional[tuple] = None, channels: int = 1,
                 audio: Optional[dict] = None) -> Dataset:
    """배열 → Dataset: 과제 판단, 문자열 정답 변환, (분류면 클래스 비율을 지켜) 나누기, 학습 데이터로 정규화.
    audio: 소리 정보 + pcm (샘플마다 듣기용 토막) → extra["audio"]에 학습·시험으로 나눠 둠 (audio.make_audio_dataset).
    task "anomaly": 분류처럼 읽되 종류가 하나(정상만)여도 됨 — 이상 탐지로 바꾸는 일은 anomaly.to_anomaly."""
    one_ok = task == "anomaly"
    if one_ok:
        task = "classification"
    X = np.asarray(X)
    X = X.astype(np.float32 if X.size * 8 > BIG_FLOAT32 else np.float64, copy=False)   # 큰 데이터는 32비트로 (메모리 절반)
    if X.ndim != 2:
        raise ValueError(f"X는 (샘플, 길이) 2차원이어야 함: {X.shape}")
    n = len(X)
    if n < MIN_SAMPLES:
        raise DataError([Issue(None, None, f"샘플이 {n}개뿐임 (최소 {MIN_SAMPLES}개)", "샘플을 더 모아 주세요")])
    task, names, yv = _labels(np.asarray(y), task, classes)
    rng = np.random.default_rng(seed)
    if task == "classification":
        if len(names) < 2 and not one_ok:
            raise DataError([Issue(None, None, f"정답 종류가 하나뿐임 ({names[0] if names else '-'})",
                                   "분류하려면 정답이 두 종류 이상이어야 합니다")])
        test = []
        for k in range(len(names)):
            idx = rng.permutation(np.flatnonzero(yv == k))
            m = int(round(len(idx) * test_ratio)) if len(idx) >= 2 else 0
            test.extend(idx[:max(m, 1 if len(idx) >= 2 else 0)].tolist())
        test = np.sort(np.asarray(test, dtype=np.int64))
    else:
        test = np.sort(rng.permutation(n)[:max(1, int(round(n * test_ratio)))])
    train = np.setdiff1d(np.arange(n), test)
    Xtr, Xte = X[train], X[test]
    if normalize and image:                            # 이미지: 픽셀 전체에 평균·표준편차 하나 (늘 0인 테두리도 그대로)
        m, s = float(Xtr.mean(dtype=np.float64)), float(Xtr.std(dtype=np.float64)) or 1.0
        mean, std = np.full(X.shape[1], m, dtype=X.dtype), np.full(X.shape[1], s, dtype=X.dtype)
    elif normalize:
        mean, std = Xtr.mean(0), Xtr.std(0)
        std = np.where(std > 0, std, 1.0)
    else:
        mean, std = np.zeros(X.shape[1]), np.ones(X.shape[1])
    src = dict(source or {})
    src.setdefault("normalize", normalize)
    src.setdefault("test_ratio", test_ratio)
    src.setdefault("seed", seed)
    if channels > 1 and X.shape[1] % channels:
        raise DataError([Issue(None, None, f"값 {X.shape[1]}개를 채널 {channels}개로 나눌 수 없음", "채널마다 길이가 같아야 합니다")])
    extra = None
    if audio is not None:
        a = dict(audio)
        pcm = np.asarray(a.pop("pcm"))
        extra = {"audio": dict(a, train=pcm[train], test=pcm[test])}
    return Dataset((Xtr - mean) / std, (Xte - mean) / std, yv[train], yv[test], task, names,
                   seq_length(X.shape[1] // channels, channels), mean, std, src, list(features or []), tuple(image) if image else None,
                   extra=extra)


# ---------------------------------------------------------------- 예시 데이터 (모두 공개된 실제 데이터)
# 원본을 작게 줄인 npz는 blocklearning/data/ (만드는 법: tools/build_examples.py), 출처·라이선스는 <파일>.SOURCE.txt.

DATA_DIR = Path(__file__).resolve().parent / "data"
CONCRETE_FEATURES = ["시멘트 (kg/m³)", "고로슬래그 (kg/m³)", "플라이애시 (kg/m³)", "물 (kg/m³)", "감수제 (kg/m³)",
                     "굵은 골재 (kg/m³)", "잔골재 (kg/m³)", "재령 (일)"]
HYDRAULIC_FEATURES = ["압력 PS1 (bar)", "압력 PS2 (bar)", "압력 PS3 (bar)", "압력 PS4 (bar)", "압력 PS5 (bar)",
                      "압력 PS6 (bar)", "모터 전력 (W)", "유량 FS1 (l/min)", "유량 FS2 (l/min)", "온도 TS1 (°C)",
                      "온도 TS2 (°C)", "온도 TS3 (°C)", "온도 TS4 (°C)", "진동 (mm/s)", "냉각 효율 (%)",
                      "냉각 동력 (kW)", "효율 계수 (%)"]
HYDRAULIC_STATES = ["정상", "냉각기 저하", "밸브 지연", "펌프 누설", "복합 고장"]


def _npz(name: str) -> dict:
    """예시 파일 하나 (웹: 화면이 누를 때 내려받아 둠 — example_files)."""
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        raise DataError([Issue(None, None, f"예시 데이터 파일이 없음: {name}.npz", "페이지를 새로 고친 뒤 다시 누르세요")])
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _float(X) -> np.ndarray:
    return np.asarray(X, dtype=np.float64).reshape(len(X), -1)


def _hydraulic_states(z: dict) -> np.ndarray:
    """유압 사이클의 상태: 냉각기(100%)·밸브(100%)·펌프(누설 0)가 모두 정상이면 정상, 하나만 나쁘면 그것, 둘 이상이면 복합.
    어큐뮬레이터 압력 차이는 정상 범위의 흔들림으로 봄 (정상 293 사이클)."""
    bad = np.stack([z["cooler"] < 100, z["valve"] < 100, z["pump"] > 0], 1)
    return np.where(bad.sum(1) == 0, 0, np.where(bad.sum(1) > 1, 4, 1 + bad.argmax(1))).astype(np.int64)


# 정답 여러 개: 유압 시스템 냉각기·밸브·펌프·축압기 상태를 한 번에 (분류 2 + 값 2)
HYDRAULIC_TARGETS = [{"name": "냉각기", "kind": "class", "classes": ["정상", "효율 저하", "거의 고장"]},
                     {"name": "밸브 (%)", "kind": "value"},
                     {"name": "펌프 누설", "kind": "class", "classes": ["없음", "약함", "심함"]},
                     {"name": "축압기 (bar)", "kind": "value"}]


def _hydraulic_multi(z: dict) -> tuple:
    """유압 사이클 → (X 17개 측정값, 정답 표: 냉각기 상태 번호 (100%·20%·3%), 밸브 %, 펌프 누설 0·1·2, 축압기 bar)."""
    cool = np.select([z["cooler"] >= 100, z["cooler"] >= 20], [0, 1], 2)
    return _float(z["X"]), np.stack([cool, z["valve"], z["pump"], z["acc"]], 1).astype(np.float64)


PLATE_FEATURES = ["X 최소", "X 최대", "Y 최소", "Y 최대", "면적 (픽셀)", "X 둘레", "Y 둘레", "밝기 합", "최소 밝기", "최대 밝기",
                  "컨베이어 길이", "강종 A300", "강종 A400", "판 두께", "가장자리 지수", "빈 공간 지수", "정사각 지수",
                  "바깥 X 지수", "가장자리 X 지수", "가장자리 Y 지수", "바깥 전체 지수", "면적 로그", "X 로그 지수",
                  "Y 로그 지수", "방향 지수", "밝기 지수", "면적 시그모이드"]
PLATE_FAULTS = ["페이스트리", "Z 긁힘", "K 긁힘", "얼룩", "오염", "돌기", "기타 결함"]
IRIS_FEATURES = ["꽃받침 길이 (cm)", "꽃받침 너비 (cm)", "꽃잎 길이 (cm)", "꽃잎 너비 (cm)"]
IRIS_NAMES = ["세토사", "버시컬러", "버지니카"]                 # 붓꽃 3종: npz의 y 번호 차례 (iris.SOURCE.txt)


DOODLES = ["사과", "바나나", "해", "자동차", "비행기", "우산", "시계", "편지 봉투", "사다리", "무지개", "티셔츠", "왕관", "돛단배",
           "꽃", "전구", "피자", "나비", "물고기", "집", "문"]       # 낙서 20종: npz의 y 번호 차례 (doodles.SOURCE.txt)


# 종류 → (파일, (X, y) 만들기, 클래스 이름(회귀는 None), 열 이름 만들기, 그림 (H, W))
EXAMPLES = {
    "ecg": ("ecg_mitdb", lambda z: (_float(z["X"]), z["y"].astype(np.int64)), ["정상", "이상"], None, None),
    "bearing": ("bearing_uottawa", lambda z: (_float(z["X"]), z["y"].astype(np.int64)),
                ["정상", "내륜 결함", "외륜 결함", "볼 결함", "복합 결함"], None, None),
    "steel_plates": ("steel_plates", lambda z: (_float(z["X"]), z["y"].astype(np.int64)), PLATE_FAULTS,
                     lambda z: PLATE_FEATURES, None),
    "iris": ("iris", lambda z: (_float(z["X"]), z["y"].astype(np.int64)), IRIS_NAMES, lambda z: IRIS_FEATURES, None),
    "hydraulic": ("hydraulic", lambda z: (_float(z["X"]), _hydraulic_states(z)), HYDRAULIC_STATES,
                  lambda z: HYDRAULIC_FEATURES, None),
    "concrete": ("concrete", lambda z: (_float(z["X"]), z["y"].astype(np.float64)), None, lambda z: CONCRETE_FEATURES, None),
    "hydraulic_valve": ("hydraulic", lambda z: (_float(z["ps2"]), z["valve"].astype(np.float64)), None, None, None),
    "steelblast": ("steelblast", lambda z: (_float(z["X"]) / 255.0, z["y"].astype(np.int64)), ["양호", "불량"], None, (64, 64)),
    "pneumonia": ("pneumonia28", lambda z: (_float(z["X"]) / 255.0, z["y"].astype(np.int64)), ["정상", "폐렴"], None, (28, 28)),
    "digits": ("digits32", lambda z: (_float(z["X"]), z["y"].astype(np.int64)), [str(i) for i in range(10)], None, (32, 32)),
    "doodles": ("doodles", lambda z: (_float(z["X"]) / 255.0, z["y"].astype(np.int64)), DOODLES, None, (28, 28)),
}
FC_EXAMPLES = {"steel_power": ("steel_power", "전력 사용량 (kWh)", 168, 24, 1, "2018-01-01T00", 3600)}
# 종류 → (파일, 열 이름, 입력·예측 길이, 간격, 첫 시각, 시점 간격 (초)): series_new는 series 바로 뒤에 이어짐


def _fc_times(kind: str, start: int, n: int) -> np.ndarray:
    """예시 예측 데이터의 시각: 첫 시각부터 start번째 점부터 n개."""
    t0, step = FC_EXAMPLES[kind][5:7]
    return np.datetime64(t0, "s") + (start + np.arange(n)) * np.timedelta64(step, "s")
AE_EXAMPLES = {"bearing_ae": "bearing", "hydraulic_ae": "hydraulic", "steelblast_ae": "steelblast",
               "pneumonia_ae": "pneumonia"}         # 이상 탐지: 분류 예시를 정상만 학습으로
GEN_EXAMPLES = {"digits_gen": "digits", "ecg_gen": "ecg"}   # 생성: 분류 예시의 입력만 (정답은 쓰지 않음)
DET_EXAMPLES = {"pcb_det": ("pcb_det", 64)}                                    # 탐지: 종류 → (파일, 그림 크기)
SEG_EXAMPLES = {"pneumatic_seg": ("pneumatic_seg", ["X"]),                       # 구간 분할: 종류 → (파일, 채널 배열들) (창·시점마다 상태 y)
                "pneumatic_seg2": ("pneumatic_seg", ["X", "P"])}
SEG_CHANNELS = {"X": "전류 (A)", "P": "공압 압력 (bar)"}
AUDIO_EXAMPLES = {"speech_words": "speech_words"}                              # 소리 분류: 종류 → 파일 (X int16 파형, sr, classes)
MULTI_EXAMPLES = {"hydraulic_multi": ("hydraulic", _hydraulic_multi, HYDRAULIC_TARGETS, HYDRAULIC_FEATURES)}   # 정답 여러 개
ALIASES = {"vibration": "bearing", "process_cls": "steel_plates", "process_reg": "concrete", "wear_rul": "hydraulic_valve",
           "surface": "steelblast", "parts_det": "pcb_det", "factory_power": "steel_power", "vibration_ae": "bearing_ae",
           "process_ae": "hydraulic_ae"}                                       # 예전(합성) 예시 이름 → 바꾼 실제 데이터
EXAMPLE_KINDS = sorted(set(EXAMPLES) | set(FC_EXAMPLES) | set(AE_EXAMPLES) | set(DET_EXAMPLES) | set(SEG_EXAMPLES)
                       | set(MULTI_EXAMPLES) | set(GEN_EXAMPLES) | set(AUDIO_EXAMPLES))


def example_files(kind: str) -> list:
    """예시 하나에 필요한 npz 파일 이름 (웹이 누를 때만 내려받음)."""
    kind = ALIASES.get(kind, kind)
    if kind in FC_EXAMPLES:
        return [FC_EXAMPLES[kind][0] + ".npz"]
    if kind in DET_EXAMPLES:
        return [DET_EXAMPLES[kind][0] + ".npz"]
    if kind in SEG_EXAMPLES:
        return [SEG_EXAMPLES[kind][0] + ".npz"]
    if kind in MULTI_EXAMPLES:
        return [MULTI_EXAMPLES[kind][0] + ".npz"]
    if kind in AUDIO_EXAMPLES:
        return [AUDIO_EXAMPLES[kind] + ".npz"]
    kind = AE_EXAMPLES.get(kind, GEN_EXAMPLES.get(kind, kind))
    return [EXAMPLES[kind][0] + ".npz"] if kind in EXAMPLES else []


def example_new(d) -> dict:
    """예시 데이터의 예측 예시용 새 데이터 (학습·시험에 쓰지 않은 10개, npz의 *_new): {names, X (원래 값), labels, truth}.
    labels: 정답 이름·값 (글자), truth: 예측은 다음 값들 · 탐지는 정답 상자."""
    kind = ALIASES.get((d.source or {}).get("example") or "", (d.source or {}).get("example") or "")
    if kind not in EXAMPLE_KINDS:
        raise DataError([Issue(None, None, "예시 데이터로 학습한 모델이 아님", "내 데이터는 CSV·폴더로 예측하세요")])
    if kind in FC_EXAMPLES:
        from blocklearning.forecast import calendar, window_channels
        H, L, z = int(d.extra["horizon"]), int(d.length), _npz(FC_EXAMPLES[kind][0])
        ext = np.concatenate([z["series"], z["series_new"]])    # 맞힐 값은 series_new의 끝 10번 (입력은 그 앞, series 끝까지 가도 됨)
        s0 = max(len(z["series"]), len(ext) - 10 * H, L)
        cal = calendar(_fc_times(kind, 0, len(ext)))[0] if d.extra.get("calendar") else None
        X, Y = window_channels(ext[s0 - L:], None if cal is None else cal[:, s0 - L:], L, H, H)
        if not len(X):
            raise DataError([Issue(None, None, f"예시 새 데이터가 입력 길이 {d.length}보다 짧음", "② 데이터에서 입력 길이를 줄이세요")])
        return {"names": [f"새 데이터 {i + 1}" for i in range(len(X))], "X": X, "labels": None, "truth": Y}
    if kind in SEG_EXAMPLES:
        f, chans = SEG_EXAMPLES[kind]
        z = _npz(f)
        X = np.concatenate([_float(z[c + "_new"]) for c in chans], 1)
        return {"names": [f"새 데이터 {i + 1}" for i in range(len(X))], "X": X, "labels": None,
                "truth": z["y_new"].astype(np.int64).tolist()}
    if kind in MULTI_EXAMPLES:
        f, make = MULTI_EXAMPLES[kind][:2]
        X, Y = make({k[:-4]: v for k, v in _npz(f).items() if k.endswith("_new")})
        return {"names": [f"새 데이터 {i + 1}" for i in range(len(X))], "X": X, "labels": None, "truth": Y.tolist()}
    if kind in AUDIO_EXAMPLES:                              # 소리: 학습 때와 같은 길이로 맞춘 토막 → 로그 멜 (원래 값) + 듣기용 PCM
        from blocklearning import audio as A
        z, sec = _npz(AUDIO_EXAMPLES[kind]), float(d.audio["seconds"])
        clips = A.example_clips(z["X_new"], int(z["sr"]), sec)
        names = [str(c) for c in z["classes"]]
        return {"names": [f"새 소리 {i + 1}" for i in range(len(clips))], "X": A.features(clips, sec).astype(np.float64),
                "labels": [names[int(v)] for v in z["y_new"]], "truth": None, "pcm": A.to_int16(clips)}
    if kind in DET_EXAMPLES:
        z = _npz(DET_EXAMPLES[kind][0])
        X, boxes, _ = _det_arrays({"X": z["X_new"], "boxes": z["boxes_new"], "names": z["names"]})
        return {"names": [f"새 그림 {i + 1}" for i in range(len(X))], "X": X, "labels": None, "truth": boxes}
    base = AE_EXAMPLES.get(kind, kind)
    f, make, names, feats, image = EXAMPLES[base]
    z = _npz(f)
    zn = {k[:-4]: v for k, v in z.items() if k.endswith("_new")}
    zn.update({k: v for k, v in z.items() if not k.endswith("_new") and k not in zn and (z[k].ndim == 0 or len(z[k]) != len(z["X"]))})
    X, y = make(zn)
    labels = [str(names[int(v)]) for v in y] if names else [f"{float(v):.6g}" for v in y]
    return {"names": [f"새 데이터 {i + 1}" for i in range(len(X))], "X": X, "labels": labels, "truth": None}


def _det_arrays(z: dict) -> tuple:
    """탐지 npz: X (그림, H, W) 0–255, boxes (상자, 6) = [그림 번호, 클래스, x, y, w, h] (0–1 비율)."""
    X = _float(z["X"]) / 255.0
    boxes = [[] for _ in range(len(X))]
    for i, k, x, y, w, h in z["boxes"]:
        boxes[int(i)].append([int(k), round(float(x), 5), round(float(y), 5), round(float(w), 5), round(float(h), 5)])
    return X, boxes, [str(c) for c in z["names"]]


def load_example(kind: str = "ecg", normalize: bool = True, test_ratio: float = 0.2, seed: int = 0,
                 L=None, H=None, stride=None, calendar: bool = True, seconds=None) -> Dataset:
    """예시 데이터 (모두 공개된 실제 데이터, 출처는 blocklearning/data/*.SOURCE.txt). 예전 합성 예시 이름은 ALIASES로 바꿔 읽음."""
    kind = ALIASES.get(kind, kind)
    if kind not in EXAMPLE_KINDS:
        raise ValueError(f"예시 데이터 종류는 {', '.join(EXAMPLE_KINDS)} 중 하나: {kind}")
    if kind in FC_EXAMPLES:
        from blocklearning.forecast import make_forecast_dataset
        f, col, L0, H0, s0 = FC_EXAMPLES[kind][:5]
        v = _npz(f)["series"]
        return make_forecast_dataset(v, int(L or L0), int(H or H0), int(stride or s0), test_ratio=test_ratio,
                                     normalize=normalize, source={"example": kind}, column=col, times=_fc_times(kind, 0, len(v)),
                                     use_calendar=calendar, time_column="시각")
    if kind in SEG_EXAMPLES:
        from blocklearning.segment import make_segment_dataset
        f, chans = SEG_EXAMPLES[kind]
        z = _npz(f)
        return make_segment_dataset(np.concatenate([_float(z[c]) for c in chans], 1), z["y"].astype(np.int64),
                                    [str(c) for c in z["names"]], test_ratio=test_ratio, seed=seed, normalize=normalize,
                                    source={"example": kind, "channel_names": [SEG_CHANNELS[c] for c in chans]}, channels=len(chans))
    if kind in MULTI_EXAMPLES:
        from blocklearning.multi import make_multi_dataset
        f, make, targets, feats = MULTI_EXAMPLES[kind]
        X, Y = make(_npz(f))
        return make_multi_dataset(X, Y, targets, test_ratio=test_ratio, seed=seed, normalize=normalize,
                                  source={"example": kind}, features=feats)
    if kind in AE_EXAMPLES:
        from blocklearning.anomaly import to_anomaly
        d = load_example(AE_EXAMPLES[kind], normalize=normalize, test_ratio=test_ratio, seed=seed)
        d.source = dict(d.source, example=kind)
        return to_anomaly(d)
    if kind in GEN_EXAMPLES:
        from blocklearning.generate import to_generation
        d = load_example(GEN_EXAMPLES[kind], normalize=normalize, test_ratio=test_ratio, seed=seed)
        d.source = dict(d.source, example=kind)
        return to_generation(d)
    if kind in AUDIO_EXAMPLES:                              # 소리: 파형을 seconds초로 맞춰 로그 멜 (audio.py)
        from blocklearning import audio as A
        sec = A.check_seconds(seconds)
        z = _npz(AUDIO_EXAMPLES[kind])
        clips = A.example_clips(z["X"], int(z["sr"]), sec)
        return A.make_audio_dataset(A.features(clips, sec), z["y"].astype(np.int64), A.to_int16(clips), sec,
                                    classes=[str(c) for c in z["classes"]], source={"example": kind, "seconds": sec},
                                    normalize=normalize, test_ratio=test_ratio, seed=seed,
                                    fitted=int(round(A.SR * sec)) != int(z["X"].shape[1]) and len(clips))
    if kind in DET_EXAMPLES:
        f, size = DET_EXAMPLES[kind]
        X, boxes, names = _det_arrays(_npz(f))
        return make_det_dataset(X, boxes, names, size, normalize, test_ratio, seed, {"example": kind})
    f, make, names, feats, image = EXAMPLES[kind]
    z = _npz(f)
    X, y = make(z)
    return make_dataset(X, y, task="classification" if names else "regression", normalize=normalize,
                        test_ratio=test_ratio, seed=seed, classes=names, source={"example": kind},
                        features=feats(z) if feats else None, image=image)
