"""라벨링 작업실의 데이터 종류: 샘플 목록·요약값(규칙·정렬·묶기용 숫자)·썸네일·크게 보기.

- series_folder: 샘플마다 CSV 하나인 폴더 (기준 값 열 하나 + 함께 볼 열 여러 개)
- image_folder: 그림 폴더 (맨 위 + 하위 폴더 한 단계)
- table: CSV 한 파일, 한 행 = 샘플
- audio_folder: 데이터 준비가 만든 소리 토막(8 kHz wav) 폴더
화면·HTTP·정답은 모른다 (labeling.py가 씀). 데이터 파일은 읽기만 한다 (소리 작업의 토막 쓰기는 labeling.py).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from blocklearning.data import (DataError, Issue, _fit_length, _gray01, _num, _numeric_columns, _read_table,
                              _column_values, _series_files, _series_key, _series_key_img, _series_matrix, class_folders, image_files, IMAGE_EXTS)

THUMB = 120                # 시계열 썸네일 점 수
IMG_THUMB = 24             # 그림 썸네일 (24×24 흑백)
DETAIL_MAX = 2000          # 크게 보기: 이보다 길면 구간별 최소·최대로 줄임
SERIES_STATS = ("length", "min", "max", "mean", "std", "first", "last", "range", "argmax_frac")
EXTRA_STATS = ("mean", "std", "min", "max")   # 함께 볼 열마다 요약값 (이름은 "열·mean")
MAX_CHANNELS = 8
IMAGE_STATS = ("mean", "std", "min", "max", "width", "height")


def _err(message: str, hint: str = "") -> DataError:
    return DataError([Issue(None, None, message, hint)])


def _series_stats(v: np.ndarray) -> dict:
    return {"length": int(len(v)), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
            "std": float(v.std()), "first": float(v[0]), "last": float(v[-1]), "range": float(v.max() - v.min()),
            "argmax_frac": float(np.argmax(v) / max(1, len(v) - 1))}


def downsample(v: np.ndarray, limit: int = DETAIL_MAX) -> list:
    """길면 limit/2 구간마다 [최소, 최대] (모양과 튀는 값을 지킴)."""
    if len(v) <= limit:
        return [float(x) for x in v]
    out = []
    for chunk in np.array_split(v, limit // 2):
        lo, hi = int(np.argmin(chunk)), int(np.argmax(chunk))
        out += [float(chunk[min(lo, hi)]), float(chunk[max(lo, hi)])]
    return out


def _sample(path=None, stats=None, thumb=None, error=None, **extra) -> dict:
    return dict({"path": path, "stats": stats, "thumb": thumb, "error": error}, **extra)


class SeriesSource:
    kind = "series_folder"
    key = staticmethod(_series_key)

    def __init__(self, src: dict):
        self.path, self.column = str(src["path"]), str(src.get("column", ""))
        extra = [str(c) for c in (src.get("columns") or []) if isinstance(c, str) and c and c != self.column]
        self.columns = [self.column] + list(dict.fromkeys(extra))[:MAX_CHANNELS - 1]   # 첫 열 = 기준 열 (정렬·학습)
        self.stat_names = SERIES_STATS + tuple(f"{c}·{k}" for c in self.columns[1:] for k in EXTRA_STATS)

    def guard_root(self) -> str:                         # 작업 파일·내보내기를 두면 안 되는 곳
        return self.path

    def scan(self) -> tuple:
        """→ (이름 → 샘플, 이름 → 처음 정답(하위 폴더 이름)). 값 열을 못 읽는 샘플은 error만."""
        files, mode, _ = _series_files(self.path)
        samples = {}
        for n, f, _ in files:
            try:
                M = _series_matrix(n, f, self.columns)
                stats = _series_stats(M[0])
                for c, v in zip(self.columns[1:], M[1:]):
                    stats.update({f"{c}·{k}": float(getattr(v, k)()) for k in EXTRA_STATS})
                thumbs = [[round(float(x), 5) for x in _fit_length(v, THUMB, "interp")] for v in M]
                samples[n] = _sample(f, stats, thumbs[0], thumbs=thumbs if len(thumbs) > 1 else None)
            except DataError as e:
                samples[n] = _sample(f, error=e.issues[0].message)
        return samples, ({n: c for n, _, c in files} if mode == "folders" else {})

    def values(self, name: str, s: dict) -> np.ndarray:
        return _series_matrix(name, s["path"], [self.column])[0]

    def detail(self, name: str, s: dict) -> dict:
        M = _series_matrix(name, s["path"], self.columns)
        out = {"values": downsample(M[0]), "n": int(M.shape[1])}
        if len(self.columns) > 1:
            out["channels"] = [{"name": c, "values": downsample(v)} for c, v in zip(self.columns, M)]
        return out


class ImageSource:
    kind = "image_folder"
    key = staticmethod(_series_key_img)

    def __init__(self, src: dict):
        self.path = str(src["path"])
        self.photos = bool(src.get("photos"))         # 사진 작업: 빈 폴더로 시작해 화면이 찍은 사진을 넣음 (labeling.add_images)
        self.stat_names = IMAGE_STATS

    def guard_root(self) -> str:
        return self.path

    @staticmethod
    def _pil():
        try:
            from PIL import Image
            return Image
        except ImportError:
            raise _err("그림을 읽으려면 Pillow가 필요함", "명령창에서 pip install pillow 를 실행한 뒤 다시 여세요")

    def read(self, name: str, f) -> dict:
        """그림 하나 → 샘플 (요약값·썸네일). 못 읽으면 error만."""
        Image = self._pil()
        try:
            with Image.open(f) as im:
                w, h = im.size
                g = _gray01(im, 64, Image)
                t = _gray01(im, IMG_THUMB, Image)
            return _sample(f, {"mean": float(g.mean()), "std": float(g.std()), "min": float(g.min()),
                               "max": float(g.max()), "width": int(w), "height": int(h)},
                           [round(float(x), 3) for x in t.reshape(-1)], width=int(w), height=int(h))
        except Exception:
            return _sample(f, error=f"그림을 읽을 수 없음: {name}")

    def scan(self) -> tuple:
        self._pil()
        if self.photos:                               # 사진 작업: 비어 있어도 됨, 하위 폴더는 이름일 뿐 (정답은 작업 파일에)
            if not Path(self.path).is_dir():
                raise _err(f"사진 폴더를 찾을 수 없음: {self.path}", "작업 파일 옆의 '<작업 이름>_사진' 폴더를 작업 파일과 함께 두세요")
            return {n: self.read(n, f) for n, f, _ in image_files(self.path)}, {}
        files = image_files(self.path)
        if not files:
            raise _err(f"그림이 없음: {self.path}", "png·jpg·bmp·gif·tif·webp가 든 폴더를 고르세요")
        samples = {n: self.read(n, f) for n, f, _ in files}
        _, groups, _, _ = class_folders(self.path, lambda f: f.suffix.lower() in IMAGE_EXTS)   # 처음 정답: 클래스 폴더 (train·test 나눔은 합침)
        cls = {f: c for c, fs in groups.items() for f in fs}
        return samples, ({n: cls[f] for n, f, _ in files if f in cls} if len(groups) >= 2 else {})

    def detail(self, name: str, s: dict) -> dict:
        return {"image": True, "width": s.get("width"), "height": s.get("height"), "n": 0, "values": []}

    def file(self, s: dict) -> Path:
        return Path(s["path"])


class TableSource:
    kind = "table"

    def __init__(self, src: dict):
        self.path, self.id_col = str(src["path"]), (src.get("id_col") or None)
        self.stat_names: tuple = ()
        self.header: list = []
        self.rows: dict = {}
        self.row_no: dict = {}                           # 이름 → 데이터 행 번호 (머리글 다음 행 = 1, 화면에 보이는 번호)

    @staticmethod
    def key(s: str) -> str:
        return s.strip().lower()

    def guard_root(self) -> str:                         # 표는 데이터 파일 하나: 그 파일만 막음
        return self.path

    def scan(self) -> tuple:
        if not Path(self.path).is_file():
            raise _err(f"표 파일을 찾을 수 없음: {self.path}", "CSV 파일의 전체 경로를 넣으세요")
        names, rows = _read_table(self.path)
        if not rows:
            raise _err(f"표에 행이 없음: {self.path}", "한 행 = 샘플 하나인 CSV를 고르세요")
        nums = [c for c in _numeric_columns(names, rows) if c != self.id_col]
        if not nums:
            raise _err("숫자 열이 없음", "측정값이 숫자로 든 열이 있어야 합니다")
        if self.id_col and self.id_col not in names:
            raise _err(f"ID 열 '{self.id_col}'이(가) 없음", "표의 머리글에 있는 열을 고르세요")
        self.stat_names, self.header = tuple(nums), list(names)
        idx = {c: names.index(c) for c in nums}
        vals = np.full((len(rows), len(nums)), np.nan)
        samples, seen = {}, {}
        for r, (rn, cells) in enumerate(rows):
            if self.id_col:
                n = cells[names.index(self.id_col)].strip() if names.index(self.id_col) < len(cells) else ""
                if not n:
                    raise _err(f"{r + 1}행의 ID 칸이 비어 있음", "ID 열의 모든 칸을 채우거나 ID 열 없이 만드세요")
                if n in seen:
                    raise _err(f"ID '{n}'이(가) {seen[n]}행과 {r + 1}행에 겹침", "ID 열 값은 행마다 달라야 합니다")
                seen[n] = r + 1
            else:
                n = f"행 {r + 1}"
            self.rows[n] = (rn, cells)
            self.row_no[n] = r + 1
            bad = [c for c in nums if idx[c] >= len(cells) or _num(cells[idx[c]]) is None]
            if bad:
                samples[n] = _sample(error=f"{r + 1}행 '{bad[0]}' 칸이 숫자가 아님")
                continue
            vals[r] = [_num(cells[idx[c]]) for c in nums]
            samples[n] = _sample(stats={c: float(vals[r][j]) for j, c in enumerate(nums)}, row=rn)
        ok = ~np.isnan(vals).any(1)
        mu, sd = vals[ok].mean(0), vals[ok].std(0) + 1e-9   # 썸네일: 열마다 전체 기준 표준화한 막대
        for r, n in enumerate(samples):
            if samples[n]["stats"]:
                samples[n]["thumb"] = [round(float(x), 3) for x in (vals[r] - mu) / sd]
        return samples, {}

    def detail(self, name: str, s: dict) -> dict:
        rn, cells = self.rows[name]
        return {"row": {c: (cells[j] if j < len(cells) else "") for j, c in enumerate(self.header)}, "line": rn,
                "row_no": self.row_no.get(name), "n": 0, "values": []}

    def write_training(self, file: str, labels: dict) -> int:
        """정답 있는 행만: 숫자 열 + 마지막 열 label (studio CSV 불러오기 형식)."""
        idx = [self.header.index(c) for c in self.stat_names]
        with open(file, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(self.stat_names) + ["label"])
            for n, lab in labels.items():
                _, cells = self.rows[n]
                w.writerow([cells[j] for j in idx] + [lab])
        return len(labels)


class LongTableSource:
    """세로로 긴 표 한 파일 (CSV·엑셀, 한 행 = 한 시점): 샘플 번호 열(id_col)이 같은 행들이 샘플 하나. 값 열 = 채널.
    화면·요약값·썸네일은 시계열 폴더와 같고, 샘플 이름은 샘플 번호. 학습용으로는 같은 모양의 긴 표 (+ label 열)를 씀
    (studio ②의 '샘플 번호' 역할과 같은 모양)."""
    kind = "long_table"
    key = staticmethod(_series_key)

    def __init__(self, src: dict):
        self.path, self.column, self.id_col = str(src["path"]), str(src.get("column", "")), str(src.get("id_col") or "")
        extra = [str(c) for c in (src.get("columns") or []) if isinstance(c, str) and c and c != self.column]
        self.columns = [self.column] + list(dict.fromkeys(extra))[:MAX_CHANNELS - 1]
        self.stat_names = SERIES_STATS + tuple(f"{c}·{k}" for c in self.columns[1:] for k in EXTRA_STATS)
        self._cache = None

    def guard_root(self) -> str:
        return self.path

    def _groups(self) -> tuple:
        if self._cache is None:
            names, rows = _read_table(self.path)
            if self.id_col not in names:
                raise _err(f"샘플 번호 열 '{self.id_col}'이(가) 없음", "샘플 번호 열을 다시 고르세요")
            for c in self.columns:
                if c not in names:
                    raise _err(f"값 열 '{c}'이(가) 없음", "값 열을 다시 고르세요")
            gi, groups = names.index(self.id_col), {}
            for rn, r in rows:
                k = r[gi].strip() if gi < len(r) else ""
                if k:
                    groups.setdefault(k, []).append((rn, r))
            if not groups:
                raise _err(f"샘플 번호 열 '{self.id_col}'이(가) 모두 비어 있음", "샘플 번호 열을 다시 고르세요")
            self._cache = (names, groups)
        return self._cache

    def _matrix(self, name: str) -> np.ndarray:
        names, groups = self._groups()
        if name not in groups:
            raise _err(f"샘플 '{name}'이(가) 없음", "")
        return np.stack([_column_values(f"샘플 '{name}'", names, groups[name], c) for c in self.columns])

    def scan(self) -> tuple:
        self._cache = None
        _, groups = self._groups()
        samples = {}
        for n in groups:
            try:
                M = self._matrix(n)
                stats = _series_stats(M[0])
                for c, v in zip(self.columns[1:], M[1:]):
                    stats.update({f"{c}·{k}": float(getattr(v, k)()) for k in EXTRA_STATS})
                thumbs = [[round(float(x), 5) for x in _fit_length(v, THUMB, "interp")] for v in M]
                samples[n] = _sample(self.path, stats, thumbs[0], thumbs=thumbs if len(thumbs) > 1 else None)
            except DataError as e:
                samples[n] = _sample(self.path, error=e.issues[0].message)
        return samples, {}

    def values(self, name: str, s: dict) -> np.ndarray:
        return self._matrix(name)[0]

    def detail(self, name: str, s: dict) -> dict:
        M = self._matrix(name)
        out = {"values": downsample(M[0]), "n": int(M.shape[1])}
        if len(self.columns) > 1:
            out["channels"] = [{"name": c, "values": downsample(v)} for c, v in zip(self.columns, M)]
        return out

    def write_training(self, file: str, labels: dict) -> int:
        """정답 있는 샘플의 모든 행: 샘플 번호, 값 열들, label (② '샘플 번호' 역할로 읽는 모양)."""
        names, groups = self._groups()
        idx = [names.index(c) for c in self.columns]
        with open(file, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow([self.id_col] + self.columns + ["label"])
            for n, lab in labels.items():
                for _, cells in groups.get(n, []):
                    w.writerow([n] + [cells[j] if j < len(cells) else "" for j in idx] + [lab])
        return len(labels)


AUDIO_STATS = ("seconds", "peak_db", "rms_db", "quiet")


def _audio_key(s: str) -> str:
    """정답 표와 소리 이름 맞추기: 공백·대소문자·.wav 무시."""
    s = s.strip().lower()
    return s[:-4] if s.endswith(".wav") else s


class AudioSource:
    """소리 작업: 데이터 준비가 만든 8 kHz 16비트 모노 wav 토막 폴더 (설치형은 작업 파일 옆 '<작업 이름>_소리',
    웹은 브라우저 보관함). 토막은 화면이 바꿔 넣고(add_clips), 원본 소리 파일은 건드리지 않는다."""
    kind = "audio_folder"
    key = staticmethod(_audio_key)

    def __init__(self, src: dict):
        from blocklearning.audio import check_seconds
        self.path = str(src["path"])
        self.seconds = check_seconds(src.get("seconds") or 1.0)
        self.stat_names = AUDIO_STATS

    def guard_root(self) -> str:
        return self.path

    def read(self, name: str, f) -> dict:
        from blocklearning import audio as A
        try:
            x = A.read_clip(f)
        except (OSError, ValueError, MemoryError):
            return _sample(f, error=f"소리를 읽을 수 없음: {name}")
        if not len(x):
            return _sample(f, error=f"빈 소리: {name}")
        return _sample(f, A.clip_stats(x), A.thumb(x))

    def scan(self) -> tuple:
        from blocklearning.audio import audio_files
        if not Path(self.path).is_dir():
            raise _err(f"소리 폴더를 찾을 수 없음: {self.path}", "작업 파일 옆의 '<작업 이름>_소리' 폴더를 작업 파일과 함께 두세요")
        files, _ = audio_files(self.path)
        return {n: self.read(n, f) for n, f, _ in files}, {}     # 하위 폴더는 이름일 뿐 (정답은 작업 파일에)

    def detail(self, name: str, s: dict) -> dict:
        from blocklearning import audio as A
        return dict(A.view(A.read_clip(s["path"])), n=0, values=[])

    def clip(self, s: dict) -> tuple:
        from blocklearning import audio as A
        return A.SR, A.to_int16(A.read_clip(s["path"]))

    def file(self, s: dict) -> Path:
        return Path(s["path"])


KINDS = {"series_folder": SeriesSource, "image_folder": ImageSource, "table": TableSource, "audio_folder": AudioSource,
         "long_table": LongTableSource}


def make_source(src: dict):
    kind = src.get("kind")
    if kind not in KINDS:
        raise _err(f"이 작업실 버전에서는 못 여는 데이터 종류: {kind}", "시계열 폴더·세로로 긴 표·이미지 폴더·표(CSV)·소리 작업만 열 수 있습니다")
    return KINDS[kind](src)
