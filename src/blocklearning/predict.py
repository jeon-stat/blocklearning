"""새 데이터로 예측(추론): 학습 때와 같은 모양으로 읽고 같은 정규화를 해서 모델에 넣을 값을 만들고, 결과를 표·CSV로.

받는 데이터 (학습 데이터의 종류에 맞춰)
- CSV: 한 행 = 샘플 하나. 값 열은 학습 때와 같은 순서·개수, 정답 열은 있어도 없어도 됨 (있으면 맞았는지 표시)
- 그림 폴더: 그림 파일들 (하위 폴더 이름이 클래스 이름이면 그것을 정답으로 봄)
- 시계열 폴더: 샘플마다 CSV 하나 (학습 때와 같은 값 열·길이 맞추기)
- 직접 넣은 값: [[값, …], …] (표 데이터)
- 시계열 예측: 긴 시계열 CSV 하나 (한 행 = 한 시점) → 끝의 지난 L개로 그다음 H개
- 이상 탐지: 분류와 같은 모양 → 샘플마다 이상 점수와 판정 (학습 결과의 기준값으로)
"""
from __future__ import annotations

import io
import csv

import numpy as np

from blocklearning.data import (IMAGE_EXTS, MAX_ISSUES, DataError, Issue, _has_header, _missing, _num, _pixels01, _read_rows,
                           encode_row, has_text, image_files, read_series_folder)

MAX_ROWS = 20000           # 한 번에 예측하는 샘플 수 상한
SHOW_ROWS = 500            # 화면 표에 보이는 행 수 (CSV에는 전부)
PIC_ROWS = 60              # 화면 목록에 썸네일(입력 값)을 붙이는 행 수
THUMB_PX = 64              # 썸네일 그림의 한 변 상한 (넘으면 건너뛰어 뽑음)
THUMB_POINTS = 100         # 썸네일 선의 점 수 상한


def top_probs(out, classes, k: int = 5) -> list:
    """분류 출력(로짓) 한 줄 → softmax 확률 큰 순 k개 [{"name", "p"}] (같으면 앞 클래스 먼저). 웹 engine.js topProbs와 같은 식."""
    o = np.asarray(out, dtype=np.float64).reshape(-1)
    e = np.exp(o - o.max())
    p = e / e.sum()
    return [{"name": str(classes[j]), "p": round(float(p[j]), 6)} for j in np.argsort(-p, kind="stable")[:k]]


def thumb(d, xn) -> dict:
    """새 데이터 한 샘플(정규화한 값) → 목록 썸네일: 그림은 원래 값(한 변 THUMB_PX 이하로 건너뛰어 뽑음)과 그 크기,
    그 밖은 원래 값 (첫 채널, 점이 많으면 고르게 THUMB_POINTS개)."""
    raw = d.raw(np.asarray(xn, dtype=np.float64))
    if getattr(d, "audio", None):                           # 소리: 스펙트로그램 (멜 칸 × 시간 칸, 시간이 길면 건너뛰어 뽑음)
        H = int(d.audio["n_mels"])
        a = raw.reshape(H, -1)
        a = a[:, ::int(np.ceil(a.shape[1] / THUMB_PX))]
        return {"input": np.round(a.reshape(-1), 1).tolist(), "input_hw": [H, int(a.shape[1])]}
    if d.image:
        H, W = d.image
        a = raw.reshape(-1, H, W)
        s = int(np.ceil(max(H, W) / THUMB_PX))
        a = a[:, ::s, ::s]
        return {"input": np.round(a.reshape(-1), 3).tolist(), "input_hw": [int(a.shape[1]), int(a.shape[2])]}
    from blocklearning.data import channels_of
    v = raw.reshape(channels_of(d.length), -1)[0]
    if len(v) > THUMB_POINTS:
        v = v[np.round(np.linspace(0, len(v) - 1, THUMB_POINTS)).astype(int)]
    return {"input": np.round(v, 5).tolist()}


def new_label(d, new: dict, i: int):
    """새 데이터 i의 정답 (화면용, 샘플 따라가기의 label과 같은 꼴). 없으면 None."""
    labels, truth = new.get("labels"), new.get("truth")
    if d.task == "regression" and labels is not None:
        try:
            return float(labels[i])
        except ValueError:
            return labels[i]
    if labels is not None:
        return labels[i]
    if truth is None:
        return None
    t = truth[i]
    if d.task == "detection":
        return f"상자 {len(t)}개"
    if d.task == "forecast":
        return f"다음 {len(t)}개 (첫 값 {float(t[0]):.4g})"
    if d.task == "segmentation":
        from blocklearning.segment import states_text
        return states_text(np.asarray(t), d.classes)
    if d.task == "multi":
        from blocklearning.multi import label_text
        return label_text(t, d.n_out.heads)
    return None


def _err(msg: str, hint: str):
    return DataError([Issue(None, None, msg, hint)])


def read_new(d, b: dict) -> dict:
    """요청 → {"names": [...], "X": 정규화한 값 (n, 특징 수) float32, "labels": 정답 문자열 목록 또는 None}."""
    n_feat = int(d.X_train.shape[1])
    if b.get("example_new"):                                # 예시 데이터의 학습·시험에 쓰지 않은 10개
        from blocklearning.data import example_new
        e = example_new(d)
        Xn = ((np.asarray(e["X"], dtype=np.float64) - d.mean) / d.std).astype(np.float32)
        return {"names": e["names"], "X": Xn, "labels": e["labels"], "truth": e["truth"], "pcm": e.get("pcm")}
    pcm = recipe = truth = None
    if d.task == "forecast":
        if not b.get("path"):
            raise _err("시계열 예측은 긴 시계열 CSV로 예측함", "한 행 = 한 시점인 CSV를 고르세요 (학습 때와 같은 값 열)")
        names, X, labels = _read_forecast(d, str(b["path"]))
    elif b.get("rows") is not None and has_text((d.source or {}).get("inputs")) and             all(isinstance(r, (list, tuple)) and len(r) == len(d.source["inputs"]) for r in b["rows"]):
        spec, X = d.source["inputs"], []                       # 글자 열이 있는 표: 원래 열마다 한 칸 (글자는 그대로)
        for r in b["rows"]:
            vals, _, bad = encode_row(list(r), spec)
            if bad:
                raise DataError([bad])
            X.append(vals)
        X = np.asarray(X, dtype=np.float64)
        names, labels = [f"입력 {i + 1}" for i in range(len(X))], None
    elif b.get("rows") is not None:
        rows = b["rows"]
        try:
            X = np.asarray(rows, dtype=np.float64).reshape(len(rows), -1)
        except (TypeError, ValueError):
            raise _err("넣은 값 중 숫자가 아닌 것이 있음", "칸마다 숫자를 넣으세요") from None
        if X.shape[1] != n_feat:
            raise _err(f"값이 {X.shape[1]}개 (모델은 {n_feat}개)", "칸을 모두 채우세요")
        names, labels = [f"입력 {i + 1}" for i in range(len(X))], None
    elif b.get("clips") is not None or b.get("audio_folder"):     # 소리: 녹음한 토막 · 소리 폴더 (학습 때와 같은 길이·로그 멜)
        if not d.audio:
            raise _err("이 모델은 소리로 학습하지 않았음", "학습 때와 같은 모양의 데이터로 추론하세요")
        from blocklearning import audio as A
        sec = float(d.audio["seconds"])
        if b.get("clips") is not None:
            names, X, pcm = A.read_clips(b["clips"], sec)
            labels = None
        else:
            names, X, pcm, labels = A.read_predict_folder(str(b["audio_folder"]), sec, d.classes)
        X = X.astype(np.float64)
    elif b.get("images") is not None:                           # 그림 바이트 (base64): ⑤ [그려서 추론]의 그림판 (draw.js) 등
        names, X, labels = _read_b64_images(d, b["images"])
    elif b.get("folder"):
        names, X, labels = _read_images(d, str(b["folder"]))
    elif b.get("series_folder"):
        src = d.source
        if not src.get("series_folder"):
            raise _err("이 모델은 시계열 폴더로 학습하지 않았음", "학습 때와 같은 모양의 CSV로 예측하세요")
        names, X, labels, mode = read_series_folder(str(b["series_folder"]), src["column"], int(src["length"]),
                                                    src.get("resample", "interp"))
        if mode != "folders":
            labels = None
    elif b.get("path") and d.task == "segmentation":            # 구간 분할: 긴 CSV를 학습 때 창 길이로 잘라 창마다 (상태 열이 있으면 정답)
        names, X, truth, recipe = _read_csv_recipe(d, str(b["path"]), _read_segment_csv)
        labels = None
    elif b.get("path"):
        names, X, labels, recipe = _read_csv_recipe(d, str(b["path"]))
    else:
        raise _err("예측할 데이터가 없음", "CSV 파일이나 폴더를 고르세요")
    if not len(X):
        raise _err("예측할 샘플이 없음", "샘플이 한 행(또는 파일 하나)에 하나씩 있는지 확인하세요")
    if len(X) > MAX_ROWS:
        raise _err(f"샘플이 {len(X):,}개 (한 번에 {MAX_ROWS:,}개까지)", "나눠서 예측하세요")
    if not np.all(np.isfinite(X)):
        raise _err("빈 칸이나 숫자가 아닌 값이 있음", "값을 확인하세요")
    Xn = ((X - d.mean) / d.std).astype(np.float32)
    if labels is not None:
        labels = [str(v) for v in labels]
    out = {"names": list(names), "X": Xn, "labels": labels, "pcm": pcm}
    if truth is not None:
        out["truth"] = truth
    if recipe:
        out["recipe"] = recipe
    return out


def _read_csv_recipe(d, path: str, reader=None) -> tuple:
    """표 다듬기 결과로 학습했으면 원본 모양 파일에 같은 단계를 먼저 (tablework.for_predict) → reader(기본 _read_csv) + 적용 정보."""
    reader = reader or _read_csv
    recipe = (d.source or {}).get("tablework")
    if not recipe:
        return (*reader(d, path), None)
    from blocklearning import tablework
    import os
    p, info = tablework.for_predict(recipe, path, need=_needed_cols(d))
    try:
        names, X, labels = reader(d, p)
        if info and p != path and reader is _read_csv:
            names = _sample_names(recipe, p, names)
        return names, X, labels, info
    finally:
        if p != path:
            try:
                os.remove(p)
            except OSError:
                pass


def _sample_names(recipe: dict, path: str, names: list) -> list:
    """표 다듬기 결과에 샘플 번호 열(요약 뒤에는 보통 열로 남음)이 있으면 행 이름 = 그 값 (겹치거나 수가 다르면 그대로)."""
    from blocklearning import tablework
    key = tablework._follow(recipe.get("group"), recipe.get("steps") or [])
    try:
        t = tablework.read(path)
    except Exception:
        return names
    if not key or key not in t.names:
        return names
    col = [str(v) for v in t.col(key)]
    return col if len(col) == len(names) and len(set(col)) == len(col) and all(col) else names


def _needed_cols(d) -> list:
    """CSV로 학습한 모델이 새 파일에서 이름으로 찾는 열 (입력 열·샘플 번호 열·값 열)."""
    src = d.source or {}
    cols = list(src.get("columns") or [])
    out = [x["name"] for x in src.get("inputs") or [] if isinstance(x, dict) and x.get("name")]
    out += list(src.get("values") or []) + list(src.get("channel_names") or [])
    g = src.get("group")
    if g is not None and g < len(cols):
        out.append(cols[g])
    return list(dict.fromkeys(out))


def _read_forecast(d, path: str) -> tuple:
    """긴 시계열 CSV → 끝의 지난 L개 (창 하나). 값 열은 학습 때 이름이 있으면 그것, 없으면 마지막 숫자 열."""
    from pathlib import Path
    from blocklearning.data import _column_values, _numeric_columns, _read_table
    names, rows = _read_table(path)
    nums = _numeric_columns(names, rows)
    if not nums:
        raise _err("숫자 열이 없음", "한 행 = 한 시점, 열 = 측정값인 CSV를 고르세요")
    col = d.extra.get("column") if d.extra.get("column") in nums else nums[-1]
    v = _column_values(Path(path).name, names, rows, col)
    L = int(d.length)
    if len(v) < L:
        raise _err(f"값이 {len(v)}개 (모델은 지난 {L}개를 봄)", f"'{col}' 열에 값이 {L}개 이상 있는 CSV를 고르세요")
    x = v[-L:]
    if d.extra.get("calendar"):                             # 시각·요일 채널로 학습한 모델: 이 CSV에도 시각 열이 있어야 함
        from blocklearning.forecast import calendar, find_times
        tcol, t = find_times(names, rows, nums)
        cal, cn = calendar(t[-L:]) if t is not None else (None, [])
        if cal is None or cn != list(d.extra["calendar"]):
            raise _err("시각 열이 없거나 간격이 학습 때와 다름", "학습 때처럼 날짜·시각 열이 있는 CSV를 고르세요 (예: 2018-01-01 00:00)")
        x = np.concatenate([x, cal.ravel()])
    return [f"'{col}' 끝 다음"], x[None], None


def _read_csv(d, path: str) -> tuple:
    """새 데이터 CSV → (행 이름, 원래 값, 정답 또는 None). CSV로 학습했으면 학습 때 열 역할을 그대로 씀:
    머리글의 열 이름으로 맞추거나, 학습 CSV와 열 수가 같으면(정답 열은 빼도 됨) 같은 자리의 열을 씀.
    빈 칸은 학습 때처럼 채우고, 글자 열은 같은 0/1 칸으로 바꿈. 입력 열만 있는 CSV도 받음."""
    src = d.source or {}
    numbered = _read_rows(path, src.get("sheet"))           # 엑셀: 학습 때와 같은 이름의 시트 (없으면 내용이 가장 큰 시트)
    if not numbered:
        raise _err("파일이 비어 있음", "샘플이 한 행에 하나씩 있는 CSV를 고르세요")
    if src.get("group") is not None:                       # 세로로 긴 시계열로 학습: 같은 모양 (샘플 번호 열로 묶음)
        return _read_long_csv(src, numbered)
    spec = src.get("inputs")
    if not spec:
        return _read_csv_values(d, numbered)
    orig = list(src.get("columns") or [])
    tg = [int(t) for t in (src.get("targets") or [src.get("label_col")]) if t is not None]
    first, ncol = numbered[0][1], len(numbered[0][1])
    header = False
    if all(s["name"] in first for s in spec) and len(set(first)) == len(first):     # 머리글의 열 이름으로 맞춤 (순서가 달라도 됨)
        header = True
        pick = [first.index(s["name"]) for s in spec]
        tname = orig[tg[0]] if len(tg) == 1 and tg[0] < len(orig) else None
        lab = first.index(tname) if tname in first else None
    else:
        header = _has_header(numbered)
        if orig and ncol == len(orig):                         # 학습 CSV와 같은 모양 (정답 열 포함)
            pick, lab = [s["col"] for s in spec], (tg[0] if len(tg) == 1 else None)
        elif orig and tg and ncol == len(orig) - len(tg):      # 정답 열만 뺀 모양
            pick, lab = [s["col"] - sum(t < s["col"] for t in tg) for s in spec], None
        elif ncol == len(spec):                                # 입력 열만
            pick, lab = list(range(ncol)), None
        elif ncol == len(spec) + 1:                            # 입력 열 + 마지막 열 정답
            pick, lab = list(range(len(spec))), ncol - 1
        else:
            n_all = f"학습 CSV와 같은 열 {len(orig)}개(정답 열은 빼도 됨)나 " if orig else ""
            raise _err(f"열이 {ncol}개 (학습 CSV는 {len(orig) or len(spec)}개, 그중 입력 {len(spec)}개)",
                       f"{n_all}입력 열 {len(spec)}개만 있는 CSV를 고르세요")
    issues, X, labels, names = [], [], [], []
    for rn, r in (numbered[1:] if header else numbered):
        if len(r) != ncol:
            issues.append(Issue(rn, None, f"{rn}행: 칸 수가 {len(r)}개 (다른 행은 {ncol}개)", "빠지거나 남는 쉼표가 있는지 확인하세요"))
        else:
            vals, _, bad = encode_row([r[k] for k in pick], spec, rn)
            if bad:
                issues.append(bad)
            else:
                X.append(vals)
                labels.append("" if lab is None or _missing(r[lab]) else r[lab])
                names.append(f"{rn}행")
        if len(issues) >= MAX_ISSUES:
            break
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    if d.image and len(X) and X.max() > 1:                   # 픽셀 0–255 → 0–1 (학습 때처럼)
        X = X / (255.0 if X.max() <= 255 else X.max())
    return names, X, (labels if lab is not None and any(labels) else None)


def _read_long_csv(src: dict, numbered: list) -> tuple:
    """세로로 긴 시계열 (한 행 = 한 시점) → (샘플 번호, 값, 정답 또는 None). 머리글의 열 이름으로 샘플 번호·값 열을 찾고,
    머리글이 없으면 학습 CSV와 같은 자리. 길이는 학습 때 길이로 맞춤 (data.long_samples)."""
    from blocklearning.data import long_samples
    cols, values = list(src.get("columns") or []), list(src.get("values") or [])
    gname = cols[src["group"]]
    lname = cols[src["label_col"]] if src.get("label_col") is not None else None
    first = numbered[0][1]
    if gname in first and all(v in first for v in values):
        names, rows = first, numbered[1:]
    elif len(first) == len(cols):
        names, rows = cols, numbered[1:] if _has_header(numbered) else numbered
    else:
        raise _err(f"샘플 번호 열 '{gname}'이나 값 열({', '.join(values)})을 찾지 못함",
                   "학습 때처럼 한 행이 한 시점이고, 같은 열 이름의 머리글이 있는 CSV·엑셀을 고르세요")
    lab = names.index(lname) if lname in names else None
    ids, X, labels, _ = long_samples(rows, names, names.index(gname), [names.index(v) for v in values], lab, src.get("length"))
    return [str(k) for k in ids], X, (labels if labels and any(labels) else None)


def _read_segment_csv(d, path: str) -> tuple:
    """구간 분할 모델: 긴 CSV (한 행 = 한 시점) → (창 이름, 창 값 (n, C·L), 시점마다 정답 (n, L) 또는 None).
    학습(segment.load_segment_csv)처럼 기록 번호 열이 있으면 기록마다, 겹치지 않게 L씩 자르고 끝에 맞춘 창을 하나 더.
    값 열은 머리글의 이름으로 (없으면 학습 CSV와 같은 자리), 상태 열이 있으면 그 상태가 정답 (모르는 상태·빈 칸은 정답 없음)."""
    from blocklearning.data import _column_values
    src = d.source or {}
    numbered = _read_rows(path, src.get("sheet"))
    if not numbered:
        raise _err("파일이 비어 있음", "한 행 = 한 시점인 CSV를 고르세요")
    cols, chans = list(src.get("columns") or []), list(src.get("channel_names") or [])
    if not chans:
        raise _err("이 모델은 CSV로 학습하지 않았음", "예시 데이터로 추론하세요")
    g = src.get("group")
    gname = cols[g] if g is not None and g < len(cols) else None
    sname = cols[src["label_col"]] if src.get("label_col") is not None and src["label_col"] < len(cols) else None
    first = numbered[0][1]
    if all(c in first for c in chans):
        names, rows = first, numbered[1:]
    elif cols and len(first) == len(cols):
        names, rows = cols, numbered[1:] if _has_header(numbered) else numbered
    else:
        miss = [c for c in chans if c not in first]
        raise _err(f"값 열 {', '.join(repr(c) for c in miss[:5])}이(가) 없음",
                   "학습 때처럼 한 행이 한 시점이고, 같은 열 이름의 머리글이 있는 CSV·엑셀을 고르세요")
    if gname is not None and gname not in names:
        raise _err(f"기록 번호 열 '{gname}'이(가) 없음", "학습 때와 같은 기록 번호 열이 있는 CSV를 고르세요")
    L = int(src.get("length") or d.length)
    gj = names.index(gname) if gname is not None else None
    sj = names.index(sname) if sname in names else None
    runs: dict = {}
    for rn, r in rows:
        runs.setdefault("" if gj is None else (r[gj] if gj < len(r) else "").strip(), []).append((rn, r))
    idx = {str(c): k for k, c in enumerate(d.classes)}
    out_n, Xs, Ts, short = [], [], [], []
    base = path.replace("\\", "/").split("/")[-1]
    for key, rs in runs.items():
        if len(rs) < L:
            short.append(key)
            continue
        V = np.stack([_column_values(f"{base} {key}".strip(), names, rs, c) for c in chans])
        y = None if sj is None else np.asarray([idx.get((r[sj] if sj < len(r) else "").strip(), -1) for _, r in rs], dtype=np.int64)
        starts = list(range(0, len(rs) - L + 1, L))
        if len(rs) % L:
            starts.append(len(rs) - L)
        for a in starts:
            out_n.append(f"{key} · {a + 1}–{a + L}" if key else f"{a + 1}–{a + L}")
            Xs.append(np.concatenate([V[c, a:a + L] for c in range(len(chans))]))
            Ts.append(None if y is None else y[a:a + L])
    if not Xs:
        raise _err(f"시점이 {L}개보다 짧음" + (f" (기록 {len(short)}개 모두)" if gj is not None else ""),
                   f"이 모델은 {L}개 시점씩 보고 나눔: 더 긴 기록을 넣으세요")
    truth = None
    if sj is not None and any((t >= 0).any() for t in Ts):
        truth = np.stack(Ts)
    return out_n, np.stack(Xs), truth


def _read_csv_values(d, numbered: list) -> tuple:
    """CSV가 아닌 것(예시·시계열 폴더)으로 학습한 모델: 값 열(과 정답 열 하나)만 있는 CSV."""
    n_feat = int(d.X_train.shape[1])
    ncol = len(numbered[0][1])
    if ncol == n_feat:
        lc = None
    elif ncol == n_feat + 1:
        lc = ncol - 1
    else:
        raise _err(f"열이 {ncol}개 (학습은 값 열 {n_feat}개)",
                   f"train 데이터와 같은 값 열 {n_feat}개 (정답 열은 있어도 없어도 됨)로 맞추세요")
    feats = [j for j in range(ncol) if j != lc]
    first = numbered[0][1]
    if any(first[j] and _num(first[j]) is None for j in feats) or (lc is not None and len(numbered) > 1 and
                                                                   _num(first[lc]) is None and
                                                                   _num(numbered[1][1][lc]) is not None):
        numbered = numbered[1:]                              # 머리글
    issues, X, labels, names = [], [], [], []
    for rn, r in numbered:
        if len(r) != ncol:
            issues.append(Issue(rn, None, f"{rn}행: 칸 수가 {len(r)}개 (다른 행은 {ncol}개)", "빠지거나 남는 쉼표가 있는지 확인하세요"))
        else:
            vals = [_num(r[j]) for j in feats]
            bad = [j for j, v in zip(feats, vals) if v is None]
            if bad:
                issues.append(Issue(rn, bad[0] + 1, f"{rn}행 {bad[0] + 1}열 '{r[bad[0]][:20]}'은(는) 숫자가 아님", "값 열에는 숫자만 있어야 합니다"))
            else:
                X.append(vals)
                labels.append(r[lc] if lc is not None else "")
                names.append(f"{rn}행")
        if len(issues) >= MAX_ISSUES:
            break
    if issues:
        raise DataError(issues[:MAX_ISSUES])
    X = np.asarray(X, dtype=np.float64)
    if d.image and len(X) and X.max() > 1:                   # 픽셀 0–255 → 0–1 (학습 때처럼)
        X = X / (255.0 if X.max() <= 255 else X.max())
    has_label = lc is not None and any(labels)
    return names, X, (labels if has_label else None)


def _image_row(im, H: int, W: int, color: bool, Image) -> np.ndarray:
    """그림 하나 → 학습 때와 같은 값 한 줄: 컬러 모델은 RGB (채널이 먼저), 흑백은 투명한 곳을 흰색으로 채운 흑백, 0–1."""
    if color:
        return _pixels01(im, H, Image, True)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return np.asarray(im.convert("L").resize((W, H)), dtype=np.float64).reshape(-1) / 255.0


MAX_B64_IMAGES = 50        # images로 한 번에 받는 그림 수
MAX_B64_BYTES = 8_000_000  # 그림 하나의 바이트 상한


def _read_b64_images(d, items) -> tuple:
    """[{name, data: base64 그림 바이트 (png·jpg·pgm 등)}] → (이름, 원래 값, None). 그림 폴더와 같은 규칙 (_image_row)."""
    import base64
    import binascii
    if not d.image:
        raise _err("이 모델은 그림으로 학습하지 않았음", "학습 때와 같은 모양의 데이터로 추론하세요")
    if not isinstance(items, list) or not items:
        raise _err("추론할 그림이 없음", "그림을 그리거나 고르세요")
    if len(items) > MAX_B64_IMAGES:
        raise _err(f"그림이 {len(items)}개 (한 번에 {MAX_B64_IMAGES}개까지)", "나눠서 추론하세요")
    from PIL import Image
    H, W = d.image
    color = getattr(d.length, "channels", 1) == 3
    names, X = [], []
    for i, it in enumerate(items):
        name = str((it or {}).get("name") or f"그림 {i + 1}")[:200]
        try:
            raw = base64.b64decode(str((it or {}).get("data") or ""), validate=True)
            if not raw or len(raw) > MAX_B64_BYTES:
                raise ValueError(len(raw))
            with Image.open(io.BytesIO(raw)) as im:
                X.append(_image_row(im, H, W, color, Image))
        except (binascii.Error, ValueError, OSError):
            raise _err(f"그림을 읽을 수 없음: {name}", "다시 그리거나 png·jpg 그림을 고르세요") from None
        names.append(name)
    return names, np.asarray(X, dtype=np.float64), None


def _read_images(d, folder: str) -> tuple:
    if not d.image:
        raise _err("이 모델은 그림으로 학습하지 않았음", "학습 때와 같은 모양의 CSV로 예측하세요")
    H, W = d.image
    color = getattr(d.length, "channels", 1) == 3
    try:
        from PIL import Image
    except ImportError:
        raise _err("그림을 읽으려면 Pillow가 필요함", "명령창에서 pip install pillow") from None
    files = image_files(folder)
    if not files:
        raise _err("폴더에 그림이 없음", f"{', '.join(IMAGE_EXTS)} 파일이 든 폴더를 고르세요")
    classes = {str(c) for c in d.classes} if d.task == "classification" else set()
    X, names, labels, issues = [], [], [], []
    for name, f, sub in files:
        try:
            with Image.open(f) as im:
                X.append(_image_row(im, H, W, color, Image))
                names.append(name)
                labels.append(sub)
        except Exception:
            issues.append(Issue(None, None, f"그림을 읽을 수 없음: {name}", "깨진 파일이면 지우거나 다시 저장하세요"))
            if len(issues) >= MAX_ISSUES:
                break
    if issues:
        raise DataError(issues)
    known = labels and all(s is not None and s in classes for s in labels)
    return names, np.asarray(X), (labels if known else None)


SHOW_PICS = 24             # 탐지: 화면에 그림으로 보이는 수


def _table_det(d, names: list, out: np.ndarray, X, truth=None) -> dict:
    """탐지: 그림마다 찾은 상자 (점수 0.5 이상). CSV는 상자마다 한 줄, 위치는 그림 크기에 대한 0–1 비율 (왼쪽 위 기준)."""
    from blocklearning.detect import SHOW_SCORE, decode
    G, K = d.n_out.grid, d.n_out.n_cls
    cls = [str(c) for c in d.classes]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["그림", "클래스", "점수", "x", "y", "너비", "높이"])
    rows, counts = [], {c: 0 for c in cls}
    for i, nm in enumerate(names):
        bs = decode(out[i], G, K, SHOW_SCORE)
        for b in bs:
            counts[cls[b[0]]] += 1
            w.writerow([nm, cls[b[0]]] + [f"{v:.4f}" for v in b[1:]])
        if not bs:
            w.writerow([nm, "", "", "", "", "", ""])
        if i < SHOW_ROWS:
            rows.append({"name": nm, "boxes": [[int(b[0])] + [round(float(v), 4) for v in b[1:]] for b in bs]})
    pics = [] if X is None else [{"name": names[i], "values": np.round(d.raw(np.asarray(X[i], dtype=np.float64)), 3).tolist(),
                                  "truth": truth[i] if truth is not None else None} for i in range(min(SHOW_PICS, len(names)))]
    n_boxes = sum(counts.values())
    summary = {"n": len(names), "task": "detection", "counts": counts, "n_boxes": n_boxes, "score": SHOW_SCORE,
               "no_box": sum(1 for r in rows if not r["boxes"])}
    return {"summary": summary, "rows": rows, "shown": min(len(names), SHOW_ROWS), "csv": "\ufeff" + buf.getvalue(),
            "has_label": False, "pics": pics}


def _table_fc_many(d, names, out: np.ndarray, X, truth) -> dict:
    """예측 (예시 새 데이터): 창마다 다음 H개와 실제 값, 평균 오차."""
    truth = np.asarray(truth, dtype=np.float64)
    from blocklearning.forecast import history
    hist = history(d, X)
    err = np.abs(out - truth)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["창", "몇 칸 뒤", "예측", "실제"])
    for i, nm in enumerate(names):
        for k in range(out.shape[1]):
            w.writerow([nm, k + 1, f"{out[i, k]:.6g}", f"{truth[i, k]:.6g}"])
    rows = [{"name": nm, "mae": float(err[i].mean()), "history": np.round(hist[i], 5).tolist(), "pred": np.round(out[i], 5).tolist(),
             "y": np.round(truth[i], 5).tolist()} for i, nm in enumerate(names)]
    summary = {"n": len(names), "task": "forecast", "many": True, "column": d.extra.get("column"), "mae": float(err.mean()),
               "horizon": int(out.shape[1])}
    return {"summary": summary, "rows": rows, "shown": len(rows), "csv": "﻿" + buf.getvalue(), "has_label": True}


def _table_fc(d, out: np.ndarray, X) -> dict:
    """예측: 다음 H개 (칸마다 한 줄) + 그림용 지난 값."""
    pred = out[0]
    from blocklearning.forecast import history
    hist = history(d, X[0])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["몇 칸 뒤", "예측"])
    rows = []
    for k, v in enumerate(pred, 1):
        w.writerow([k, f"{v:.6g}"])
        rows.append({"name": f"{k}칸 뒤", "pred": float(v)})
    summary = {"n": len(pred), "task": "forecast", "column": d.extra.get("column"), "history": np.round(hist, 5).tolist(),
               "pred": np.round(pred, 5).tolist(), "mean": float(pred.mean()), "range": [float(pred.min()), float(pred.max())]}
    return {"summary": summary, "rows": rows, "shown": len(rows), "csv": "\ufeff" + buf.getvalue(), "has_label": False}


def _table_ae(d, names: list, out: np.ndarray, labels, X, results) -> dict:
    """이상 탐지: 샘플마다 이상 점수, 학습 결과의 기준값보다 크면 이상. 정답이 있으면 (정상 이름이 아니면 이상) 맞았는지."""
    from blocklearning.anomaly import scores
    s = scores(out, np.asarray(X, dtype=np.float64))
    th = (results or {}).get("threshold")
    normal = d.extra["normal"]
    truth = None if labels is None else [str(v) != str(normal) for v in labels]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["샘플", "이상 점수", "판정"] + (["정답", "맞음"] if labels else []))
    rows = []
    for i, nm in enumerate(names):
        ab = None if th is None else bool(s[i] > th)
        ok = None if truth is None or ab is None else ab == truth[i]
        w.writerow([nm, f"{s[i]:.6g}", "" if ab is None else ("이상" if ab else "정상")] +
                   ([labels[i], "O" if ok else "X"] if labels else []))
        if i < SHOW_ROWS:
            rows.append({"name": nm, "score": float(s[i]), "anomaly": ab, "label": None if labels is None else labels[i], "ok": ok})
    summary = {"n": len(names), "task": "anomaly", "threshold": th, "normal": normal, "mean": float(s.mean())}
    if th is not None:
        summary["counts"] = {"정상": int((s <= th).sum()), "이상": int((s > th).sum())}
        if truth is not None:
            summary["accuracy"] = float(np.mean([(s[i] > th) == truth[i] for i in range(len(names))]))
    return {"summary": summary, "rows": rows, "shown": min(len(names), SHOW_ROWS), "csv": "\ufeff" + buf.getvalue(),
            "has_label": labels is not None}


def table(d, names: list, out: np.ndarray, labels, X=None, results=None, truth=None) -> dict:
    """모델 출력 (n, n_out) → 화면 표·요약·CSV 글자. X: 정규화한 입력 (탐지면 그림으로 보여 줌, 이상 탐지는 점수에, 분류·회귀는 썸네일).
    results: 학습 결과 (이상 탐지의 기준값). 행마다 index(새 데이터 번호: 그 샘플의 추론 과정을 볼 때 씀) — 시계열 예측 파일 하나는 빼고."""
    if d.task == "forecast" and truth is None:
        return _table_fc(d, np.asarray(out, dtype=np.float64).reshape(len(names), -1), X)
    r = _table(d, names, out, labels, X, results, truth)
    for i, row in enumerate(r["rows"]):
        row["index"] = i
    return r


def _table(d, names: list, out: np.ndarray, labels, X=None, results=None, truth=None) -> dict:
    if d.task == "segmentation":
        from blocklearning import segment
        return segment.table(d, names, out, truth)
    out = np.asarray(out, dtype=np.float64).reshape(len(names), -1)
    if d.task == "multi":
        from blocklearning import multi
        return multi.table(d, names, out, truth)
    if d.task == "detection":
        return _table_det(d, names, out, X, truth)
    if d.task == "forecast":
        return _table_fc_many(d, names, out, X, truth)
    if d.task == "anomaly":
        return _table_ae(d, names, out, labels, X, results)
    cls = d.task == "classification"
    rows, summary = [], {"n": len(names), "task": d.task}
    buf = io.StringIO()
    w = csv.writer(buf)
    if cls:
        names_c = [str(c) for c in d.classes]
        e = np.exp(out - out.max(1, keepdims=True))
        prob = e / e.sum(1, keepdims=True)
        pred = prob.argmax(1)
        w.writerow(["샘플", "예측", "확신도"] + [f"확률_{c}" for c in names_c] + (["정답", "맞음"] if labels else []))
        for i, nm in enumerate(names):
            p = names_c[pred[i]]
            ok = None if labels is None else (labels[i] == p)
            w.writerow([nm, p, f"{prob[i, pred[i]]:.4f}"] + [f"{v:.4f}" for v in prob[i]] +
                       ([labels[i], "O" if ok else "X"] if labels else []))
            if i < SHOW_ROWS:
                rows.append({"name": nm, "pred": p, "conf": float(prob[i, pred[i]]),
                             "label": None if labels is None else labels[i], "ok": ok, "probs": top_probs(out[i], names_c, 3)})
        summary["counts"] = {c: int((pred == k).sum()) for k, c in enumerate(names_c)}
        if labels is not None:
            summary["accuracy"] = float(np.mean([labels[i] == names_c[pred[i]] for i in range(len(names))]))
        summary["low_conf"] = int((prob.max(1) < 0.6).sum())
    else:
        pred = out[:, 0]
        w.writerow(["샘플", "예측"] + (["정답", "오차"] if labels else []))
        ys = None
        if labels is not None:
            try:
                ys = np.asarray([float(v) for v in labels])
            except ValueError:
                labels = None
        for i, nm in enumerate(names):
            w.writerow([nm, f"{pred[i]:.6g}"] + ([labels[i], f"{pred[i] - ys[i]:.6g}"] if labels is not None else []))
            if i < SHOW_ROWS:
                rows.append({"name": nm, "pred": float(pred[i]), "label": None if ys is None else float(ys[i]),
                             "err": None if ys is None else float(pred[i] - ys[i])})
        summary["mean"] = float(pred.mean())
        summary["range"] = [float(pred.min()), float(pred.max())]
        if ys is not None:
            summary["mae"] = float(np.mean(np.abs(pred - ys)))
    if X is not None:                                       # 목록 썸네일: 앞쪽 PIC_ROWS개만
        for i, row in enumerate(rows[:PIC_ROWS]):
            row.update(thumb(d, X[i]))
    return {"summary": summary, "rows": rows, "shown": min(len(names), SHOW_ROWS), "csv": "﻿" + buf.getvalue(),
            "has_label": labels is not None}


def new_data_kinds(d) -> list:
    """이 모델에 넣을 수 있는 새 데이터 종류 (화면이 단추를 고름): series(시계열 폴더) · folder(그림 폴더) · csv · rows(직접)."""
    if d.task == "detection":
        return ["example", "folder"] if (d.source or {}).get("example") else ["folder"]
    if d.task == "generation":                              # 생성은 새 데이터를 넣지 않음 (④ 결과에서 새 샘플을 만듦)
        return []
    ex = ["example"] if (d.source or {}).get("example") else []   # 예시 데이터: 학습·시험에 쓰지 않은 10개
    if d.task == "forecast":
        return ex + ["csv"]
    if d.task == "segmentation":                            # CSV로 학습: 같은 모양의 긴 CSV
        return ex + (["csv"] if (d.source or {}).get("channel_names") else [])
    if d.task == "multi":                                   # 정답 열이 여럿인 CSV는 ② 역할 표가 생기면
        return ex + (["rows"] if _n_inputs(d) <= 40 else [])
    if d.audio:                                             # 소리: 녹음 (브라우저 마이크) · 소리 폴더
        return ex + ["mic", "audio"]
    if d.source.get("series_folder"):
        return ex + ["series", "csv"]
    if d.image:                                             # 그림 분류: 그림판에 그려서 (draw)
        return ex + (["draw"] if d.task == "classification" else []) + ["folder", "csv"]
    return ex + (["csv", "rows"] if _n_inputs(d) <= 40 else ["csv"])


def _n_inputs(d) -> int:
    """직접 넣을 칸 수: 글자 열이 있으면 원래 열 수 (0/1 칸으로 나누기 전), 아니면 값 수."""
    inputs = (d.source or {}).get("inputs")
    return len(inputs) if has_text(inputs) else int(d.X_train.shape[1])
