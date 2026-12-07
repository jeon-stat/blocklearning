"""표 다듬기 (데이터 준비): CSV·엑셀을 열어 할 일을 단계(레시피)로 쌓아 가공하고 새 CSV로 저장한다.

원본은 바꾸지 않는다. 레시피는 JSON으로 저장할 수 있고 열을 이름으로 가리키므로, 같은 레시피를 나중에 새 파일
(⑤ 추론 등)에 다시 적용할 수 있다. 설치형·웹(Pyodide) 공통이라 pandas는 쓰지 않는다.

표는 열 단위(Table: 열 이름 + 열마다 글자 목록)로 다룬다. 단계는 건드린 열만 새로 만들고 나머지 열은 앞 표와
함께 쓰므로 단계를 여러 번 적용해도 복사가 적다 (행을 빼거나 정렬하는 단계만 모든 열을 새로 만듦).
값은 모두 글자 그대로 두고, 숫자 판단은 data._num (1,234 같은 천 단위 쉼표 포함).

레시피: {"version": 1, "source": 경로, "sheet": 시트|None, "group": 샘플 번호 열 이름|None, "state": 상태 열 이름|None,
        "steps": [단계...]} (저장한 파일에는 source_rel: 레시피 파일 기준 원본 경로도)
단계 (op):
  drop_cols {cols}                        열 빼기
  rename    {col, to}                     이름 바꾸기 (이미 있는 이름이면 오류)
  fill      {col|cols, how, value?}       빈 칸 채우기: prev(앞 값)·next(뒤 값)·interp(숫자 열 보간, 양 끝은 가까운 값)·
                                          value(정한 값)·drop_rows(그 행 빼기). group이 있으면 앞·뒤·보간은 샘플 안에서만
                                          (per_sample: false면 표 전체로).
  replace   {col|cols, from: [값...], to} 값 바꾸기 (정확히 같은 값만, 빈 칸은 "")
  filter    {col, cmp, value?, keep}      행 고르기: = != < <= > >= (값이 숫자면 숫자로, 아니면 글자로) · empty · not_empty.
                                          keep=True면 맞는 행만 남기고, False면 맞는 행을 뺌.
  sort      {by: [{col, desc}]}           정렬 (안정 정렬, 숫자 칸은 숫자로 → 글자 칸 → 빈 칸은 늘 맨 뒤)
  formula   {to, expr}                    식으로 열 만들기 (같은 이름이 있으면 덮어씀). 식은 tablexpr (eval 없음),
                                          lag·rolling_mean 같은 함수는 샘플 안에서.
  summarize {by?, aggs: [{col, how, as?}], counts?: [{col, value, as?}]}
                                          샘플마다 한 행 (by = 샘플 번호 열, 없으면 레시피의 group). how: SUMMARY_HOWS.
                                          counts = 그 값이 나온 행 수. 이름 기본값 '열_how'·'열_값'. 뒤로는 group 없음.
  join      {file, sheet?, left_on, right_on, how: left|inner, cols?}
                                          다른 표 붙이기 (키: 둘 다 숫자면 숫자로, 아니면 글자로, 빈 칸은 짝 없음).
                                          오른쪽에 같은 키가 여럿이면 행이 늘어남 (경고). 겹치는 이름은 '이름_2'.
                                          file이 상대 경로면 원본 파일의 폴더 기준 (레시피 파일에는 file_rel도).
  melt      {id_cols, value_cols?, name_col='열', value_col='값'}   넓은 표 → 긴 표 (행마다 값 열 수만큼)
  pivot     {index, columns, values, agg: first|last|mean|sum|count}     긴 표 → 넓은 표 (새 열은 값이 처음 나온 순)
                                          새 열 이름은 값에 따라 정해지므로 뒤 단계는 계산할 때 검사.
  stack     {file, sheet?, source?}       다른 표를 아래에 붙이기 (열은 이름으로 맞춤, 한쪽에 없는 열은 빈 칸).
                                          source = 파일 이름을 넣을 열 이름 (이쪽 행은 원본 파일 이름). file은 join과 같은 규칙.
                                          ⑤ 추론에서는 늘 건너뜀 (다른 파일의 행을 추론할 표에 섞지 않음).
  datetime  {col, format?, parts: [...], minus?, unit: s|d}
                                          날짜·시각 열 → 부분 열 '열_part' (DT_PARTS), minus = 다른 날짜 열과의 차 '열-minus_unit'.
                                          format이 없으면 2026-12-07 · 2026/12/07 · 2026.12.07 · 20261207 (+ HH:MM[:SS[.f]]).
                                          elapsed = 샘플 안 첫 날짜부터 지난 초. 읽을 수 없는 칸은 빈 칸. 같은 이름 열은 덮어씀.
빈 칸 = 아무것도 없거나 공백뿐인 칸. "NA" 같은 글자는 빈 칸이 아님 (replace로 ""로 바꾼 뒤 채움).
"""
from __future__ import annotations

import bisect
import csv
import datetime as _dt
import json
import math
import operator
import os
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from blocklearning import tablexpr
from blocklearning.data import DataError, Issue, _num, _read_table

VERSION = 1
OPS = {"drop_cols": "열 빼기", "rename": "이름 바꾸기", "fill": "빈 칸 채우기", "replace": "값 바꾸기",
       "filter": "행 고르기", "sort": "정렬", "formula": "식으로 열 만들기", "summarize": "샘플마다 요약",
       "join": "다른 표 붙이기", "melt": "넓은 표 → 긴 표", "pivot": "긴 표 → 넓은 표", "stack": "다른 표 아래에 붙이기",
       "datetime": "날짜·시각"}
FILE_OPS = ("join", "stack")                               # 다른 파일을 읽는 단계 (붙일 파일 경로·사본·상대 경로)
DT_PARTS = {"year": "연", "month": "월", "day": "일", "hour": "시", "minute": "분", "second": "초", "weekday": "요일(월=0)",
            "yday": "연중 날짜", "elapsed": "지난 초"}
DT_UNITS = {"s": 1.0, "d": 86400.0}
FILL_HOWS = ("prev", "next", "interp", "value", "drop_rows")
SUMMARY_HOWS = {"mean": "평균", "std": "표준편차", "min": "최소", "max": "최대", "first": "처음 값", "last": "마지막 값",
                "count": "값 개수", "blank": "빈 칸 수", "median": "중앙값", "mode": "가장 많은 값", "nunique": "값 종류 수"}
NUMERIC_HOWS = ("mean", "std", "median")                   # 숫자 열만 (min·max는 글자 열이면 글자 순서로)
JOIN_HOWS = ("left", "inner")
PIVOT_AGGS = ("first", "last", "mean", "sum", "count")
CMPS = ("=", "!=", "<", "<=", ">", ">=", "empty", "not_empty")
NUM_RATIO = 0.9           # 빈 칸 빼고 이만큼 숫자면 숫자 열 (data._text_column과 같은 기준)
FEW_VALUES = 50           # 값 종류가 이 이하면 profile이 값마다 개수를 줌 (상태·범주 열: 바꾸기·고르기 값 고르기)
UNIQUE_CAP = 1000         # profile: 값 종류는 이만큼까지 셈 (넘으면 unique_more)
SERIES_LIMIT = 20000      # sample_series: 샘플 번호 열이 없을 때 그래프로 줄 행 수 한도


class Table:
    """열 단위 표: names[j] = 열 이름, cols[j] = 그 열의 칸 글자들 (모든 열의 길이가 같음), rn[i] = i번 행의 원본 행 번호
    (원본 표의 데이터 행 번호 = 머리글 다음 행이 1, 화면에 보이는 번호. 행을 빼거나 정렬해도 따라감). 열 목록은 단계끼리 함께 쓰므로 고치지 말 것."""
    __slots__ = ("names", "cols", "n", "rn")

    def __init__(self, names: list, cols: list, n: Optional[int] = None, rn: Optional[list] = None):
        self.names, self.cols = list(names), list(cols)
        self.n = len(cols[0]) if cols else int(n or 0)
        self.rn = list(range(1, self.n + 1)) if rn is None else rn

    def with_cols(self, names: list, cols: list) -> "Table":
        """행은 그대로, 열만 바꾼 표."""
        return Table(names, cols, self.n, self.rn)

    @classmethod
    def from_rows(cls, names: list, rows: list, strip: bool = True, rn: Optional[list] = None) -> "Table":
        """행 목록(칸 글자 목록들) → 표. 칸은 앞뒤 공백을 뗀 글자로 (공백뿐인 칸 = 빈 칸; strip=False는 이미 뗀 행).
        짧은 행은 빈 칸으로 채우고, 머리글보다 긴 행이 있으면 '열 k' 이름을 더함.
        같은 이름이 둘 이상이면 뒤의 것에 ' (2)', ' (3)'을 붙임 (단계가 열을 이름으로 가리키므로)."""
        names = [str(c).strip() for c in names]
        if strip:
            rows = [["" if c is None else str(c).strip() for c in r] for r in rows]
        width = max([len(names)] + [len(r) for r in rows])
        names += [f"열 {j + 1}" for j in range(len(names), width)]
        seen: dict = {}
        for j, c in enumerate(names):
            k = seen.get(c, 0) + 1
            seen[c] = k
            if k > 1:
                while f"{c} ({k})" in seen:
                    k += 1
                names[j] = f"{c} ({k})"
                seen[names[j]] = 1
        full = [r if len(r) == width else list(r) + [""] * (width - len(r)) for r in rows]
        cols = [list(c) for c in zip(*full)] if full else [[] for _ in names]
        return cls(names, cols, len(rows), rn)

    def rows(self, start: int = 0, stop: Optional[int] = None) -> list:
        """행 목록 (start ≤ 행 < stop)."""
        if not self.cols:
            return [[] for _ in range(max(0, min(self.n, stop if stop is not None else self.n) - start))]
        return [list(r) for r in zip(*(c[start:stop] for c in self.cols))]

    def col(self, name: str) -> list:
        return self.cols[self.names.index(name)]

    def take(self, idx: list) -> "Table":
        """행 번호 목록대로 새 표 (행 빼기·정렬)."""
        if len(idx) < 2:
            return Table(self.names, [[c[i] for i in idx] for c in self.cols], len(idx), [self.rn[i] for i in idx])
        get = operator.itemgetter(*idx)
        return Table(self.names, [list(get(c)) for c in self.cols], len(idx), list(get(self.rn)))


def read(path, sheet: Optional[str] = None) -> Table:
    """CSV·엑셀 → 표 (data._read_table: 인코딩·구분자·머리글 판단·엑셀 시트가 ②와 같음)."""
    names, rows = _read_table(path, sheet)
    if not names:
        raise DataError([Issue(None, None, f"{Path(path).name}: 파일이 비어 있음", "값이 든 CSV나 엑셀 파일을 고르세요")])
    return Table.from_rows(names, [r for _, r in rows], strip=False)   # _read_rows가 이미 공백을 뗌. 행 번호 = 데이터 행 1부터


# ------------------------------------------------------------ 칸 판단

def _empty(v: str) -> bool:
    return not v                                        # 칸은 늘 앞뒤 공백을 뗀 글자 (Table.from_rows·단계가 지킴)


def _nums(col: list) -> list:
    """칸마다 숫자 (data._num과 같은 판단, 숫자가 아니거나 빈 칸이면 None)."""
    return _scan(col)[0]


def _nums_n(col: list) -> tuple:
    """(_nums, 빈 칸 수)."""
    nums, empty, _ = _scan(col)
    return nums, empty


def _scan(col: list) -> tuple:
    """(_nums, 빈 칸 수, float()가 안 되는 글자들 {글자: 숫자|None}). float()가 되는 칸은 바로,
    안 되는 칸(빈 칸·글자·천 단위 쉼표)은 같은 글자를 한 번만 data._num으로."""
    out, bad = [], {}
    app = out.append
    for v in col:
        try:
            x = float(v)
            app(x if x - x == 0 else None)                 # nan·inf는 숫자가 아님 (data._num과 같게)
        except ValueError:
            x = bad.get(v, bad)
            if x is bad:
                x = bad[v] = _num(v) if v else None
            app(x)
    return out, col.count(""), bad


def _numeric(nums: list, empty: int) -> bool:
    """숫자 열: 빈 칸 빼고 NUM_RATIO 넘게 숫자 (data._text_column과 같은 기준)."""
    filled = len(nums) - empty
    return filled > 0 and len(nums) - nums.count(None) >= NUM_RATIO * filled


def _fmt(x: float) -> str:
    """보간한 값 → 글자 (정수면 정수로, 아니면 유효숫자 10자리)."""
    if float(x).is_integer() and abs(x) < 1e15:
        return str(int(x))
    return format(x, ".10g")


# ------------------------------------------------------------ 레시피 검사

def _err(k: Optional[int], step, message: str, hint: str) -> DataError:
    where = ""
    if k is not None:
        op = step.get("op") if isinstance(step, dict) else None
        where = f"{k + 1}번째 단계" + (f" ({OPS[op]})" if op in OPS else "") + ": "
    e = DataError([Issue(None, None, where + message, hint)])
    e.step, e.bare, e.pos, e.end = k, message, None, None
    return e


def _cols_of(step: dict) -> list:
    c = step.get("cols", step.get("col"))
    if isinstance(c, str):
        return [c]
    return list(c) if isinstance(c, (list, tuple)) else []


def _text(v) -> Optional[str]:
    """레시피의 값 (글자·숫자 허용) → 글자."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return _fmt(float(v))
    return v.strip() if isinstance(v, str) else None


def check(names: list, recipe: dict, base=None) -> list:
    """레시피가 이 열 이름들에 맞는지 (칸 값은 보지 않음, join은 붙일 파일의 머리글을 읽음). 맞으면 단계마다 그 단계 뒤의
    열 이름들 (긴 표 → 넓은 표 뒤는 값을 봐야 알 수 있으므로 None, 그 뒤 단계는 계산할 때 검사), 아니면 DataError.
    DataError에는 .step (0부터, 레시피 전체 문제면 None). base: join 파일의 상대 경로 기준 폴더 (없으면 원본 파일의 폴더)."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("steps", []), list):
        raise _err(None, None, "레시피 모양이 맞지 않음", "steps 목록이 있는 레시피 파일인지 확인하세요")
    if int(recipe.get("version", VERSION) or VERSION) > VERSION:
        raise _err(None, None, "더 새 버전에서 만든 레시피임", "BlockLearning을 새 버전으로 바꾼 뒤 여세요")
    names = list(names)
    base = base if base is not None else _base_of(recipe)
    group = recipe.get("group")
    if group is not None and group not in names:
        raise _err(None, None, f"샘플 번호 열 '{group}'이(가) 표에 없음", "샘플 번호 열을 다시 고르세요")
    # 상태 열은 원본에 없어도 됨 (식·잇기로 만든 열): 그 열이 생긴 뒤부터 상태 열 (없으면 없는 것으로)
    after: list = []
    for k, s in enumerate(recipe.get("steps") or []):
        if names is None:                                   # 앞의 긴 표 → 넓은 표: 열 이름은 계산해야 앎
            _check_op(k, s)
            after.append(None)
            continue
        names, group = _check_step(k, s, names, group, base)
        after.append(None if names is None else list(names))
    return after


def _check_op(k: int, s) -> None:
    if not isinstance(s, dict) or s.get("op") not in OPS:
        raise _err(k, s, f"모르는 단계 '{s.get('op') if isinstance(s, dict) else s}'",
                   "단계는 " + "·".join(OPS.values()) + " 중 하나여야 합니다")


def _str_list(v) -> Optional[list]:
    """열 이름 목록 (글자 하나도 목록으로). 모양이 틀리면 None."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)) and all(isinstance(c, str) for c in v):
        return list(v)
    return None


def _check_step(k: int, s, names: list, group: Optional[str], base) -> tuple:
    """단계 하나를 이 열 이름들로 검사 → (단계 뒤의 열 이름들|None, 단계 뒤의 샘플 번호 열). 틀리면 DataError (.step = k)."""
    _check_op(k, s)
    op = s["op"]

    def need(cols):
        if not cols:
            raise _err(k, s, "열을 고르지 않음", "이 단계에 쓸 열을 고르세요")
        for c in cols:
            if c not in names:
                raise _err(k, s, f"열 '{c}'이(가) 없음", "앞 단계에서 그 열의 이름을 바꾸거나 뺐는지 확인하세요")

    def unique(outs):
        seen = set()
        for nm in outs:
            if nm in seen:
                raise _err(k, s, f"'{nm}' 이름이 겹침", "as로 다른 이름을 정하세요")
            seen.add(nm)

    if op == "drop_cols":
        cols = _cols_of(s)
        need(cols)
        names = [c for c in names if c not in cols]
        if group in cols:
            group = None
    elif op == "rename":
        col, to = s.get("col"), _text(s.get("to"))
        need([col] if isinstance(col, str) else [])
        if not to:
            raise _err(k, s, "새 이름이 비어 있음", "새 열 이름을 넣으세요")
        if to != col and to in names:
            raise _err(k, s, f"'{to}'라는 열이 이미 있음", "다른 이름을 쓰거나 그 열을 먼저 빼세요")
        names = [to if c == col else c for c in names]
        if group == col:
            group = to
    elif op == "fill":
        need(_cols_of(s))
        if s.get("how") not in FILL_HOWS:
            raise _err(k, s, f"채우는 방법 '{s.get('how')}'을(를) 모름", "앞 값·뒤 값·보간·정한 값·행 빼기 중에서 고르세요")
        if s["how"] == "value" and not _text(s.get("value")):
            raise _err(k, s, "채울 값이 비어 있음", "빈 칸에 넣을 값을 쓰세요")
    elif op == "replace" and "pairs" in s:                  # 값마다 새 값: [[바꿀 값, 새 값]...]
        need(_cols_of(s))
        pairs = s.get("pairs")
        if not isinstance(pairs, list) or not pairs or not all(
                isinstance(p, (list, tuple)) and len(p) == 2 and _text(p[0]) is not None and _text(p[1]) is not None for p in pairs):
            raise _err(k, s, "바꿀 값을 고르지 않음", "바꿀 값과 새 값을 짝으로 넣으세요 (빈 칸은 빈 글자)")
        if len({_text(p[0]) for p in pairs}) < len(pairs):
            raise _err(k, s, "같은 값을 두 번 바꿈", "바꿀 값마다 짝 하나만 두세요")
    elif op == "replace":
        need(_cols_of(s))
        frm = s.get("from")
        frm = [frm] if isinstance(frm, (str, int, float)) and not isinstance(frm, bool) else frm
        if not isinstance(frm, list) or not frm or any(_text(v) is None for v in frm):
            raise _err(k, s, "바꿀 값을 고르지 않음", "바꿀 값을 하나 이상 고르세요 (빈 칸은 빈 글자)")
        if _text(s.get("to")) is None:
            raise _err(k, s, "바뀔 값이 없음", "새 값을 쓰세요 (지우려면 빈 글자)")
    elif op == "filter":
        col = s.get("col")
        need([col] if isinstance(col, str) else [])
        if s.get("cmp") not in CMPS:
            raise _err(k, s, f"비교 '{s.get('cmp')}'을(를) 모름", "= != < <= > >= 빈 칸 · 빈 칸 아님 중에서 고르세요")
        if s["cmp"] not in ("empty", "not_empty") and _text(s.get("value")) is None:
            raise _err(k, s, "비교할 값이 없음", "비교할 값을 쓰세요")
    elif op == "sort":
        by = s.get("by")
        if not isinstance(by, list) or not by or not all(isinstance(b, dict) for b in by):
            raise _err(k, s, "정렬할 열을 고르지 않음", "정렬 기준 열을 하나 이상 고르세요")
        need([b.get("col") for b in by])
    elif op == "formula":
        to, expr = _text(s.get("to")), s.get("expr")
        if not to:
            raise _err(k, s, "새 열 이름이 비어 있음", "만들 열 이름을 넣으세요 (있는 열이면 덮어씀)")
        if not isinstance(expr, str) or not expr.strip():
            raise _err(k, s, "식이 비어 있음", "예: [sensor] * 2, lag(sensor), if(step > 3, 'B', 'A')")
        try:
            used = tablexpr.refs(expr)
        except tablexpr.FormulaError as e:
            err = _err(k, s, e.text(), "식을 고치세요")
            err.pos, err.end = e.pos, None if e.pos is None else (e.end if e.end is not None else e.pos + 1)
            raise err from None
        for c in used:
            if c not in names:
                span = tablexpr.col_span(expr, c)
                where = f"{span[0] + 1}번째 글자 근처: " if span else ""
                err = _err(k, s, f"{where}없는 열 [{c}]", "열 이름을 확인하세요 (공백·기호가 있는 이름은 [이름]으로)")
                err.pos, err.end = span or (None, None)
                raise err
        if to not in names:
            names = names + [to]
    elif op == "summarize":
        by = s.get("by") or group
        if not by:
            raise _err(k, s, "샘플 번호 열이 없음", "샘플 번호 열을 고르거나 묶을 열(by)을 정하세요")
        need([by])
        aggs, counts = s.get("aggs") or [], s.get("counts") or []
        if not isinstance(aggs, list) or not isinstance(counts, list) or not all(isinstance(a, dict) for a in aggs + counts):
            raise _err(k, s, "요약 모양이 맞지 않음", "aggs·counts는 {col, how}·{col, value} 목록이어야 합니다")
        if not aggs and not counts:
            raise _err(k, s, "요약할 열을 고르지 않음", "평균·최대 같은 요약이나 값 세기를 하나 이상 넣으세요")
        outs = [by]
        for a in aggs:
            need([a.get("col")] if isinstance(a.get("col"), str) else [])
            if a.get("how") not in SUMMARY_HOWS:
                raise _err(k, s, f"요약 방법 '{a.get('how')}'을(를) 모름", "·".join(SUMMARY_HOWS) + " 중에서 고르세요")
            outs.append(_summary_name(a))
        for c in counts:
            need([c.get("col")] if isinstance(c.get("col"), str) else [])
            if _text(c.get("value")) is None:
                raise _err(k, s, "셀 값을 정하지 않음", "개수를 셀 값을 쓰세요 (빈 칸은 빈 글자)")
            outs.append(_count_name(c))
        unique(outs)
        names, group = outs, None
    elif op == "join":
        file = s.get("file")
        if not isinstance(file, str) or not file.strip():      # 아직 파일을 고르지 않은 단계: 아무것도 하지 않음 (오류 아님)
            return names, group
        left, right_on = _str_list(s.get("left_on")), _str_list(s.get("right_on"))
        if not left or not right_on:
            raise _err(k, s, "키 열을 고르지 않음", "두 표에서 같은 값을 가진 열(키)을 고르세요")
        if len(left) != len(right_on):
            raise _err(k, s, "왼쪽·오른쪽 키 열 수가 다름", "키 열을 짝으로 고르세요")
        if s.get("how", "left") not in JOIN_HOWS:
            raise _err(k, s, f"붙이는 방법 '{s.get('how')}'을(를) 모름", "left(모든 행 남김)·inner(짝이 있는 행만) 중에서 고르세요")
        need(left)
        try:
            right = right_table(file, s.get("sheet"), base)
        except DataError as e:
            raise _err(k, s, e.issues[0].message, e.issues[0].hint) from None
        for c in right_on:
            if c not in right.names:
                raise _err(k, s, f"붙일 표에 열 '{c}'이(가) 없음", "오른쪽 키 열을 다시 고르세요")
        cols = _join_cols(s, right.names)
        for c in cols:
            if c not in right.names:
                raise _err(k, s, f"붙일 표에 열 '{c}'이(가) 없음", "가져올 열을 다시 고르세요")
        names = names + _new_names(names, cols)
    elif op == "melt":
        ids, vals = _str_list(s.get("id_cols") or []), s.get("value_cols")
        if ids is None or (vals is not None and _str_list(vals) is None):
            raise _err(k, s, "열 목록 모양이 맞지 않음", "id_cols·value_cols는 열 이름 목록이어야 합니다")
        for c in ids:
            need([c])
        vals = _str_list(vals) if vals is not None else [c for c in names if c not in ids]
        if not vals:
            raise _err(k, s, "펼칠 값 열이 없음", "긴 표로 펼칠 열을 하나 이상 고르세요")
        need(vals)
        if set(vals) & set(ids):
            raise _err(k, s, "같은 열이 그대로 둘 열과 펼칠 열에 함께 있음", "한쪽에서 빼세요")
        name_col, value_col = _text(s.get("name_col")) or "열", _text(s.get("value_col")) or "값"
        unique(ids + [name_col, value_col])
        names = ids + [name_col, value_col]
        group = group if group in ids else None
    elif op == "pivot":
        index = _str_list(s.get("index") or [])
        cols_c, vals_c = s.get("columns"), s.get("values")
        if not index:
            raise _err(k, s, "행으로 둘 열(index)을 고르지 않음", "샘플 번호 열처럼 한 행을 정하는 열을 고르세요")
        need(index)
        need([cols_c] if isinstance(cols_c, str) else [])
        need([vals_c] if isinstance(vals_c, str) else [])
        if cols_c in index or vals_c in index or cols_c == vals_c:
            raise _err(k, s, "index·columns·values에 같은 열이 겹침", "세 자리에 서로 다른 열을 고르세요")
        if s.get("agg", "first") not in PIVOT_AGGS:
            raise _err(k, s, f"모으는 방법 '{s.get('agg')}'을(를) 모름", "first·last·mean·sum·count 중에서 고르세요")
        names, group = None, (group if group in index else None)
    elif op == "stack":
        file = s.get("file")
        if not isinstance(file, str) or not file.strip():      # 아직 파일을 고르지 않은 단계: 아무것도 하지 않음
            return names, group
        try:
            right = right_table(file, s.get("sheet"), base)
        except DataError as e:
            raise _err(k, s, e.issues[0].message, e.issues[0].hint) from None
        names = _stack_names(names, right.names, _text(s.get("source")) or None)
    elif op == "datetime":
        col, minus = s.get("col"), s.get("minus")
        need([col] if isinstance(col, str) else [])
        parts = s.get("parts") or []
        if not isinstance(parts, list) or any(p not in DT_PARTS for p in parts):
            raise _err(k, s, "모르는 날짜 부분", "·".join(DT_PARTS) + " 중에서 고르세요")
        if minus is not None and minus != "":
            need([minus] if isinstance(minus, str) else [])
            if s.get("unit", "s") not in DT_UNITS:
                raise _err(k, s, f"단위 '{s.get('unit')}'을(를) 모름", "s(초)·d(일) 중에서 고르세요")
        fmt = s.get("format")
        if fmt not in (None, "") and (not isinstance(fmt, str) or "%" not in fmt):
            raise _err(k, s, "날짜 형식에 %Y 같은 자리가 없음", "예: %Y-%m-%d %H:%M (비우면 저절로 읽음)")
        outs = _dt_names(s)
        if not outs:
            raise _err(k, s, "만들 열을 고르지 않음", "연·월·일 같은 부분이나 다른 날짜 열과의 차를 고르세요")
        unique(outs)
        names = names + [c for c in outs if c not in names]
    return names, group


def _stack_names(names: list, right_names: list, source: Optional[str]) -> list:
    """아래에 붙인 뒤의 열 이름: 이쪽 열 + (파일 이름 열) + 저쪽에만 있는 열 (pandas.concat과 같은 순서)."""
    out = list(names) + ([source] if source and source not in names else [])
    have = set(out)
    return out + [c for c in right_names if c not in have]


def _dt_names(s: dict) -> list:
    """날짜·시각 단계가 만드는 열 이름들."""
    col = s.get("col")
    out = [f"{col}_{p}" for p in s.get("parts") or [] if p in DT_PARTS]
    if isinstance(s.get("minus"), str) and s["minus"]:
        out.append(f"{col}-{s['minus']}_{s.get('unit', 's')}")
    return out


def _summary_name(a: dict) -> str:
    return _text(a.get("as")) or f"{a['col']}_{a['how']}"


def _count_name(c: dict) -> str:
    return _text(c.get("as")) or f"{c['col']}_{_text(c.get('value'))}"


def _join_cols(s: dict, right_names: list) -> list:
    cols = _str_list(s.get("cols") or [])
    keys = _str_list(s.get("right_on")) or []
    return cols if cols else [c for c in right_names if c not in keys]


def _new_names(names: list, cols: list) -> list:
    """붙일 열 이름: 이미 있는 이름이면 '이름_2', '이름_3'..."""
    taken, out = set(names), []
    for c in cols:
        nm, j = c, 2
        while nm in taken:
            nm, j = f"{c}_{j}", j + 1
        taken.add(nm)
        out.append(nm)
    return out


def step_refs(s: dict, group: Optional[str] = None) -> list:
    """단계가 쓰는 열 이름들 (없는 열 판단). 식이 틀리면 식의 열은 빼고."""
    op = s.get("op")
    if op in ("drop_cols", "fill", "replace"):
        return _cols_of(s)
    if op in ("rename", "filter"):
        return [s["col"]] if isinstance(s.get("col"), str) else []
    if op == "sort":
        return [b.get("col") for b in s.get("by") or [] if isinstance(b, dict) and isinstance(b.get("col"), str)]
    if op == "formula":
        try:
            return tablexpr.refs(s.get("expr"))
        except tablexpr.FormulaError:
            return []
    if op == "summarize":
        by = s.get("by") or group
        return ([by] if by else []) + [a.get("col") for a in (s.get("aggs") or []) + (s.get("counts") or [])
                                       if isinstance(a, dict) and isinstance(a.get("col"), str)]
    if op == "join":
        return _str_list(s.get("left_on")) or []
    if op == "melt":
        return (_str_list(s.get("id_cols") or []) or []) + (_str_list(s.get("value_cols") or []) or [])
    if op == "pivot":
        return (_str_list(s.get("index") or []) or []) + [c for c in (s.get("columns"), s.get("values")) if isinstance(c, str)]
    if op == "datetime":
        return [c for c in (s.get("col"), s.get("minus")) if isinstance(c, str) and c]
    return []


def rename_in_step(s: dict, old: str, new: str) -> dict:
    """단계 안의 열 old를 new로 (앞 단계의 이름 바꾸기를 고쳤을 때 뒤 단계를 따라가게; 식 안의 열 이름도)."""
    s = dict(s)
    sub = lambda v: new if v == old else v
    for key in ("col", "columns", "values", "by", "minus"):
        if isinstance(s.get(key), str):
            s[key] = sub(s[key])
    for key in ("cols", "left_on", "id_cols", "value_cols", "index"):
        if isinstance(s.get(key), list):
            s[key] = [sub(c) for c in s[key]]
    if s.get("op") == "sort" and isinstance(s.get("by"), list):
        s["by"] = [dict(b, col=sub(b.get("col"))) if isinstance(b, dict) else b for b in s["by"]]
    if s.get("op") == "summarize":
        for key in ("aggs", "counts"):
            if isinstance(s.get(key), list):
                s[key] = [dict(a, col=sub(a.get("col"))) if isinstance(a, dict) else a for a in s[key]]
    if s.get("op") == "formula" and isinstance(s.get("expr"), str):
        s["expr"] = tablexpr.rename(s["expr"], old, new)
    return s


# ------------------------------------------------------------ 붙일 표 (join)

_RIGHT: dict = {}           # (경로, 시트, 고친 시각, 크기) → 표 (같은 파일을 단계마다 다시 읽지 않음)


def _src_name(recipe: dict) -> str:
    """원본 파일 이름 (아래에 붙이기의 파일 이름 열: 이쪽 행)."""
    src = recipe.get("source") if isinstance(recipe, dict) else None
    return Path(src).name if src else ""


def _base_of(recipe: dict) -> Optional[str]:
    src = recipe.get("source") if isinstance(recipe, dict) else None
    return str(Path(src).parent) if src else None


def join_path(file: str, base=None) -> Path:
    """join 파일 경로: 상대 경로면 base(원본 파일의 폴더) 기준."""
    p = Path(file)
    return p if p.is_absolute() or base is None else Path(base) / p


def right_table(file: str, sheet: Optional[str] = None, base=None) -> Table:
    """붙일 표 (읽은 표는 파일이 바뀌지 않는 동안 다시 씀)."""
    p = join_path(file, base)
    try:
        st = p.stat()
        if not p.is_file():
            raise OSError
    except OSError:
        raise DataError([Issue(None, None, f"붙일 파일을 찾을 수 없음: {file}",
                               "파일 위치를 확인하거나 단계에서 파일을 다시 고르세요")]) from None
    key = (str(p.resolve()), sheet or None, st.st_mtime_ns, st.st_size)
    t = _RIGHT.get(key)
    if t is None:
        t = read(p, sheet or None)
        if len(_RIGHT) >= 4:
            _RIGHT.pop(next(iter(_RIGHT)))
        _RIGHT[key] = t
    return t


def _file_stamp(file, base) -> Optional[list]:
    try:
        st = join_path(file, base).stat()
        return [st.st_mtime_ns, st.st_size]
    except (OSError, TypeError):
        return None


def attached(recipe: dict, base=None) -> list:
    """레시피가 붙이는 파일들 [{step, file, sheet, path, exists}] (웹: 보관함에 사본을 같이 넣을 때)."""
    base = base if base is not None else _base_of(recipe)
    out = []
    for k, s in enumerate(recipe.get("steps") or []):
        if isinstance(s, dict) and s.get("op") in FILE_OPS and isinstance(s.get("file"), str) and s["file"].strip():
            p = join_path(s["file"], base)
            out.append({"step": k, "file": s["file"], "sheet": s.get("sheet"), "path": str(p), "exists": p.is_file()})
    return out


def relink(recipe: dict, files: dict) -> dict:
    """join 파일 경로를 바꾼 레시피 {옛 경로: 새 경로} (웹: 보관함의 사본을 새 자리에 풀었을 때)."""
    steps = [dict(s, file=files[s["file"]]) if isinstance(s, dict) and s.get("op") in FILE_OPS and s.get("file") in files else s
             for s in recipe.get("steps") or []]
    return dict(recipe, steps=steps)


# ------------------------------------------------------------ 단계 적용

def _group_keys(t: Table, group: Optional[str]) -> Optional[list]:
    return t.col(group) if group is not None and group in t.names else None


def _contiguous(keys: list) -> bool:
    """같은 샘플 번호의 행이 한 덩어리로 붙어 있는지."""
    seen = set()
    prev = object()
    for v in keys:
        if v != prev:
            if v in seen:
                return False
            seen.add(v)
            prev = v
    return True


class _Groups:
    """샘플 나누기 (단계 하나에서 열 여러 개가 함께 씀): members[g] = 샘플 g의 행들 (표 순서), of[i] = 행 i의 샘플,
    pos[i] = 샘플 안 위치. 샘플 번호 열이 없으면 표 전체가 샘플 하나."""

    def __init__(self, keys: Optional[list], n: int):
        if keys is None:
            self.members, self.of, self.pos = [range(n)], None, None
            return
        gid: dict = {}
        members: list = []
        of, pos = [0] * n, [0] * n
        for i, k in enumerate(keys):
            g = gid.get(k)
            if g is None:
                g = gid[k] = len(members)
                members.append([])
            m = members[g]
            of[i], pos[i] = g, len(m)
            m.append(i)
        self.members, self.of, self.pos = members, of, pos

    def where(self, i: int) -> tuple:
        return (0, i) if self.of is None else (self.of[i], self.pos[i])


def _fill_dir(c: list, grp: _Groups, step: int) -> tuple:
    """빈 칸을 같은 샘플의 앞 값(step=−1)·뒤 값(+1)으로 → (새 열|None, 채운 행들(오름차순), 채울 값이 없어 남은 칸 수).
    빈 칸만 차례로 보며 샘플 안 바로 앞(뒤) 행을 봄 — 그 행이 빈 칸이었어도 먼저 채웠으므로 이어서 채워짐."""
    holes = [i for i, v in enumerate(c) if not v]
    if not holes:
        return None, [], 0
    if step > 0:
        holes.reverse()
    out, done, left = list(c), [], 0
    for i in holes:
        g, p = grp.where(i)
        m = grp.members[g]
        q = p + step
        v = out[m[q]] if 0 <= q < len(m) else ""
        if v:
            out[i] = v
            done.append(i)
        else:
            left += 1
    if step > 0:
        done.reverse()
    return (out if done else None), done, left


def _fill_interp(c: list, grp: _Groups, scan: tuple) -> tuple:
    """숫자 보간 (샘플 안에서, 행 순서를 x로). 양 끝은 가까운 값. 숫자가 아닌 칸은 그대로 두고 기준으로도 안 씀.
    → (새 열|None, 채운 행들, 채울 값이 없어 남은 칸 수, 숫자가 아닌 칸 수)."""
    nums, empty, _ = scan
    text = len(c) - empty - (len(nums) - nums.count(None))
    if not empty:
        return None, [], 0, text
    hit: dict = {}                                       # 빈 칸이 있는 샘플만
    for i, v in enumerate(c):
        if not v:
            hit.setdefault(grp.where(i)[0], None)
    out, done, left = list(c), [], 0
    for g in hit:
        idx = grp.members[g]
        xs = [p for p, i in enumerate(idx) if nums[i] is not None]
        if not xs:
            left += sum(1 for i in idx if not c[i])
            continue
        for p, i in enumerate(idx):
            if c[i]:
                continue
            a = bisect.bisect_left(xs, p)
            if a == 0:
                y = nums[idx[xs[0]]]
            elif a == len(xs):
                y = nums[idx[xs[-1]]]
            else:
                x0, x1 = xs[a - 1], xs[a]
                y0, y1 = nums[idx[x0]], nums[idx[x1]]
                y = y0 + (y1 - y0) * (p - x0) / (x1 - x0)
            out[i] = _fmt(y)
            done.append(i)
    done.sort()
    return (out if done else None), done, left, text


def _step_fill(t: Table, s: dict, group: Optional[str]) -> tuple:
    cols, how = _cols_of(s), s["how"]
    info = {"changed": 0, "dropped": 0, "warnings": [], "cells": {}}
    if how == "drop_rows":
        cs = [t.col(c) for c in cols]
        keep = [i for i, cells in enumerate(zip(*cs)) if all(cells)]
        info["dropped"] = t.n - len(keep)
        return (t.take(keep) if info["dropped"] else t), info
    new = list(t.cols)
    left = text = 0
    grps: dict = {}

    within = group if s.get("per_sample", True) is not False else None

    def groups(name):                                    # 샘플 나누기는 단계마다 한 번 (샘플 번호 열 자체는 표 전체로)
        key = within if name != within else None
        if key not in grps:
            grps[key] = _Groups(_group_keys(t, key), t.n)
        return grps[key]

    for name in cols:
        j = t.names.index(name)
        c = t.cols[j]
        if how in ("prev", "next"):
            out, done, l = _fill_dir(c, groups(name), -1 if how == "prev" else 1)
        elif how == "interp":
            sc = _scan(c)
            if not _numeric(sc[0], sc[1]):
                raise _err(s.get("_k"), s, f"'{name}' 열은 숫자 열이 아님 (보간은 숫자 열만)", "앞 값·뒤 값·정한 값으로 채우세요")
            out, done, l, tx = _fill_interp(c, groups(name), sc)
            text += tx
        else:
            v = _text(s.get("value"))
            done = [i for i, x in enumerate(c) if not x]
            out, l = (list(c), 0) if done else (None, 0)
            for i in done:
                out[i] = v
        left += l
        if out is not None:
            new[j] = out
        if done:
            info["cells"][name] = done
            info["changed"] += len(done)
    if left:
        where = "샘플 안에 " if within is not None and how != "value" else ""
        info["warnings"].append(f"{where}채울 값이 없는 빈 칸 {left}개는 그대로 둠")
    if text:
        info["warnings"].append(f"숫자가 아닌 칸 {text}개는 보간에 쓰지 않고 그대로 둠")
    return t.with_cols(t.names, new), info


def _step_replace(t: Table, s: dict) -> tuple:
    if "pairs" in s:
        table = {_text(a): _text(b) for a, b in s["pairs"]}
    else:
        frm = s.get("from")
        to = _text(s.get("to"))
        table = {_text(v): to for v in ([frm] if not isinstance(frm, list) else frm)}
    table = {a: b for a, b in table.items() if a != b}
    info = {"changed": 0, "dropped": 0, "warnings": [], "cells": {}}
    new = list(t.cols)
    for name in _cols_of(s):
        j = t.names.index(name)
        c = t.cols[j]
        done = [i for i, v in enumerate(c) if v in table]
        if done:
            out = list(c)
            for i in done:
                out[i] = table[out[i]]
            new[j] = out
            info["cells"][name] = done
            info["changed"] += len(done)
    return t.with_cols(t.names, new), info


_CMP = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _matches(c: list, cmp: str, value: Optional[str]) -> list:
    """칸마다 조건에 맞는지 (True/False 목록). 값이 숫자면 숫자 칸만 숫자로 비교 (글자 칸·빈 칸은 != 에만 맞음),
    값이 글자면 글자로 비교 (빈 칸은 != 에만 맞음). 값이 빈 글자면 = 는 빈 칸, != 는 빈 칸이 아닌 칸."""
    if cmp == "empty":
        return [not v for v in c]
    if cmp == "not_empty":
        return [bool(v) for v in c]
    value = value or ""
    if not value:
        if cmp in ("=", "!="):
            want = cmp == "="
            return [(not v) is want for v in c]
        return [False] * len(c)
    f = _CMP[cmp]
    vn = _num(value)
    if vn is not None:
        nums = _nums(c)
        if cmp == "!=":
            return [x is None or x != vn for x in nums]
        return [x is not None and f(x, vn) for x in nums]
    if cmp == "!=":
        return [v != value for v in c]
    return [bool(v) and f(v, value) for v in c]


def _step_filter(t: Table, s: dict) -> tuple:
    want = s.get("keep", True) is not False
    c, value = t.col(s["col"]), _text(s.get("value"))
    if s["cmp"] in ("<", "<=", ">", ">=") and value and _num(value) is None and _numeric(*_nums_n(c)):
        raise _err(s.get("_k"), s, f"'{s['col']}' 열은 숫자 열인데 비교할 값 '{value}'이(가) 숫자가 아님", "숫자를 쓰세요")
    hit = _matches(c, s["cmp"], value)
    keep = [i for i, h in enumerate(hit) if h is want]
    info = {"changed": 0, "dropped": t.n - len(keep), "warnings": [], "cells": {}}
    if not keep:
        info["warnings"].append("남은 행이 없음")
    return (t.take(keep) if info["dropped"] else t), info


def _sort_pass(idx: list, c: list, desc: bool) -> list:
    """안정 정렬 한 번 (지금 순서 idx를 열 c로): 숫자 칸(숫자로) → 글자 칸(글자로) → 빈 칸. 내림차순에서도 빈 칸은 맨 뒤.
    숫자 칸은 열 종류와 상관없이 숫자로 비교 (9가 10보다 앞). reverse=True도 같은 값의 순서는 지킴."""
    nums = _nums(c)
    num = [i for i in idx if nums[i] is not None]
    rest = [i for i in idx if nums[i] is None]
    text = [i for i in rest if c[i]]
    num.sort(key=nums.__getitem__, reverse=desc)
    text.sort(key=c.__getitem__, reverse=desc)
    return num + text + [i for i in rest if not c[i]]


def _step_sort(t: Table, s: dict, group: Optional[str]) -> tuple:
    idx = list(range(t.n))
    for b in reversed(s["by"]):                       # 뒤 기준부터 안정 정렬을 거듭 → 앞 기준이 먼저
        idx = _sort_pass(idx, t.col(b["col"]), bool(b.get("desc")))
    moved = sum(1 for p, i in enumerate(idx) if p != i)
    info = {"changed": 0, "dropped": 0, "moved": moved, "warnings": [], "cells": {}}
    if not moved:
        return t, info
    out = t.take(idx)
    keys = _group_keys(out, group)
    if keys is not None and not _contiguous(keys):
        info["warnings"].append(f"정렬 뒤 같은 샘플('{group}')의 행이 떨어져 있음 — 샘플 번호 열을 첫 기준으로 두면 샘플이 붙어 있음")
    return out, info


def _info(**kw) -> dict:
    return dict({"changed": 0, "dropped": 0, "warnings": [], "cells": {}}, **kw)


def _typed(t: Table):
    """식에 줄 열 값: 숫자 열은 숫자(숫자가 아닌 칸은 글자 그대로), 글자 열은 글자, 빈 칸은 None. 열마다 한 번만."""
    memo: dict = {}

    def get(name):
        hit = memo.get(name)
        if hit is None:
            c = t.col(name)
            nums, empty, _ = _scan(c)
            if _numeric(nums, empty):
                hit = [x if x is not None else (v or None) for x, v in zip(nums, c)]
            else:
                hit = [v or None for v in c]
            memo[name] = hit
        return hit
    return get


def _members(t: Table, group: Optional[str]) -> list:
    return _Groups(_group_keys(t, group), t.n).members


def _step_formula(t: Table, s: dict, group: Optional[str]) -> tuple:
    to, expr = _text(s["to"]), s["expr"]
    sample = bool(tablexpr.funcs(expr) & tablexpr.SAMPLE_FUNCS)
    ctx = tablexpr.Ctx(t.n, _typed(t), _members(t, group) if sample else [range(t.n)])
    out = tablexpr.evaluate(expr, ctx)
    info = _info()
    if to in t.names:
        j = t.names.index(to)
        old = t.cols[j]
        done = [i for i, (a, b) in enumerate(zip(old, out)) if a != b]
        new = list(t.cols)
        new[j] = out
        t = t.with_cols(t.names, new)
        if done:
            info["cells"][to] = done
            info["changed"] = len(done)
    else:
        t = t.with_cols(t.names + [to], t.cols + [out])
        info["added"] = [to]
    if ctx.bad:
        info["warnings"].append(f"숫자로 바꿀 수 없는 값 {ctx.bad}개는 빈 칸으로 계산함")
    if ctx.zero:
        info["warnings"].append(f"0으로 나눈 칸 {ctx.zero}개는 빈 칸")
    if ctx.domain:
        info["warnings"].append(f"계산할 수 없는 칸(음수의 제곱근·0 이하의 로그 등) {ctx.domain}개는 빈 칸")
    blank = out.count("")
    if blank == t.n and t.n:
        info["warnings"].append("모든 칸이 빈 칸이 됨")
    return t, info


def _median(xs: list) -> float:
    xs = sorted(xs)
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def _agg_cells(c: list, members: list, how: str, k, s, name: str) -> list:
    """샘플마다 요약한 칸 글자 (summarize)."""
    out = []
    if how in NUMERIC_HOWS or how in ("min", "max"):
        nums, empty, _ = _scan(c)
        numeric = _numeric(nums, empty)
        if not numeric and how in NUMERIC_HOWS:
            raise _err(k, s, f"'{name}' 열은 숫자 열이 아님 ({SUMMARY_HOWS[how]}은(는) 숫자 열만)",
                       "처음 값·가장 많은 값·값 개수 같은 요약을 쓰세요")
        for m in members:
            if numeric:
                xs = [nums[i] for i in m if nums[i] is not None]
                if not xs:
                    out.append("")
                elif how == "mean":
                    out.append(_fmt(sum(xs) / len(xs)))
                elif how == "std":
                    mu = sum(xs) / len(xs)
                    out.append(_fmt(math.sqrt(max(0.0, sum((x - mu) ** 2 for x in xs) / len(xs)))))
                elif how == "median":
                    out.append(_fmt(_median(xs)))
                else:
                    out.append(_fmt(min(xs) if how == "min" else max(xs)))
            else:                                           # 글자 열의 최소·최대: 글자 순서 (날짜 글자 등)
                xs = [c[i] for i in m if c[i]]
                out.append((min(xs) if how == "min" else max(xs)) if xs else "")
        return out
    for m in members:
        if how == "first":
            out.append(next((c[i] for i in m if c[i]), ""))
        elif how == "last":
            out.append(next((c[i] for i in reversed(m) if c[i]), ""))
        elif how == "count":
            out.append(str(sum(1 for i in m if c[i])))
        elif how == "blank":
            out.append(str(sum(1 for i in m if not c[i])))
        elif how == "nunique":
            out.append(str(len({c[i] for i in m if c[i]})))
        else:                                               # mode: 가장 많은 값 (같으면 먼저 나온 값)
            cnt = Counter(c[i] for i in m if c[i])
            out.append(max(cnt, key=lambda v: (cnt[v], -_first_pos(c, m, v))) if cnt else "")
    return out


def _first_pos(c: list, m, v) -> int:
    for p, i in enumerate(m):
        if c[i] == v:
            return p
    return 0


def _same_value(c: list, value: str) -> list:
    """칸마다 그 값인지 (둘 다 숫자면 숫자로: 1 = 1.0)."""
    vn = _num(value) if value else None
    if vn is None:
        return [v == value for v in c]
    nums = _nums(c)
    return [x == vn if x is not None else v == value for x, v in zip(nums, c)]


def _step_summarize(t: Table, s: dict, group: Optional[str]) -> tuple:
    by = s.get("by") or group
    k = s.get("_k")
    keys = t.col(by)
    members = _Groups(keys, t.n).members
    names, cols = [by], [[keys[m[0]] for m in members]]
    for a in s.get("aggs") or []:
        names.append(_summary_name(a))
        cols.append(_agg_cells(t.col(a["col"]), members, a["how"], k, s, a["col"]))
    for cnt in s.get("counts") or []:
        hit = _same_value(t.col(cnt["col"]), _text(cnt.get("value")))
        names.append(_count_name(cnt))
        cols.append([str(sum(1 for i in m if hit[i])) for m in members])
    out = Table(names, cols, len(members), [t.rn[m[0]] for m in members])
    info = _info(dropped=t.n - out.n)
    return out, info


def _keys(t: Table, cols: list) -> list:
    """행마다 키 (둘 다 숫자면 숫자로 같게: 1 = 1.0). 빈 칸이 있으면 None (짝 없음)."""
    parts = []
    for name in cols:
        c = t.col(name)
        nums = _nums(c)
        parts.append([x if x is not None else (("t", v) if v else None) for x, v in zip(nums, c)])
    if len(parts) == 1:
        return parts[0]
    return [None if any(p is None for p in ks) else ks for ks in zip(*parts)]


def _step_join(t: Table, s: dict, base) -> tuple:
    if not isinstance(s.get("file"), str) or not s["file"].strip():
        return t, _info()
    right = right_table(s["file"], s.get("sheet"), base)
    left_on, right_on = _str_list(s["left_on"]), _str_list(s["right_on"])
    how = s.get("how", "left")
    rk = _keys(right, right_on)
    index: dict = {}
    for r, key in enumerate(rk):
        if key is not None:
            index.setdefault(key, []).append(r)
    lk = _keys(t, left_on)
    li, ri = [], []
    unmatched = grown = 0
    for i, key in enumerate(lk):
        hit = index.get(key) if key is not None else None
        if hit:
            li.extend([i] * len(hit))
            ri.extend(hit)
            grown += len(hit) - 1
        else:
            unmatched += 1
            if how == "left":
                li.append(i)
                ri.append(None)
    cols = _join_cols(s, right.names)
    new_names = _new_names(t.names, cols)
    base_t = t if li == list(range(t.n)) else t.take(li)
    add = []
    for c in cols:
        rc = right.col(c)
        add.append([rc[r] if r is not None else "" for r in ri])
    out = Table(base_t.names + new_names, base_t.cols + add, len(li), base_t.rn)
    info = _info(dropped=unmatched if how == "inner" else 0, grown=grown, added=new_names)
    if grown:
        info["warnings"].append(f"붙일 표에 같은 키의 행이 여럿 — 행이 {grown}개 늘어남")
    if unmatched:
        info["warnings"].append(f"짝이 없는 행 {unmatched}개" + (" 뺌" if how == "inner" else "는 붙인 열을 빈 칸으로 둠"))
    renamed = [f"{a} → {b}" for a, b in zip(cols, new_names) if a != b]
    if renamed:
        info["warnings"].append("이름이 겹쳐 바꿈: " + ", ".join(renamed))
    return out, info


def _step_melt(t: Table, s: dict) -> tuple:
    ids = _str_list(s.get("id_cols") or []) or []
    vals = _str_list(s.get("value_cols")) if s.get("value_cols") is not None else [c for c in t.names if c not in ids]
    name_col, value_col = _text(s.get("name_col")) or "열", _text(s.get("value_col")) or "값"
    m = len(vals)
    idx = [i for i in range(t.n) for _ in range(m)]
    vcols = [t.col(c) for c in vals]
    cols = [[c[i] for i in idx] for c in (t.col(x) for x in ids)]
    cols.append(vals * t.n)
    cols.append([v for row in zip(*vcols) for v in row])
    out = Table(ids + [name_col, value_col], cols, len(idx), [t.rn[i] for i in idx])
    return out, _info()


def _step_pivot(t: Table, s: dict) -> tuple:
    index = _str_list(s["index"])
    agg = s.get("agg", "first")
    k = s.get("_k")
    ccol, vcol = t.col(s["columns"]), t.col(s["values"])
    nums = None
    if agg in ("mean", "sum"):
        nums, empty, _ = _scan(vcol)
        if not _numeric(nums, empty):
            raise _err(k, s, f"'{s['values']}' 열은 숫자 열이 아님 (평균·합은 숫자 열만)", "first나 count로 모으세요")
    ikeys = list(zip(*(t.col(c) for c in index)))
    first: dict = {}                                       # 행 키 → 처음 나온 행 (새 표의 행 순서)
    for i, key in enumerate(ikeys):
        first.setdefault(key, i)
    order = list(first)
    rpos = {key: r for r, key in enumerate(order)}
    newcols: dict = {}
    cells: dict = {}
    blank_col = dup = 0
    for i in range(t.n):
        cv = ccol[i]
        if not cv:
            blank_col += 1
            continue
        cj = newcols.setdefault(cv, len(newcols))
        cells.setdefault((rpos[ikeys[i]], cj), []).append(i)
    out_cols = [[key[j] for key in order] for j in range(len(index))]
    for cj in range(len(newcols)):
        col = []
        for r in range(len(order)):
            hit = cells.get((r, cj))
            if not hit:
                col.append("")
            elif agg == "count":
                col.append(str(sum(1 for i in hit if vcol[i])))
            elif agg in ("first", "last"):
                vals = [vcol[i] for i in hit if vcol[i]]
                if len(vals) > 1:
                    dup += 1
                col.append((vals[0] if agg == "first" else vals[-1]) if vals else "")
            else:
                xs = [nums[i] for i in hit if nums[i] is not None]
                col.append(_fmt(sum(xs) / len(xs) if agg == "mean" else sum(xs)) if xs else "")
        out_cols.append(col)
    out = Table(index + _new_names(index, list(newcols)), out_cols, len(order), [t.rn[first[key]] for key in order])
    info = _info(dropped=t.n - out.n, added=list(out.names[len(index):]))
    if dup:
        info["warnings"].append(f"같은 칸에 값이 여럿인 곳 {dup}개 — " + ("첫 값을 씀" if agg == "first" else "마지막 값을 씀"))
    if blank_col:
        info["warnings"].append(f"'{s['columns']}'이(가) 빈 칸인 행 {blank_col}개는 열을 만들 수 없어 뺌")
    return out, info


def _step_stack(t: Table, s: dict, base, group: Optional[str], src: str) -> tuple:
    """다른 표를 아래에 (열은 이름으로 맞춤). src = 이쪽 행의 파일 이름 (파일 이름 열을 새로 만들 때)."""
    if not isinstance(s.get("file"), str) or not s["file"].strip():
        return t, _info()
    right = right_table(s["file"], s.get("sheet"), base)
    source = _text(s.get("source")) or None
    names = _stack_names(t.names, right.names, source)
    here = dict(zip(t.names, t.cols))
    if source and source not in here:
        here[source] = [src] * t.n
    there = dict(zip(right.names, right.cols))
    if source:
        there[source] = [Path(s["file"]).name] * right.n
    blank_l, blank_r = [""] * t.n, [""] * right.n
    cols = [here.get(c, blank_l) + there.get(c, blank_r) for c in names]
    out = Table(names, cols, t.n + right.n, t.rn + right.rn)
    info = _info(grown=right.n, added=[c for c in names if c not in t.names])
    if group and group in t.names and group in right.names:
        same = (set(t.col(group)) & set(right.col(group))) - {""}
        if same:
            info["warnings"].append(f"이쪽과 같은 샘플 번호 {len(same)}개 — 같은 샘플로 합쳐짐")
    return out, info


_DT_SEP = re.compile(r"(?P<y>\d{4})(?P<s>[-/.])(?P<m>\d{1,2})(?P=s)(?P<d>\d{1,2})"
                     r"(?:[ T](?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:\.(?P<f>\d{1,6}))?)?)?")
_DT_COMPACT = re.compile(r"(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})"
                         r"(?:[ T](?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:\.(?P<f>\d{1,6}))?)?)?")


def parse_dt(v: str, fmt: Optional[str] = None):
    """칸 글자 → datetime (읽을 수 없으면 None). fmt가 있으면 strptime, 없으면 2026-12-07 · 2026/12/07 · 2026.12.07 · 20261207
    (뒤에 ' HH:MM', ' HH:MM:SS', 'THH:MM:SS.ffffff')."""
    if not v:
        return None
    if fmt:
        try:
            return _dt.datetime.strptime(v, fmt)
        except ValueError:
            return None
    m = _DT_SEP.fullmatch(v) or _DT_COMPACT.fullmatch(v)
    if not m:
        return None
    g = m.groupdict()
    try:
        return _dt.datetime(int(g["y"]), int(g["m"]), int(g["d"]), int(g["H"] or 0), int(g["M"] or 0), int(g["S"] or 0),
                            int((g["f"] or "0").ljust(6, "0")))
    except ValueError:
        return None


def _dates(c: list, fmt: Optional[str]) -> tuple:
    """칸마다 datetime|None, 읽을 수 없는 칸 수 (빈 칸 빼고). 같은 글자는 한 번만 읽음."""
    memo: dict = {}
    out, bad = [], 0
    for v in c:
        d = memo.get(v, memo)
        if d is memo:
            d = memo[v] = parse_dt(v, fmt)
        if d is None and v:
            bad += 1
        out.append(d)
    return out, bad


def _seconds(td) -> float:
    return td.total_seconds()


def _step_datetime(t: Table, s: dict, group: Optional[str]) -> tuple:
    fmt = s.get("format") or None
    col = s["col"]
    ds, bad = _dates(t.col(col), fmt)
    outs: list = []
    for p in s.get("parts") or []:
        if p == "elapsed":
            out = [""] * t.n
            for m in _members(t, group if group != col else None):
                t0 = next((ds[i] for i in m if ds[i] is not None), None)
                if t0 is not None:
                    for i in m:
                        if ds[i] is not None:
                            out[i] = _fmt(_seconds(ds[i] - t0))
        elif p == "weekday":
            out = ["" if d is None else str(d.weekday()) for d in ds]
        elif p == "yday":
            out = ["" if d is None else str(d.timetuple().tm_yday) for d in ds]
        else:
            out = ["" if d is None else str(getattr(d, p)) for d in ds]
        outs.append(out)
    if isinstance(s.get("minus"), str) and s["minus"]:
        d2, bad2 = _dates(t.col(s["minus"]), fmt)
        bad += bad2 if s["minus"] != col else 0
        unit = DT_UNITS[s.get("unit", "s")]
        outs.append(["" if a is None or b is None else _fmt(_seconds(a - b) / unit) for a, b in zip(ds, d2)])
    names, cols = list(t.names), list(t.cols)
    info = _info(added=[])
    for name, out in zip(_dt_names(s), outs):
        if name in names:
            j = names.index(name)
            done = [i for i, (a, b) in enumerate(zip(cols[j], out)) if a != b]
            cols[j] = out
            if done:
                info["cells"][name] = done
                info["changed"] += len(done)
        else:
            names.append(name)
            cols.append(out)
            info["added"].append(name)
    if bad:
        info["warnings"].append(f"날짜로 읽을 수 없는 칸 {bad}개는 빈 칸")
    return t.with_cols(names, cols), info


def _step(t: Table, s: dict, k: int, names: dict, base=None, src: str = "") -> tuple:
    """단계 하나 → (새 표, 정보(cells 포함)). names = {"group", "state"} 이름을 이름 바꾸기·열 빼기·모양 바꾸기에 따라 고침.
    계산 전에 지금 표의 열로 단계를 검사 (긴 표 → 넓은 표 뒤의 단계는 여기서 처음 검사됨)."""
    _check_step(k, s, t.names, names.get("group"), base)
    before = set(t.names)
    op = s["op"]
    s = dict(s, _k=k)
    group = names.get("group")
    if op == "drop_cols":
        drop = set(_cols_of(s))
        keep = [j for j, c in enumerate(t.names) if c not in drop]
        t = t.with_cols([t.names[j] for j in keep], [t.cols[j] for j in keep])
        info = _info()
        if group in drop:
            info["warnings"].append(f"샘플 번호 열 '{group}'을(를) 뺌 — 뒤 단계는 표 전체를 한 샘플로 봄")
    elif op == "rename":
        to = _text(s["to"])
        t = t.with_cols([to if c == s["col"] else c for c in t.names], t.cols)
        info = _info()
        for key, v in names.items():
            if v == s["col"]:
                names[key] = to
    elif op == "fill":
        t, info = _step_fill(t, s, group)
    elif op == "replace":
        t, info = _step_replace(t, s)
    elif op == "filter":
        t, info = _step_filter(t, s)
    elif op == "sort":
        t, info = _step_sort(t, s, group)
    elif op == "formula":
        t, info = _step_formula(t, s, group)
    elif op == "summarize":
        t, info = _step_summarize(t, s, group)
        names["group"] = None
    elif op == "join":
        t, info = _step_join(t, s, base)
    elif op == "melt":
        t, info = _step_melt(t, s)
    elif op == "stack":
        t, info = _step_stack(t, s, base, group, src)
    elif op == "datetime":
        t, info = _step_datetime(t, s, group)
    else:
        t, info = _step_pivot(t, s)
        g = names["group"]
        if g in t.names and len(set(t.col(g))) == t.n:      # 샘플마다 한 행이 됨: 요약처럼 샘플 번호 열이 보통 열로
            names["group"] = None
    for key, v in names.items():                         # 빠진 열 (열 빼기·요약·모양 바꾸기). 상태 열은 아직 안 생긴 열일 수 있음
        if v is not None and v not in t.names and (key == "group" or v in before):
            names[key] = None
    return t, info


def _report(info: dict, op: str, t: Table) -> tuple:
    """단계 정보 → (화면에 줄 정보, 바뀐 칸)."""
    info = dict(info)
    cells = info.pop("cells")
    first = min((v[0] for v in cells.values() if v), default=None)
    return dict(info, op=op, first=first, n_rows=t.n, n_cols=len(t.names)), cells


def _error(e: DataError) -> dict:
    """화면에 줄 오류. 식 오류면 pos·end = 식 안의 글자 위치 (코드 포인트, 0부터, end는 그 뒤)."""
    out = {"step": e.step, "message": getattr(e, "bare", e.issues[0].message), "hint": e.issues[0].hint}
    if getattr(e, "pos", None) is not None:
        out["pos"], out["end"] = e.pos, e.end if e.end is not None else e.pos + 1
    return out


def _run(t: Table, recipe: dict, until: Optional[int], stop: bool = False) -> tuple:
    """단계 적용. stop=False면 틀린 단계에서 DataError (.step), True면 그 단계 앞까지의 결과와 정보의 error."""
    steps = list(recipe.get("steps") or [])
    steps = steps if until is None else steps[:max(0, int(until))]
    error = None
    base = _base_of(recipe)
    try:
        check(t.names, dict(recipe, steps=steps), base)
    except DataError as e:
        if not stop or getattr(e, "step", None) is None:
            raise
        error, steps = e, steps[:e.step]
    names = {"group": recipe.get("group"), "state": recipe.get("state")}     # 이름 바꾸기·열 빼기를 따라감
    report, last = [], {}
    for k, s in enumerate(steps):
        try:
            t, info = _step(t, s, k, names, base, _src_name(recipe))
        except DataError as e:
            e.step = k
            if not stop:
                raise
            error = e
            break
        r, last = _report(info, s["op"], t)
        report.append(r)
    if error is not None and len(report) < len(steps):
        last = {}                                         # 틀린 단계 앞에서 멈춤: 바뀐 칸 표시 없음
    err = None if error is None else _error(error)
    state = names["state"] if names["state"] in t.names else None       # 아직 안 생긴 상태 열 (식·잇기로 만들 열)은 없는 것으로
    return t, {"steps": report, "group": names["group"], "state": state, "n_rows": t.n, "n_cols": len(t.names),
               "error": err}, {"cells": last}


def apply(t: Table, recipe: dict) -> tuple:
    """레시피의 단계를 모두 적용 → (새 표, 정보). 원본 표는 그대로. 틀린 단계가 있으면 DataError (.step = 0부터).
    정보: {"steps": [{"op", "changed": 바뀐 칸 수, "dropped": 빠진 행 수, "moved"(정렬), "first": 처음 바뀐 행,
    "warnings", "n_rows", "n_cols": 그 단계 뒤 크기}], "group"·"state": 단계를 거친 뒤의 샘플 번호 열·상태 열 이름
    (이름 바꾸기 반영, 빼면 None), "n_rows", "n_cols", "error": None}."""
    t, rep, _ = _run(t, recipe, None)
    return t, rep


def apply_until(t: Table, recipe: dict, k: int, stop: bool = True) -> tuple:
    """앞의 k개 단계만 적용 (k = 0이면 원본) → (표, 정보, 바뀐 칸). 화면 미리보기용.
    바뀐 칸 = k번째 단계가 값을 바꾼 칸 {"cells": {열 이름: [행 번호...]}} (그 단계 뒤의 표 기준, 오름차순) — preview(changed=)에.
    stop=True(기본)면 틀린 단계에서 멈추고 그 앞까지의 결과 + 정보의 error {step, message, hint} (화면: 그 단계를 오류로)."""
    return _run(t, recipe, k, stop)


def apply_rows(names: list, rows: list, recipe: dict) -> tuple:
    """행 목록으로 부르기: (열 이름, 행 목록, 레시피) → (열 이름, 행 목록, 정보)."""
    t, rep = apply(Table.from_rows(names, rows), recipe)
    return t.names, t.rows(), rep


# ------------------------------------------------------------ 살펴보기 (화면)

def profile(t: Table, group: Optional[str] = None, cols: Optional[list] = None) -> dict:
    """열마다 {name, kind: number|text, empty: 빈 칸 수, unique: 값 종류 수 (빈 칸 빼고, UNIQUE_CAP에서 멈춤 — unique_more),
    min·max·mean (숫자 열), top: 가장 많은 값 [값, 개수] (글자 열·종류가 적은 열), values: 종류가 FEW_VALUES 이하면
    [[값, 개수]...] (많은 순)}. cols: 이 열들만 (없으면 모두).
    group이 있으면 샘플 수·샘플 길이(최소·최대·중앙)와 같은 샘플의 행이 붙어 있는지 (contiguous)."""
    out_cols = []
    for name, c in zip(t.names, t.cols):
        if cols is not None and name not in cols:
            continue
        nums, empty, _ = _scan(c)
        numeric = _numeric(nums, empty)
        kinds = set(c[:4 * UNIQUE_CAP])
        if len(kinds) <= UNIQUE_CAP:
            kinds = set(c)
        n_kinds = len(kinds) - ("" in kinds)
        d = {"name": name, "kind": "number" if numeric else "text", "empty": empty, "unique": min(n_kinds, UNIQUE_CAP),
             "unique_more": n_kinds > UNIQUE_CAP, "min": None, "max": None, "mean": None, "top": None, "values": None}
        if numeric:
            xs = [x for x in nums if x is not None]
            d["min"], d["max"], d["mean"] = min(xs), max(xs), sum(xs) / len(xs)
        if n_kinds <= FEW_VALUES or (not numeric and n_kinds):
            counts = sorted(([v, n] for v, n in Counter(c).items() if v), key=lambda p: -p[1])
            d["top"] = counts[0] if counts else None
            if n_kinds <= FEW_VALUES:
                d["values"] = counts
        out_cols.append(d)
    out = {"n_rows": t.n, "n_cols": len(t.names), "columns": out_cols, "group": None}
    keys = _group_keys(t, group)
    if keys is not None:
        sizes: dict = {}
        for v in keys:
            sizes[v] = sizes.get(v, 0) + 1
        ls = sorted(sizes.values())
        out["group"] = {"name": group, "samples": len(ls), "contiguous": _contiguous(keys),
                        "length": {"min": ls[0], "max": ls[-1], "median": ls[len(ls) // 2]} if ls else None}
    return out


def preview(t: Table, start: int = 0, n: int = 50, changed: Optional[dict] = None) -> dict:
    """쪽 하나: start번 행부터 n행 (0부터). rn = 그 행들의 원본 행 번호 (파일 줄 번호),
    marks = 바뀐 칸 [[쪽 안의 행 위치, 열 위치]...] (apply_until의 바뀐 칸)."""
    start = max(0, min(int(start), max(0, t.n - 1)))
    stop = min(t.n, start + max(0, int(n)))
    marks = []
    for name, idx in ((changed or {}).get("cells") or {}).items():
        if name not in t.names:
            continue
        j = t.names.index(name)
        a = bisect.bisect_left(idx, start)
        b = bisect.bisect_left(idx, stop)
        marks += [[i - start, j] for i in idx[a:b]]
    marks.sort()
    return {"names": list(t.names), "start": start, "total": t.n, "rows": t.rows(start, stop), "rn": t.rn[start:stop],
            "marks": marks}


def sample_keys(t: Table, group: str) -> list:
    """샘플 번호들 (처음 나온 순서)."""
    return list(dict.fromkeys(t.col(group)))


def sample_series(t: Table, group: Optional[str], key=None) -> dict:
    """샘플 하나의 열 값들 (그래프): {key, rows: 표의 행 번호들, columns: [{name, kind}], values: {이름: 값들}}.
    숫자 열(그 샘플 안에서 판단)은 숫자 (빈 칸·글자는 None), 글자 열은 글자 그대로. 샘플 번호 열은 뺌.
    group이 없으면 표 전체를 한 샘플로 (앞 SERIES_LIMIT행까지, truncated)."""
    if group is None:
        rows = list(range(min(t.n, SERIES_LIMIT)))
        truncated = t.n > SERIES_LIMIT
    else:
        keys = t.col(group)
        key = str(key)
        rows = [i for i, v in enumerate(keys) if v == key]
        truncated = False
        if not rows:
            raise DataError([Issue(None, None, f"샘플 '{key}'이(가) 없음", "샘플 번호를 다시 고르세요")])
    columns, values = [], {}
    for name, c in zip(t.names, t.cols):
        if name == group:
            continue
        cells = [c[i] for i in rows]
        nums, empty = _nums_n(cells)
        if _numeric(nums, empty):
            columns.append({"name": name, "kind": "number"})
            values[name] = nums
        else:
            columns.append({"name": name, "kind": "text"})
            values[name] = cells
    return {"key": key, "rows": rows, "columns": columns, "values": values, "truncated": truncated}


# ------------------------------------------------------------ 저장

def save_csv(path, t: Table) -> int:
    """표 → CSV (UTF-8 BOM: 엑셀에서 한글이 깨지지 않게, 데이터 준비의 다른 내보내기와 같음). 행 수를 돌려줌."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(t.names)
        w.writerows(zip(*t.cols) if t.cols else ([] for _ in range(t.n)))
    return t.n


def new_recipe(source=None, sheet: Optional[str] = None, group: Optional[str] = None, steps: Optional[list] = None,
               state: Optional[str] = None) -> dict:
    """레시피: 원본 파일·시트, 샘플 번호 열(group)·상태 열(state) 이름 (단계 시작 때 이름), 단계들."""
    return {"version": VERSION, "source": None if source is None else str(source), "sheet": sheet, "group": group,
            "state": state, "steps": list(steps or [])}


def recipe_text(recipe: dict) -> str:
    return json.dumps(dict(recipe, version=VERSION), ensure_ascii=False, indent=1)


def parse_recipe(text: str) -> dict:
    """레시피 JSON 글자 → 레시피 (모양만 검사: 열 이름은 표가 있어야 check로)."""
    try:
        r = json.loads(text)
    except ValueError:
        raise _err(None, None, "레시피 파일을 읽을 수 없음", "표 다듬기에서 저장한 레시피 파일인지 확인하세요") from None
    if not isinstance(r, dict) or not isinstance(r.get("steps"), list):
        raise _err(None, None, "레시피 모양이 맞지 않음", "표 다듬기에서 저장한 레시피 파일인지 확인하세요")
    try:
        newer = int(r.get("version") or 0) > VERSION
    except (TypeError, ValueError):
        newer = True
    if newer:
        raise _err(None, None, "더 새 버전에서 만든 레시피임", "BlockLearning을 새 버전으로 바꾼 뒤 여세요")
    for k, st in enumerate(r["steps"]):
        if not isinstance(st, dict) or st.get("op") not in OPS:
            raise _err(k, st, f"모르는 단계 '{st.get('op') if isinstance(st, dict) else st}'",
                       "단계는 " + "·".join(OPS.values()) + " 중 하나여야 합니다")
    out = new_recipe(r.get("source"), r.get("sheet"), r.get("group"), r["steps"], r.get("state"))
    if isinstance(r.get("source_rel"), str):
        out["source_rel"] = r["source_rel"]
    if isinstance(r.get("result"), dict):                     # 저장한 결과 (결과 파일·샘플 번호 열·상태 열·크기)
        out["result"] = r["result"]
    return out


def save_recipe(path, recipe: dict) -> None:
    """레시피 파일 (JSON). 원본 경로는 레시피 파일 기준 상대 경로(source_rel)도 함께 (폴더째 옮겨도 열리게)."""
    r = dict(recipe)
    r.pop("source_rel", None)
    here = Path(path).resolve().parent

    def rel(f):
        try:
            return Path(os.path.relpath(Path(f).resolve(), here)).as_posix()
        except ValueError:                                    # 다른 드라이브
            return None
    if r.get("source"):
        sr = rel(r["source"])
        if sr:
            r["source_rel"] = sr
    base = _base_of(r)
    steps = []
    for st in r.get("steps") or []:                           # 붙일 파일도 레시피 파일 기준 상대 경로를 함께
        if isinstance(st, dict) and st.get("op") in FILE_OPS and isinstance(st.get("file"), str):
            st = {k: v for k, v in st.items() if k != "file_rel"}
            fr = rel(join_path(st["file"], base))
            if fr:
                st["file_rel"] = fr
        steps.append(st)
    r["steps"] = steps
    Path(path).write_text(recipe_text(r), encoding="utf-8")


def load_recipe(path) -> dict:
    """레시피 파일 → 레시피. 원본(source)이 없으면 레시피 파일 기준 상대 경로(source_rel)에서 찾음."""
    r = parse_recipe(Path(path).read_text(encoding="utf-8-sig"))
    here = Path(path).resolve().parent
    rel = r.get("source_rel")
    if rel and not (r.get("source") and Path(r["source"]).exists()):
        cand = here / rel
        if cand.exists():
            r["source"] = str(cand)
    base = _base_of(r)
    for st in r["steps"]:                                     # 붙일 파일: 그 자리에 없으면 레시피 파일 기준 상대 경로
        if st.get("op") in FILE_OPS and isinstance(st.get("file"), str) and isinstance(st.get("file_rel"), str):
            if not join_path(st["file"], base).is_file() and (here / st["file_rel"]).is_file():
                st["file"] = str(here / st["file_rel"])
    return r


def run_recipe(recipe: dict, path=None, sheet: Optional[str] = None) -> tuple:
    """파일을 읽어 레시피를 적용 → (표, 정보). path가 없으면 레시피의 source·sheet (새 파일에 같은 단계를 다시 적용할 때 path)."""
    p = path if path is not None else recipe.get("source")
    if not p:
        raise _err(None, None, "읽을 파일이 없음", "다듬을 CSV나 엑셀 파일을 고르세요")
    return apply(read(p, sheet if path is not None else recipe.get("sheet")), recipe)


def _adapt(s: dict, cols: list, group: Optional[str]) -> tuple:
    """새 파일에 없는 열을 쓰는 단계 → (고친 단계|None(건너뜀), 없는 열들). 건너뛸 수 없으면 DataError (.step은 부른 쪽이)."""
    have = set(cols)
    miss = [c for c in step_refs(s, group) if c not in have]
    if not miss:
        return s, []
    op = s["op"]
    fatal = None
    if op in ("drop_cols", "fill", "replace"):              # 있는 열만으로
        left = [c for c in _cols_of(s) if c in have]
        if not left:
            return None, miss
        s = {k: v for k, v in s.items() if k not in ("col", "cols")}
        s["cols"] = left
        return s, miss
    if op == "summarize":
        by = s.get("by") or group
        if by not in have:
            fatal = by or "(샘플 번호 열)"
        else:
            aggs = [a for a in s.get("aggs") or [] if a.get("col") in have]
            counts = [c for c in s.get("counts") or [] if c.get("col") in have]
            if not aggs and not counts:
                fatal = miss[0]
            else:
                return dict(s, aggs=aggs, counts=counts), miss
    elif op == "melt":
        ids = _str_list(s.get("id_cols") or []) or []
        bad = [c for c in ids if c not in have]
        if bad:
            fatal = bad[0]
        else:
            vals = [c for c in _str_list(s.get("value_cols") or []) or [] if c in have]
            if not vals:
                fatal = miss[0]
            else:
                return dict(s, value_cols=vals), miss
    elif op in ("join", "pivot"):
        fatal = miss[0]
    elif op == "datetime" and s.get("col") in have and s.get("parts"):     # 다른 날짜 열만 없음: 차는 빼고 부분 열만
        return dict(s, minus=None), miss
    if fatal is not None:
        raise _err(None, s, f"열 '{fatal}'이(가) 없음 — 이 단계({OPS[op]})는 건너뛸 수 없음",
                   "새 파일에 그 열이 있는지 확인하세요")
    return None, miss


def run_recipe_on(recipe: dict, path, *, sheet: Optional[str] = None, skip_missing: bool = True) -> tuple:
    """새 파일(⑤ 추론 등)에 같은 단계를 적용 → (표, 정보). skip_missing이면 없는 열(보통 정답·상태 열)을 쓰는 단계는
    건너뛰고 (열 여러 개를 쓰는 단계는 있는 열만으로), 정보의 skipped에 [{step, op, missing, partial}]를 남김.
    요약의 묶는 열·붙이기의 키·긴 표 → 넓은 표의 열처럼 빠지면 결과 모양이 달라지는 경우는 DataError (.step).
    레시피의 샘플 번호 열·상태 열이 새 파일에 없으면 없는 것으로 (정보의 warnings)."""
    t = read(path, sheet)
    base = _base_of(recipe)
    check(t.names, dict(recipe, group=None, state=None, steps=[]))   # 레시피 모양·버전
    names = {"group": recipe.get("group"), "state": recipe.get("state")}
    warnings = []
    for key, label in (("group", "샘플 번호 열"), ("state", "상태 열")):
        if names[key] is not None and names[key] not in t.names:
            if key == "group":
                warnings.append(f"{label} '{names[key]}'이(가) 없어 표 전체를 한 샘플로 봄")
            names[key] = None
    report, skipped = [], []
    for k, s in enumerate(recipe.get("steps") or []):
        _check_op(k, s)
        if s["op"] == "stack":                              # 다른 파일의 행은 추론할 표에 섞지 않음
            if isinstance(s.get("file"), str) and s["file"].strip():
                skipped.append({"step": k, "op": "stack", "missing": [s["file"]], "partial": False})
            continue
        if skip_missing:
            try:
                s2, miss = _adapt(s, t.names, names["group"])
            except DataError as e:
                raise _err(k, s, e.bare, e.issues[0].hint) from None
            if s2 is None:
                skipped.append({"step": k, "op": s["op"], "missing": miss, "partial": False})
                continue
            if s["op"] == "join" and isinstance(s.get("file"), str) and s["file"].strip()                     and not join_path(s["file"], base).is_file():    # 붙일 표가 없음 (보통 학습 때만 쓴 정답 표)
                skipped.append({"step": k, "op": "join", "missing": [s["file"]], "partial": False})
                continue
            if miss:
                skipped.append({"step": k, "op": s["op"], "missing": miss, "partial": True})
            s = s2
        try:
            t, info = _step(t, s, k, names, base)
        except DataError as e:
            e.step = k
            raise
        report.append(_report(info, s["op"], t)[0])
    return t, {"steps": report, "skipped": skipped, "warnings": warnings, "group": names["group"], "state": names["state"],
               "n_rows": t.n, "n_cols": len(t.names)}


def needs_recipe(recipe: dict, names: list) -> bool:
    """이 열 이름들의 파일에 레시피를 적용해야 하는지. 이미 결과 모양(저장한 결과의 열이 상태 열 빼고 다 있음)이고
    원본 모양이 아니면 False (같은 단계를 두 번 적용하지 않게). 둘 다 모자라면 (정답 열이 없는 새 파일 등) 결과에만 있는 열과
    원본에만 있는 열 중 더 많이 가진 쪽으로. 원본과 결과의 열이 같거나 모르면 True."""
    res = recipe.get("result") if isinstance(recipe.get("result"), dict) else {}
    out, src = res.get("names"), res.get("source_names")
    if not isinstance(out, list):
        return True
    have = set(names)
    out_need = set(out) - {res.get("state")}
    src_need = set(src or []) - {recipe.get("state"), res.get("state")}
    has_out = out_need <= have
    has_src = bool(src) and src_need <= have
    if has_out or has_src or not src:
        return not (has_out and not has_src)
    only_out, only_src = set(out) - set(src), set(src) - set(out)      # 둘 다 모자람 (정답 열이 없는 새 파일 등): 더 닮은 쪽
    hit = lambda cols: len(cols & have) / len(cols) if cols else 0.0
    return not hit(only_out) > hit(only_src)


def for_predict(recipe, path, sheet: Optional[str] = None, need: Optional[list] = None) -> tuple:
    """⑤ 추론: 학습 데이터가 표 다듬기 결과면 새 파일에도 같은 단계를 (needs_recipe일 때만) → (읽을 파일 경로, 정보|None).
    적용했으면 결과를 임시 CSV로 쓰고 그 경로 (부른 쪽이 지움). 정보: {total, applied, steps: [{step, op, skipped, partial,
    report}], warnings, n_rows} — report는 run_recipe_on의 단계 정보 (건너뛴 단계는 None). 틀리면 DataError ('표 다듬기 n단계…')."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("steps"), list) or not recipe["steps"]:
        return path, None
    t0 = read(path, sheet)
    if not needs_recipe(recipe, t0.names):
        return path, None
    try:
        t, info = run_recipe_on(recipe, path, sheet=sheet)
    except DataError as e:
        out = DataError([Issue(None, None, "표 다듬기 " + e.issues[0].message, e.issues[0].hint)] + e.issues[1:])
        out.step = getattr(e, "step", None)
        raise out from None
    gone = [c for c in (need or []) if c not in t.names]  # 모델이 쓰는 열이 결과에 없음: 어느 원본 열이 없는지
    if gone:
        raise _missing_for_model(recipe, gone, info, t0.names)
    skipped = {x["step"]: x for x in info["skipped"]}
    reports = iter(info["steps"])
    steps = []
    for k, st in enumerate(recipe["steps"]):
        sk = skipped.get(k)
        full = bool(sk) and not sk["partial"]
        steps.append({"step": st, "op": st.get("op"), "skipped": full, "partial": bool(sk and sk["partial"]),
                      "report": None if full else next(reports, None)})
    import tempfile
    fd, out = tempfile.mkstemp(suffix=".csv", prefix="bl_recipe_")
    os.close(fd)
    save_csv(out, t)
    return out, {"total": len(steps), "applied": sum(1 for x in steps if not x["skipped"]), "steps": steps,
                 "warnings": info["warnings"], "n_rows": t.n, "source_rows": t0.n}


def _origin(name: str, steps: list) -> tuple:
    """결과 열 이름 → (원본 이름, 단계가 만든 열이면 그 단계 번호 또는 None). 이름 바꾸기를 거꾸로 따라감."""
    for k in range(len(steps) - 1, -1, -1):
        s = steps[k]
        op = s.get("op")
        if op == "rename" and _text(s.get("to")) == name:
            name = s.get("col")
        elif op == "formula" and _text(s.get("to")) == name:
            return name, k
        elif op == "datetime" and name in _dt_names(s):
            return name, k
        elif op == "stack" and name == (_text(s.get("source")) or None):
            return name, k
        elif op in ("summarize", "melt", "pivot", "join"):
            return name, k
    return name, None


def _sources(name: str, steps: list, depth: int = 0) -> Optional[set]:
    """결과 열 → 그 열을 만드는 데 쓴 원본 열들 (식·요약·값 세기를 거꾸로). 모르면 None."""
    o, k = _origin(name, steps)
    if k is None:
        return {o}
    if depth > 50:
        return None
    s, before = steps[k], steps[:k]
    used = None
    if s.get("op") == "formula":
        try:
            used = tablexpr.refs(s.get("expr"))
        except tablexpr.FormulaError:
            return None
    elif s.get("op") == "datetime":
        used = [c for c in (s.get("col"), s.get("minus")) if isinstance(c, str) and c]
    elif s.get("op") == "summarize":
        hit = [a for a in s.get("aggs") or [] if isinstance(a, dict) and _summary_name(a) == o] +               [c for c in s.get("counts") or [] if isinstance(c, dict) and _count_name(c) == o]
        if o == s.get("by"):
            return _sources(o, before, depth + 1)
        used = [h.get("col") for h in hit if isinstance(h.get("col"), str)] or None
    if not used:
        return None
    out: set = set()
    for c in used:
        got = _sources(c, before, depth + 1)
        if got is None:
            return None
        out |= got
    return out


def _missing_for_model(recipe: dict, gone: list, info: dict, have: list) -> DataError:
    """⑤ 레시피를 적용한 결과에 모델이 쓰는 열이 없을 때: '원본 열 'x'이(가) 없음 (표 다듬기 n단계가 씀)'."""
    steps = recipe.get("steps") or []
    names: list = []
    for c in gone:
        src = _sources(c, steps)
        if src is None:                                   # 거꾸로 따라갈 수 없음: 건너뛴 단계가 못 찾은 원본 열
            src = set()
            for x in info.get("skipped") or []:
                for m in x.get("missing") or []:
                    o2, k2 = _origin(m, steps[:x["step"]])
                    if k2 is None:
                        src.add(o2)
        names += sorted(n for n in src if n not in have) or [_origin(c, steps)[0]]
    names = list(dict.fromkeys(n for n in names if n))
    at = sorted({x["step"] + 1 for x in info.get("skipped") or [] if set(x.get("missing") or []) & set(names)})
    where = f" (표 다듬기 {', '.join(str(k) for k in at)}단계가 씀)" if at else ""
    msg = "원본 열 " + ", ".join(f"'{n}'" for n in names[:5]) + ("이(가)" if len(names) == 1 else " 등이") + f" 없음{where}"
    return DataError([Issue(None, None, msg, "학습 때 원본 파일과 같은 열이 있는 파일을 고르세요")])


def guess_target(t: Table, group: Optional[str]) -> Optional[str]:
    """상태 열이 없는 결과(요약 뒤 등)의 정답 열 짐작: 값이 2~20가지인 글자 열 중 마지막 (없으면 None)."""
    for name in reversed(t.names):
        if name == group:
            continue
        c = t.col(name)
        nums, empty, _ = _scan(c)
        if _numeric(nums, empty):
            continue
        if 2 <= len(set(c) - {""}) <= 20:
            return name
    return None


def guess_task(t: Table, group: Optional[str], state: Optional[str]) -> Optional[str]:
    """표 다듬기 결과의 과제 짐작: 샘플 번호 열·상태 열이 있을 때, 상태가 샘플 안에서 바뀌면 구간 분할(segmentation),
    샘플마다 같으면 분류(classification). 빈 칸은 보지 않음. 짐작할 수 없으면 None."""
    if not group or not state or group not in t.names or state not in t.names:
        return None
    seen: dict = {}
    for key, v in zip(t.col(group), t.col(state)):
        if not v:
            continue
        w = seen.setdefault(key, v)
        if w != v:
            return "segmentation"
    return "classification" if seen else None


# ------------------------------------------------------------ 작업 (화면 하나가 여는 표 다듬기: 설치형 서버·웹 Pyodide 공통)

SAMPLE_KEYS = 20000       # 화면에 줄 샘플 번호 수 한도 (샘플 고르기 목록)
PAGE = 50                 # 표 한 쪽 행 수


def _follow(name: Optional[str], steps: list) -> Optional[str]:
    """열 이름이 단계들(이름 바꾸기·열 빼기)을 거친 뒤의 이름 (빠지면 None)."""
    for s in steps:
        if name is None:
            return None
        if s.get("op") == "rename" and s.get("col") == name:
            name = _text(s.get("to")) or name
        elif s.get("op") == "drop_cols" and name in _cols_of(s):
            return None
    return name


def guess_group(t: Table) -> Optional[str]:
    """샘플 번호 열 짐작 (②·데이터 준비의 세로로 긴 표와 같은 규칙: data._guess_group)."""
    from blocklearning.data import _guess_group
    j = _guess_group(t.names, t.cols, -1)
    return None if j is None else t.names[j]


class Session:
    """표 다듬기 작업 하나: 원본 표 + 레시피 + 단계 결과 캐시 (고친 단계 앞은 다시 계산하지 않음).
    화면은 set(레시피) → view(k)로 k번째 단계까지의 결과를 보고, page·series·profile로 필요한 만큼만 받는다."""

    def __init__(self, path, sheet: Optional[str] = None, recipe: Optional[dict] = None, name: Optional[str] = None):
        from blocklearning.data import XLSX_EXTS, xlsx_sheet_names
        self.path = str(path)
        self.sheets: list = []
        if Path(self.path).suffix.lower() in XLSX_EXTS:
            self.sheets, auto = xlsx_sheet_names(self.path)
            sheet = sheet if sheet in self.sheets else auto
        else:
            sheet = None
        self.sheet = sheet
        self.name = name or Path(self.path).name
        self.t0 = read(self.path, sheet)
        r = dict(recipe or {})
        self.saved = r.get("result") if isinstance(r.get("result"), dict) else None     # 마지막으로 저장한 결과 (레시피 파일)
        group = r.get("group") if "group" in r else guess_group(self.t0)
        self.recipe = new_recipe(self.path, sheet, group if group in self.t0.names else None, list(r.get("steps") or []),
                                 _text(r.get("state")) or None)
        self._cache: list = [self._origin()]                # i = i번째 단계 뒤 (키, 표, 정보, 바뀐 칸, 샘플 번호 열 이름)
        self._light: dict = {}
        self.error = None
        self._compute()

    # ---------------------------------------------------------- 계산
    def _base(self) -> str:
        return str(Path(self.path).parent)

    def _key(self, steps: list) -> str:
        stamps = [_file_stamp(s.get("file"), self._base()) for s in steps if isinstance(s, dict) and s.get("op") in FILE_OPS]
        return json.dumps([self.recipe["group"], steps, stamps], ensure_ascii=False, sort_keys=True)

    def _origin(self) -> tuple:
        return (self._key([]), self.t0, None, {}, {"group": self.recipe["group"]})

    def set(self, recipe: dict) -> None:
        """새 레시피 (단계·샘플 번호 열·상태 열). 앞에서부터 같은 단계는 캐시를 그대로 씀."""
        names = self.t0.names
        group = recipe.get("group", self.recipe["group"])
        state = recipe.get("state", self.recipe["state"])
        steps = recipe.get("steps")
        self.recipe = new_recipe(self.path, self.sheet, group if group in names else None,
                                 list(steps if isinstance(steps, list) else self.recipe["steps"]), _text(state) or None)
        if self._cache[0][0] != self._key([]):           # 샘플 번호 열이 바뀜: 처음부터
            self._cache = [self._origin()]
        self._compute()

    def _compute(self) -> None:
        steps = self.recipe["steps"]
        self.error = None
        try:
            check(self.t0.names, dict(self.recipe, state=None, steps=steps), self._base())
            valid = len(steps)
        except DataError as e:
            if getattr(e, "step", None) is None:
                raise
            self.error, valid = _error(e), e.step
        for i in range(1, valid + 1):
            key = self._key(steps[:i])
            if i < len(self._cache) and self._cache[i][0] == key:
                continue
            del self._cache[i:]
            _, t, _, _, names = self._cache[i - 1]
            names = dict(names)
            try:
                t2, info = _step(t, steps[i - 1], i - 1, names, self._base(), Path(self.path).name)
            except DataError as e:
                e.step = i - 1
                self.error = _error(e)
                break
            rep, cells = _report(info, steps[i - 1]["op"], t2)
            self._cache.append((key, t2, rep, cells, names))
        del self._cache[min(len(self._cache), valid + 1):]
        live = {id(c) for entry in self._cache for c in entry[1].cols}
        self._light = {k: v for k, v in self._light.items() if k in live}

    def done(self) -> int:
        """오류 없이 계산된 단계 수 (오류가 있으면 그 단계 앞까지)."""
        return len(self._cache) - 1

    def table(self, k: Optional[int] = None) -> Table:
        k = self.done() if k is None else max(0, min(int(k), self.done()))
        return self._cache[k][1]

    def names_at(self, k: int) -> dict:
        """k번째 단계 뒤의 샘플 번호 열·상태 열 이름."""
        k = max(0, min(int(k), self.done()))
        state = _follow(self.recipe["state"], self.recipe["steps"][:k])
        return {"group": self._cache[k][4]["group"], "state": state if state in self._cache[k][1].names else None}

    def _col_kind(self, c: list) -> dict:
        hit = self._light.get(id(c))
        if hit is None or hit[0] is not c:
            nums, empty = _nums_n(c)
            num = _numeric(nums, empty)
            ident = (num and not empty and len(c) > 1 and all(x is not None and x == int(x) for x in nums)
                     and len(set(nums)) == len(nums))          # 정수이고 행마다 다름 = 번호 열 (넓은 → 긴의 처음 값: 그대로)
            hit = self._light[id(c)] = (c, {"kind": "number" if num else "text", "empty": empty, "ident": ident})
        return hit[1]

    # ---------------------------------------------------------- 화면에 줄 것
    def view(self, k: Optional[int] = None, start: int = 0, n: int = PAGE, key=None) -> dict:
        """k번째 단계까지의 결과: 단계마다 정보, 그 표의 열(종류·빈 칸), 샘플 번호들, 표 한 쪽 (key가 있으면 그 샘플만).
        k가 오류 단계 뒤면 오류 앞까지의 결과."""
        k = self.done() if k is None else max(0, min(int(k), self.done()))
        t = self._cache[k][1]
        nm = self.names_at(k)
        steps = []
        for i in range(len(self.recipe["steps"])):
            if i + 1 < len(self._cache):
                steps.append(self._cache[i + 1][2])
            elif self.error and self.error["step"] == i:
                steps.append({"error": self.error})
            else:
                steps.append(None)
        inputs, names = [], list(self.t0.names)                # 단계마다 들어가는 열 이름 (고치기 칸의 열 고르기)
        groups, group = [], self.recipe["group"]              # 단계마다 들어갈 때의 샘플 번호 열 (요약·모양 바꾸기 뒤는 없음)
        for i in range(len(self.recipe["steps"])):
            inputs.append(list(names))
            groups.append(group)
            if i + 1 < len(self._cache):
                names = list(self._cache[i + 1][1].names)
                group = self._cache[i + 1][4]["group"]
        keys = sample_keys(t, nm["group"]) if nm["group"] else []
        return {"name": self.name, "path": self.path, "sheet": self.sheet, "sheets": self.sheets, "recipe": self.recipe,
                "orig": {"rows": self.t0.n, "cols": len(self.t0.names), "names": list(self.t0.names)},
                "steps": steps, "inputs": inputs, "groups": groups, "error": self.error, "k": k, "done": self.done(),
                "group": nm["group"], "state": nm["state"], "n_rows": t.n, "n_cols": len(t.names),
                "cols": [dict(name=c, **self._col_kind(col)) for c, col in zip(t.names, t.cols)],
                "before": None if k == 0 else [dict(name=c, **self._col_kind(col))                 # 고른 단계 앞 (효과 줄: 빈 칸 n → m)
                                               for c, col in zip(self._cache[k - 1][1].names, self._cache[k - 1][1].cols)],
                "samples": keys[:SAMPLE_KEYS], "n_samples": len(keys),
                "changed": sum(len(v) for v in self._cache[k][3].values()),
                "page": self.page(k, start, n, key)}

    def page(self, k: int, start: int = 0, n: int = PAGE, key=None) -> dict:
        """표 한 쪽 (key: 그 샘플의 행만). 바뀐 칸은 k번째 단계가 바꾼 칸."""
        k = max(0, min(int(k), self.done()))
        t, cells = self._cache[k][1], self._cache[k][3]
        group = self.names_at(k)["group"]
        if key is None or group is None:
            return dict(preview(t, start, n, {"cells": cells}), key=None)
        rows = [i for i, v in enumerate(t.col(group)) if v == str(key)]
        start = max(0, min(int(start), max(0, len(rows) - 1)))
        idx = rows[start:start + max(0, int(n))]
        pos = {i: r for r, i in enumerate(idx)}
        marks = sorted([pos[i], t.names.index(c)] for c, v in cells.items() if c in t.names for i in v if i in pos)
        return {"names": list(t.names), "start": start, "total": len(rows), "rows": [[c[i] for c in t.cols] for i in idx],
                "rn": [t.rn[i] for i in idx], "marks": marks, "key": str(key)}

    def series(self, k: int, key=None) -> dict:
        """한 샘플의 그래프 값 (샘플 번호 열이 없으면 앞부분). 상태 열은 글자 그대로도 (상태 띠)."""
        k = max(0, min(int(k), self.done()))
        t = self._cache[k][1]
        nm = self.names_at(k)
        if nm["group"] and key is None and t.n:
            key = t.col(nm["group"])[0]
        out = sample_series(t, nm["group"], key)
        if nm["state"] and nm["state"] in t.names:
            c = t.col(nm["state"])
            out["state"] = [c[i] for i in out["rows"]]
        return out

    def profile(self, k: int, cols: Optional[list] = None) -> dict:
        k = max(0, min(int(k), self.done()))
        return profile(self._cache[k][1], self.names_at(k)["group"], cols)

    # ---------------------------------------------------------- 저장
    def save(self, out, recipe_file=None) -> dict:
        """결과 CSV (모든 단계) + 레시피 파일 (.dltable: 결과 파일·결과의 샘플 번호 열·상태 열도 적어 둠)."""
        if self.error:
            e = self.error
            raise _err(e["step"], self.recipe["steps"][e["step"]], e["message"], e["hint"])
        same = lambda a, b: os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))
        if self.path and same(out, self.path):              # 원본은 그대로 (덮어쓰면 단계를 다시 적용할 원본이 사라짐)
            raise DataError([Issue(None, None, "결과를 원본 파일에 덮어쓸 수 없음", "결과 파일 이름을 원본과 다르게 정하세요")])
        t = self.table()
        save_csv(out, t)
        result = dict(self.meta(), path=str(out))
        if recipe_file:
            save_recipe(recipe_file, dict(self.recipe, result=result))
        self.saved = result
        return dict(result, recipe=None if not recipe_file else str(recipe_file),
                    work=recipe_text(dict(self.recipe, result=result)))

    def meta(self) -> dict:
        """요약 (웹 '내 작업'·② 준비한 데이터 목록, 저장한 결과): 단계 수, 결과 크기, 결과의 샘플 번호 열·상태 열."""
        t = self.table()
        nm = self.names_at(self.done())
        return {"kind": "tablework", "steps": len(self.recipe["steps"]), "rows": t.n, "cols": len(t.names),
                "samples": len(sample_keys(t, nm["group"])) if nm["group"] else None, "group": nm["group"], "state": nm["state"],
                "task": guess_task(t, nm["group"], nm["state"]), "target": nm["state"] or guess_target(t, nm["group"]),
                "names": list(t.names), "source_names": list(self.t0.names)}

    def pandas_code(self, full_paths: bool = False) -> str:
        """레시피를 pandas 코드로 (tablepandas.to_pandas). 틀린 단계가 있으면 DataError (저장과 같음)."""
        if self.error:
            e = self.error
            raise _err(e["step"], self.recipe["steps"][e["step"]], e["message"], e["hint"])
        from blocklearning.tablepandas import to_pandas
        steps = self.recipe["steps"]
        groups = [self._cache[i][4]["group"] for i in range(len(steps))]
        headers = {self.path: self.t0.names != [f"열 {j + 1}" for j in range(len(self.t0.names))]}
        return to_pandas(dict(self.recipe, source=self.path), None if full_paths else self.name,
                         full_paths=full_paths, groups=groups, headers=headers)

    def attached(self) -> list:
        """붙이는 파일들 (웹: 보관함에 사본을 같이 넣을 때) — tablework.attached."""
        return attached(self.recipe, self._base())

    @classmethod
    def load(cls, recipe_file) -> "Session":
        """레시피 파일(.dltable)로 다시 열기. 원본이 없으면 DataError."""
        r = load_recipe(recipe_file)
        src = r.get("source")
        if not src or not Path(src).exists():
            raise _err(None, None, f"원본 표를 찾을 수 없음: {src}", "원본 파일을 레시피 파일과 같은 폴더에 두거나, 표를 다시 고르세요")
        return cls(src, r.get("sheet"), r)
