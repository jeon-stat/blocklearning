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
빈 칸 = 아무것도 없거나 공백뿐인 칸. "NA" 같은 글자는 빈 칸이 아님 (replace로 ""로 바꾼 뒤 채움).
"""
from __future__ import annotations

import bisect
import csv
import json
import operator
import os
from collections import Counter
from pathlib import Path
from typing import Optional

from blocklearning.data import DataError, Issue, _num, _read_table

VERSION = 1
OPS = {"drop_cols": "열 빼기", "rename": "이름 바꾸기", "fill": "빈 칸 채우기", "replace": "값 바꾸기",
       "filter": "행 고르기", "sort": "정렬"}
FILL_HOWS = ("prev", "next", "interp", "value", "drop_rows")
CMPS = ("=", "!=", "<", "<=", ">", ">=", "empty", "not_empty")
NUM_RATIO = 0.9           # 빈 칸 빼고 이만큼 숫자면 숫자 열 (data._text_column과 같은 기준)
FEW_VALUES = 50           # 값 종류가 이 이하면 profile이 값마다 개수를 줌 (상태·범주 열: 바꾸기·고르기 값 고르기)
UNIQUE_CAP = 1000         # profile: 값 종류는 이만큼까지 셈 (넘으면 unique_more)
SERIES_LIMIT = 20000      # sample_series: 샘플 번호 열이 없을 때 그래프로 줄 행 수 한도


class Table:
    """열 단위 표: names[j] = 열 이름, cols[j] = 그 열의 칸 글자들 (모든 열의 길이가 같음), rn[i] = i번 행의 원본 행 번호
    (파일의 줄 번호, 행을 빼거나 정렬해도 따라감). 열 목록은 단계끼리 함께 쓰므로 고치지 말 것."""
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
    return Table.from_rows(names, [r for _, r in rows], strip=False, rn=[k for k, _ in rows])   # _read_rows가 이미 공백을 뗌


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
    e.step, e.bare = k, message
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


def check(names: list, recipe: dict) -> list:
    """레시피가 이 열 이름들에 맞는지 (칸 값은 보지 않음). 맞으면 단계마다 그 단계 뒤의 열 이름들, 아니면 DataError.
    DataError에는 .step (0부터, 레시피 전체 문제면 None)."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("steps", []), list):
        raise _err(None, None, "레시피 모양이 맞지 않음", "steps 목록이 있는 레시피 파일인지 확인하세요")
    if int(recipe.get("version", VERSION) or VERSION) > VERSION:
        raise _err(None, None, "더 새 버전에서 만든 레시피임", "BlockLearning을 새 버전으로 바꾼 뒤 여세요")
    names = list(names)
    group = recipe.get("group")
    if group is not None and group not in names:
        raise _err(None, None, f"샘플 번호 열 '{group}'이(가) 표에 없음", "샘플 번호 열을 다시 고르세요")
    state = recipe.get("state")
    if state is not None and state not in names:
        raise _err(None, None, f"상태 열 '{state}'이(가) 표에 없음", "상태 열을 다시 고르세요")
    after = []
    for k, s in enumerate(recipe.get("steps") or []):
        if not isinstance(s, dict) or s.get("op") not in OPS:
            raise _err(k, s, f"모르는 단계 '{s.get('op') if isinstance(s, dict) else s}'",
                       "단계는 " + "·".join(OPS.values()) + " 중 하나여야 합니다")
        op = s["op"]

        def need(cols, k=k, s=s):
            if not cols:
                raise _err(k, s, "열을 고르지 않음", "이 단계에 쓸 열을 고르세요")
            for c in cols:
                if c not in names:
                    raise _err(k, s, f"열 '{c}'이(가) 없음", "앞 단계에서 그 열의 이름을 바꾸거나 뺐는지 확인하세요")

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
        elif op == "replace" and "pairs" in s:              # 값마다 새 값: [[바꿀 값, 새 값]...]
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
        after.append(list(names))
    return after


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


def _step(t: Table, s: dict, k: int, names: dict) -> tuple:
    """단계 하나 → (새 표, 정보(cells 포함)). names = {"group", "state"} 이름을 이름 바꾸기·열 빼기에 따라 고침."""
    op = s["op"]
    s = dict(s, _k=k)
    group = names.get("group")
    if op == "drop_cols":
        drop = set(_cols_of(s))
        keep = [j for j, c in enumerate(t.names) if c not in drop]
        t = t.with_cols([t.names[j] for j in keep], [t.cols[j] for j in keep])
        info = {"changed": 0, "dropped": 0, "warnings": [], "cells": {}}
        if group in drop:
            info["warnings"].append(f"샘플 번호 열 '{group}'을(를) 뺌 — 뒤 단계는 표 전체를 한 샘플로 봄")
        for key, v in names.items():
            if v in drop:
                names[key] = None
    elif op == "rename":
        to = _text(s["to"])
        t = t.with_cols([to if c == s["col"] else c for c in t.names], t.cols)
        info = {"changed": 0, "dropped": 0, "warnings": [], "cells": {}}
        for key, v in names.items():
            if v == s["col"]:
                names[key] = to
    elif op == "fill":
        t, info = _step_fill(t, s, group)
    elif op == "replace":
        t, info = _step_replace(t, s)
    elif op == "filter":
        t, info = _step_filter(t, s)
    else:
        t, info = _step_sort(t, s, group)
    return t, info


def _report(info: dict, op: str, t: Table) -> tuple:
    """단계 정보 → (화면에 줄 정보, 바뀐 칸)."""
    info = dict(info)
    cells = info.pop("cells")
    first = min((v[0] for v in cells.values() if v), default=None)
    return dict(info, op=op, first=first, n_rows=t.n, n_cols=len(t.names)), cells


def _error(e: DataError) -> dict:
    return {"step": e.step, "message": getattr(e, "bare", e.issues[0].message), "hint": e.issues[0].hint}


def _run(t: Table, recipe: dict, until: Optional[int], stop: bool = False) -> tuple:
    """단계 적용. stop=False면 틀린 단계에서 DataError (.step), True면 그 단계 앞까지의 결과와 정보의 error."""
    steps = list(recipe.get("steps") or [])
    steps = steps if until is None else steps[:max(0, int(until))]
    error = None
    try:
        check(t.names, dict(recipe, steps=steps))
    except DataError as e:
        if not stop or getattr(e, "step", None) is None:
            raise
        error, steps = e, steps[:e.step]
    names = {"group": recipe.get("group"), "state": recipe.get("state")}     # 이름 바꾸기·열 빼기를 따라감
    report, last = [], {}
    for k, s in enumerate(steps):
        try:
            t, info = _step(t, s, k, names)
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
    return t, {"steps": report, "group": names["group"], "state": names["state"], "n_rows": t.n, "n_cols": len(t.names),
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
    if r.get("source"):
        try:
            r["source_rel"] = Path(os.path.relpath(Path(r["source"]).resolve(), Path(path).resolve().parent)).as_posix()
        except ValueError:                                    # 다른 드라이브
            pass
    Path(path).write_text(recipe_text(r), encoding="utf-8")


def load_recipe(path) -> dict:
    """레시피 파일 → 레시피. 원본(source)이 없으면 레시피 파일 기준 상대 경로(source_rel)에서 찾음."""
    r = parse_recipe(Path(path).read_text(encoding="utf-8-sig"))
    rel = r.get("source_rel")
    if rel and not (r.get("source") and Path(r["source"]).exists()):
        cand = Path(path).resolve().parent / rel
        if cand.exists():
            r["source"] = str(cand)
    return r


def run_recipe(recipe: dict, path=None, sheet: Optional[str] = None) -> tuple:
    """파일을 읽어 레시피를 적용 → (표, 정보). path가 없으면 레시피의 source·sheet (새 파일에 같은 단계를 다시 적용할 때 path)."""
    p = path if path is not None else recipe.get("source")
    if not p:
        raise _err(None, None, "읽을 파일이 없음", "다듬을 CSV나 엑셀 파일을 고르세요")
    return apply(read(p, sheet if path is not None else recipe.get("sheet")), recipe)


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
                                 r.get("state") if r.get("state") in self.t0.names else None)
        self._cache: list = [self._origin()]                # i = i번째 단계 뒤 (키, 표, 정보, 바뀐 칸, 샘플 번호 열 이름)
        self._light: dict = {}
        self.error = None
        self._compute()

    # ---------------------------------------------------------- 계산
    def _key(self, steps: list) -> str:
        return json.dumps([self.recipe["group"], steps], ensure_ascii=False, sort_keys=True)

    def _origin(self) -> tuple:
        return (self._key([]), self.t0, None, {}, {"group": self.recipe["group"]})

    def set(self, recipe: dict) -> None:
        """새 레시피 (단계·샘플 번호 열·상태 열). 앞에서부터 같은 단계는 캐시를 그대로 씀."""
        names = self.t0.names
        group = recipe.get("group", self.recipe["group"])
        state = recipe.get("state", self.recipe["state"])
        steps = recipe.get("steps")
        self.recipe = new_recipe(self.path, self.sheet, group if group in names else None,
                                 list(steps if isinstance(steps, list) else self.recipe["steps"]), state if state in names else None)
        if self._cache[0][0] != self._key([]):           # 샘플 번호 열이 바뀜: 처음부터
            self._cache = [self._origin()]
        self._compute()

    def _compute(self) -> None:
        steps = self.recipe["steps"]
        self.error = None
        try:
            check(self.t0.names, dict(self.recipe, state=None, steps=steps))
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
                t2, info = _step(t, steps[i - 1], i - 1, names)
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
        return {"group": self._cache[k][4]["group"], "state": _follow(self.recipe["state"], self.recipe["steps"][:k])}

    def _col_kind(self, c: list) -> dict:
        hit = self._light.get(id(c))
        if hit is None or hit[0] is not c:
            nums, empty = _nums_n(c)
            hit = self._light[id(c)] = (c, {"kind": "number" if _numeric(nums, empty) else "text", "empty": empty})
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
        for i in range(len(self.recipe["steps"])):
            inputs.append(list(names))
            if i + 1 < len(self._cache):
                names = list(self._cache[i + 1][1].names)
        keys = sample_keys(t, nm["group"]) if nm["group"] else []
        return {"name": self.name, "path": self.path, "sheet": self.sheet, "sheets": self.sheets, "recipe": self.recipe,
                "orig": {"rows": self.t0.n, "cols": len(self.t0.names), "names": list(self.t0.names)},
                "steps": steps, "inputs": inputs, "error": self.error, "k": k, "done": self.done(),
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
                "samples": len(sample_keys(t, nm["group"])) if nm["group"] else None, "group": nm["group"], "state": nm["state"]}

    @classmethod
    def load(cls, recipe_file) -> "Session":
        """레시피 파일(.dltable)로 다시 열기. 원본이 없으면 DataError."""
        r = load_recipe(recipe_file)
        src = r.get("source")
        if not src or not Path(src).exists():
            raise _err(None, None, f"원본 표를 찾을 수 없음: {src}", "원본 파일을 레시피 파일과 같은 폴더에 두거나, 표를 다시 고르세요")
        return cls(src, r.get("sheet"), r)
