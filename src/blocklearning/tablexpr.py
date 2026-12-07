"""표 다듬기의 식 (formula 단계): 작은 파서(글자 → 토큰 → 나무) + 열 단위 계산. eval은 쓰지 않는다.

식 모양
  열        [이름] (공백·한글·기호 포함) 또는 이름이 글자·숫자·_ 로만 되어 있으면 그대로 (sensor, 압력)
  값        12 · 1.5 · 2e-3 · '글자' · "글자" (따옴표 안의 같은 따옴표는 두 번: 'it''s')
  연산      + - * / % ** (−·×·÷도 됨) · 비교 = != < <= > >= (== · <> 도 됨) · and or not · 괄호
  함수      abs round(x, n=0) floor ceil sqrt log(x, 밑=e) exp min(a, b, ..) max(..) if(조건, 참, 거짓)
            isblank(x) num(x) text(x) len(x)
  샘플 안   lag(x, k=1) lead(x, k=1) diff(x, k=1) cumsum(x) rolling_mean(x, w) rolling_std(x, w) rolling_max(x, w)
            rolling_min(x, w) row() count() sample_mean(x) sample_max(x) sample_min(x) sample_std(x) first(x) last(x)
            (샘플 번호 열이 있으면 같은 샘플 안에서, 없으면 표 전체를 한 샘플로)

계산 규칙
  - 빈 칸이 섞인 연산·함수의 결과는 빈 칸, 비교는 거짓. and·or·not·if 에서 빈 칸은 거짓.
    min·max는 빈 칸을 빼고 (모두 빈 칸이면 빈 칸), len(빈 칸) = 0, isblank만 빈 칸을 참으로.
  - 숫자 연산에 숫자가 아닌 글자가 들어가면 그 칸은 빈 칸 (경고로 개수를 알림). 0으로 나누기·음수의 제곱근 등도 빈 칸.
  - 비교: 한쪽이 숫자면 다른 쪽도 숫자로 (1 = '1.0' 은 참), 둘 다 글자면 글자로.
  - 결과 칸: 숫자는 정수면 정수로, 참·거짓은 1·0.
  - rolling_*: 그 행과 앞쪽 w−1행 (샘플 처음은 있는 만큼), 빈 칸은 빼고. 표준편차는 모두 모표준편차(나누기 n).
  - first·last·sample_*: 그 샘플의 빈 칸이 아닌 값으로.
"""
from __future__ import annotations

import math
import re
from collections import deque
from typing import Callable, Optional

from blocklearning.data import _num

KEYWORDS = {"and", "or", "not"}
# 함수: 이름 → (값 최소 개수, 최대 개수(None = 몇 개든), 상수여야 하는 값 위치 → 종류)
FUNCS = {
    "abs": (1, 1, {}), "round": (1, 2, {1: "int"}), "floor": (1, 1, {}), "ceil": (1, 1, {}), "sqrt": (1, 1, {}),
    "log": (1, 2, {}), "exp": (1, 1, {}), "min": (1, None, {}), "max": (1, None, {}), "if": (3, 3, {}),
    "isblank": (1, 1, {}), "num": (1, 1, {}), "text": (1, 1, {}), "len": (1, 1, {}),
    "lag": (1, 2, {1: "int"}), "lead": (1, 2, {1: "int"}), "diff": (1, 2, {1: "int"}), "cumsum": (1, 1, {}),
    "rolling_mean": (2, 2, {1: "pos"}), "rolling_std": (2, 2, {1: "pos"}), "rolling_max": (2, 2, {1: "pos"}),
    "rolling_min": (2, 2, {1: "pos"}), "row": (0, 0, {}), "count": (0, 0, {}),
    "sample_mean": (1, 1, {}), "sample_max": (1, 1, {}), "sample_min": (1, 1, {}), "sample_std": (1, 1, {}),
    "first": (1, 1, {}), "last": (1, 1, {}),
}
SAMPLE_FUNCS = {"lag", "lead", "diff", "cumsum", "rolling_mean", "rolling_std", "rolling_max", "rolling_min", "row", "count",
                "sample_mean", "sample_max", "sample_min", "sample_std", "first", "last"}
_ORD = ["2번째", "3번째", "4번째"]
MAX_LEN = 2000                                              # 식 글자 수
MAX_NEST = 20                                               # 괄호·함수·부호가 겹치는 수 (파서 재귀: 웹 Pyodide의 낮은 재귀 한도 기준)
MAX_TREE = 120                                              # 계산 나무 깊이 (a + b + c … 도 한 겹씩: 계산 재귀)


class FormulaError(Exception):
    """식의 오류. pos = 글자 위치 (0부터, 모르면 None)."""

    def __init__(self, message: str, pos: Optional[int] = None, end: Optional[int] = None):
        self.message, self.pos, self.end = message, pos, end          # end: 틀린 곳의 끝 (없으면 pos 한 글자)
        super().__init__(self.text())

    def text(self) -> str:
        return (f"{self.pos + 1}번째 글자 근처: " if self.pos is not None else "") + self.message


# ------------------------------------------------------------ 글자 → 토큰

_NUM = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_NAME = re.compile(r"[^\W\d]\w*")
_OPS = ("**", "<=", ">=", "!=", "<>", "==", "+", "-", "*", "/", "%", "(", ")", "<", ">", "=", ",", "−", "×", "÷")
_OP_SAME = {"−": "-", "×": "*", "÷": "/", "==": "=", "<>": "!="}


def tokens(expr: str) -> list:
    """[(종류, 값, 처음 위치, 끝 위치)...] + ("end"). 종류: num·str·col([이름])·name·op."""
    out, i, n = [], 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "[":
            j = expr.find("]", i + 1)
            if j < 0:
                raise FormulaError("열 이름을 닫는 ]가 없음", i)
            name = expr[i + 1:j].strip()
            if not name:
                raise FormulaError("[ ] 안에 열 이름이 없음", i)
            out.append(("col", name, i, j + 1))
            i = j + 1
            continue
        if ch in "'\"":
            j, buf = i + 1, []
            while True:
                k = expr.find(ch, j)
                if k < 0:
                    raise FormulaError("따옴표가 닫히지 않음", i)
                buf.append(expr[j:k])
                if k + 1 < n and expr[k + 1] == ch:            # '' = 따옴표 글자 하나
                    buf.append(ch)
                    j = k + 2
                    continue
                break
            out.append(("str", "".join(buf), i, k + 1))
            i = k + 1
            continue
        m = _NUM.match(expr, i)
        if m:
            out.append(("num", float(m.group()), i, m.end()))
            i = m.end()
            continue
        m = _NAME.match(expr, i)
        if m:
            out.append(("name", m.group(), i, m.end()))
            i = m.end()
            continue
        for op in _OPS:
            if expr.startswith(op, i):
                out.append(("op", _OP_SAME.get(op, op), i, i + len(op)))
                i += len(op)
                break
        else:
            raise FormulaError(f"알 수 없는 글자 '{ch}'", i)
    out.append(("end", None, n, n))
    return out


# ------------------------------------------------------------ 토큰 → 나무
# 마디: ("num", 값) ("str", 값) ("col", 이름, 위치) ("call", 함수, [값들], 위치) ("bin", 연산, a, b, 위치)
#       ("neg", a, 위치) ("cmp", 연산, a, b, 위치) ("and", a, b) ("or", a, b) ("not", a)

class _Parser:
    def __init__(self, expr: str):
        self.expr, self.t, self.i, self.nest = expr, tokens(expr), 0, 0

    def deeper(self, pos: int, end: int, what: str = "괄호가"):
        self.nest += 1
        if self.nest > MAX_NEST:
            raise FormulaError(f"{what} 너무 깊음 (최대 {MAX_NEST}겹)", pos, end)

    def last_end(self) -> int:
        return self.t[self.i - 1][3] if self.i else 0

    def peek(self):
        return self.t[self.i]

    def take(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def is_op(self, *ops) -> bool:
        k, v = self.t[self.i][:2]
        return k == "op" and v in ops

    def is_word(self, w: str) -> bool:
        k, v = self.t[self.i][:2]
        return k == "name" and v.lower() == w

    def parse(self):
        if self.peek()[0] == "end":
            raise FormulaError("식이 비어 있음")
        node = self.or_()
        k, v, pos, _ = self.peek()
        if k != "end":
            if k == "op" and v == ")":
                raise FormulaError("여는 괄호 없이 닫는 괄호가 있음", pos)
            raise FormulaError(f"식이 여기서 끝나야 함 ('{self.expr[pos:pos + 12]}' 앞에 연산이 빠졌는지 확인)", pos)
        return node

    def or_(self):
        a = self.and_()
        while self.is_word("or"):
            self.take()
            a = ("or", a, self.and_())
        return a

    def and_(self):
        a = self.not_()
        while self.is_word("and"):
            self.take()
            a = ("and", a, self.not_())
        return a

    def not_(self):
        if self.is_word("not"):
            _, _, pos, end = self.take()
            self.deeper(pos, end, "not이")
            a = ("not", self.not_())
            self.nest -= 1
            return a
        return self.cmp()

    def cmp(self):
        a = self.add()
        if self.is_op("=", "!=", "<", "<=", ">", ">="):
            _, op, pos, _ = self.take()
            a = ("cmp", op, a, self.add(), pos)
            if self.is_op("=", "!=", "<", "<=", ">", ">="):
                raise FormulaError("비교를 이어 쓸 수 없음 (and로 나눠 쓰세요)", self.peek()[2])
        return a

    def add(self):
        a = self.mul()
        while self.is_op("+", "-"):
            _, op, pos, _ = self.take()
            a = ("bin", op, a, self.mul(), pos)
        return a

    def mul(self):
        a = self.unary()
        while self.is_op("*", "/", "%"):
            _, op, pos, _ = self.take()
            a = ("bin", op, a, self.unary(), pos)
        return a

    def unary(self):
        if self.is_op("-", "+"):
            _, op, pos, end = self.take()
            self.deeper(pos, end, "부호가")
            a = self.unary()
            self.nest -= 1
            if op == "+":
                return a
            if a[0] == "num":
                return ("num", -a[1])
            return ("neg", a, pos)
        return self.power()

    def power(self):
        a = self.atom()
        if self.is_op("**"):
            _, _, pos, _ = self.take()
            return ("bin", "**", a, self.unary(), pos)           # 오른쪽으로 묶음: 2**3**2 = 2**9, -2**2 = -4
        return a

    def atom(self):
        k, v, pos, end = self.take()
        if k == "num":
            return ("num", v)
        if k == "str":
            return ("str", v)
        if k == "col":
            return ("col", v, pos)
        if k == "op" and v == "(":
            self.deeper(pos, end)
            node = self.or_()
            if not self.is_op(")"):
                raise FormulaError("닫는 괄호가 없음", pos)
            self.take()
            self.nest -= 1
            return node
        if k == "name":
            if v.lower() in KEYWORDS:
                raise FormulaError(f"'{v}' 앞에 값이 있어야 함", pos, end)
            if self.is_op("("):
                self.deeper(pos, end)
                node = self.call(v, pos, end)
                self.nest -= 1
                return node
            return ("col", v, pos)
        if k == "end":
            raise FormulaError("식이 덜 끝남 (값이 더 있어야 함)", pos)
        if k == "op" and v == ")":
            raise FormulaError("괄호 안이 비어 있거나 값이 빠짐", pos)
        raise FormulaError(f"'{v}' 자리에 값이 있어야 함", pos)

    def call(self, name: str, pos: int, name_end: int):
        f = name.lower()
        if f not in FUNCS:
            raise FormulaError(f"모르는 함수 {name}", pos, name_end)
        open_pos = self.take()[2]
        args, spans = [], []
        if not self.is_op(")"):
            while True:
                a0 = self.peek()[2]
                args.append(self.or_())
                spans.append((a0, self.last_end()))
                if self.is_op(","):
                    self.take()
                    continue
                break
        if not self.is_op(")"):
            raise FormulaError(f"함수 {f}의 닫는 괄호가 없음", open_pos)
        self.take()
        lo, hi, const = FUNCS[f]
        if len(args) < lo or (hi is not None and len(args) > hi):
            want = f"{lo}개" if lo == hi else (f"{lo}개 이상" if hi is None else f"{lo}~{hi}개")
            raise FormulaError(f"함수 {f}에는 값이 {want} 들어감 (지금 {len(args)}개)", pos, name_end)
        for j, kind in const.items():
            if j < len(args):
                a = args[j]
                ok = a[0] == "num" and float(a[1]).is_integer() and (kind != "pos" or a[1] >= 1)
                if not ok:
                    what = "1 이상의 정수" if kind == "pos" else "정수"
                    raise FormulaError(f"함수 {f}의 {_ORD[j - 1]} 값은 {what}여야 함", *spans[j])
        return ("call", f, args, pos)


_CACHE: dict = {}


def parse(expr: str):
    """식 → 나무 (같은 식은 다시 읽지 않음). 틀리면 FormulaError."""
    if not isinstance(expr, str):
        raise FormulaError("식이 비어 있음")
    hit = _CACHE.get(expr)
    if hit is None:
        if len(_CACHE) > 256:
            _CACHE.clear()
        if len(expr) > MAX_LEN:
            raise FormulaError(f"식이 너무 김 ({len(expr):,}글자, 최대 {MAX_LEN:,}글자)", MAX_LEN, len(expr))
        node = _Parser(expr).parse()
        _check_depth(node)
        hit = _CACHE[expr] = node
    return hit


def _kids(node) -> list:
    k = node[0]
    if k in ("bin", "cmp"):
        return [node[2], node[3]]
    if k in ("and", "or"):
        return [node[1], node[2]]
    if k in ("neg", "not"):
        return [node[1]]
    if k == "call":
        return list(node[2])
    return []


def _check_depth(root):
    """나무 깊이가 MAX_TREE를 넘으면 오류 (재귀 없이 셈). 위치는 그 깊이에 닿은 연산 (모르면 None)."""
    stack = [(root, 1, None)]
    while stack:
        node, dep, at = stack.pop()
        if node[0] in ("bin", "cmp", "neg", "call", "col"):
            at = node[-1] if isinstance(node[-1], int) else at
        if dep > MAX_TREE:
            raise FormulaError(f"식이 너무 길게 이어짐 (연산이 최대 {MAX_TREE}겹: 나눠서 새 열 여러 개로)", at)
        stack.extend((c, dep + 1, at) for c in _kids(node))


def refs(expr: str) -> list:
    """식이 쓰는 열 이름들 (처음 나온 순)."""
    out: list = []

    def walk(node):
        kind = node[0]
        if kind == "col":
            if node[1] not in out:
                out.append(node[1])
        elif kind == "call":
            for a in node[2]:
                walk(a)
        elif kind in ("bin", "cmp"):
            walk(node[2])
            walk(node[3])
        elif kind in ("and", "or"):
            walk(node[1])
            walk(node[2])
        elif kind in ("neg", "not"):
            walk(node[1])
    walk(parse(expr))
    return out


def funcs(expr: str) -> set:
    """식이 쓰는 함수 이름들."""
    out: set = set()

    def walk(node):
        kind = node[0]
        if kind == "call":
            out.add(node[1])
            for a in node[2]:
                walk(a)
        elif kind in ("bin", "cmp"):
            walk(node[2])
            walk(node[3])
        elif kind in ("and", "or"):
            walk(node[1])
            walk(node[2])
        elif kind in ("neg", "not"):
            walk(node[1])
    walk(parse(expr))
    return out


def col_pos(expr: str, name: str) -> Optional[int]:
    """그 열을 처음 쓰는 글자 위치 (없는 열 오류의 위치)."""
    for k, v, pos, _ in tokens(expr):
        if k in ("col", "name") and v == name:
            return pos
    return None


def col_span(expr: str, name: str) -> Optional[tuple]:
    """그 열을 처음 쓰는 글자 자리 (처음, 끝) — 없는 열 오류의 밑줄."""
    try:
        toks = tokens(expr)
    except FormulaError:
        return None
    for k, v, pos, end in toks:
        if k in ("col", "name") and v == name:
            return pos, end
    return None


def col_text(name: str) -> str:
    """열 이름을 식에 쓰는 모양: 글자·숫자·_ 로만 된 이름(키워드·함수 이름 아님)은 그대로, 아니면 [이름]."""
    if _NAME.fullmatch(name) and name.lower() not in KEYWORDS and name.lower() not in FUNCS:
        return name
    return f"[{name}]"


def rename(expr: str, old: str, new: str) -> str:
    """식 안의 열 old를 new로 (이름 바꾸기를 따라감). 식의 나머지 글자는 그대로."""
    try:
        toks = tokens(expr)
    except FormulaError:
        return expr
    out, last = [], 0
    for idx, (k, v, pos, end) in enumerate(toks):
        is_call = k == "name" and toks[idx + 1][0] == "op" and toks[idx + 1][1] == "("
        if (k == "col" or (k == "name" and not is_call and v.lower() not in KEYWORDS)) and v == old:
            out.append(expr[last:pos])
            out.append(f"[{new}]" if k == "col" else col_text(new))   # 쓴 모양 그대로: [ ]로 썼으면 [ ], 아니면 되는 대로
            last = end
    out.append(expr[last:])
    return "".join(out)


# ------------------------------------------------------------ 계산 (열 단위)

class _C:
    """상수 (모든 행이 같은 값)."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


class Ctx:
    """계산 하나의 준비물: n = 행 수, column(이름) → 칸 값 목록 (float·str·None), members = 샘플마다 행 번호들."""

    def __init__(self, n: int, column: Callable, members: list):
        self.n, self.column, self.members = n, column, members
        self.bad = self.zero = self.domain = 0               # 숫자가 아닌 칸 · 0으로 나눔 · 계산할 수 없음 (경고)


def _tonum(v, ctx: Ctx):
    t = type(v)
    if t is float:
        return v
    if v is None:
        return None
    if t is bool:
        return 1.0 if v else 0.0
    x = _num(v)
    if x is None:
        ctx.bad += 1
    return x


def _truth(v) -> bool:
    if v is None:
        return False
    if type(v) is float:
        return v != 0
    return bool(v)


def _fmt(x) -> str:
    if x is None:
        return ""
    t = type(x)
    if t is bool:
        return "1" if x else "0"
    if t is float:
        if x != x or x in (math.inf, -math.inf):
            return ""
        if x.is_integer() and abs(x) < 1e15:
            return str(int(x))
        return format(x, ".10g")
    return x


def _vec(a, n: int) -> list:
    return [a.v] * n if isinstance(a, _C) else a


def _map1(f, a):
    if isinstance(a, _C):
        return _C(f(a.v))
    return [f(x) for x in a]


def _map2(f, a, b, n: int):
    if isinstance(a, _C) and isinstance(b, _C):
        return _C(f(a.v, b.v))
    if isinstance(a, _C):
        x = a.v
        return [f(x, y) for y in b]
    if isinstance(b, _C):
        y = b.v
        return [f(x, y) for x in a]
    return list(map(f, a, b))


def _arith(op: str, ctx: Ctx):
    def f(x, y):
        if x is None or y is None:
            return None
        if type(x) is not float:
            x = _tonum(x, ctx)
        if type(y) is not float:
            y = _tonum(y, ctx)
        if x is None or y is None:
            return None
        try:
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            if op == "/":
                return x / y
            if op == "%":
                return x % y
            r = x ** y
            if isinstance(r, complex):
                ctx.domain += 1
                return None
            return r
        except ZeroDivisionError:
            ctx.zero += 1
            return None
        except OverflowError:
            ctx.domain += 1
            return None
    return f


_CMPF = {"=": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
         ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


def _compare(op: str):
    g = _CMPF[op]

    def f(x, y):
        if x is None or y is None:
            return False
        tx, ty = type(x), type(y)
        if tx is bool:
            x, tx = (1.0 if x else 0.0), float
        if ty is bool:
            y, ty = (1.0 if y else 0.0), float
        if tx is float or ty is float:
            if tx is not float:
                x = _num(x)
            if ty is not float:
                y = _num(y)
            if x is None or y is None:                        # 숫자와 숫자가 아닌 글자: 같지 않음, 크기는 비교하지 않음
                return op == "!="
            return g(x, y)
        return g(x, y)
    return f


def _math1(fn, ctx: Ctx):
    def f(x):
        if x is None:
            return None
        if type(x) is not float:
            x = _tonum(x, ctx)
            if x is None:
                return None
        try:
            return float(fn(x))
        except (ValueError, OverflowError):
            ctx.domain += 1
            return None
    return f


def _round(x: float, n: int) -> float:
    """반올림 (0.5는 0에서 먼 쪽으로: round(2.5) = 3, round(-2.5) = -3)."""
    p = 10.0 ** n
    y = math.floor(abs(x) * p + 0.5) / p
    return y if x >= 0 else -y


def _text_of(v) -> Optional[str]:
    return None if v is None else _fmt(v)


def evaluate(expr: str, ctx: Ctx) -> list:
    """식을 모든 행에 → 칸 글자 목록 (빈 칸 = "")."""
    r = _ev(parse(expr), ctx)
    n = ctx.n
    if isinstance(r, _C):
        return [_fmt(r.v)] * n
    return [_fmt(v) for v in r]


def _ev(node, ctx: Ctx):
    kind = node[0]
    n = ctx.n
    if kind == "num":
        return _C(float(node[1]))
    if kind == "str":
        return _C(node[1] if node[1] != "" else None)
    if kind == "col":
        return ctx.column(node[1])
    if kind == "bin":
        return _map2(_arith(node[1], ctx), _ev(node[2], ctx), _ev(node[3], ctx), n)
    if kind == "neg":
        def neg(x):
            y = x if type(x) is float else _tonum(x, ctx)
            return None if y is None else -y
        return _map1(neg, _ev(node[1], ctx))
    if kind == "cmp":
        return _map2(_compare(node[1]), _ev(node[2], ctx), _ev(node[3], ctx), n)
    if kind == "and":
        return _map2(lambda x, y: _truth(x) and _truth(y), _ev(node[1], ctx), _ev(node[2], ctx), n)
    if kind == "or":
        return _map2(lambda x, y: _truth(x) or _truth(y), _ev(node[1], ctx), _ev(node[2], ctx), n)
    if kind == "not":
        return _map1(lambda x: not _truth(x), _ev(node[1], ctx))
    return _call(node[1], node[2], ctx)


def _const_int(node) -> int:
    return int(node[1])


def _call(f: str, args: list, ctx: Ctx):
    n = ctx.n
    if f in SAMPLE_FUNCS:
        return _sample_call(f, args, ctx)
    if f == "if":
        c, a, b = (_ev(x, ctx) for x in args)
        if isinstance(c, _C):
            return a if _truth(c.v) else b
        av, bv = _vec(a, n), _vec(b, n)
        return [x if _truth(t) else y for t, x, y in zip(c, av, bv)]
    if f in ("min", "max"):
        vals = [_map1(lambda x: None if x is None else _tonum(x, ctx), _ev(a, ctx)) for a in args]
        pick = min if f == "min" else max

        def g(*xs):
            xs = [x for x in xs if x is not None]
            return pick(xs) if xs else None
        if all(isinstance(v, _C) for v in vals):
            return _C(g(*(v.v for v in vals)))
        return list(map(g, *(_vec(v, n) for v in vals)))
    if f == "round":
        d = _const_int(args[1]) if len(args) > 1 else 0
        return _map1(_math1(lambda x: _round(x, d), ctx), _ev(args[0], ctx))
    if f == "log":
        x = _ev(args[0], ctx)
        if len(args) == 1:
            return _map1(_math1(math.log, ctx), x)
        base = _ev(args[1], ctx)

        def lg(a, b):
            if a is None or b is None:
                return None
            a, b = _tonum(a, ctx), _tonum(b, ctx)
            if a is None or b is None:
                return None
            try:
                return math.log(a, b)
            except (ValueError, ZeroDivisionError):
                ctx.domain += 1
                return None
        return _map2(lg, x, base, n)
    if f == "isblank":
        return _map1(lambda x: x is None, _ev(args[0], ctx))
    if f == "num":
        def to_num(x):
            if x is None or type(x) is float:
                return x
            if type(x) is bool:
                return 1.0 if x else 0.0
            return _num(x)
        return _map1(to_num, _ev(args[0], ctx))
    if f == "text":
        return _map1(_text_of, _ev(args[0], ctx))
    if f == "len":
        return _map1(lambda x: 0.0 if x is None else float(len(_fmt(x))), _ev(args[0], ctx))
    fn = {"abs": abs, "floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt, "exp": math.exp}[f]
    return _map1(_math1(fn, ctx), _ev(args[0], ctx))


# ------------------------------------------------------------ 샘플 안 함수

def _nums_of(x, ctx: Ctx) -> list:
    """값 목록 → 숫자 목록 (빈 칸·숫자가 아닌 칸은 None)."""
    return [v if type(v) is float else (None if v is None else _tonum(v, ctx)) for v in _vec(x, ctx.n)]


def _sample_call(f: str, args: list, ctx: Ctx):
    n, members = ctx.n, ctx.members
    if f == "row":
        out = [0.0] * n
        for m in members:
            for p, i in enumerate(m):
                out[i] = float(p)
        return out
    if f == "count":
        out = [0.0] * n
        for m in members:
            c = float(len(m))
            for i in m:
                out[i] = c
        return out
    x = _ev(args[0], ctx)
    if f in ("lag", "lead", "diff"):
        k = _const_int(args[1]) if len(args) > 1 else 1
        shift = -k if f == "lead" else k
        xv = _vec(x, n)
        prev = [None] * n
        for m in members:
            L = len(m)
            for p, i in enumerate(m):
                q = p - shift
                if 0 <= q < L:
                    prev[i] = xv[m[q]]
        if f != "diff":
            return prev
        return _map2(_arith("-", ctx), xv, prev, n)
    if f == "first" or f == "last":
        xv = _vec(x, n)
        out = [None] * n
        for m in members:
            seq = m if f == "first" else reversed(m)
            v = next((xv[i] for i in seq if xv[i] is not None), None)
            for i in m:
                out[i] = v
        return out
    xs = _nums_of(x, ctx)
    out = [None] * n
    if f == "cumsum":
        for m in members:
            s = 0.0
            for i in m:
                v = xs[i]
                if v is not None:
                    s += v
                    out[i] = s
        return out
    if f.startswith("sample_"):
        how = f[7:]
        for m in members:
            vals = [xs[i] for i in m if xs[i] is not None]
            if not vals:
                continue
            if how == "mean":
                v = sum(vals) / len(vals)
            elif how == "max":
                v = max(vals)
            elif how == "min":
                v = min(vals)
            else:
                mu = sum(vals) / len(vals)
                v = math.sqrt(max(0.0, sum((a - mu) ** 2 for a in vals) / len(vals)))
            for i in m:
                out[i] = v
        return out
    w = _const_int(args[1])
    how = f[8:]
    for m in members:
        if how in ("mean", "std"):
            s = s2 = 0.0
            c = 0
            for p, i in enumerate(m):
                v = xs[i]
                if v is not None:
                    s += v
                    s2 += v * v
                    c += 1
                if p >= w:
                    u = xs[m[p - w]]
                    if u is not None:
                        s -= u
                        s2 -= u * u
                        c -= 1
                if c:
                    mu = s / c
                    out[i] = mu if how == "mean" else math.sqrt(max(0.0, s2 / c - mu * mu))
        else:
            dq: deque = deque()                               # 창 안의 후보 위치 (값이 단조)
            better = (lambda a, b: a >= b) if how == "max" else (lambda a, b: a <= b)
            for p, i in enumerate(m):
                v = xs[i]
                if v is not None:
                    while dq and better(v, xs[m[dq[-1]]]):
                        dq.pop()
                    dq.append(p)
                while dq and dq[0] <= p - w:
                    dq.popleft()
                if dq:
                    out[i] = xs[m[dq[0]]]
    return out
