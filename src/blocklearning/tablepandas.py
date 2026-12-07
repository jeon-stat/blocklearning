"""표 다듬기 레시피 → pandas 파이썬 코드 (앱 밖에서 같은 다듬기를 다시 하려고).

만드는 코드는 pandas·numpy만 씀 (엑셀은 openpyxl). 값은 앱처럼 모두 글자로 다루고 (빈 칸 = ""), 숫자 판단·정렬·빈 칸 규칙·
식의 계산이 앱(tablework·tablexpr)과 같은 값을 내도록 작은 도움 함수를 함께 적는다 (쓰는 것만). 식은 나무(tablexpr.parse)를
함수 호출로 옮겨 적으므로 사용자가 쓴 글을 eval하지 않는다. 이 파일은 pandas가 없어도 코드를 만든다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from blocklearning import tablexpr
from blocklearning import tablework as tw

# ------------------------------------------------------------ 도움 함수 (만드는 코드에 그대로 들어감)
# 이름 → (코드, 먼저 있어야 하는 도움 함수들). 적는 순서는 HELPERS의 순서.
HELPERS: dict = {}


def _h(name: str, deps: tuple, code: str) -> None:
    HELPERS[name] = (code.strip("\n") + "\n", deps)


_h("num", (), '''
THOUSANDS = re.compile(r"[-+]?\\d{1,3}(,\\d{3})+(\\.\\d+)?")


def num(v):
    """칸 글자 → 숫자 (1,234 같은 천 단위 쉼표도). 숫자가 아니거나 빈 칸이면 None."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        if not isinstance(v, str) or not THOUSANDS.fullmatch(v):
            return None
        x = float(v.replace(",", ""))
    return x if math.isfinite(x) else None


def nums(s):
    """열 → 숫자 열 (빈 칸·글자는 NaN)."""
    return pd.Series([num(v) for v in s], index=s.index, dtype=float)


def is_number_col(s):
    """숫자 열: 빈 칸을 빼고 90% 넘게 숫자."""
    filled = int((s != "").sum())
    return filled > 0 and int(nums(s).notna().sum()) >= 0.9 * filled


def fmt(x):
    """숫자 → 칸 글자 (정수면 정수로, 아니면 유효숫자 10자리; 없으면 빈 칸)."""
    if x is None:
        return ""
    x = float(x)
    if x != x or x in (math.inf, -math.inf):
        return ""
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return format(x, ".10g")
''')

_h("read", (), '''
EXCEL_ERRORS = {"#N/A", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#NULL!"}


def cell_text(v):
    """엑셀 칸 → 글자 (날짜는 2026-12-07 또는 2026-12-07 13:30:00, 참·거짓은 TRUE·FALSE, 오류 칸은 빈 칸)."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, datetime.datetime):
        return v.strftime("%Y-%m-%d" if v.time() == datetime.time() else "%Y-%m-%d %H:%M:%S")
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    v = str(v).strip()
    return "" if v in EXCEL_ERRORS else v


def read_table(path, sheet=None, header=True):
    """CSV·엑셀 → 모든 칸이 글자인 표 (앞뒤 공백을 떼고 빈 줄은 뺌; 앱과 같게 읽음).
    CSV는 UTF-8 → cp949 순서로 읽고 구분자는 첫 줄에서 (, ; 탭). header=False면 열 이름은 '열 1, 열 2, …'."""
    if str(path).lower().endswith((".xlsx", ".xlsm")):
        raw = pd.read_excel(path, sheet_name=sheet if sheet else 0, header=None, dtype=object)
        rows = [[cell_text(v) for v in r] for r in raw.itertuples(index=False)]
        rows = [r for r in rows if any(r)]
        width = max((len(r) for r in rows), default=0)
        while width and all(not r[width - 1] for r in rows):       # 모두 빈 맨 끝 열은 뺌
            width -= 1
        rows = [r[:width] for r in rows]
    else:
        data = open(path, "rb").read()
        for enc in ("utf-8-sig", "cp949"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        lines = text.splitlines()
        sep = next((d for d in (",", ";", "\\t") if lines and d in lines[0]), ",")
        rows = [[c.strip() for c in r] for r in csv.reader(lines, delimiter=sep)]
        rows = [r for r in rows if any(r)]
    if not rows:
        return pd.DataFrame(dtype=object)
    if header:
        names, rows = [c or f"열 {j + 1}" for j, c in enumerate(rows[0])], rows[1:]
    else:
        names = [f"열 {j + 1}" for j in range(len(rows[0]))]
    width = max([len(names)] + [len(r) for r in rows])
    names += [f"열 {j + 1}" for j in range(len(names), width)]
    seen = {}
    for j, c in enumerate(names):                                   # 같은 이름은 'a (2)', 'a (3)'
        k = seen.get(c, 0) + 1
        seen[c] = k
        if k > 1:
            while f"{c} ({k})" in seen:
                k += 1
            names[j] = f"{c} ({k})"
            seen[names[j]] = 1
    rows = [r + [""] * (width - len(r)) for r in rows]
    return pd.DataFrame(rows, columns=names, dtype=object)


def no_nan(df):
    """빠진 칸(NaN)을 빈 글자로."""
    return df.astype(object).where(df.notna(), "")
''')

_h("groups", (), '''
def members(df, group):
    """샘플마다 행 위치들 (샘플 번호 열이 없으면 표 전체가 한 샘플)."""
    if group is None:
        return [np.arange(len(df))]
    pos = df.groupby(group, sort=False).indices
    return [pos[k] for k in df[group].drop_duplicates()]
''')

_h("fill_blank", ("num",), '''
def fill_blank(s, keys, how):
    """빈 칸을 같은 샘플(keys)의 앞 값(prev)·뒤 값(next)으로. keys가 None이면 표 전체로."""
    x = s.mask(s == "")
    g = x.groupby(keys, sort=False) if keys is not None else x
    x = g.ffill() if how == "prev" else g.bfill()
    return x.astype(object).where(x.notna(), "")
''')

_h("interp_blank", ("num",), '''
def interp_blank(s, keys):
    """빈 칸을 숫자 보간으로 (샘플 안에서, 행 순서를 x로, 양 끝은 가까운 값). 숫자가 아닌 칸은 그대로 두고 기준으로도 안 씀."""
    y = nums(s).to_numpy()
    blank = (s == "").to_numpy()
    out = s.to_numpy().copy()
    groups = [np.arange(len(s))] if keys is None else list(keys.groupby(keys, sort=False).indices.values())
    for idx in groups:
        holes = np.flatnonzero(blank[idx])
        ok = np.flatnonzero(~np.isnan(y[idx]))
        if not len(holes) or not len(ok):
            continue
        for p in holes:
            a = np.searchsorted(ok, p)
            if a == 0:
                v = y[idx[ok[0]]]
            elif a == len(ok):
                v = y[idx[ok[-1]]]
            else:
                x0, x1 = int(ok[a - 1]), int(ok[a])
                y0, y1 = float(y[idx[x0]]), float(y[idx[x1]])
                v = y0 + (y1 - y0) * (int(p) - x0) / (x1 - x0)
            out[idx[p]] = fmt(v)
    return pd.Series(out, index=s.index, dtype=object)
''')

_h("sort_rows", ("num",), '''
def sort_rows(df, by):
    """안정 정렬 (by = [(열, 내림차순?)], 앞 기준이 먼저). 기준마다: 숫자 칸(숫자로) → 글자 칸(글자로) → 빈 칸은 늘 맨 뒤."""
    for col, desc in reversed(by):
        s = df[col]
        x = nums(s)
        a = x[x.notna()].sort_values(ascending=not desc, kind="stable").index
        t = s[x.isna() & (s != "")].sort_values(ascending=not desc, kind="stable").index
        e = s[x.isna() & (s == "")].index
        df = df.loc[a.append(t).append(e)].reset_index(drop=True)
    return df
''')

_h("formula", ("num",), '''
# 식으로 새 열: 칸 값은 숫자(float)·글자(str)·빈 칸(None)·참거짓(bool). 빈 칸이 섞인 계산은 빈 칸, 비교는 거짓.
class Cols:
    """식에 쓰는 열 값: 숫자 열은 숫자(숫자가 아닌 칸은 글자 그대로), 글자 열은 글자, 빈 칸은 None."""

    def __init__(self, df):
        self.df, self.memo = df, {}

    def __getitem__(self, name):
        if name not in self.memo:
            s = self.df[name]
            if is_number_col(s):
                self.memo[name] = [x if x is not None else (v or None) for x, v in zip(map(num, s), s)]
            else:
                self.memo[name] = [v or None for v in s]
        return self.memo[name]


def to_num(v):
    if type(v) is float or v is None:
        return v
    if type(v) is bool:
        return 1.0 if v else 0.0
    return num(v)


def truth(v):
    if v is None:
        return False
    return v != 0 if type(v) is float else bool(v)


def to_text(vals):
    """계산 결과 → 칸 글자 (정수면 정수로, 참·거짓은 1·0, 계산할 수 없는 값은 빈 칸)."""
    out = []
    for x in vals:
        if x is None:
            out.append("")
        elif type(x) is bool:
            out.append("1" if x else "0")
        elif type(x) is float:
            out.append(fmt(x))
        else:
            out.append(x)
    return out


def _arith(op, x, y):
    if x is None or y is None:
        return None
    x, y = to_num(x), to_num(y)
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
        return None if isinstance(r, complex) else r
    except (ZeroDivisionError, OverflowError):
        return None


def add(a, b): return [_arith("+", x, y) for x, y in zip(a, b)]
def sub(a, b): return [_arith("-", x, y) for x, y in zip(a, b)]
def mul(a, b): return [_arith("*", x, y) for x, y in zip(a, b)]
def div(a, b): return [_arith("/", x, y) for x, y in zip(a, b)]
def mod(a, b): return [_arith("%", x, y) for x, y in zip(a, b)]
def power(a, b): return [_arith("**", x, y) for x, y in zip(a, b)]


def neg(a):
    return [None if y is None else -y for y in map(to_num, a)]


CMP = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _cmp(op, x, y):
    """한쪽이 숫자면 다른 쪽도 숫자로 (안 되면 != 만 참), 둘 다 글자면 글자로. 빈 칸은 거짓."""
    if x is None or y is None:
        return False
    if type(x) is bool:
        x = 1.0 if x else 0.0
    if type(y) is bool:
        y = 1.0 if y else 0.0
    if type(x) is float or type(y) is float:
        x, y = (x if type(x) is float else num(x)), (y if type(y) is float else num(y))
        if x is None or y is None:
            return op == "!="
    return CMP[op](x, y)


def eq(a, b): return [_cmp("=", x, y) for x, y in zip(a, b)]
def ne(a, b): return [_cmp("!=", x, y) for x, y in zip(a, b)]
def lt(a, b): return [_cmp("<", x, y) for x, y in zip(a, b)]
def le(a, b): return [_cmp("<=", x, y) for x, y in zip(a, b)]
def gt(a, b): return [_cmp(">", x, y) for x, y in zip(a, b)]
def ge(a, b): return [_cmp(">=", x, y) for x, y in zip(a, b)]
def and_(a, b): return [truth(x) and truth(y) for x, y in zip(a, b)]
def or_(a, b): return [truth(x) or truth(y) for x, y in zip(a, b)]
def not_(a): return [not truth(x) for x in a]
def if_(c, a, b): return [x if truth(t) else y for t, x, y in zip(c, a, b)]


def _pick(f, cols):
    out = []
    for row in zip(*cols):
        xs = [x for x in (to_num(x) for x in row if x is not None) if x is not None]
        out.append(f(xs) if xs else None)
    return out


def min_(*cols): return _pick(min, cols)
def max_(*cols): return _pick(max, cols)


def math1(fn, a):
    out = []
    for x in a:
        x = to_num(x)
        if x is None:
            out.append(None)
            continue
        try:
            out.append(float(fn(x)))
        except (ValueError, OverflowError):
            out.append(None)
    return out


def round_(a, n=0):
    def r(x):
        p = 10.0 ** n
        y = math.floor(abs(x) * p + 0.5) / p                       # 0.5는 0에서 먼 쪽으로
        return y if x >= 0 else -y
    return math1(r, a)


def log_(a, b=None):
    if b is None:
        return math1(math.log, a)
    out = []
    for x, y in zip(a, b):
        x, y = to_num(x), to_num(y)
        if x is None or y is None:
            out.append(None)
            continue
        try:
            out.append(math.log(x, y))
        except (ValueError, ZeroDivisionError):
            out.append(None)
    return out


def isblank(a): return [x is None for x in a]
def num_(a): return [to_num(x) for x in a]
def text_(a): return [None if x is None else to_text([x])[0] for x in a]
def len_(a): return [0.0 if x is None else float(len(to_text([x])[0])) for x in a]
''')

_h("sample_funcs", ("formula",), '''
# 샘플 안 함수: g = 샘플마다 행 위치들 (members)
def row_(g, n):
    out = [0.0] * n
    for m in g:
        for p, i in enumerate(m):
            out[i] = float(p)
    return out


def count_(g, n):
    out = [0.0] * n
    for m in g:
        for i in m:
            out[i] = float(len(m))
    return out


def shift(a, k, g):
    """같은 샘플의 k행 앞 값 (k < 0이면 뒤 값)."""
    out = [None] * len(a)
    for m in g:
        for p, i in enumerate(m):
            if 0 <= p - k < len(m):
                out[i] = a[m[p - k]]
    return out


def lag(a, k, g): return shift(a, k, g)
def lead(a, k, g): return shift(a, -k, g)
def diff(a, k, g): return sub(a, shift(a, k, g))


def first(a, g, last=False):
    out = [None] * len(a)
    for m in g:
        seq = list(reversed(m)) if last else m
        v = next((a[i] for i in seq if a[i] is not None), None)
        for i in m:
            out[i] = v
    return out


def cumsum(a, g):
    xs, out = [to_num(x) for x in a], [None] * len(a)
    for m in g:
        s = 0.0
        for i in m:
            if xs[i] is not None:
                s += xs[i]
                out[i] = s
    return out


def sample_stat(a, g, how):
    """샘플 전체의 평균(mean)·최대(max)·최소(min)·표준편차(std, 나누기 n)."""
    xs, out = [to_num(x) for x in a], [None] * len(a)
    for m in g:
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
            v = math.sqrt(max(0.0, sum((x - mu) ** 2 for x in vals) / len(vals)))
        for i in m:
            out[i] = v
    return out


def rolling(a, w, g, how):
    """그 행과 앞쪽 w−1행 (샘플 처음은 있는 만큼, 빈 칸은 빼고)의 mean·std·max·min."""
    xs, out = [to_num(x) for x in a], [None] * len(a)
    for m in g:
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
            dq = collections.deque()
            better = (lambda x, y: x >= y) if how == "max" else (lambda x, y: x <= y)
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
''')

_h("summary", ("num",), '''
def summary(s, g, how):
    """샘플마다 요약 칸 (빈 칸은 빼고; 숫자 열이면 숫자로, 글자 열의 최소·최대는 글자 순서)."""
    vals = s.tolist()
    if how in ("mean", "std", "median", "min", "max") and is_number_col(s):
        x = [num(v) for v in vals]
        out = []
        for m in g:
            xs = [x[i] for i in m if x[i] is not None]
            if not xs:
                out.append("")
            elif how == "mean":
                out.append(fmt(sum(xs) / len(xs)))
            elif how == "std":
                mu = sum(xs) / len(xs)
                out.append(fmt(math.sqrt(max(0.0, sum((v - mu) ** 2 for v in xs) / len(xs)))))
            elif how == "median":
                xs = sorted(xs)
                h = len(xs) // 2
                out.append(fmt(xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2))
            else:
                out.append(fmt(min(xs) if how == "min" else max(xs)))
        return out
    out = []
    for m in g:
        cells = [vals[i] for i in m if vals[i]]
        if how in ("min", "max"):
            out.append((min(cells) if how == "min" else max(cells)) if cells else "")
        elif how == "first":
            out.append(cells[0] if cells else "")
        elif how == "last":
            out.append(cells[-1] if cells else "")
        elif how == "count":
            out.append(str(len(cells)))
        elif how == "blank":
            out.append(str(len(m) - len(cells)))
        elif how == "nunique":
            out.append(str(len(set(cells))))
        else:                                                   # mode: 가장 많은 값 (같으면 먼저 나온 값)
            cnt = collections.Counter(cells)
            out.append(max(cnt, key=lambda v: (cnt[v], -cells.index(v))) if cnt else "")
    return out


def count_value(s, g, value):
    """샘플마다 그 값이 나온 행 수 (둘 다 숫자면 숫자로: 1 = 1.0)."""
    vn = num(value) if value else None
    vals = s.tolist()
    hit = [v == value for v in vals] if vn is None else [num(v) == vn if num(v) is not None else v == value for v in vals]
    return [str(sum(1 for i in m if hit[i])) for m in g]
''')

_h("join", ("num",), '''
def join_keys(df, cols, unmatched=False):
    """행마다 잇는 키 (둘 다 숫자면 숫자로 같게: 1 = 1.0). 빈 칸이 있으면 짝 없음 (None, unmatched면 짝이 될 수 없는 값)."""
    parts = []
    for c in cols:
        part = []
        for v in df[c]:
            x = num(v)
            part.append(f"n:{x + 0.0!r}" if x is not None else (f"t:{v}" if v else None))
        parts.append(part)
    keys = ["\\x00".join(ks) if None not in ks else None for ks in zip(*parts)]
    if unmatched:
        keys = [k if k is not None else f"x:{i}" for i, k in enumerate(keys)]
    return pd.Series(keys, index=df.index, dtype=object)


def new_names(taken, cols):
    """붙일 열 이름: 이미 있는 이름이면 '이름_2', '이름_3'…"""
    taken, out = set(taken), []
    for c in cols:
        nm, j = c, 2
        while nm in taken:
            nm, j = f"{c}_{j}", j + 1
        taken.add(nm)
        out.append(nm)
    return out


def join(df, right, left_on, right_on, how="left", cols=None):
    """다른 표의 열을 키로 붙임 (이쪽 행 순서 그대로, 저쪽에 같은 키가 여럿이면 행이 늘어남)."""
    cols = cols or [c for c in right.columns if c not in right_on]
    add = right[cols].copy()
    add.columns = new = new_names(df.columns, cols)
    add["__key__"] = join_keys(right, right_on)
    add = add[add["__key__"].notna()]
    out = df.assign(__key__=join_keys(df, left_on, unmatched=True)).merge(add, on="__key__", how=how)
    out = out.drop(columns="__key__").reset_index(drop=True)
    out[new] = no_nan(out[new])
    return out
''')

_h("pivot", ("num", "join"), '''
def pivot_wide(df, index, columns, values, agg):
    """긴 표 → 넓은 표: index 값마다 한 행 (처음 나온 순), columns 값마다 새 열 (처음 나온 순, 빈 칸인 행은 뺌).
    한 칸에 값이 여럿이면 agg: first·last(빈 칸 빼고) · mean·sum(숫자) · count(빈 칸이 아닌 값 수)."""
    def pick(v):
        v = [x for x in v if x]
        if agg == "count":
            return str(len(v))
        if agg in ("first", "last"):
            return (v[0] if agg == "first" else v[-1]) if v else ""
        xs = [x for x in map(num, v) if x is not None]
        return fmt(sum(xs) / len(xs) if agg == "mean" else sum(xs)) if xs else ""
    rows = df[index].drop_duplicates().reset_index(drop=True)
    part = df[df[columns] != ""]
    new = part[columns].drop_duplicates().tolist()
    if not new:
        return rows
    cell = part.groupby(index + [columns], sort=False)[values].agg(pick)
    wide = cell.unstack(columns).reindex(columns=new)
    wide.columns = new_names(index, new)
    out = rows.merge(wide.reset_index(), on=index, how="left")
    return no_nan(out)
''')

_h("dates", (), '''
DATE_SEP = re.compile(r"(?P<y>\\d{4})(?P<s>[-/.])(?P<m>\\d{1,2})(?P=s)(?P<d>\\d{1,2})"
                      r"(?:[ T](?P<H>\\d{1,2}):(?P<M>\\d{2})(?::(?P<S>\\d{2})(?:\\.(?P<f>\\d{1,6}))?)?)?")
DATE_COMPACT = re.compile(r"(?P<y>\\d{4})(?P<m>\\d{2})(?P<d>\\d{2})"
                          r"(?:[ T](?P<H>\\d{1,2}):(?P<M>\\d{2})(?::(?P<S>\\d{2})(?:\\.(?P<f>\\d{1,6}))?)?)?")


def parse_date(v, fmt=None):
    """칸 글자 → datetime (읽을 수 없으면 None). fmt가 없으면 2026-12-07 · 2026/12/07 · 2026.12.07 · 20261207 (+ HH:MM[:SS])."""
    if not v:
        return None
    if fmt:
        try:
            return datetime.datetime.strptime(v, fmt)
        except ValueError:
            return None
    m = DATE_SEP.fullmatch(v) or DATE_COMPACT.fullmatch(v)
    if not m:
        return None
    g = m.groupdict()
    try:
        return datetime.datetime(int(g["y"]), int(g["m"]), int(g["d"]), int(g["H"] or 0), int(g["M"] or 0),
                                 int(g["S"] or 0), int((g["f"] or "0").ljust(6, "0")))
    except ValueError:
        return None


def to_dates(s, fmt=None):
    memo = {v: parse_date(v, fmt) for v in set(s)}
    return pd.Series([memo[v] for v in s], index=s.index, dtype="datetime64[us]")


def seconds(td):
    """시간 차 → 초 (마이크로초까지)."""
    us = td.astype("timedelta64[us]")
    out = pd.Series(np.nan, index=td.index)
    ok = us.notna()
    out[ok] = us[ok].astype("int64") / 1e6
    return out


def elapsed(d, keys=None):
    """샘플(keys) 안 첫 날짜부터 지난 초."""
    if keys is not None:
        t0 = d.groupby(keys, sort=False).transform("first")
    else:
        t0 = d.dropna().iloc[0] if d.notna().any() else pd.NaT
    return seconds(d - t0)
''')

IMPORTS = {"base": ["import collections", "import csv", "import datetime", "import math", "import operator", "import re", "", "import numpy as np",
                    "import pandas as pd"]}


# ------------------------------------------------------------ 식: 나무 → 함수 호출
_BIN = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "mod", "**": "power"}
_CMPN = {"=": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
_MATH = {"abs": "abs", "floor": "math.floor", "ceil": "math.ceil", "sqrt": "math.sqrt", "exp": "math.exp"}


def _expr_code(node) -> tuple:
    """식 나무 → (파이썬 식 글자, 샘플 함수를 쓰는지)."""
    sample = False

    def ex(nd) -> str:
        nonlocal sample
        k = nd[0]
        if k == "num":
            return f"[{float(nd[1])!r}] * n"
        if k == "str":
            return f"[{nd[1]!r}] * n" if nd[1] != "" else "[None] * n"
        if k == "col":
            return f"v[{nd[1]!r}]"
        if k == "bin":
            return f"{_BIN[nd[1]]}({ex(nd[2])}, {ex(nd[3])})"
        if k == "neg":
            return f"neg({ex(nd[1])})"
        if k == "cmp":
            return f"{_CMPN[nd[1]]}({ex(nd[2])}, {ex(nd[3])})"
        if k in ("and", "or"):
            return f"{k}_({ex(nd[1])}, {ex(nd[2])})"
        if k == "not":
            return f"not_({ex(nd[1])})"
        f, args = nd[1], nd[2]
        if f in tablexpr.SAMPLE_FUNCS:
            sample = True
            if f in ("row", "count"):
                return f"{f}_(g, n)"
            a = ex(args[0])
            if f in ("lag", "lead", "diff"):
                return f"{f}({a}, {int(args[1][1]) if len(args) > 1 else 1}, g)"
            if f in ("first", "last"):
                return f"first({a}, g, last=True)" if f == "last" else f"first({a}, g)"
            if f == "cumsum":
                return f"cumsum({a}, g)"
            if f.startswith("sample_"):
                return f"sample_stat({a}, g, {f[7:]!r})"
            return f"rolling({a}, {int(args[1][1])}, g, {f[8:]!r})"
        if f == "if":
            return f"if_({ex(args[0])}, {ex(args[1])}, {ex(args[2])})"
        if f in ("min", "max"):
            return f"{f}_({', '.join(ex(a) for a in args)})"
        if f == "round":
            return f"round_({ex(args[0])}, {int(args[1][1]) if len(args) > 1 else 0})"
        if f == "log":
            return f"log_({ex(args[0])}" + (f", {ex(args[1])})" if len(args) > 1 else ")")
        if f in ("isblank",):
            return f"isblank({ex(args[0])})"
        if f in ("num", "text", "len"):
            return f"{f}_({ex(args[0])})"
        return f"math1({_MATH[f]}, {ex(args[0])})"
    code = ex(node)
    return code, sample


# ------------------------------------------------------------ 코드 만들기
def _q(v) -> str:
    return repr(v)


def _comment(text: str) -> str:
    return " ".join(str(text).split())


def to_pandas(recipe: dict, src_name: Optional[str] = None, *, full_paths: bool = False, groups: Optional[list] = None,
              headers: Optional[dict] = None) -> str:
    """레시피 → pandas 코드 (글자). src_name = 코드가 읽을 원본 경로 (없으면 레시피 원본의 파일 이름, full_paths면 전체 경로).
    groups[k] = k번째 단계에 들어갈 때의 샘플 번호 열 (작업이 계산해 둔 것; 없으면 단계로 따라감).
    headers = {경로: 머리글이 있는지} (없으면 파일을 읽어 판단). 붙일 파일 경로도 full_paths가 아니면 파일 이름만."""
    base = tw._base_of(recipe)
    src = recipe.get("source") or ""
    headers = dict(headers or {})

    def has_header(path, sheet=None) -> bool:
        key = str(path)
        if key not in headers:
            try:
                names = tw.read(path, sheet).names if path == src else tw.right_table(path, sheet, base).names
                headers[key] = names != [f"열 {j + 1}" for j in range(len(names))]
            except Exception:
                headers[key] = True
        return headers[key]

    def where(path) -> str:
        p = tw.join_path(path, base) if path != src else Path(path)
        return str(p.resolve()) if full_paths else p.name

    src_path = src_name or (where(src) if src else "data.csv")
    stem = Path(src_path).stem
    out_path = str(Path(src_path).with_name(stem + "_다듬음.csv")) if full_paths else stem + "_다듬음.csv"
    need: list = ["num", "read"]
    body: list = []
    group = recipe.get("group")
    steps = recipe.get("steps") or []

    def use(*names):
        for nm in names:
            for d in HELPERS[nm][1]:
                use(d)
            if nm not in need:
                need.append(nm)

    for k, s in enumerate(steps):
        if groups is not None and k < len(groups):
            group = groups[k]
        op = s.get("op")
        lines = _step_code(s, group, use, where, has_header, Path(src).name if src else src_path)
        if lines is None:
            continue
        body.append(f"# {k + 1}. {tw.OPS.get(op, op)}" + (f": {_comment(_describe(s))}" if _describe(s) else ""))
        body += lines
        body.append("")
        group = _group_after(s, group)

    head = [f"# 표 다듬기 레시피 ({len(steps)}단계)를 pandas로 옮긴 코드 — BlockLearning에서 만듦",
            "# 필요한 것: pip install pandas openpyxl",
            "# 실행하면 결과를 새 CSV(OUT)로 저장합니다 (원본은 그대로)." if full_paths else
            "# 원본 파일과 같은 폴더에서 실행하면 결과를 새 CSV(OUT)로 저장합니다 (원본은 그대로).", ""]
    code = head + IMPORTS["base"] + ["", f"SRC = {_q(src_path)}", f"OUT = {_q(out_path)}", ""]
    code.append("")
    order = [nm for nm in HELPERS if nm in need]
    for nm in order:
        code.append(HELPERS[nm][0])
        code.append("")
    code.append(f"df = read_table(SRC, {_q(recipe.get('sheet'))}, header={has_header(src, recipe.get('sheet')) if src else True})")
    code.append("")
    code += body
    code.append('df.to_csv(OUT, index=False, encoding="utf-8-sig")')
    code.append('print(f"{OUT}: {len(df):,}행 × {len(df.columns):,}열")')
    return "\n".join(code).replace("\n\n\n\n", "\n\n\n") + "\n"


def _describe(s: dict) -> str:
    op = s.get("op")
    cols = tw._cols_of(s)
    if op == "drop_cols":
        return ", ".join(cols)
    if op == "rename":
        return f"{s.get('col')} → {s.get('to')}"
    if op == "fill":
        return f"{', '.join(cols)} · {s.get('how')}" + (f" {s.get('value')}" if s.get("how") == "value" else "")
    if op == "filter":
        v = "" if s.get("cmp") in ("empty", "not_empty") else f" {s.get('value')}"
        return f"{s.get('col')} {s.get('cmp')}{v} " + ("남기기" if s.get("keep", True) is not False else "빼기")
    if op == "sort":
        return ", ".join(f"{b.get('col')} {'↓' if b.get('desc') else '↑'}" for b in s.get("by") or [])
    if op == "formula":
        return f"{s.get('to')} = {s.get('expr')}"
    if op in ("join", "stack"):
        return Path(str(s.get("file") or "")).name
    if op == "datetime":
        return str(s.get("col"))
    return ""


def _group_after(s: dict, group: Optional[str]) -> Optional[str]:
    """단계 뒤의 샘플 번호 열 (tablework._check_step과 같은 규칙)."""
    op = s.get("op")
    if op == "drop_cols" and group in tw._cols_of(s):
        return None
    if op == "rename" and group == s.get("col"):
        return tw._text(s.get("to")) or group
    if op == "summarize":
        return None
    if op == "melt":
        return group if group in (tw._str_list(s.get("id_cols") or []) or []) else None
    if op == "pivot":
        return group if group in (tw._str_list(s.get("index") or []) or []) else None
    return group


def _step_code(s: dict, group: Optional[str], use, where, has_header, src_file: str) -> Optional[list]:
    op = s.get("op")
    q = _q
    if op == "drop_cols":
        return [f"df = df.drop(columns={q(tw._cols_of(s))})"]
    if op == "rename":
        return [f"df = df.rename(columns={{{q(s['col'])}: {q(tw._text(s['to']))}}})"]
    if op == "fill":
        cols, how = tw._cols_of(s), s["how"]
        if how == "drop_rows":
            return [f"df = df[(df[{q(cols)}] != \"\").all(axis=1)].reset_index(drop=True)"]
        within = group if s.get("per_sample", True) is not False else None
        out = []
        for c in cols:
            keys = f"df[{q(within)}]" if within is not None and c != within else "None"
            if how == "value":
                out.append(f"df[{q(c)}] = df[{q(c)}].mask(df[{q(c)}] == \"\", {q(tw._text(s.get('value')))})")
            elif how == "interp":
                use("interp_blank")
                out.append(f"df[{q(c)}] = interp_blank(df[{q(c)}], {keys})")
            else:
                use("fill_blank")
                out.append(f"df[{q(c)}] = fill_blank(df[{q(c)}], {keys}, {q(how)})")
        return out
    if op == "replace":
        if "pairs" in s:
            table = {tw._text(a): tw._text(b) for a, b in s["pairs"]}
        else:
            frm = s.get("from")
            table = {tw._text(v): tw._text(s.get("to")) for v in ([frm] if not isinstance(frm, list) else frm)}
        table = {a: b for a, b in table.items() if a != b}
        out = [f"table = {q(table)}"]
        for c in tw._cols_of(s):
            out.append(f"df[{q(c)}] = df[{q(c)}].map(lambda x: table.get(x, x))")
        return out
    if op == "filter":
        c, cmp, value = s["col"], s["cmp"], tw._text(s.get("value")) or ""
        col = f"df[{q(c)}]"
        if cmp == "empty":
            mask = f'{col} == ""'
        elif cmp == "not_empty":
            mask = f'{col} != ""'
        elif not value:
            mask = {"=": f'{col} == ""', "!=": f'{col} != ""'}.get(cmp, "pd.Series(False, index=df.index)")
        else:
            pyop = {"=": "==", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}[cmp]
            vn = tw._num(value)
            if vn is not None:
                use("num")
                mask = f"nums({col}) {pyop} {vn!r}"                 # 숫자로 (글자·빈 칸은 != 에만 맞음)
            elif cmp == "!=":
                mask = f"{col} != {q(value)}"
            else:
                mask = f'({col} != "") & ({col} {pyop} {q(value)})'
        keep = s.get("keep", True) is not False
        return [f"mask = {mask}", f"df = df[{'mask' if keep else '~mask'}].reset_index(drop=True)"]
    if op == "sort":
        use("sort_rows")
        by = [(b["col"], bool(b.get("desc"))) for b in s["by"]]
        return [f"df = sort_rows(df, {q(by)})"]
    if op == "formula":
        use("formula")
        node = tablexpr.parse(s["expr"])
        code, sample = _expr_code(node)
        out = ["n, v = len(df), Cols(df)"]
        if sample:
            use("sample_funcs", "groups")
            out.append(f"g = members(df, {q(group)})")
        out.append(f"df[{q(tw._text(s['to']))}] = to_text({code})")
        return out
    if op == "summarize":
        use("summary", "groups")
        by = s.get("by") or group
        out = [f"g = members(df, {q(by)})", "df = pd.DataFrame({", f"    {q(by)}: df[{q(by)}].drop_duplicates().tolist(),"]
        for a in s.get("aggs") or []:
            out.append(f"    {q(tw._summary_name(a))}: summary(df[{q(a['col'])}], g, {q(a['how'])}),")
        for c in s.get("counts") or []:
            out.append(f"    {q(tw._count_name(c))}: count_value(df[{q(c['col'])}], g, {q(tw._text(c.get('value')))}),")
        out.append("}, dtype=object)")
        return out
    if op == "join":
        if not isinstance(s.get("file"), str) or not s["file"].strip():
            return None
        use("join")
        cols = tw._str_list(s.get("cols") or []) or None
        return [f"right = read_table({q(where(s['file']))}, {q(s.get('sheet'))}, header={has_header(s['file'], s.get('sheet'))})",
                f"df = join(df, right, {q(tw._str_list(s['left_on']))}, {q(tw._str_list(s['right_on']))}, {q(s.get('how', 'left'))}"
                + (f", cols={q(cols)})" if cols else ")")]
    if op == "melt":
        ids = tw._str_list(s.get("id_cols") or []) or []
        vals = tw._str_list(s.get("value_cols")) if s.get("value_cols") is not None else None
        name_col, value_col = tw._text(s.get("name_col")) or "열", tw._text(s.get("value_col")) or "값"
        out = [f"ids = {q(ids)}",
               f"vals = {q(vals)}" if vals is not None else "vals = [c for c in df.columns if c not in ids]",
               "m = len(vals)",
               "melted = pd.DataFrame({c: np.repeat(df[c].to_numpy(dtype=object), m) for c in ids}, dtype=object)",
               f"melted[{q(name_col)}] = np.tile(np.array(vals, dtype=object), len(df))",
               f"melted[{q(value_col)}] = df[vals].to_numpy(dtype=object).reshape(-1)",
               "df = melted"]
        return out
    if op == "pivot":
        use("pivot")
        return [f"df = pivot_wide(df, {q(tw._str_list(s['index']))}, {q(s['columns'])}, {q(s['values'])}, {q(s.get('agg', 'first'))})"]
    if op == "stack":
        if not isinstance(s.get("file"), str) or not s["file"].strip():
            return None
        source = tw._text(s.get("source")) or None
        out = [f"right = read_table({q(where(s['file']))}, {q(s.get('sheet'))}, header={has_header(s['file'], s.get('sheet'))})"]
        if source:
            out += [f"if {q(source)} not in df.columns:", f"    df[{q(source)}] = {q(src_file)}",
                    f"right[{q(source)}] = {q(Path(s['file']).name)}"]
        out.append("df = no_nan(pd.concat([df, right], ignore_index=True))")
        return out
    if op == "datetime":
        use("dates")
        col, fmt = s["col"], s.get("format") or None
        names = tw._dt_names(s)
        out = [f"d = to_dates(df[{q(col)}], {q(fmt)})"]
        parts = {"year": "d.dt.year", "month": "d.dt.month", "day": "d.dt.day", "hour": "d.dt.hour", "minute": "d.dt.minute",
                 "second": "d.dt.second", "weekday": "d.dt.weekday", "yday": "d.dt.dayofyear"}
        j = 0
        for p in s.get("parts") or []:
            if p == "elapsed":
                keys = f"df[{q(group)}]" if group is not None and group != col else "None"
                expr = f"elapsed(d, {keys})"
            else:
                expr = parts[p]
            out.append(f"df[{q(names[j])}] = {expr}.map(fmt)")
            j += 1
        if isinstance(s.get("minus"), str) and s["minus"]:
            unit = tw.DT_UNITS[s.get("unit", "s")]
            div = "" if unit == 1.0 else f" / {unit!r}"
            out.append(f"df[{q(names[j])}] = (seconds(d - to_dates(df[{q(s['minus'])}], {q(fmt)})){div}).map(fmt)")
        return out
    raise ValueError(f"모르는 단계 {op}")
