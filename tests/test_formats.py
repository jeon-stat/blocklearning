"""흔한 데이터 모양: 엑셀(.xlsx), train·test로 나뉜 폴더, 클래스 폴더 안의 깊은 폴더, 껍데기 폴더, gif·tif·webp 그림."""
import zipfile
from pathlib import Path

import numpy as np
import pytest

from blocklearning import audio as A
from blocklearning import data as D

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
RNS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def _xlsx(path: Path, rows: list, date_cols=(), first_sheet_file="sheet2.xml"):
    """엑셀이 쓰는 모양 그대로의 작은 xlsx: 글자는 공유 문자열, 날짜는 일련번호 + 날짜 서식, 빈 칸은 칸 자체가 없음.
    첫 시트가 sheet2.xml (통합 문서의 관계를 따라가는지 봄), sheet1.xml은 쓰지 않는 다른 시트."""
    shared, idx = [], {}

    def col(j):
        s = ""
        j += 1
        while j:
            j, r = divmod(j - 1, 26)
            s = chr(65 + r) + s
        return s

    xml_rows = []
    for i, row in enumerate(rows, start=1):
        cells = []
        for j, v in enumerate(row):
            ref = f"{col(j)}{i}"
            if v is None:
                continue
            if isinstance(v, str):
                k = idx.setdefault(v, len(shared))
                if k == len(shared):
                    shared.append(v)
                cells.append(f'<c r="{ref}" t="s"><v>{k}</v></c>')
            else:
                style = ' s="1"' if j in date_cols else ""
                cells.append(f'<c r="{ref}"{style}><v>{v}</v></c>')
        xml_rows.append(f'<row r="{i}">{"".join(cells)}</row>')
    sheet = f'<?xml version="1.0"?><worksheet {NS}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
    other = f'<?xml version="1.0"?><worksheet {NS}><sheetData><row r="1"><c r="A1"><v>999</v></c></row></sheetData></worksheet>'
    sst = f'<?xml version="1.0"?><sst {NS}>' + "".join(f"<si><t>{s}</t></si>" for s in shared) + "</sst>"
    styles = (f'<?xml version="1.0"?><styleSheet {NS}><numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy\\-mm\\-dd hh:mm"/></numFmts>'
              '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="164"/></cellXfs></styleSheet>')
    wb = (f'<?xml version="1.0"?><workbook {NS} {RNS}><sheets><sheet name="데이터" sheetId="2" r:id="rId9"/>'
          '<sheet name="다른" sheetId="1" r:id="rId1"/></sheets></workbook>')
    rels = ('<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId9" Target="worksheets/{first_sheet_file}"/><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr(f"xl/worksheets/{first_sheet_file}", sheet)
        z.writestr("xl/worksheets/sheet1.xml", other)
        z.writestr("xl/sharedStrings.xml", sst)
        z.writestr("xl/styles.xml", styles)
    return path


# ---------------------------------------------------------------- 엑셀

def test_xlsx_reads_first_sheet_with_text_dates_and_blanks(tmp_path):
    rows = [["시각", "온도", "등급", "정답"]]
    for i in range(12):
        rows.append([46023 + i / 24, 20 + i * 0.5 if i != 3 else None, "A" if i % 2 else "B", "정상" if i % 3 else "이상"])
    f = _xlsx(tmp_path / "t.xlsx", rows, date_cols=(0,))
    got = D._read_rows(f)
    assert got[0] == (1, ["시각", "온도", "등급", "정답"])
    assert got[1][1] == ["2026-01-01 00:00:00", "20.0", "B", "이상"]
    assert got[2][1][0] == "2026-01-01 01:00:00"            # 00:59:59로 밀리지 않음
    assert got[4][1][1] == ""                                # 빈 칸 (엑셀은 칸을 아예 안 씀)
    assert all(len(r) == 4 for _, r in got)                  # 칸 수를 맞춤
    d = D.load_csv(str(f))
    assert d.task == "classification" and d.X_train.shape[1] == 3   # 온도 + 등급 원-핫 2칸 (시각은 행마다 달라 안 씀)


def test_xlsx_works_for_forecast_and_label_table(tmp_path):
    from blocklearning.forecast import load_forecast_csv
    rows = [["시각", "전력"]] + [[46023 + i / 24, float(np.sin(i / 3) * 10 + 50)] for i in range(300)]
    d = load_forecast_csv(str(_xlsx(tmp_path / "f.xlsx", rows, date_cols=(0,))), window=24, horizon=6)
    assert d.X_train.shape[0] > 10
    table = _xlsx(tmp_path / "lab.xlsx", [["file", "label"], ["a.csv", "x"], ["b.csv", "y"]])
    assert D._label_table(str(table), {"a", "b"}, D._series_key) == {"a": "x", "b": "y"}


def test_old_xls_and_broken_xlsx_say_what_to_do(tmp_path):
    (tmp_path / "old.xls").write_bytes(b"\xd0\xcf\x11\xe0 not a zip")
    with pytest.raises(D.DataError, match="xls"):
        D._read_rows(tmp_path / "old.xls")
    (tmp_path / "bad.xlsx").write_bytes(b"not a zip")
    with pytest.raises(D.DataError, match="엑셀 파일을 열 수 없음"):
        D._read_rows(tmp_path / "bad.xlsx")


# ---------------------------------------------------------------- 이미지 폴더 모양

def _img(path: Path, v: int, fmt=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((12, 12), v, np.uint8)).save(path, format=fmt)


def test_image_train_test_split_folders_are_merged(tmp_path):
    for split in ("train", "test"):
        for c, v in (("cat", 30), ("dog", 220)):
            for k in range(3):
                _img(tmp_path / "data" / split / c / f"{k}.png", v)
    d = D.load_image_folder(str(tmp_path / "data"), size=8)
    assert d.classes == ["cat", "dog"] and len(d.y_train) + len(d.y_test) == 12
    assert any("train" in n for n in d.source.get("notes", []))


def test_image_deep_folders_wrapper_and_more_formats(tmp_path):
    root = tmp_path / "dataset"                               # 껍데기 폴더: dataset/images/<클래스>/…
    for k in range(3):
        _img(root / "images" / "ok" / "a" / f"{k}.png", 40)
        _img(root / "images" / "ok" / "b" / f"{k}.gif", 40, "GIF")  # 클래스 안의 깊은 폴더, gif
        _img(root / "images" / "ng" / f"{k}.tif", 200, "TIFF")
        _img(root / "images" / "ng" / f"{k}.webp", 200, "WEBP")
    d = D.load_image_folder(str(root), size=8)
    assert d.classes == ["ng", "ok"] and len(d.y_train) + len(d.y_test) == 12


def test_image_split_folders_without_classes_explain(tmp_path):
    for split in ("train", "test"):
        for k in range(3):
            _img(tmp_path / "d" / split / f"{k}.png", 100)
    with pytest.raises(D.DataError, match="train·test 폴더 안에 클래스 폴더가 없음"):
        D.load_image_folder(str(tmp_path / "d"), size=8)


def test_image_files_reach_deep_folders(tmp_path):
    _img(tmp_path / "top.png", 1)
    _img(tmp_path / "a" / "b" / "deep.png", 1)
    assert [(n, c) for n, _, c in D.image_files(str(tmp_path))] == [("a/b/deep.png", "a"), ("top.png", None)]


# ---------------------------------------------------------------- 시계열 폴더 모양

def _series(path: Path, k: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("v\n" + "\n".join(str(np.sin(i / (2 + k))) for i in range(30)), encoding="utf-8")


def test_series_split_folders_merge_classes_not_split_names(tmp_path):
    for split in ("train", "test"):
        for c in ("normal", "fault"):
            for k in range(3):
                _series(tmp_path / split / c / f"{split}_{k}.csv", k)
    files, mode, notes = D._series_files(str(tmp_path))
    assert mode == "folders" and sorted({c for _, _, c in files}) == ["fault", "normal"] and len(files) == 12
    assert any("train" in n for n in notes)


def test_series_split_folders_without_classes_are_not_classes(tmp_path):
    for split in ("train", "test"):
        for k in range(3):
            _series(tmp_path / split / f"{k}.csv", k)
    files, mode, notes = D._series_files(str(tmp_path))
    assert mode == "none" and len(files) == 6 and any("정답이 아님" in n for n in notes)


def test_series_folder_reads_excel_samples(tmp_path):
    for c in ("a", "b"):
        for k in range(2):
            _xlsx(tmp_path / c / f"{k}.xlsx", [["v"]] + [[float(np.sin(i / (2 + k)))] for i in range(20)])
    files, mode, _ = D._series_files(str(tmp_path))
    assert mode == "folders" and len(files) == 4 and all(n.endswith(".xlsx") for n, _, _ in files)


# ---------------------------------------------------------------- 소리 폴더 모양

def test_audio_split_and_deep_folders(tmp_path):
    t = np.arange(A.SR) / A.SR
    for split in ("train", "test"):
        for c, hz in (("low", 200), ("high", 1500)):
            p = tmp_path / split / c / "rec" / f"{split}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(A.write_wav(0.3 * np.sin(2 * np.pi * hz * t), A.SR))
    (tmp_path / "readme.txt").write_text("x")
    files, other = A.audio_files(str(tmp_path))
    assert sorted(c for _, _, c in files) == ["high", "high", "low", "low"] and other == {"txt": 1}


# ---------------------------------------------------------------- 세로로 긴 시계열 (한 행 = 한 시점, 샘플 번호 열)

def _long_csv(path: Path, n_samples=24, mixed=False, header="id,t,x,y,label"):
    rng = np.random.default_rng(0)
    lines = [header]
    for k in range(n_samples):
        lab = "fault" if k % 2 else "ok"
        for i in range(30 + k % 5):                           # 샘플마다 길이가 다름
            x = np.sin(i / 3) + (0.8 * np.sin(i) if k % 2 else 0) + rng.normal(0, 0.05)
            cell = "" if i == 5 else f"{x:.4f}"                # 빈 칸 하나 (앞뒤 값으로 메움)
            y = "ok" if mixed and k == 3 and i == 7 else lab
            lines.append(f"s{k:02d},{i},{cell},{np.cos(i / 5):.4f},{y}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_long_csv_groups_rows_into_samples(tmp_path):
    f = _long_csv(tmp_path / "long.csv")
    cols = D.csv_columns(str(f))
    assert cols["group"] == 0 and cols["group_skip"] == [1]    # id = 샘플 번호 (정답 열도 덩어리지만 종류가 적음), t = 샘플마다 다시 세는 순번
    d = D.load_csv(str(f), targets=[4], skip=[1], group=0)
    L = d.source["length"]
    assert L == 32 and d.source["values"] == ["x", "y"]       # 길이 중앙값, 숫자 값 열마다 채널
    assert len(d.y_train) + len(d.y_test) == 24 and d.X_train.shape[1] == 2 * L and d.classes == ["fault", "ok"]
    s = d.summary()
    assert [c["role"] for c in s["columns"]] == ["group", "skip", "input", "input", "target"]


def test_long_csv_mixed_label_in_one_sample_is_an_error(tmp_path):
    f = _long_csv(tmp_path / "long.csv", mixed=True)
    with pytest.raises(D.DataError, match="샘플 's03'의 정답이 2가지"):
        D.load_csv(str(f), targets=[4], skip=[1], group=0)


def test_long_csv_reload_and_predict(tmp_path):
    torch = pytest.importorskip("torch")
    from blocklearning.core import Studio
    from blocklearning import predict as P
    f = _long_csv(tmp_path / "long.csv")
    s = Studio()
    c, r = s.call("POST", "/api/data/load", {"path": str(f), "targets": [4], "skip": [1], "group": 0})
    assert c == 200, r
    shape = s.data.X_train.shape
    assert s.load_source(s.data.source)["length"] == s.data.source["length"] and s.data.X_train.shape == shape   # 프로젝트 다시 열기
    c, r = s.call("POST", "/api/data/load", {"roles_reload": {"targets": [4], "skip": [1], "group": 0, "length": 16}})
    assert c == 200 and s.data.X_train.shape[1] == 2 * 16
    new = _long_csv(tmp_path / "new.csv", n_samples=6, header="id,t,x,y,label")
    names, X, labels = P._read_csv(s.data, str(new))
    assert names == [f"s{k:02d}" for k in range(6)] and X.shape == (6, 2 * 16) and labels[:2] == ["ok", "fault"]
    lines = new.read_text(encoding="utf-8").splitlines()       # 열 순서가 달라도 이름으로 찾고, 정답 열이 없어도 됨
    swapped = ["label,y,id,x"] + [",".join([r.split(",")[4], r.split(",")[3], r.split(",")[0], r.split(",")[2]]) for r in lines[1:]]
    (tmp_path / "swap.csv").write_text("\n".join(l.split(",", 1)[1] for l in swapped), encoding="utf-8")
    names2, X2, labels2 = P._read_csv(s.data, str(tmp_path / "swap.csv"))
    assert names2 == names and np.allclose(X2, X) and labels2 is None
