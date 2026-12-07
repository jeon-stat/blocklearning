"""데이터 준비로 다루는 데이터: 구간 정답으로 학습, 엑셀 시트 고르기, YOLO·COCO 상자 가져오기, 정답 없는 세로로 긴 시계열."""
import json
from pathlib import Path

import numpy as np
import pytest

from blocklearning import data as D
from blocklearning.labeling import LabelProject

from tests.test_formats import _long_csv, _xlsx


def _stage_folder(tmp, n=14):
    root = tmp / "stages"
    root.mkdir()
    for i in range(n):
        stages = ["A"] * 10 + ["B"] * 15 + ["C"] * 5
        (root / f"c{i:02d}.csv").write_text("v,w,stage\n" + "\n".join(f"{np.sin(j / 3) + i:.3f},{j % 4},{s}" for j, s in enumerate(stages)),
                                            encoding="utf-8")
    return root


# ---------------------------------------------------------------- 구간 정답 → 구간 분할 학습

def test_segment_job_becomes_segmentation_data(tmp_path):
    from blocklearning.core import Studio
    root = _stage_folder(tmp_path)
    p = LabelProject.new(str(root), "v", [], str(tmp_path / "g.dllabel"), schema="segments", columns=["v", "w"])
    p.import_column("stage")
    p.paint("c00.csv", 20, 30, None)                       # 칠하지 않은 곳: 정답 없음 (−1, 손실·성적에서 뺌)
    s = Studio()
    r = s._label_use(p, False, None)
    d = s.data
    assert d.task == "segmentation" and d.classes == ["A", "B", "C"] and d.source["group"] == 0
    assert d.source["channel_names"] == ["v", "w"]          # 값 열 두 개 = 채널 두 개
    L = d.source["length"]
    assert L == 30 and len(d.X_train) + len(d.X_test) == 14 and d.source["ignored_steps"] == 10   # 파일 하나 = 창 하나 (길이가 모두 같음)
    assert (np.concatenate([d.y_train, d.y_test]) == 2).any()     # 끝에만 있는 상태 C도 들어감
    assert r["label_file"].endswith("_구간.csv")
    assert s.load_source(d.source)["task"] == "segmentation"   # 프로젝트 다시 열기


def test_segment_csv_with_record_column(tmp_path):
    from blocklearning.segment import load_segment_csv
    f = tmp_path / "rec.csv"
    lines = ["rec,x,state"]
    for k in range(15):
        lines += [f"r{k},{np.sin(i / 2):.3f},{'on' if i % 16 < 8 else 'off'}" for i in range(32)]
    f.write_text("\n".join(lines), encoding="utf-8")
    d = load_segment_csv(str(f), state_col=2, group=0, length=16)
    assert len(d.X_train) + len(d.X_test) == 30             # 기록마다 창 2개, 기록을 넘는 창은 없음


# ---------------------------------------------------------------- 엑셀 시트

def test_xlsx_picks_biggest_sheet_and_named_sheet(tmp_path):
    f = _xlsx(tmp_path / "t.xlsx", [["a", "b"]] + [[i, i * 2] for i in range(20)])
    names, auto = D.xlsx_sheet_names(f)
    assert names == ["데이터", "다른"] and auto == "데이터"
    assert D._read_rows(f)[0][1] == ["a", "b"]
    assert D._read_rows(f, "다른") == [(1, ["999"])]
    cols = D.csv_columns(str(f))
    assert cols["sheets"] == ["데이터", "다른"] and cols["sheet"] == "데이터"


# ---------------------------------------------------------------- YOLO·COCO 상자 가져오기

def _img_folder(tmp, n=4):
    from PIL import Image
    root = tmp / "imgs"
    root.mkdir()
    for i in range(n):
        Image.fromarray(np.full((40, 80), 100, np.uint8)).save(root / f"p{i}.png")
    return root


def test_import_yolo_folder(tmp_path):
    pytest.importorskip("PIL")
    root = _img_folder(tmp_path)
    p = LabelProject.new(str(root), "", ["cat"], str(tmp_path / "b.dllabel"), kind="image_folder", schema="boxes")
    lab = tmp_path / "yolo"
    (lab / "labels").mkdir(parents=True)
    (lab / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    (lab / "labels" / "p0.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n", encoding="utf-8")
    (lab / "labels" / "p1.txt").write_text("1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n", encoding="utf-8")   # 네 꼭짓점 = 상자
    (lab / "labels" / "p2.txt").write_text("0 0.1 0.1 0.6 0.1 0.3 0.6\n", encoding="utf-8")          # 다각형
    (lab / "labels" / "zz.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")                  # 그림이 없음
    r = p.import_boxes(str(lab))
    assert r == {"applied": 3, "shapes": 4, "unknown": 1, "kept_manual": 0, "new_classes": ["dog"]}
    assert p.item("p0.png")["boxes"] == [[0.4, 0.3, 0.2, 0.4, "cat"], [0.2, 0.2, 0.1, 0.1, "dog"]]
    assert p.item("p1.png")["boxes"] == [[0.1, 0.1, 0.4, 0.4, "dog"]]
    assert p.item("p2.png")["boxes"][0][0] == "poly" and p.item("p0.png")["by"] == "import"
    p.undo()                                                 # 한 번에 되돌림
    assert not p.item("p0.png").get("boxes")


def test_import_coco_json(tmp_path):
    pytest.importorskip("PIL")
    root = _img_folder(tmp_path)
    p = LabelProject.new(str(root), "", ["x"], str(tmp_path / "b.dllabel"), kind="image_folder", schema="boxes")
    p.set_boxes("p3.png", [[0.1, 0.1, 0.2, 0.2, "x"]])       # 사람이 그린 것은 그대로 둠
    coco = {"images": [{"id": 7, "file_name": "sub/p0.png", "width": 80, "height": 40}, {"id": 8, "file_name": "p3.png", "width": 80, "height": 40}],
            "categories": [{"id": 1, "name": "bolt"}, {"id": 2, "name": "nut"}],
            "annotations": [{"image_id": 7, "category_id": 1, "bbox": [8, 4, 16, 20]},
                            {"image_id": 7, "category_id": 2, "bbox": [0, 0, 8, 8], "segmentation": [[0, 0, 8, 0, 8, 8]]},
                            {"image_id": 8, "category_id": 1, "bbox": [0, 0, 8, 8]}]}
    f = tmp_path / "coco.json"
    f.write_text(json.dumps(coco), encoding="utf-8")
    r = p.import_boxes(str(f))
    assert r["applied"] == 1 and r["kept_manual"] == 1 and r["shapes"] == 2
    b = p.item("p0.png")["boxes"]
    assert b[0] == [0.1, 0.1, 0.2, 0.5, "bolt"] and b[1][0] == "poly" and b[1][-1] == "nut"


# ---------------------------------------------------------------- 정답 없는 세로로 긴 시계열 (데이터 준비)

def test_long_table_job_label_and_train(tmp_path):
    from blocklearning.core import Studio
    f = _long_csv(tmp_path / "long.csv")
    p = LabelProject.new(str(f), "x", ["ok", "fault"], str(tmp_path / "l.dllabel"), kind="long_table", id_col="id", columns=["x", "y"])
    st = p.state()
    assert st["counts"]["total"] == 24
    it = p.item("s01")
    assert it["channels"] and len(it["values"]) >= 30          # 샘플 하나 = 같은 번호의 행들, 값 열마다 채널
    for k in range(24):
        p.set_labels([f"s{k:02d}"], "fault" if k % 2 else "ok")
    s = Studio()
    s._label_use(p, False, None)
    d = s.data
    assert d.source["group"] == 0 and d.classes == ["fault", "ok"] and len(d.y_train) + len(d.y_test) == 24
