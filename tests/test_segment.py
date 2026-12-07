"""구간 분할 (시점마다 상태): 예시 데이터 · 검사 규칙 · PyTorch 학습·결과 · 웹 엔진 학습 · ⑤ 예측 · 프로젝트 저장."""
import json
import warnings

import numpy as np
import pytest
import torch

from blocklearning import segment, tasks
from blocklearning.data import load_example
from blocklearning.graph import build_graph_model, check_graph, from_blocks
from blocklearning.jobs import Job, TrainSettings, train_job

T = {t["id"]: t for f in tasks.CATALOG for s in f["subtasks"] for t in s.get("templates", [])}


def small(n_train=96, n_test=32):
    d = load_example("pneumatic_seg")
    d.X_train, d.y_train, d.X_test, d.y_test = d.X_train[:n_train], d.y_train[:n_train], d.X_test[:n_test], d.y_test[:n_test]
    return d


def test_example_data():
    d = load_example("pneumatic_seg")
    assert d.task == "segmentation" and d.y_train.shape == d.X_train.shape and d.length == 256
    assert int(d.n_out) == len(d.classes) * d.length and d.n_out.n_cls == 5
    s = d.summary()
    json.dumps(s, ensure_ascii=False)
    assert s["segment"]["n_classes"] == 5 and all(len(p["states"]) == 256 for p in s["preview"])
    assert sum(s["class_counts"].values()) == d.y_train.size + d.y_test.size


def test_runs_and_text():
    assert segment.runs([0, 0, 1, 1, 1, 0]) == [[0, 0, 2], [1, 2, 3], [0, 5, 1]]
    assert segment.states_text([0, 0, 2], ["a", "b", "c"]) == "a → c"


@pytest.mark.parametrize("tid", ["seg_tcn", "seg_unet", "seg_bigru"])
def test_templates_check_and_keep_length(tid):
    d = load_example("pneumatic_seg")
    c = check_graph(from_blocks(T[tid]["blocks"]), d.length, d.n_out)
    assert c.ok, c.issues


def test_length_rule():
    d = load_example("pneumatic_seg")
    for blocks in ([{"type": "conv", "channels": 8, "kernel": 3, "stride": 1}, {"type": "global_avg"}, {"type": "output"}],
                   [{"type": "conv", "channels": 8, "kernel": 3, "stride": 1}, {"type": "pool", "size": 2}, {"type": "output"}]):
        c = check_graph(from_blocks(blocks), d.length, d.n_out)
        assert not c.ok and "구간 분할" in c.issues[0].message


def test_torch_training_result_and_project(tmp_path):
    d = small()
    g = from_blocks(T["seg_tcn"]["blocks"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = train_job(Job("t"), g, d, TrainSettings(epochs=3))
    assert r["metric_name"] == "accuracy" and 0 <= r["test_metric"] <= 1 and r["epochs_done"] == 3
    assert np.asarray(r["confusion"]).sum() == d.y_test.size and len(r["seg_samples"]) == segment.N_SHOW
    m = r["model"].eval()
    with torch.no_grad():
        out = m(torch.as_tensor(d.X_test[:, None, :], dtype=torch.float32)).numpy()
    assert segment.metric(out, d.y_test, 5) == pytest.approx(r["test_metric"])
    from blocklearning.core import Studio
    s = Studio()
    s.api_data_load({"example": "pneumatic_seg"})
    s.model, s.model_graph, s.results = m, g, {k: v for k, v in r.items() if k != "model"}
    p = s.api_predict({"example_new": True})
    assert p["summary"]["task"] == "segmentation" and p["has_label"] and len(p["rows"]) == 10
    assert len(p["rows"][0]["seg_pred"]) == 256 and p["csv"].count("\n") == 10 * 256 + 1
    a = s.api_activations({"sample_index": 0})
    assert "→" in a["prediction"] or a["prediction"] in d.classes


def test_web_engine_training_matches_torch(tmp_path):
    from tests.test_engine import _train_js, pytestmark as engine_mark
    if engine_mark.mark.args[0]:
        pytest.skip(engine_mark.mark.kwargs.get("reason"))
    d = small(64, 24)
    g = from_blocks([{"type": "conv", "channels": 8, "kernel": 5, "stride": 1}, {"type": "act", "kind": "relu"},
                     {"type": "conv", "channels": 8, "kernel": 3, "stride": 1, "dilation": 2}, {"type": "act", "kind": "relu"},
                     {"type": "output"}])                       # node(CPU)에서 빨리 돌게 작은 모델
    w = _train_js(tmp_path, g, d, {"epochs": 2, "lr": 1e-3, "batch_size": 16, "seed": 0})
    assert len(w["progress"]) == 2 and w["out"] is not None
    net = build_graph_model(g, d.length, d.n_out).eval()
    net.load_state_dict({k: torch.as_tensor(np.asarray(v["data"], dtype=np.float32).reshape(v["shape"])) for k, v in w["state"].items()})
    with torch.no_grad():
        out = net(torch.as_tensor(d.X_test[:, None, :], dtype=torch.float32)).numpy()
    assert np.allclose(out.ravel(), np.asarray(w["out"]), atol=1e-3)
    assert segment.metric(out, d.y_test, 5) == pytest.approx(w["result"]["test_metric"], abs=1e-6)


def test_keras_code_uses_per_step_loss():
    """TensorFlow 코드: 출력 (상태 × 길이)를 시점마다 교차 엔트로피로 (펼친 출력에 바로 걸면 모양이 맞지 않음)."""
    from blocklearning.core import Studio
    s = Studio()
    s.api_data_load({"example": "pneumatic_seg"})
    code = s.api_code({"framework": "tensorflow", "graph": from_blocks(T["seg_bigru"]["blocks"]), "settings": {"epochs": 1}})["code"]
    assert "def seg_loss(target, out):" in code and "loss=seg_loss" in code and "N_STATES = 5" in code
    tcode = s.api_code({"framework": "pytorch", "graph": from_blocks(T["seg_tcn"]["blocks"]), "settings": {"epochs": 1}})["code"]
    assert "시점마다 상태 번호 (샘플, 길이)" in tcode


# ---------------------------------------------------------------- 정답 없는 시점 (상태가 빈 칸 → −1)

def _stage_csv(path, n=40, T=152, blank=(70, 80), lens=None):
    """공정 단계 같은 모양의 가짜 데이터: 샘플마다 T시점, 상태 0 → 1 → (빈 칸) → 2 → 3 (열 run_id, step, sensor, Stage)."""
    rng = np.random.default_rng(0)
    lines = ["run_id,step,sensor,Stage"]
    for s in range(n):
        for t in range(lens[s] if lens else T):
            st = 0 if t < 30 else 1 if t < blank[0] else "" if t < blank[1] else 2 if t < 120 else 3
            lv = {0: 0.0, 1: 2.0, "": 1.0, 2: 3.0, 3: 0.5}[st]
            lines.append(f"{s + 1},{t},{lv + rng.normal(0, 0.2):.4f},{st}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_group_blank_steps_keep_windows_and_whole_length(tmp_path):
    f = _stage_csv(tmp_path / "w.csv")
    d = segment.load_segment_csv(str(f), state_col=3, group=0, skip=[1])
    y = np.concatenate([d.y_train, d.y_test])
    assert d.length == 152 and len(y) == 40                  # 기본 창 = 샘플 하나 통째, 창을 하나도 잃지 않음
    assert (y == -1).sum() == 40 * 10 and d.source["ignored_steps"] == 400 and "empty_windows" not in d.source
    assert d.classes == ["0", "1", "2", "3"] and set(np.unique(y)) == {-1, 0, 1, 2, 3}
    s = d.summary()
    assert sum(s["class_counts"].values()) == y.size - 400 and "→" in s["preview"][0]["label"]
    d32 = segment.load_segment_csv(str(f), state_col=3, group=0, skip=[1], length=32)
    assert len(d32.y_train) + len(d32.y_test) == 40 * 5    # 일부만 빈 창도 그대로 (예전에는 빈 칸이 든 창을 뺌)
    d8 = segment.load_segment_csv(str(f), state_col=3, group=0, skip=[1], length=8)
    assert d8.source["empty_windows"] == 40                 # 상태가 모두 빈 창 (72–79)만 뺌
    assert len(d8.y_train) + len(d8.y_test) == 40 * 19 - 40


def test_default_length_whole_record_rule(tmp_path):
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "a.csv", n=40, T=160)), state_col=3, group=0, skip=[1])
    assert d.length == 160
    lens = [152 + (s % 2) * 8 for s in range(40)]           # 기록 길이가 다름: 예전 규칙 (기록의 1/4쯤, 8의 배수)
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "b.csv", lens=lens)), state_col=3, group=0, skip=[1])
    assert d.length == 32
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "c.csv", n=40, T=600)), state_col=3, group=0, skip=[1])
    assert d.length == 144                                   # 512보다 긴 기록: 예전 규칙
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "d.csv", n=8)), state_col=3, group=0, skip=[1])
    assert d.length == 32                                    # 기록이 너무 적어 창이 모자람: 예전 규칙


def test_blank_state_without_group_is_still_an_error(tmp_path):
    from blocklearning.data import DataError
    f = tmp_path / "one.csv"
    f.write_text("x,state\n" + "\n".join(f"{i % 7},{'' if i == 50 else 'a' if i % 40 < 20 else 'b'}" for i in range(800)), encoding="utf-8")
    with pytest.raises(DataError, match="상태 칸이 비어"):
        segment.load_segment_csv(str(f))


def test_ignored_steps_left_out_of_metric_confusion_and_tables():
    K, L = 3, 6
    rng = np.random.default_rng(0)
    y = rng.integers(0, K, (20, L))
    y[:, 2:4] = -1
    X = rng.normal(size=(20, L))
    d = segment.make_segment_dataset(X, y, ["a", "b", "c"], test_ratio=0.25)
    yt = d.y_test
    keep = yt >= 0
    out = rng.normal(size=(len(yt), K * L))
    p = segment.predicted(out, len(yt), K)
    want = float((p[keep] == yt[keep]).mean())
    assert segment.metric(out, yt, K) == pytest.approx(want)
    out2 = out.reshape(len(yt), K, L).copy()
    out2[:, :, 2:4] = rng.normal(size=(len(yt), K, 2)) * 10   # 정답 없는 시점의 예측은 성적을 바꾸지 않음
    assert segment.metric(out2.reshape(len(yt), -1), yt, K) == pytest.approx(want)
    r = segment.result(out, rng.normal(size=(len(d.y_train), K * L)), d)
    assert np.asarray(r["confusion"]).sum() == keep.sum()
    for smp in r["seg_samples"]:
        i = smp["index"]
        assert smp["acc"] == pytest.approx(float((p[i][keep[i]] == yt[i][keep[i]]).mean())) and -1 in smp["truth"]
    assert segment.states_text([0, 0, -1, -1, 1], ["a", "b"]) == "a → b"
    t = segment.table(d, [f"w{i}" for i in range(len(yt))], out, yt)
    assert t["summary"]["accuracy"] == pytest.approx(want)
    assert t["rows"][0]["acc"] == pytest.approx(float((p[0][keep[0]] == yt[0][keep[0]]).mean()))
    line = t["csv"].splitlines()[3]                           # 창 w0의 시점 2: 정답 칸이 빈 칸
    assert line.endswith(",") and line.startswith("w0,2,")
    assert segment.accuracy([0, 1], [-1, -1]) is None


def _blank_data(tmp_path, n=40):
    return segment.load_segment_csv(str(_stage_csv(tmp_path / "w.csv", n=n)), state_col=3, group=0, skip=[1])


SMALL = [{"type": "conv", "channels": 8, "kernel": 5, "stride": 1}, {"type": "act", "kind": "relu"}, {"type": "output"}]


def test_torch_training_with_blank_steps(tmp_path):
    d = _blank_data(tmp_path)
    g = from_blocks(SMALL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = train_job(Job("t"), g, d, TrainSettings(epochs=3))
        r2 = train_job(Job("t"), g, d, TrainSettings(epochs=2, loss=[{"term": "ce", "smooth": 0.1, "balance": True}, {"term": "dice", "w": 0.5}]))
    assert np.isfinite(r["test_metric"]) and np.isfinite(r2["test_metric"])
    assert np.asarray(r["confusion"]).sum() == (d.y_test >= 0).sum()
    with torch.no_grad():
        out = r["model"].eval()(torch.as_tensor(d.X_test[:, None, :], dtype=torch.float32)).numpy()
    assert segment.metric(out, d.y_test, 4) == pytest.approx(r["test_metric"])


def test_web_engine_training_with_blank_steps_matches_torch(tmp_path):
    from tests.test_engine import _train_js, pytestmark as engine_mark
    if engine_mark.mark.args[0]:
        pytest.skip(engine_mark.mark.kwargs.get("reason"))
    from blocklearning import losses
    d = _blank_data(tmp_path, n=24)
    g = from_blocks(SMALL)
    for spec in (None, [{"term": "ce", "smooth": 0.1, "balance": True}, {"term": "dice", "w": 0.5}]):
        s = {"epochs": 2, "lr": 1e-3, "batch_size": 8, "seed": 0}
        if spec:
            s.update(loss=[dict(t, label=losses.label(t)) for t in losses.normalize(spec, "segmentation")],
                     class_weights=losses.class_weights(d.y_train, 4).tolist())
        w = _train_js(tmp_path, g, d, s)
        assert all(np.isfinite(p["loss"]) for p in w["progress"])
        net = build_graph_model(g, d.length, d.n_out).eval()
        net.load_state_dict({k: torch.as_tensor(np.asarray(v["data"], dtype=np.float32).reshape(v["shape"])) for k, v in w["state"].items()})
        with torch.no_grad():
            out = net(torch.as_tensor(d.X_test[:, None, :], dtype=torch.float32)).numpy()
        assert np.allclose(out.ravel(), np.asarray(w["out"]), atol=1e-3)
        assert segment.metric(out, d.y_test, 4) == pytest.approx(w["result"]["test_metric"], abs=1e-6)   # 엔진도 −1 시점을 세지 않음


def test_exported_code_ignores_blank_steps(tmp_path):
    """내보내는 PyTorch 코드: 기본·조립한 손실 모두 정답 −1 시점을 뺌 (실행해 BlockLearning 손실과 값 비교). Keras 코드도 같은 식."""
    from blocklearning import losses
    from blocklearning.core import Studio
    d = _blank_data(tmp_path, n=16)
    s = Studio()
    s.data = d
    spec = [{"term": "ce", "smooth": 0.1, "balance": True}, {"term": "dice", "w": 0.5}]
    X, y = d.X_train[:, None, :].astype(np.float32), d.y_train
    for settings in ({"epochs": 1}, {"epochs": 1, "loss": spec}):
        code = s.api_code({"framework": "pytorch", "graph": from_blocks(SMALL), "settings": settings})["code"]
        ns: dict = {}
        exec(compile(code.replace('if __name__ == "__main__":', "if False:"), "studio.py", "exec"), ns)
        m = ns["train"](ns["StudioModel"](), X, y, epochs=1)
        with torch.no_grad():
            out = m(torch.as_tensor(X))
        assert torch.isfinite(out).all()
        if "loss" in settings:
            want = losses.build(losses.normalize(spec, "segmentation"), "segmentation", seg_K=4,
                                cw=torch.as_tensor(losses.class_weights(y, 4)))(out, torch.as_tensor(y), m)[0]
            assert float(ns["studio_loss"](out, torch.as_tensor(y), m)) == pytest.approx(float(want), rel=1e-4)
        else:
            assert "ignore_index=-1" in code
    k = s.api_code({"framework": "tensorflow", "graph": from_blocks(SMALL), "settings": {"epochs": 1}})["code"]
    assert "tf.maximum(t, 0)" in k and "keep = tf.cast(t >= 0" in k
    compile(k, "studio_tf.py", "exec")


def test_predict_long_csv_with_and_without_states(tmp_path):
    """⑤ 구간 분할: 학습 때와 같은 모양의 긴 CSV (상태 열이 있어도 없어도) → 기록마다 창, 상태가 있으면 정답."""
    from blocklearning.predict import new_data_kinds, read_new
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "a.csv")), state_col=3, group=0, skip=[1])
    assert "csv" in new_data_kinds(d)
    new = read_new(d, {"path": str(_stage_csv(tmp_path / "b.csv", n=3))})
    assert new["names"] == ["1 · 1–152", "2 · 1–152", "3 · 1–152"] and new["X"].shape == (3, 152)
    assert new["truth"].shape == (3, 152) and (new["truth"][0, :30] == 0).all() and (new["truth"][0, 70:80] == -1).all()
    raw = (tmp_path / "b.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "c.csv").write_text("\n".join(",".join(l.split(",")[:3]) for l in raw), encoding="utf-8")   # 상태 열 없음
    new2 = read_new(d, {"path": str(tmp_path / "c.csv")})
    assert "truth" not in new2 and np.allclose(new2["X"], new["X"])
    (tmp_path / "d.csv").write_text("\n".join(raw[:1] + raw[1:200]), encoding="utf-8")         # 기록 2는 47시점 (짧음: 뺌)
    new3 = read_new(d, {"path": str(tmp_path / "d.csv")})
    assert new3["names"] == ["1 · 1–152"]
    from blocklearning.predict import table
    out = np.zeros((3, len(d.classes) * 152), dtype=np.float32)
    r = table(d, new["names"], out, None, new["X"], None, new["truth"])
    assert r["summary"]["task"] == "segmentation" and r["has_label"] and len(r["rows"]) == 3


def test_predict_long_csv_end_window(tmp_path):
    from blocklearning.predict import read_new
    d = segment.load_segment_csv(str(_stage_csv(tmp_path / "a.csv")), state_col=3, group=0, skip=[1], length=64)
    new = read_new(d, {"path": str(_stage_csv(tmp_path / "b.csv", n=1))})
    assert new["names"] == ["1 · 1–64", "1 · 65–128", "1 · 89–152"]                # 끝에 맞춘 창 하나 더 (학습과 같게)
