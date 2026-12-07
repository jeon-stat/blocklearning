"""편집기 왼쪽 목록(graph.js PALETTE)과 묶음(PACKS): 모든 블록이 알맞은 자리에서 검사를 통과하고, 묶음을 넣은 모델이
검사·만들기·계산까지 되는지 (node로 graph.js를 불러 그래프를 만들고 Python이 검사)."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from blocklearning.blocks import to_model_input
from blocklearning.graph import build_graph_model, check_graph
from blocklearning.layers import tv_unavailable

GRAPH_JS = Path(__file__).resolve().parents[1] / "src" / "blocklearning" / "static" / "graph.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")


def _node(script: str):
    code = f"const L = require({json.dumps(str(GRAPH_JS))});\n{script}"
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def _base(kind):
    """Input → (Conv 8채널) → [여기] → Flatten → Output. kind: s 줄 · i 그림 · v 숫자 묶음."""
    pre = {"s": [{"id": "c", "type": "conv", "channels": 8, "kernel": 3, "stride": 1, "inputs": ["input"]}],
           "i": [{"id": "c", "type": "conv2d", "channels": 8, "kernel": 3, "stride": 1, "inputs": ["input"]}],
           "v": [{"id": "c0", "type": "conv", "channels": 8, "kernel": 3, "stride": 1, "inputs": ["input"]},
                 {"id": "c", "type": "global_avg", "inputs": ["c0"]}]}[kind]
    return {"version": 2, "nodes": [{"id": "input", "type": "input"}] + pre +
            [{"id": "f", "type": "flatten", "inputs": ["c"]}, {"id": "o", "type": "output", "inputs": ["f"]}]}


DIMS = {"s": (32, None), "i": (64, (8, 8)), "v": (32, None)}
SHAPE = {"s": [8, 32], "i": [8, 8, 8], "v": [8]}


def _ok(g, kind):
    L, image = DIMS[kind]
    c = check_graph(g, L, 3, image=image)
    return c, L, image


def test_every_pack_builds_and_runs():
    packs = _node("process.stdout.write(JSON.stringify(L.PACKS.map((p) => [p.id, p.ranks])));")
    assert len(packs) >= 14
    done = 0
    for pid, ranks in packs:
        for kind, rank in (("s", 2), ("i", 3), ("v", 1)):
            if rank not in ranks:
                continue
            g = _node(f"""const g = {json.dumps(_base(kind))};
              const pk = L.makePack({json.dumps(pid)}, {SHAPE[kind][0]}, {rank}, {SHAPE[kind][1] if rank == 2 else 0});
              process.stdout.write(JSON.stringify(L.insertPack(g, "c", "f", pk).graph));""")
            c, L_, image = _ok(g, kind)
            assert c.ok, (pid, kind, [(i.node, i.message) for i in c.issues])
            net = build_graph_model(g, L_, 3, image=image).eval()
            X = np.random.default_rng(0).normal(size=(2, image[0] * image[1] if image else L_))
            import torch
            with torch.no_grad():
                y = net(torch.as_tensor(to_model_input(net.kind, X, image=image), dtype=torch.float32))
            assert tuple(y.shape) == (2, 3), pid
            done += 1
    assert done >= 20


def test_every_palette_block_checks_somewhere():
    """목록의 블록마다: 줄·그림·숫자 묶음 중 맞는 자리(증강은 Input 바로 뒤)에서 기본 설정으로 검사 통과."""
    items = _node("process.stdout.write(JSON.stringify(Object.entries(L.PALETTE).map(([id, p]) => [id, p.cat, p.make()])));")
    assert len(items) >= 85
    bad = []
    for pid, cat, node in items:
        if node["type"] in ("add", "concat", "multiply", "average", "maximum", "cross_attn"):
            continue                                           # 입력 둘 이상 (다른 시험에서)
        if node["type"] == "tv_backbone" and tv_unavailable():
            continue                                           # torchvision이 없는 환경 (test_tv_backbone에서)
        ok = False
        for kind in ("s", "i", "v"):
            g = _base(kind)
            n = dict(node, id="x", inputs=["c"])
            if cat in ("aug", "pre") or node["type"] in ("embedding", "spectrogram", "patch_embed"):
                n["inputs"] = ["input"]
                g["nodes"] = [g["nodes"][0], n, {"id": "f", "type": "flatten", "inputs": ["x"]}, g["nodes"][-1]]
            else:
                g["nodes"].insert(-2, n)
                g["nodes"][-2]["inputs"] = ["x"]
            L_, image = DIMS[kind]
            if node["type"] == "spectrogram":
                L_ = 256
            if check_graph(g, L_, 3, image=image).ok:
                ok = True
                break
        if not ok:
            bad.append(pid)
    assert not bad, bad


def test_two_input_connect_and_merge_list():
    r = _node("""const g = {version: 2, nodes: [{id: "input", type: "input"}, {id: "a", type: "conv", channels: 4, kernel: 3, stride: 1, inputs: ["input"]},
        {id: "b", type: "conv", channels: 4, kernel: 3, stride: 1, inputs: ["input"]}, {id: "x", type: "cross_attn", heads: 2, inputs: ["a"]},
        {id: "o", type: "output", inputs: ["x"]}]};
      const g2 = L.connect(g, "b", "x").graph, g3 = L.connect(g2, "input", "x").graph;
      process.stdout.write(JSON.stringify([g2.nodes[3].inputs, g3.nodes[3].inputs, L.label({type: "mha", heads: 4, causal: true, pos: "rope"})]));""")
    assert r[0] == ["a", "b"] and r[1] == ["a", "input"] and r[2] == "Causal Attention · 4 heads · RoPE"


def test_for_input_follows_shape():
    r = _node("""process.stdout.write(JSON.stringify([L.forInput({type: "max_pool", size: 2}, "timeseries", 3).type,
      L.forInput({type: "conv2d", channels: 4, kernel: 3}, "image", 2).type, L.forInput({type: "conv", channels: 4, kernel: 9}, "image").kernel,
      L.forInput({type: "mha", heads: 2}, "image", 3).type]));""")
    assert r == ["max_pool2d", "conv", 3, "mha"]


def test_residual_packs_right_after_input():
    """지름길로 더하는 묶음(ResNet 등)을 Input 바로 뒤(흑백 그림·한 줄 신호 = 1채널)에 넣어도 모양이 맞음:
    들어오는 채널 수가 묶음 채널 수와 다르면 1×1로 먼저 맞춤 (2026-12-04 'ResNet 블록을 넣으면 문제' 고침)."""
    same = _node("process.stdout.write(JSON.stringify(L.PACKS.map((p) => [p.id, p.ranks])));")
    import torch
    done = 0
    for pid, ranks in same:
        for kind, rank, C, L_, image in (("s", 2, 1, 32, None), ("i", 3, 1, 64, (8, 8)), ("v", 1, 3, 3, None)):
            if rank not in ranks:
                continue
            base = {"version": 2, "nodes": [{"id": "input", "type": "input"}, {"id": "f", "type": "flatten", "inputs": ["input"]},
                                            {"id": "o", "type": "output", "inputs": ["f"]}]}
            g = _node(f"""const pk = L.makePack({json.dumps(pid)}, {C}, {rank}, {L_ if rank == 2 else 0});
              process.stdout.write(JSON.stringify(L.insertPack({json.dumps(base)}, "input", "f", pk).graph));""")
            c = check_graph(g, L_, 3, image=image)
            assert c.ok, (pid, kind, [(i.node, i.message) for i in c.issues])
            net = build_graph_model(g, L_, 3, image=image).eval()
            X = np.random.default_rng(0).normal(size=(2, L_))
            with torch.no_grad():
                y = net(torch.as_tensor(to_model_input(net.kind, X, image=image), dtype=torch.float32))
            assert tuple(y.shape) == (2, 3), (pid, kind)
            done += 1
    assert done >= 20


def _resnet1d():
    from blocklearning.tasks import catalog_view
    sub = next(s for f in catalog_view()["families"] for s in f["subtasks"] if s["id"] == "cls_ts")
    return next(t for t in sub["templates"] if t["id"] == "resnet1d")["graph"]


def _edges(g):
    out = []

    def walk(nodes):
        for n in nodes:
            out.extend((x, n["id"]) for x in n.get("inputs") or [])
            if n.get("body"):
                walk(n["body"]["nodes"])
    walk(g["nodes"])
    return out


def test_blocks_fit_every_edge_of_a_residual_model():
    """화면에서 블록을 선 위에 넣는 규칙(shapeAt → nodeAt)으로 ResNet1D(32채널, Repeat 안 지름길)의 모든 선에 넣어도 검사 통과:
    Conv·SeparableConv·GLU는 중간이면 들어온 채널 수 그대로, 순환 층은 뒤가 줄을 받으면 return_sequences,
    Attention heads·GroupNorm groups·SE ratio는 들어온 채널(Input 바로 뒤 1채널)에 맞춤 (2026-12-04 전수 검사)."""
    g = _resnet1d()
    L_ = 128
    c = check_graph(g, L_, 3)
    assert c.ok
    shapes = {k: list(v) for k, v in c.shapes.items()}
    items = ["conv", "conv:causal", "sep_conv", "glu", "lstm", "gru:bi", "simple_rnn", "mha", "mha:causal", "linear_attn",
             "groupnorm", "se", "cbam", "conv2d"]
    edges = [e for e in _edges(g) if e[1] not in ("b5", "b6")]      # GlobalAvgPool 뒤(숫자 묶음)는 줄을 받는 층을 못 씀
    graphs = _node(f"""const g = {json.dumps(g)}, shapes = {json.dumps(shapes)}, out = [];
      for (const [from, to] of {json.dumps(edges)}) for (const id of {json.dumps(items)}) {{
        const sh = L.shapeAt(g, shapes, from, to, [1, {L_}]);
        out.push([id, from, to, L.insertOnEdge(g, from, to, Object.assign({{id: "zz"}}, L.nodeAt(L.PALETTE[id].make(), "timeseries", sh, from, g, to)))]);
      }}
      process.stdout.write(JSON.stringify(out));""")
    rnn_in_repeat = lambda i, t: i.split(":")[0] in ("lstm", "gru", "simple_rnn") and t.startswith("b3_")   # Repeat 안 순환 층은 원래 안 됨
    graphs = [x for x in graphs if not rnn_in_repeat(x[0], x[2])]
    bad = [(i, f, t, [x.message for x in check_graph(gg, L_, 3).issues]) for i, f, t, gg in graphs]
    bad = [b for b in bad if b[3]]
    assert not bad, bad[:5]
    import torch
    for i, f, t, gg in graphs[::7]:                                 # 검사를 통과하면 만들고 계산도 됨
        net = build_graph_model(gg, L_, 3).eval()
        X = np.random.default_rng(0).normal(size=(2, L_))
        with torch.no_grad():
            y = net(torch.as_tensor(to_model_input(net.kind, X), dtype=torch.float32))
        assert tuple(y.shape) == (2, 3), (i, f, t)


def test_packs_inside_repeat_use_the_repeat_input_shape():
    """Repeat 안의 입구('in') 뒤에 묶음을 넣으면 그 Repeat로 들어오는 모양(32채널)을 씀 (전에는 모름 → 16채널로 만들어 Add가 어긋남)."""
    g = _resnet1d()
    c = check_graph(g, 128, 3)
    shapes = {k: list(v) for k, v in c.shapes.items()}
    packs = _node("process.stdout.write(JSON.stringify(L.PACKS.filter((p) => p.ranks.includes(2)).map((p) => p.id)));")
    res = _node(f"""const g = {json.dumps(g)}, shapes = {json.dumps(shapes)}, out = [];
      const sh = L.shapeAt(g, shapes, "in", "b3_0_0", [1, 128]);
      for (const id of {json.dumps(packs)}) out.push([id, sh, L.insertPack(g, "in", "b3_0_0", L.makePack(id, sh[0], sh.length, sh[1])).graph]);
      process.stdout.write(JSON.stringify(out));""")
    assert res[0][1] == [32, 128]
    for pid, sh, gg in res:
        if pid in ("dense", "inception", "unet"):                   # 채널·크기를 바꾸는 묶음은 Repeat 지름길과 원래 안 맞음
            continue
        cc = check_graph(gg, 128, 3)
        assert cc.ok, (pid, [(i.node, i.message) for i in cc.issues])


def test_channel_growing_packs_in_residual_point_at_the_pack():
    """Inception·DenseNet 묶음(채널 32 → 48)을 ResNet1D의 Residual 묶음 안 Add 바로 앞이나 지름길에 넣으면,
    문제는 Add가 아니라 그 묶음의 마지막 Concat에 (채널 48개 · 32개 · 더할 수 없음)."""
    g = _resnet1d()
    shapes = {k: list(v) for k, v in check_graph(g, 128, 3).shapes.items()}
    res = _node(f"""const g = {json.dumps(g)}, shapes = {json.dumps(shapes)}, out = [];
      for (const id of ["inception", "dense"]) for (const [a, b] of [["b3_0_4", "b3_0_add"], ["in", "b3_0_add"]]) {{
        const sh = L.shapeAt(g, shapes, a, b, [1, 128]), pk = L.makePack(id, sh[0], sh.length, sh[1]);
        const r = L.insertPack(g, a, b, pk), ex = pk.nodes.find((n) => n.id === pk.exit);
        const cat = ex.type === "concat" ? ex : pk.nodes.find((n) => n.id === ex.inputs[0]);      // Inception: Concat → ReLU
        out.push([id, a, r.graph, r.ids[pk.nodes.indexOf(cat)]]);
      }}
      process.stdout.write(JSON.stringify(out));""")
    for pid, at, gg, concat in res:
        cc = check_graph(gg, 128, 3)
        body = next(n for n in gg["nodes"] if n["type"] == "repeat")["body"]["nodes"]
        cat = next(n for n in body if n["id"] == concat)
        assert cat["type"] == "concat", (pid, cat)
        assert [i.node for i in cc.issues] == [concat], (pid, at, [(i.node, i.message) for i in cc.issues])
        m = cc.issues[0].message
        assert "채널 48개" in m and "채널 32개" in m and "더할 수 없음" in m, m


def test_unet_pack_on_odd_size_names_the_size():
    """U-Net 한 단계 묶음을 7×7·15×15 그림에 넣으면 문제는 묶음의 MaxPool에: 받은 크기와 2로 나누어떨어져야 함."""
    for H in (7, 15):
        g = _node(f"""const g = {json.dumps(_base("i"))}, pk = L.makePack("unet", 8, 3, 0), r = L.insertPack(g, "c", "f", pk);
          process.stdout.write(JSON.stringify([r.graph, r.ids[pk.nodes.findIndex((n) => n.type === "max_pool2d")]]));""")
        cc = check_graph(g[0], H * H, 3, image=(H, H))
        assert [i.node for i in cc.issues] == [g[1]], [(i.node, i.message) for i in cc.issues]
        assert f"{H}×{H}" in cc.issues[0].message and "2로 나누어떨어지지" in cc.issues[0].message
        assert f"{H + 1}×{H + 1}" in cc.issues[0].hint


def test_packs_stay_within_width_limits():
    """묶음의 넓히는 층(4배 등)이 검사 한도(Conv 256 · Dense 1024)를 넘지 않게: 128채널 줄 뒤 Transformer·MobileNet·ConvNeXt,
    Flatten(4096) 뒤 MLP 블록도 통과. MLP-Mixer는 (채널, 길이)에만 넣고 길이가 256을 넘으면 알아듣는 말로 막음."""
    for pid in ("transformer", "mobilenet", "convnext", "mlp", "resnet"):
        g = _node(f"""const g = {{version: 2, nodes: [{{id: "input", type: "input"}}, {{id: "c", type: "conv", channels: 128, kernel: 3, stride: 1, inputs: ["input"]}},
            {{id: "f", type: "flatten", inputs: ["c"]}}, {{id: "o", type: "output", inputs: ["f"]}}]}};
          process.stdout.write(JSON.stringify(L.insertPack(g, "c", "f", L.makePack({json.dumps(pid)}, 128, 2, 32)).graph));""")
        cc = check_graph(g, 32, 3)
        assert cc.ok, (pid, [(i.node, i.message) for i in cc.issues])
    for pid in ("mlp", "resnet", "bottleneck"):
        g = _node(f"""const g = {{version: 2, nodes: [{{id: "input", type: "input"}}, {{id: "f", type: "flatten", inputs: ["input"]}},
            {{id: "o", type: "output", inputs: ["f"]}}]}};
          process.stdout.write(JSON.stringify(L.insertPack(g, "f", "o", L.makePack({json.dumps(pid)}, 4096, 1, 0)).graph));""")
        cc = check_graph(g, 4096, 3)
        assert cc.ok, (pid, [(i.node, i.message) for i in cc.issues])
    msgs = _node("""const out = [];
      for (const [r, L_] of [[3, 0], [1, 0], [2, 512]]) { try { L.makePack("mixer", 16, r, L_); out.push(null); } catch (e) { out.push(e.message); } }
      process.stdout.write(JSON.stringify(out));""")
    assert all(m and "MLP-Mixer" in m for m in msgs), msgs
