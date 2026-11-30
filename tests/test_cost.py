"""③ 모델 정보의 곱셈·덧셈 수: torch 없이 층 계획에서 센 값이 실제 torch 모델의 곱셈 수와 같은지."""
import pytest

from blocklearning import tasks as T
from blocklearning.analysis import model_cost
from blocklearning.tasks import _view

torch = pytest.importorskip("torch")
from blocklearning.graph import build_graph_model  # noqa: E402


def _torch_macs(m, x):
    tot = [0]

    def hook(mod, i, o):
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d)):
            tot[0] += mod.weight.numel() * o[0].numel() // o.shape[1]
        elif isinstance(mod, torch.nn.Linear):
            tot[0] += mod.weight.numel() * (o.numel() // o.shape[-1])
        elif isinstance(mod, (torch.nn.LSTM, torch.nn.GRU)):
            steps = o[0].shape[1] if mod.batch_first else o[0].shape[0]
            tot[0] += sum(p.numel() for n, p in mod.named_parameters() if "weight" in n) * steps
    kinds = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU)
    hs = [mm.register_forward_hook(hook) for mm in m.modules() if isinstance(mm, kinds)]
    m.eval()
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    return tot[0]


@pytest.mark.parametrize("tpl, L, image", [
    (T.T_CNN, 140, None), (T.T_RESNET, 140, None), (T.T_TCN, 140, None), (T.T_SEG_GRU, 140, None),
    (T.T_MLP, 140, None), (T.T_CNN2D, 784, (28, 28)), (T.T_RESNET2D, 784, (28, 28)), (T.T_LENET, 784, (28, 28)),
])
def test_macs_match_torch(tpl, L, image):
    g = _view(tpl)["graph"]
    c = model_cost(g, L, 2, image)
    m = build_graph_model(g, L, 2, image=image)
    x = torch.zeros((1, 1) + tuple(image) if image else (1, 1, L))
    assert c["macs"] == _torch_macs(m, x)
    assert sum(n["params"] for n in c["nodes"].values()) == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert c["act_mb"] > 0


def test_attention_adds_position_products():
    g = {"version": 2, "nodes": [{"id": "input", "type": "input"},
                                 {"id": "c", "type": "conv", "channels": 16, "kernel": 3, "inputs": ["input"]},
                                 {"id": "a", "type": "mha", "heads": 2, "inputs": ["c"]},
                                 {"id": "gp", "type": "global_avg", "inputs": ["a"]},
                                 {"id": "output", "type": "output", "inputs": ["gp"]}]}
    c = model_cost(g, 64, 2)
    proj = c["nodes"]["a"]["params"] - 4 * 16                  # 투영 가중치 (편향 빼고)
    assert c["nodes"]["a"]["macs"] == proj * 64 + 2 * 64 * 64 * 16
