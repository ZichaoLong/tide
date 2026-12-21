import io
import pytest
import torch
from tide import ModelConfig, TideModel, TopologyConfig, build_topology
from tide.model import LayerOutput
from tide.residual import Carriers
from tide.structure import summarize_graph


def test_graph_visibility():
    summaries = [
        summarize_graph(
            build_topology(TopologyConfig(kind="lattice", n=16, depth=2, neighbor=mode))
        )
        for mode in ("adjacent", "xor", "stride", "repeat")
    ]
    assert len({g["degree_sha256"] for g in summaries}) == 1
    assert len({g["edges_sha256"] for g in summaries}) == 4
    assert [g["dd_reach"]["min"] for g in summaries] == [5, 16, 16, 2]
    assert all(g["path_count"]["max"] == 64 for g in summaries)
    for n in (16, 32, 64):
        summary = summarize_graph(
            build_topology(
                TopologyConfig(
                    kind="multiscale",
                    n=n,
                    profile="compact-5-dd4",
                    hubs=n // 8,
                    hub_tree=True,
                )
            )
        )
        assert summary["degrees"]["H"]["incoming"]["max"] <= 22
    with pytest.raises(ValueError):
        build_topology(TopologyConfig(kind="lattice", n=5, neighbor="xor"))


@pytest.mark.parametrize("mode", ["whole", "weighted", "stages", "local", "narrow"])
def test_baseline_survives_silence_once(mode):
    graph = build_topology(TopologyConfig(kind="lattice", depth=2, n=4))
    x = torch.randn(1, 5, 64, dtype=torch.float64, requires_grad=True)
    lanes = Carriers(graph, x, mode)
    for l, w in enumerate(graph.widths):
        v = torch.ones(w * 4, 1, 5, 64, dtype=x.dtype)
        out = LayerOutput(v, torch.zeros_like(v[..., 0]))
        lanes.advance(l, out)
    result = lanes.finish(out)
    torch.testing.assert_close(result, x, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), x)[0], torch.ones_like(x)
    )


def test_side_channel_direct_formula():
    g = build_topology(TopologyConfig(kind="lattice", n=2, depth=1))
    x = torch.randn(2, 3, 64, dtype=torch.double)
    lanes = Carriers(g, x, "local")
    expected = x
    for l, w in enumerate(g.widths):
        a = torch.randn(2 * w, *x.shape, dtype=x.dtype)
        b = torch.rand(a.shape[:-1], dtype=x.dtype)
        expected = expected + sum(
            value * gate.unsqueeze(-1) for value, gate in zip(a, b)
        ) / (2 * w)
        output = LayerOutput(a, b)
        lanes.advance(l, output)
    torch.testing.assert_close(lanes.finish(output), expected)


@pytest.mark.parametrize(
    "mode,score",
    [
        ("local", "private"),
        ("stages", "encoded"),
        ("weighted", "regional"),
        ("narrow", "uniform"),
        ("whole", "private"),
    ],
)
def test_training_split_gradient_and_fresh_resume(mode, score):
    torch.manual_seed(55)
    cfg = ModelConfig(
        TopologyConfig(kind="lattice", n=2, depth=1, neighbor="xor"),
        d=64,
        memory="S",
        sharing="region_shared",
        scoring=score,
        residual=mode,
    )
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    model = TideModel(cfg).double()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(1, 5, 64, dtype=torch.double, requires_grad=True)
    whole = model(x).readout()
    a = model(x[:, :2])
    b = model(x[:, 2:], a.state)
    joined = torch.cat([a.readout(), b.readout()], 1)
    torch.testing.assert_close(joined, whole)
    roots = (x, *model.parameters())

    def gradients(y):
        return torch.autograd.grad(
            y.square().sum(), roots, allow_unused=True, retain_graph=True
        )

    for ga, gb in zip(gradients(whole), gradients(joined)):
        torch.testing.assert_close(ga, gb, atol=1e-7, rtol=1e-6)
    assert torch.autograd.grad(whole[:, :2].sum(), x)[0][:, 2:].count_nonzero() == 0

    def step(net, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = net(x.detach()).readout().square().mean()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)

    step(model, opt)
    f = io.BytesIO()
    torch.save((model.state_dict(), opt.state_dict()), f)
    f.seek(0)
    fresh = TideModel(cfg).double()
    new = torch.optim.AdamW(fresh.parameters())
    weights, history = torch.load(f, weights_only=True)
    fresh.load_state_dict(weights)
    new.load_state_dict(history)
    step(model, opt)
    step(fresh, new)
    for p, q in zip(model.parameters(), fresh.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
