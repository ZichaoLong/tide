"""Static receiver packing on heterogeneous graphs. Compare to the rectangular path."""
from dataclasses import replace

import pytest
import torch

from tide import ModelConfig, TopologyConfig, TideModel
from tide.model import reception_groups, LayerOutput


def config(timing="timed", n=32, **kwargs):
    return ModelConfig(topology=TopologyConfig(kind="multiscale", profile="compact-5-dd4",
        n=n, hubs=2, partition="mixed", timing=timing, period=6 if timing=="timed" else None),
        d=64, memory="X", sharing="region_shared", budget=2, attention_backend="math", **kwargs)


def test_plan():
    assert not reception_groups([2] * 400)
    assert not reception_groups([1, 80])
    assert not reception_groups([7] * 63 + [8])
    assert reception_groups([5]*58+[6]*6+[67]*2) == (tuple(range(64)), (64,65))
    c = config()
    assert "reception_layout" not in c.to_dict()
    packed = replace(c, reception_layout="degree")
    assert ModelConfig.from_dict(packed.to_dict()) == packed
    with pytest.raises(ValueError):
        replace(packed, aggregation="incoming_wide")
    with pytest.raises(ValueError):
        replace(c, reception_layout="bad")


@pytest.mark.parametrize("timing,mode", [("timed","regions"), ("settle","reception"), ("timed","none")])
def test_stateful_update(timing, mode):
    torch.manual_seed(53)
    c = config(timing, checkpoint_reception=mode=="reception", checkpoint_regions=mode=="regions")
    ordinary = TideModel(c).double()
    grouped = TideModel(replace(c, reception_layout="degree", parameter_indexing="static_view")).double()
    grouped.load_state_dict(ordinary.state_dict(), strict=True)
    assert grouped._row_groups and not ordinary._row_groups
    assert any(sum(g, ()) != tuple(range(34)) for g in grouped._row_groups.values())
    x = torch.randn(1, 4, c.d, dtype=torch.float64)
    with torch.inference_mode():
        grouped(x)
    results = []
    for model in (ordinary, grouped):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        src = x.clone().requires_grad_()
        a = model(src[:, :2], record_work=True)
        b = model(src[:, 2:], a.state, record_work=True)
        values = [a.readout(), b.readout()]
        if timing=="timed":
            values.append(model.flush(b.state).readout())
        sum(v.square().mean() for v in values).backward()
        opt.step()
        results.append((values, a.work, b.work, src.grad))
    for a, b in zip(*results):
        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
    for (k,a),(name,b) in zip(ordinary.named_parameters(),grouped.named_parameters()):
        assert k==name
        torch.testing.assert_close(a.grad,b.grad,rtol=1e-8,atol=1e-10)
        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)


def test_only_gather_real_prefixes_and_keep_zero_prior_roots():
    model = TideModel(config("settle", n=64, reception_layout="degree")).double()
    r = 4
    layers = []
    for nodes in model.layer_nodes:
        x = torch.randn(len(nodes),1,1,64,dtype=torch.float64,requires_grad=True)
        s = torch.ones(len(nodes),1,1,dtype=torch.float64)
        s[::3] = 0
        layers.append(LayerOutput(x,s.requires_grad_()))
    args=(r,layers,(),{"D":x},1,1,torch.device("cpu"))
    parts=model._region_incoming(*args,return_constant_zero=True)
    assert [(t.size(0),t.size(3)) for t in parts[0]] == [(64,6),(2,67)]
    dense=model._incoming(*args,return_constant_zero=True)
    roots = [t for layer in layers for t in (layer.values,layer.strengths)]
    def grad(incoming):
        v,m,c,f=incoming
        u,controls,*_=model._evaluate_region(r,v,m,c,torch.tensor([4]),constant_zero=f)
        return torch.autograd.grad(u.sum()+controls.sum(),roots,allow_unused=True)
    a, b = grad(parts),grad(dense)
    assert any(t is not None and t[::3].abs().sum()>0 for t in a[1::2])
    torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-9)
