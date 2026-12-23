"""Small, endpoint-only interventions. All hooks are local to the measured model."""

from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import math
import torch
from .r5_models import category


def enable_attribution(model):
    """Split the existing active union. Tied vocabulary is outside the backbone."""
    totals = Counter()
    by_id = {}
    for name, p in model.named_parameters():
        key = category(name)
        if key != "vocabulary":
            by_id[id(p)] = key
            totals[key] += p.numel()
    model.r5_totals = totals
    if model.family == "tide":
        meter = model._activity_meter
        meter.module_role = {}
        always = totals.copy()
        for leaves in meter.dynamic.values():
            for leaf in leaves:
                roles = set()
                for p in leaf.parameters(recurse=False):
                    roles.add(by_id[id(p)])
                    always[by_id[id(p)]] -= p.numel()
                if len(roles) != 1:
                    raise ValueError("ambiguous full module")
                meter.module_role[id(leaf)] = roles.pop()
        meter.always_by_role = always


def active_categories(model, work):
    a = work["activity"]
    if model.family == "tide":
        values = a["active_by_role"]
    else:
        values = model.r5_totals.copy()
        if model.family == "moe":
            for b, route in zip(model.blocks, work["routing"]):
                block = getattr(b, "moe", b)
                lanes = getattr(model, "lanes", 1)
                k = route.get("top_k", route.get("selected"))
                values["content"] -= (len(block.experts) - lanes * k) * sum(
                    p.numel() for p in block.experts[0].parameters()
                )
                if "candidates" in route:
                    values["control"] -= (len(block.experts) - lanes * route["candidates"]) * (
                        model.d // lanes
                    )
    if min(values.values()) < 0 or not math.isclose(
        sum(values.values()), a["mean_active_backbone_parameters"], rel_tol=1e-10
    ):
        raise ValueError("activity categories do not partition A")
    return values


@contextmanager
def intervention(core, name):
    """Mute only the selected content. Keep its input mass, allow all later reactions."""
    with ExitStack() as cleanup:
        if name == "flat_scores":
            for layer in core.regional:
                hook = layer.register_forward_hook(lambda m, x, y: torch.zeros_like(y))
                cleanup.callback(hook.remove)
        elif name == "no_carrier":
            original = core.config
            core.config = replace(original, residual="none")
            cleanup.callback(setattr, core, "config", original)
        elif name in ("mute_hub", "mute_dd"):
            original = core._incoming
            graph = core.graph

            def incoming(region, *args, **kwargs):
                content, *rest = original(region, *args, **kwargs)
                mask = torch.zeros((len(content), content.shape[3]), dtype=torch.bool)
                rows = kwargs.get("rows")
                if rows is None:
                    rows = range(len(graph.regions[region]))
                for i, row in enumerate(rows):
                    node = graph.regions[region][row]
                    for j, edge in enumerate(graph.incoming[node]):
                        src = graph.nodes[graph.edges[edge].src]
                        dst = graph.nodes[node]
                        mask[i, j] = src.role == "H" if name == "mute_hub" else src.role == dst.role == "D"
                return content.masked_fill(mask.to(content.device)[:, None, None, :, None], 0), *rest

            if "_incoming" in vars(core):
                cleanup.callback(setattr, core, "_incoming", original)
            else:
                cleanup.callback(delattr, core, "_incoming")
            core._incoming = incoming
        else:
            raise ValueError("unknown intervention")
        yield


@torch.no_grad()
def probe(model, stream, device):
    if model.training or model.family != "tide":
        raise ValueError("requires evaluation mode on Tide")
    window = next(iter(stream.windows(0, min(32, stream.size))))
    x, y = stream.tensors([window], device)

    def loss():
        logits = model(x, target_mask=y != -100).logits
        value = float(
            torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100)
        )
        if not math.isfinite(value):
            raise ArithmeticError("nonfinite diagnostic NLL")
        return value

    base = loss()
    modes = ["mute_dd", "flat_scores"]
    if any(v.role == "H" for v in model.core.graph.nodes):
        modes.append("mute_hub")
    if model.core.config.residual != "none":
        modes.append("no_carrier")
    delta = {}
    for mode in modes:
        with intervention(model.core, mode):
            delta[mode] = loss() - base
    return dict(
        tokens=window.stop - window.first,
        coverage=stream.coverage([window]),
        split="selection",
        reference=base,
        nll_change=delta,
    )
