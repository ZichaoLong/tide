"""Audit each registered binding, a real masked gradient, active counts and the static graph."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path


def check(args):
    import torch
    from pilotlab.models3 import build_model
    from pilotlab.r5_models import describe
    from pilotlab.r4_train_work import EdgeTraffic
    from contextlib import nullcontext

    name, spec, row = args
    torch.manual_seed(5409)
    exact = describe(spec)
    if any(v != row[k] for k, v in exact.items()):
        raise ValueError("model definition drift " + name)
    model = build_model(spec, 8192)
    from pilotlab.r5_diagnostics import enable_attribution, active_categories

    enable_attribution(model)
    x = torch.randint(8192, (1, 5))
    mask = torch.tensor([[False, True, True, True, True]])
    trace = EdgeTraffic(model.core) if model.family == "tide" else None
    with trace.measured(mask) if trace else nullcontext():
        out = model(x, record_work=True, target_mask=mask)
    a = out.work["activity"]
    if not a["qualified"] or a["measured_external_tokens"] != 4:
        raise ValueError("invalid measured activity " + name)
    active_categories(model, out.work)
    if trace:
        actual = trace.snapshot()
        if not actual["covered"] or any(
            actual["structure"][k] != row["graph"][k] for k in ("edges_sha256", "degree_sha256")
        ):
            raise ValueError("observed graph mismatch " + name)
    loss = out.logits.float()[mask].square().mean()
    if hasattr(out, "auxiliary_loss"):
        loss = loss + 0.01 * out.auxiliary_loss
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0, error_if_nonfinite=True)
    if not 0 < float(norm):
        raise ValueError("no nonzero gradient " + name)
    if trace:
        from pilotlab.r5_diagnostics import probe
        from pilotlab.r4_train_data import Window

        class ShortStream:
            size = 5

            def windows(self, start, n):
                yield Window(0, 0, 0, 5, 0, 5)

            def tensors(self, rows, device):
                return x, (x + 1) % 8192

            def coverage(self, rows):
                return "synthetic"

        model.eval()
        with torch.no_grad():
            reference = model(x).logits
        probe(model, ShortStream(), "cpu")
        with torch.no_grad():
            torch.testing.assert_close(model(x).logits, reference, atol=0, rtol=0)
    return dict(model=name, gradient=float(norm), active=a["mean_active_backbone_parameters"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    models = json.loads((a.inputs / "models.json").read_bytes())
    plan = json.loads((a.inputs / "research.json").read_bytes())
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for record in pool.map(check, [(k, s, plan["rows"][k]) for k, s in models.items()]):
            print(json.dumps(record), flush=True)
