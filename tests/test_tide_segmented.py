from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_segmented_worker import block_chain, segmented_steps, switch_tokens


def test_switch_is_at_natural_reset_and_keeps_replica_independent_coverage():
    assert switch_tokens(828672, 1, 4, 128, 4) == 829440
    assert switch_tokens(2**20, 2, 4, 128, 4) == 2**20
    data = np.arange(24).reshape(4, 6)
    origin = "00" * 32
    assert block_chain(origin, data) == block_chain(
        block_chain(origin, data[:2]), data[2:]
    )
    assert block_chain(origin, data) != block_chain(origin, data[::-1])
    task = dict(batch_size=2, sequence_length=128, stream_chunks=4)
    case = dict(start=2**20, batch=4, target=2**21)
    assert segmented_steps(task, case, 2**21) == 4096 + 2048
    with pytest.raises(ValueError):
        segmented_steps(task, case, 2**20 + 128)


def test_parallel_logits_keep_rank_local_measured_work_outside_the_gradient_return(
    monkeypatch,
):
    import torch
    import benchmark_tide_data_parallel as bench
    from pilotlab.models import LMOutput

    class Model(torch.nn.Module):
        def forward(self, x, state, record_work=False):
            return LMOutput(
                x * 2, state + x, {"tokens": len(x)} if record_work else None
            )

    class LocalDDP(torch.nn.Module):
        def __init__(self, module, **kwargs):
            super().__init__()
            self.module = module

        def forward(self, *args):
            return self.module(*args)

    monkeypatch.setattr(bench, "DistributedDataParallel", LocalDDP)
    m = bench.ParallelTide(Model(), torch.device("cpu"))
    x = torch.ones(4, requires_grad=True)
    sample = m(x, x, record_work=True)
    sample.logits.sum().backward()
    assert (
        torch.all(x.grad == 2)
        and not sample.state.requires_grad
        and sample.work == {"tokens": 4}
    )
    assert m(x, x).work is None
