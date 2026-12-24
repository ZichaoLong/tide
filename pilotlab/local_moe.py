"""Finite local expert ablations with a fixed token-to-home map and no capacity drops."""

import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

from .models import CausalAttention, TransformerState, TransformerLM, _check_tokens
from .models3 import Expert, MoEOutput, _activity, parameter_counts, tensor_health

MODES = ("home", "exchange", "neighbor", "hierarchy", "lanes", "memory")


def repartition(vocab, groups, layer):
    """Balance vocabulary entries, not observed traffic. Independent of training RNG and torch version."""
    def key(token):
        return hashlib.sha256(f"tide-repartition-v1/{layer}/{token}".encode("ascii")).digest()

    table = [0] * vocab
    for i, token in enumerate(sorted(range(vocab), key=key)):
        table[token] = i % groups
    return torch.tensor(table, device="cpu", dtype=torch.long)


class LocalBlock(nn.Module):
    def __init__(self, spec, layer, d, heads, vocab=None):
        super().__init__()
        self.mode = spec["local"]
        self.layer, self.k = layer, spec["top_k"]
        self.n, self.width = spec["experts"], spec["group_size"]
        self.groups = self.n // self.width
        if (
            self.groups < 2
            or self.n % self.width
            or self.groups & (self.groups - 1)
            or self.mode not in (*MODES, "repartition")
            or not 1 <= self.k <= self.width
        ):
            raise ValueError("invalid local expert partition")
        if self.mode == "repartition":
            self.register_buffer("partition", repartition(vocab, self.groups, layer), persistent=False)
        self.attention = CausalAttention(d, heads, spec["window"])
        self.attention_norm = nn.RMSNorm(d, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(d, eps=1e-5)
        self.router = nn.Parameter(torch.empty(self.groups, self.width, d))
        nn.init.normal_(self.router, std=0.02)
        self.experts = nn.ModuleList(Expert(d, spec["ffn_width"]) for _ in range(self.n))
        if self.mode == "hierarchy":
            self.pair = nn.Linear(d, 2, bias=False)
        if self.mode == "memory":
            self.history = nn.Linear(d, d, bias=False)

    def forward(self, x, home, state, offset, mask, record):
        cache, previous = (None, None) if state is None else state
        att, cache = self.attention(self.attention_norm(x), cache, offset)
        x = x + att
        h = self.ffn_norm(x)
        if self.mode == "repartition":
            group = self.partition.index_select(0, home.flatten()).view_as(home)
        else:
            group = home % self.groups
        other = group ^ (1 << (self.layer % (self.groups.bit_length() - 1)))
        if self.mode == "exchange" or (self.mode == "lanes" and self.layer % 2):
            group = other
        history = None
        if self.mode == "memory":
            # Private causal running means. The evaluator materializes all prefix
            # slots. This is a semantic ablation, not a physical sparse speedup.
            hit = F.one_hot(group, self.groups).to(h.dtype)
            sums = (hit[..., None] * h[:, :, None]).cumsum(1)
            counts = hit.cumsum(1)
            if previous is not None:
                sums, counts = sums + previous[0], counts + previous[1]
            history = sums[:, -1:].clone(), counts[:, -1:].clone()
            read = (hit[..., None] * sums / counts.clamp_min(1)[..., None]).sum(2)
            h = h + self.history(read)
        flat = h.flatten(0, 1)
        with torch.autocast(h.device.type, enabled=False):
            mass = None
            if self.mode == "hierarchy":
                prob = self.pair(flat.float()).softmax(-1)
                mass, side = prob.max(-1)
                group = torch.where(side.view_as(group).bool(), other, group)
            ids = group.reshape(-1, 1)
            if self.mode == "neighbor":
                ids = torch.cat((ids, other.reshape(-1, 1)), 1)
            candidates = self.router[ids].flatten(1, 2)
            logits = torch.bmm(candidates, flat.float().unsqueeze(-1)).squeeze(-1)
            total = logits.shape[-1]
            prob = logits.softmax(-1)
            top, index = logits.topk(self.k, dim=-1)
            gate = top.softmax(-1) if self.k > 1 else prob.gather(-1, index)
            if mass is not None:
                gate = gate * mass[:, None]
            chosen = ids.gather(1, index // self.width) * self.width + index % self.width
        update = torch.zeros_like(flat)
        for expert, ffn in enumerate(self.experts):
            rows, slots = (chosen == expert).nonzero(as_tuple=True)
            if rows.numel():
                values = ffn(flat.index_select(0, rows))
                update = update.index_add(
                    0, rows, (values * gate[rows, slots, None].to(values.dtype)).to(update.dtype)
                )
        hit = F.one_hot(index, total).float().mean(1).reshape(*mask.shape, total)
        # Within-window balancing is invariant under splitting physical batches.
        weight = mask.unsqueeze(-1)
        mean = (hit * weight).sum(1) / weight.sum(1).clamp_min(1)
        aux = (mean * (prob.view_as(hit) * weight).sum(1)).sum() * total / mask.sum().clamp_min(1)
        work = None
        if record:
            work = dict(
                dispatch_rows_by_expert=torch.bincount(
                    chosen[mask.flatten()].flatten().cpu(), minlength=self.n
                ).tolist(),
                candidates=total,
                selected=self.k,
                expert_groups=self.groups,
            )
        return x + update.view_as(h), (cache, history), aux, work


class LocalMoE(nn.Module):
    family = "moe"
    readout_policy = "causal_per_input_position"

    def __init__(self, spec, vocab):
        super().__init__()
        self.model_spec = spec
        self.lanes = 2 if spec["local"] == "lanes" else 1
        self.d = spec["d"]
        if self.d % self.lanes or spec["heads"] % self.lanes:
            raise ValueError("uneven local residual lanes")
        self.embedding = nn.Embedding(vocab, self.d)
        self.blocks = nn.ModuleList(
            LocalBlock(spec, i, self.d // self.lanes, spec["heads"] // self.lanes, vocab)
            for i in range(spec["layers"])
        )
        self.output_norm = nn.RMSNorm(self.d, eps=1e-5)
        self.apply(TransformerLM._initialize)
        with torch.no_grad():
            for block in self.blocks:
                for layer in [block.attention.out, *(e.down for e in block.experts)]:
                    layer.weight.div_(math.sqrt(2 * len(self.blocks)))

    def forward(self, tokens, state=None, record_work=False, target_mask=None):
        _check_tokens(tokens)
        if state is not None and len(state.layers) != len(self.blocks):
            raise ValueError("local state layer count differs")
        b, t = tokens.shape
        mask = torch.ones_like(tokens, dtype=torch.bool) if target_mask is None else target_mask
        x = self.embedding(tokens).view(b, t, self.lanes, -1).transpose(1, 2).reshape(b * self.lanes, t, -1)
        # Two lanes use different banks at every layer. This makes the per-token
        # active parameter union exact, including layers with the exchange offset.
        home = (tokens[:, None] + torch.arange(self.lanes, device=x.device)[None, :, None]).reshape(-1, t)
        valid = mask.repeat_interleave(self.lanes, 0)
        start = 0 if state is None else state.position
        saved, losses, routes = [], [], []
        for i, block in enumerate(self.blocks):
            x, cache, loss, route = block(
                x, home, None if state is None else state.layers[i], start, valid, record_work
            )
            saved.append(cache)
            losses.append(loss)
            if record_work:
                routes.append(route)
            if self.lanes == 2 and i % 2 == 1 and i + 1 < len(self.blocks):
                # Permute one quarter of each representation across the pair.
                lanes = x.view(b, 2, t, -1)
                q = x.shape[-1] // 4
                x = torch.cat((lanes[..., :-q], lanes.flip(1)[..., -q:]), -1).reshape_as(x)
        x = x.reshape(b, self.lanes, t, -1).transpose(1, 2).reshape(b, t, self.d)
        logits = F.linear(self.output_norm(x), self.embedding.weight)
        work = None
        if record_work:
            counts = parameter_counts(self)
            active = counts["backbone_total_parameters"]
            for block, r in zip(self.blocks, routes):
                active -= (block.n - block.k * self.lanes) * sum(
                    p.numel() for p in block.experts[0].parameters()
                )
                active -= (block.n - r["candidates"] * self.lanes) * (self.d // self.lanes)
            work = dict(
                routing=routes,
                input_positions=b * t,
                empty_output_positions=0,
                activity=_activity(counts, torch.full((int(mask.sum()),), active)),
                health={"logits": tensor_health(logits)},
            )
        return MoEOutput(
            logits, TransformerState(start + t, tuple(saved)), work, torch.stack(losses).mean()
        )
