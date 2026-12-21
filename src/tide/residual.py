"""Finite Settle instance extensions. The side channel never enters a mass solver."""

import torch
from torch import nn
from .parameters import NodeVector, norm


class PrivateScore(nn.Module):
    """One private scoring vector per candidate, independent of neighbours."""

    def __init__(self, count, d):
        super().__init__()
        self.readout = NodeVector(count, d)
        nn.init.normal_(self.readout.value, std=d**-0.5)

    def forward(self, u, received, memory, owners):
        z = norm(u)
        return z, (z * self.readout(owners)[:, None, None]).sum(-1)


class UniformScore(nn.Module):
    def forward(self, u, received, memory, owners):
        return u, torch.zeros_like(received)


class Independent(nn.Module):
    def forward(self, z, score, mass, prior_face):
        return score


def resize_positions(x, width):
    """Map adjacent binary positions. Contraction counts an ancestor exactly once."""
    if len(x) == width:
        return x
    if len(x) > width and len(x) % width == 0:
        return x.reshape(width, len(x) // width, *x.shape[1:]).mean(1)
    if width % len(x):
        raise ValueError("unbalanced side-channel positions")
    return x.repeat_interleave(width // len(x), dim=0)


class Carriers:
    """One lane per D address, no persistent history or cross-token writes."""

    def __init__(self, graph, x, mode):
        self.graph, self.mode, self.x = graph, mode, x
        self.n = graph.config.n
        self.value = x.expand(graph.widths[0], self.n, *x.shape)
        if mode == "narrow":
            self.value = self.project(self.value)
        self.work = 0

    def project(self, value):
        if self.mode != "narrow":
            return value
        # Interleaved lanes carry complementary halves. The full vector is
        # reconstructed only at the terminal port.
        even = torch.arange(self.n, device=value.device) % 2
        half = (
            torch.arange(value.shape[-1], device=value.device) >= value.shape[-1] // 2
        )
        return value * (even[None, :, None, None, None] == half)

    def input(self, layer, members):
        if self.mode in ("whole", "weighted") or layer == 0:
            return None
        if self.mode == "stages" and layer % 2:
            return None
        first = self.graph.nodes[members[0]]
        if first.role != "D":
            return None
        v = self.value[first.position]
        if len(members) > self.n:
            v = torch.cat((v, v.new_zeros(len(members) - self.n, *v.shape[1:])))
        return v

    def advance(self, layer, output):
        if self.mode in ("whole", "weighted"):
            return
        if self.mode != "stages" or layer % 2 or layer == len(self.graph.widths) - 1:
            ids = [i for i, v in enumerate(self.graph_layers[layer]) if v.role == "D"]
            delta = output.values[ids] * output.strengths[ids][..., None]
            self.value = self.value + self.project(delta.reshape_as(self.value))
        if layer + 1 < len(self.graph.widths):
            self.value = resize_positions(self.value, self.graph.widths[layer + 1])
            self.work += self.value.numel() // (2 if self.mode == "narrow" else 1)

    @property
    def graph_layers(self):
        if not hasattr(self, "_layers"):
            self._layers = [[] for _ in self.graph.widths]
            for v in self.graph.nodes:
                self._layers[v.layer].append(v)
        return self._layers

    def finish(self, final):
        if self.mode in ("whole", "weighted"):
            weight = final.strengths.sum(0)
            total = weight.clamp_min(1)[..., None]
            branch = (final.values * final.strengths[..., None]).sum(0)
            if self.mode == "weighted":
                return (self.x + branch) / (1 + weight[..., None])
            return self.x + branch / total
        return self.value.mean((0, 1)) * (2 if self.mode == "narrow" else 1)
