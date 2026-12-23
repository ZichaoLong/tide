"""Bounded evaluation instrumentation for physical work and realized Tide edge traffic."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np


def io_counters():
    try:
        rows = (line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
        return {k: int(v) for k, v in rows if k in ("read_bytes", "write_bytes", "rchar", "wchar")}
    except (OSError, ValueError):
        return None


class EdgeTraffic:
    """Measure positive receipts including log-encoded weak messages in scored logical periods."""
    def __init__(self, core):
        self.core = core
        graph = core.graph
        self.routes, self.bins, pictures = [], {}, []
        self.observed_rows = set()
        for region, owners in enumerate(graph.regions):
            entries = []
            for row, owner in enumerate(owners):
                dst = graph.nodes[owner]
                for slot, edge_id in enumerate(graph.incoming[owner]):
                    edge = graph.edges[edge_id]
                    src = graph.nodes[edge.src]
                    distance = abs((src.position + .5) / graph.widths[src.layer] -
                                   (dst.position + .5) / graph.widths[dst.layer])
                    band = "zero" if distance == 0 else "to_1_8" if distance <= .125 else "to_1_2" if distance <= .5 else "over_1_2"
                    key = f"{src.layer}>{dst.layer}/{band}"
                    measure = self.bins.setdefault(key, dict(edges=0, distance_sum=0., slots=0, positive=0, mass=0.))
                    measure["edges"] += 1
                    measure["distance_sum"] += distance
                    entries.append((key, row, slot))
                    pictures.append((edge.src, edge.dst, edge.source_class, edge.delay))
            self.routes.append(entries)
        indeg, outdeg = [len(e) for e in graph.incoming], [len(e) for e in graph.outgoing]
        def signature(table):
            return hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).hexdigest()
        self.structure = dict(nodes=len(graph.nodes), edges=len(graph.edges), widths=list(graph.widths),
                              degree_sha256=signature(list(zip(indeg, outdeg))), edges_sha256=signature(sorted(pictures)),
                              in_degree=dict(min=min(indeg), max=max(indeg), mean=sum(indeg)/len(indeg)),
                              out_degree=dict(min=min(outdeg), max=max(outdeg), mean=sum(outdeg)/len(outdeg)),
                              rewire_seed=getattr(graph.config, "rewire_seed", None),
                              distance="absolute difference between normalized position-bin centers")

    @contextmanager
    def measured(self, target_mask):
        original = self.core._incoming
        selected = target_mask.detach().cpu().numpy()
        if not self.core.settle:
            selected = np.repeat(selected, self.core.graph.period, axis=1)
        valid_ticks = int(selected.sum())

        def capture(region, *args, **kwargs):
            values = original(region, *args, **kwargs)
            entries = self.routes[region]
            # Physical reception groups have local row numbers. Edge identity
            # and coverage always refer to the original graph region.
            rows = kwargs.get("rows")
            if rows is not None:
                local = {row: i for i, row in enumerate(rows)}
                entries = [(k, row, slot) for k, row, slot in entries if row in local]
            if entries:
                # The existing route table numbers real edges in graph.incoming
                # order; external input slots and rectangular padding are excluded.
                coded = values[1].detach().float().cpu().numpy()
                if coded.shape[1:3] != selected.shape:
                    raise ValueError("incoming logical clock differs from sampled token periods")
                coded = coded.transpose(0, 3, 1, 2)[:, :, selected]
                positive = np.count_nonzero(coded, axis=-1)
                physical = coded.astype(np.float64)
                if self.core.weak_log:
                    weak = physical < 0
                    physical[weak] = np.exp(physical[weak])
                mass = physical.sum(-1)
                for key, row, slot in entries:
                    self.observed_rows.add((region, row))
                    if rows is not None:
                        row = local[row]
                    table = self.bins[key]
                    table["slots"] += valid_ticks
                    table["positive"] += int(positive[row, slot])
                    table["mass"] += float(mass[row, slot])
            return values

        nested = "_incoming" in vars(self.core)
        self.core._incoming = capture
        try:
            yield
        finally:
            if nested:
                self.core._incoming = original
            else:
                del self.core._incoming

    def snapshot(self):
        return dict(structure=self.structure, bins=self.bins, covered=all(
            (r, row) in self.observed_rows for r, entries in enumerate(self.routes) for _, row, _ in entries))


def merged_traffic(peers):
    observed = [p["traffic"] for p in peers if p.get("traffic") and p["usage"]["tokens"]]
    if not observed:
        return None
    static = observed[0]["structure"]
    if any(v["structure"] != static or not v["covered"] for v in observed):
        raise ValueError("sampled Tide edge identities or region coverage differ")
    output = {}
    for key, first in observed[0]["bins"].items():
        output[key] = dict(edges=first["edges"], mean_normalized_distance=first["distance_sum"]/first["edges"],
                           observed_slots=sum(v["bins"][key]["slots"] for v in observed),
                           positive_messages=sum(v["bins"][key]["positive"] for v in observed),
                           received_mass=sum(v["bins"][key]["mass"] for v in observed))
    return dict(graph=static, by_layer_and_distance=output, unit="real graph edge per scored logical tick",
                scope="evaluation sample, excludes external injections and physical padding")
