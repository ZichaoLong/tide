"""Static visibility through declared content edges only. No inference about gating."""

from hashlib import sha256
import json
from statistics import median


def summarize_graph(graph):
    def digest(value):
        return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

    def summary(xs):
        return dict(min=min(xs), median=median(xs), max=max(xs)) if xs else {}

    incoming = list(map(len, graph.incoming))
    outgoing = list(map(len, graph.outgoing))
    directed = sorted((e.src, e.dst, e.source_class, e.delay) for e in graph.edges)
    detail = {}
    for kind in ("D", "H"):
        nodes = [v.id for v in graph.nodes if v.role == kind]
        detail[kind] = dict(
            count=len(nodes),
            incoming=summary([incoming[v] for v in nodes]),
            outgoing=summary([outgoing[v] for v in nodes]),
        )
    # Avoid enumerating exponentially many paths. A bit represents one D port.
    sources = {
        i: 1 << n for n, i in enumerate(graph.input_nodes) if graph.nodes[i].role == "D"
    }
    reach, plain, ways, phases, hops = [], [], [], [], []
    for v in graph.nodes:
        paths = int(v.id in sources)
        a = b = sources.get(v.id, 0)
        times = {0} if a else set()
        depths = set(times)
        for j in graph.incoming[v.id]:
            e = graph.edges[j]
            a |= reach[e.src]
            b |= plain[e.src]
            paths += ways[e.src]
            times.update(t + e.delay for t in phases[e.src])
            depths.update(h + 1 for h in hops[e.src])
        reach.append(a)
        plain.append(b if v.role == "D" else 0)
        ways.append(paths)
        phases.append(times)
        hops.append(depths)
    outputs = graph.output_nodes
    return dict(
        nodes=len(graph.nodes),
        edges=len(directed),
        widths=list(graph.widths),
        input_ports=len(graph.input_nodes),
        output_ports=len(outputs),
        degrees=detail,
        region_size=summary(list(map(len, graph.regions))),
        candidate_pairs=sum(len(g) ** 2 for g in graph.regions),
        dd_reach=summary([plain[i].bit_count() for i in outputs]),
        reach=summary([reach[i].bit_count() for i in outputs]),
        path_count=summary([ways[i] for i in outputs]),
        delays=sorted(set.union(*(phases[i] for i in outputs))),
        hops=sorted(set.union(*(hops[i] for i in outputs))),
        degree_sha256=digest(list(zip(incoming, outgoing))),
        edges_sha256=digest(directed),
    )
