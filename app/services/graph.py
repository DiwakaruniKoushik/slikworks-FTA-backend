# app/services/graph.py

"""
Derive a directed graph from the FTA component list, and validate it.

The component list is the single source of truth; the graph is a PURE function of
it (no AI). Edges are derived from **signal-name matching**: a component's output
signal whose name matches another component's input name *is* the edge
(producer -> consumer). Each signal name has exactly one producer; >=0 consumers
(fan-out). Used by Step 1 (architecture view) and later by Step 3 (the hazard's
upstream cone).

Note: legacy architecture docs may still carry an `outputs[].connectsTo` array.
It is intentionally ignored here — wiring is now inferred from names, which was
verified byte-identical to the old `connectsTo` method on the seed architectures
(arch_v1 / arch_v2). `validate()` lints the two cases where name-matching is
ambiguous (a name with no producer, or a name with more than one producer).
"""

from typing import Any, Dict, List

import networkx as nx


def _producers(components: List[dict]) -> Dict[str, List[str]]:
    """Map output-signal name -> list of component ids that produce it.

    A name appearing on >1 component's outputs is ambiguous (flagged in validate).
    Blank names are ignored (they cannot match an input deterministically).
    """
    producers: Dict[str, List[str]] = {}
    for c in components:
        for out in c.get("outputs", []) or []:
            name = out.get("name", "")
            if not name:
                continue
            producers.setdefault(name, []).append(c["id"])
    return producers


def _edges(components: List[dict]) -> List[dict]:
    """Signal-name-matched edges: (producer, signal, consumer).

    An output signal whose name matches another component's input name is an edge
    producer -> consumer. A signal with multiple producers (ambiguous) contributes
    an edge from *each* producer to the consumer; a signal with no producer (a
    boundary/dangling input) contributes no edge. Both cases are surfaced by
    `validate()`. Self-edges (a component consuming its own output of the same
    name) are skipped to avoid spurious self-loops.
    """
    producers = _producers(components)
    edges: List[dict] = []
    for c in components:
        for inp in c.get("inputs", []) or []:
            name = inp.get("name", "")
            if not name:
                continue
            for src in producers.get(name, []):
                if src == c["id"]:
                    continue
                edges.append({"from": src, "signal": name, "to": c["id"]})
    return edges


def build_graph(components: List[dict]) -> nx.DiGraph:
    """Components → directed graph (flow direction: producer → consumer)."""
    g = nx.DiGraph()
    for c in components:
        g.add_node(c["id"], name=c.get("name", c["id"]), type=c.get("type", ""))
    for e in _edges(components):
        g.add_edge(e["from"], e["to"], signal=e["signal"])
    return g


def validate(components: List[dict]) -> List[dict]:
    """
    Lightweight lint. Because the wiring is *inferred* from signal names, the two
    name-matching ambiguities are first-class: an input name with NO producer
    (dangling input) and an output name with >1 producer (ambiguous source).
    """
    issues: List[dict] = []
    by_id = {c["id"]: c for c in components}
    g = build_graph(components)
    producers = _producers(components)

    # >1 producer for the same signal name → ambiguous source (which one feeds a
    # consumer of this name is undecidable; we emit an edge from each, but flag it).
    for name, srcs in producers.items():
        if len(srcs) > 1:
            src_names = ", ".join(by_id.get(s, {}).get("name", s) for s in srcs)
            issues.append({
                "level": "warning", "type": "ambiguous_producer", "signal": name,
                "components": srcs,
                "message": (
                    f"signal '{name}' is produced by {len(srcs)} components "
                    f"({src_names}) — ambiguous source"
                ),
            })

    for c in components:
        name = c.get("name", c["id"])
        has_in = bool(c.get("inputs"))
        has_out = bool(c.get("outputs"))

        if not has_in and not has_out:
            issues.append({
                "level": "warning", "component": c["id"], "type": "orphan",
                "message": f"{name} has no inputs and no outputs",
            })

        # An output whose name matches no downstream input is unconsumed (fan-out 0).
        consumed = {
            inp.get("name")
            for other in components
            for inp in (other.get("inputs", []) or [])
            if other["id"] != c["id"]
        }
        for out in c.get("outputs", []) or []:
            oname = out.get("name", "")
            if oname and oname not in consumed:
                issues.append({
                    "level": "info", "component": c["id"], "type": "unused_output",
                    "message": f"output '{oname}' of {name} is not consumed by any component",
                })

    # An input name with no producer = dangling input (boundary input or missing link).
    for c in components:
        name = c.get("name", c["id"])
        for inp in c.get("inputs", []) or []:
            iname = inp.get("name", "")
            if iname and iname not in producers:
                issues.append({
                    "level": "info", "component": c["id"], "type": "boundary_input",
                    "message": (
                        f"input '{iname}' of {name} has no upstream producer "
                        f"(boundary input, or a missing link)"
                    ),
                })

    try:
        for cyc in nx.simple_cycles(g):
            names = " -> ".join(by_id.get(n, {}).get("name", n) for n in cyc)
            issues.append({
                "level": "warning", "type": "cycle", "components": cyc,
                "message": f"feedback loop: {names}",
            })
    except Exception:
        pass

    if g.number_of_nodes() > 1:
        islands = list(nx.weakly_connected_components(g))
        if len(islands) > 1:
            issues.append({
                "level": "info", "type": "islands", "count": len(islands),
                "message": f"architecture has {len(islands)} disconnected groups — likely a missing link",
            })

    return issues


def graph_summary(components: List[dict]) -> Dict[str, Any]:
    """Everything the frontend needs to show the derived graph + lint results."""
    g = build_graph(components)
    by_id = {c["id"]: c for c in components}
    sources = [n for n in g.nodes if g.in_degree(n) == 0]
    sinks = [n for n in g.nodes if g.out_degree(n) == 0]
    return {
        "node_count": g.number_of_nodes(),
        "edges": [
            {
                "from": u, "from_name": by_id.get(u, {}).get("name", u),
                "to": v, "to_name": by_id.get(v, {}).get("name", v),
                "signal": d.get("signal", ""),
            }
            for u, v, d in g.edges(data=True)
        ],
        "sources": [{"id": n, "name": by_id.get(n, {}).get("name", n)} for n in sources],
        "sinks": [{"id": n, "name": by_id.get(n, {}).get("name", n)} for n in sinks],
        "issues": validate(components),
    }
