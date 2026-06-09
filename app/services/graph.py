# app/services/graph.py

"""
Derive a directed graph from the FTA component list, and validate it.

The component list is the single source of truth; the graph is a PURE function of
it (no AI). Edges are per-output-signal: a component's output `connectsTo` a
downstream component. Used by Step 1 (architecture view) and later by Step 3
(the hazard's upstream cone).
"""

from typing import Any, Dict, List

import networkx as nx


def _edges(components: List[dict]) -> List[dict]:
    """Per-output-signal edges: (from component, signal, to component)."""
    ids = {c["id"] for c in components}
    edges: List[dict] = []
    for c in components:
        for out in c.get("outputs", []) or []:
            for target in out.get("connectsTo", []) or []:
                if target in ids:
                    edges.append({"from": c["id"], "signal": out.get("name", ""), "to": target})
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
    Lightweight lint. Because the wiring is *declared* (dropdowns), not inferred,
    we only flag completeness anomalies for the user to fix in the list.
    """
    issues: List[dict] = []
    by_id = {c["id"]: c for c in components}
    g = build_graph(components)

    for c in components:
        name = c.get("name", c["id"])
        has_in = bool(c.get("inputs"))
        has_out = bool(c.get("outputs"))

        if not has_in and not has_out:
            issues.append({
                "level": "warning", "component": c["id"], "type": "orphan",
                "message": f"{name} has no inputs and no outputs",
            })

        for out in c.get("outputs", []) or []:
            targets = out.get("connectsTo", []) or []
            if not targets:
                issues.append({
                    "level": "info", "component": c["id"], "type": "unused_output",
                    "message": f"output '{out.get('name', '')}' of {name} is not connected",
                })
            for t in targets:
                tgt = by_id.get(t)
                if tgt and out.get("name") not in {s.get("name") for s in (tgt.get("inputs", []) or [])}:
                    issues.append({
                        "level": "warning", "component": c["id"], "type": "signal_mismatch",
                        "message": (
                            f"'{out.get('name', '')}' connects to {tgt.get('name', t)} "
                            f"which has no matching input"
                        ),
                    })

    produced = {(e["to"], e["signal"]) for e in _edges(components)}
    for c in components:
        name = c.get("name", c["id"])
        for inp in c.get("inputs", []) or []:
            if (c["id"], inp.get("name")) not in produced:
                issues.append({
                    "level": "info", "component": c["id"], "type": "boundary_input",
                    "message": (
                        f"input '{inp.get('name', '')}' of {name} has no upstream producer "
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
