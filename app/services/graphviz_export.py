# app/services/graphviz_export.py

"""
FaultTree -> Graphviz DOT (pure Python, always available) and optional SVG
(requires the Graphviz `dot` binary on PATH + the `graphviz` python package).

Fill / shape / style are sourced from the SINGLE node-kind registry in
`app.services.node_kinds` (NODE_KINDS) — there is no local color table here. This
is the only consumer that switches on the *specific* intermediate-family kind, so
it is the one the node-kind parity guard checks. `NODE_KINDS_CONSUMED` advertises
which kinds this renderer can fill (it consumes the registry directly, so it is
exactly the registry's kind set — parity is structurally guaranteed).
"""

from app.services.node_kinds import NODE_KINDS, fill_for, shape_for, style_for

# The kinds this renderer can name. It drives fill/shape/style straight off the
# registry, so it consumes every registered kind. The parity script asserts this
# equals set(NODE_KINDS).
NODE_KINDS_CONSUMED = set(NODE_KINDS)


def _esc(s: str) -> str:
    return (s or "").replace("\\", " ").replace('"', "'").replace("\n", "\\n")


def to_dot(tree: dict) -> str:
    nodes = tree.get("nodes", {})
    lines = [
        "digraph FaultTree {",
        "  rankdir=TB;",
        '  node [fontname="Helvetica", fontsize=10];',
        '  edge [arrowhead=none, color="#555555"];',
    ]
    for nid, n in nodes.items():
        kind = n.get("kind", "intermediate")
        label = _esc(n.get("label", ""))
        fill = fill_for(kind)
        if shape_for(kind) == "circle":
            lines.append(f'  "{nid}" [label="{label}", shape=circle, style=filled, fillcolor="{fill}"];')
        else:
            style = style_for(kind)
            lines.append(f'  "{nid}" [label="{label}", shape=box, style="{style}", fillcolor="{fill}"];')

        kids = n.get("children") or []
        if kids:
            g = n.get("gate") or {}
            glabel = g.get("type", "OR")
            if glabel == "VOTING":
                glabel = f'{g.get("k", "k")}/{g.get("n", "n")}'
            gid = f"g_{nid}"
            lines.append(f'  "{gid}" [label="{glabel}", shape=box, style="rounded,filled", fillcolor="#ffffff", width=0.5, height=0.3];')
            lines.append(f'  "{nid}" -> "{gid}";')
            for k in kids:
                lines.append(f'  "{gid}" -> "{k}";')
    lines.append("}")
    return "\n".join(lines)


def to_svg(tree: dict) -> bytes:
    try:
        import graphviz  # type: ignore
    except Exception as e:  # package not installed
        raise RuntimeError(f"graphviz python package unavailable: {e}") from e
    return graphviz.Source(to_dot(tree)).pipe(format="svg")  # raises if the `dot` binary is missing
