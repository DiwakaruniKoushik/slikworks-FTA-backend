# app/services/graphviz_export.py

"""
FaultTree -> Graphviz DOT (pure Python, always available) and optional SVG
(requires the Graphviz `dot` binary on PATH + the `graphviz` python package).
"""

_FILL = {
    "top": "#ffd9d2", "intermediate": "#d4e7ff", "component_error": "#fff2c4",
    "signal_error": "#d6f5d6", "basic_event": "#ffffff", "reference": "#ececec",
}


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
        if kind == "basic_event":
            lines.append(f'  "{nid}" [label="{label}", shape=circle, style=filled, fillcolor="#ffffff"];')
        else:
            style = "rounded,filled,dashed" if kind == "reference" else "rounded,filled"
            lines.append(f'  "{nid}" [label="{label}", shape=box, style="{style}", fillcolor="{_FILL.get(kind, "#ffffff")}"];')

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
