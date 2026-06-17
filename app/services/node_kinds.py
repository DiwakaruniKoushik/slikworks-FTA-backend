# app/services/node_kinds.py

"""
SINGLE SOURCE OF TRUTH for the FTA node-kind set + per-kind render metadata.

`assemble.build_fault_tree` emits exactly seven node kinds — top, intermediate,
component_error, signal_error, signal_internal, basic_event, reference. Two
consumers care about the *specific* kind: only `graphviz_export` switches on it
(for fill / shape / style). `quantify` and `cutsets` are kind-AGNOSTIC (they
branch only on basic_event vs reference vs "has children" gate), so they need no
entry here.

This module is STDLIB-ONLY on purpose: `assemble.py` pulls in networkx + pydantic,
but the parity script and `graphviz_export` must import the kind registry without
dragging those in. Keeping the table here keeps the parity check fast and
import-clean.

The fills/shapes/styles below are byte-preserved from the old inline `_FILL` dict
+ to_dot rendering in graphviz_export, EXCEPT `signal_internal`, which previously
had no entry and silently fell through to white (#ffffff) — visually identical to
a basic_event box fill. It now gets its own distinct green.
"""

# One entry per kind. label = human label; fill = hex; shape = box|circle;
# style = graphviz node style string.
NODE_KINDS = {
    "top": {
        "label": "Top event",
        "fill": "#ffd9d2",
        "shape": "box",
        "style": "rounded,filled",
    },
    "intermediate": {
        "label": "Intermediate",
        "fill": "#d4e7ff",
        "shape": "box",
        "style": "rounded,filled",
    },
    "component_error": {
        "label": "Component error",
        "fill": "#fff2c4",
        "shape": "box",
        "style": "rounded,filled",
    },
    "signal_error": {
        "label": "Signal error",
        "fill": "#d6f5d6",
        "shape": "box",
        "style": "rounded,filled",
    },
    "signal_internal": {
        "label": "Internal signal fault",
        "fill": "#bfe9c0",  # NEW distinct fill (was missing -> rendered white)
        "shape": "box",
        "style": "rounded,filled",
    },
    "basic_event": {
        "label": "Basic event",
        "fill": "#ffffff",
        "shape": "circle",
        "style": "filled",
    },
    "reference": {
        "label": "Reference",
        "fill": "#ececec",
        "shape": "box",
        "style": "rounded,filled,dashed",
    },
}

# The canonical kind set — frozen so consumers can compare against it.
KIND_SET = frozenset(NODE_KINDS)

# The fallback fill for an unknown kind (also the historical default).
DEFAULT_FILL = "#ffffff"
DEFAULT_SHAPE = "box"
DEFAULT_STYLE = "rounded,filled"


def fill_for(kind: str) -> str:
    """Registry fill for a known kind, else the default '#ffffff'."""
    entry = NODE_KINDS.get(kind)
    return entry["fill"] if entry else DEFAULT_FILL


def shape_for(kind: str) -> str:
    """Registry shape ('box' | 'circle') for a known kind, else 'box'."""
    entry = NODE_KINDS.get(kind)
    return entry["shape"] if entry else DEFAULT_SHAPE


def style_for(kind: str) -> str:
    """Registry graphviz style string for a known kind, else 'rounded,filled'."""
    entry = NODE_KINDS.get(kind)
    return entry["style"] if entry else DEFAULT_STYLE


def label_for(kind: str) -> str:
    """Human label for a known kind, else the kind string itself."""
    entry = NODE_KINDS.get(kind)
    return entry["label"] if entry else str(kind)
