# app/services/quantify.py

"""
V1 FTA quantification — a PURE transform of (tree, T) → per-node failure
probability Q, the top-event probability, and an equivalent system failure
rate (FIT). No AI; mirrors build_fault_tree's deterministic-assembler style.

Standard rare-event FTA math (events assumed independent). Shared events
(`reference` nodes) resolve to the referenced node's Q and are counted once
(memoization); loops contribute 0 (cycle guard). Minimal cut sets / BDD
exactness are a later iteration.
"""

import math
from typing import Dict, List, Optional

FIT_PER_HOUR = 1e-9  # FIT = failures per 1e9 hours


def fit_to_q(fit: Optional[float], dc: Optional[float], t_hours: float) -> float:
    """Exponential CDF of the UNDETECTED (residual) failure over mission time T."""
    if fit is None:
        return 0.0
    lam = fit * FIT_PER_HOUR * (1.0 - (dc or 0.0) / 100.0)
    if lam <= 0 or t_hours <= 0:
        return 0.0
    return 1.0 - math.exp(-lam * t_hours)


def gate_combine(gate: Optional[dict], qs: List[float]) -> float:
    """Combine child probabilities per the gate type (all clamped to [0,1])."""
    g = (gate or {}).get("type", "OR")
    qs = [max(0.0, min(1.0, q)) for q in qs]

    if g == "AND":
        p = 1.0
        for q in qs:
            p *= q
        return p

    if g == "PRIORITY_AND":
        if not qs:
            return 0.0
        p = 1.0
        for q in qs:
            p *= q
        return min(1.0, p / math.factorial(len(qs)))

    if g == "VOTING":
        # single redundant-unit Q + K/N; system fails when N-K+1 of N units fail
        q = qs[0] if qs else 0.0
        n = int((gate or {}).get("n") or 0)
        k = int((gate or {}).get("k") or 0)
        if n <= 0:
            return q  # not configured → behaves as the single event
        m_f = n - k + 1
        if not (0 <= m_f <= n):
            return 0.0
        return min(1.0, math.comb(n, m_f) * (q ** m_f))

    # OR (default) — exact: 1 - Π(1-q)
    p = 1.0
    for q in qs:
        p *= (1.0 - q)
    return 1.0 - p


def calculate_tree(tree: dict, t_hours: float) -> dict:
    """(tree, T) → { node_q, top_q, system_fit, t_hours, incomplete }."""
    nodes: Dict[str, dict] = tree.get("nodes", {}) or {}
    top_id = tree.get("top_event_id")
    node_q: Dict[str, float] = {}
    stats = {"missing": 0, "basic": 0}

    def q_of(nid: Optional[str], stack: frozenset) -> float:
        if not nid:
            return 0.0
        if nid in node_q:
            return node_q[nid]
        if nid in stack:  # loop guard
            return 0.0
        node = nodes.get(nid)
        if not node:
            return 0.0
        kind = node.get("kind")
        if kind == "basic_event":
            stats["basic"] += 1
            if node.get("failure_rate") is None:
                stats["missing"] += 1
            q = fit_to_q(node.get("failure_rate"), node.get("diagnostic"), t_hours)
        elif kind == "reference":
            q = q_of(node.get("ref"), stack | {nid})
        else:
            child_qs = [q_of(c, stack | {nid}) for c in (node.get("children") or [])]
            inhibit = node.get("inhibit")
            inhibit = 1.0 if inhibit is None else max(0.0, min(1.0, float(inhibit)))
            q = inhibit * gate_combine(node.get("gate") or {}, child_qs)
        q = max(0.0, min(1.0, q))
        node_q[nid] = q
        return q

    top_q = q_of(top_id, frozenset())

    if t_hours > 0 and 0.0 <= top_q < 1.0:
        lam = (-math.log(1.0 - top_q) / t_hours) if top_q > 0 else 0.0
        system_fit: Optional[float] = lam / FIT_PER_HOUR  # back to FIT units
    else:
        system_fit = None  # saturated (Q≈1) or no mission time

    return {
        "node_q": node_q,
        "top_q": top_q,
        "system_fit": system_fit,
        "t_hours": t_hours,
        "incomplete": {
            "missing_fit": stats["missing"],
            "basic_events": stats["basic"],
        },
    }
