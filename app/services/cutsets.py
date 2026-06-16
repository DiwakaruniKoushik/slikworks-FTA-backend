# app/services/cutsets.py

"""
FTA cut-set enumeration.

A *cut set* is a conjunction (AND) of events whose joint occurrence causes the
top event — one product term of the top function's sum-of-products (DNF) form.
This enumerates ALL cut sets BEFORE reduction: non-minimal terms (e.g. {B2,B3}
when {B2} alone already fails the top) are kept. To stay tractable on large
trees, enumeration is capped at a maximum ORDER (number of atoms in a term);
`max_order` is just a parameter, so higher orders are available on demand.

Atoms are exactly the BDD variables of the quantification engine, so each cut
set's probability is exact under the same model:
  basic event               → q = fit_to_q
  VOTING / PRIORITY_AND      → one "module" atom, q = the module probability
  INHIBIT (node inhibit<1)   → a conditioning atom, q = inhibit, added to every
                               cut set passing through that node (counts to order)
Per cut set we report Q = Π q(atoms) and an equivalent FIT.

Because non-minimal cut sets are kept, the per-cut-set Q/FIT do NOT sum to the
top value (overlaps are double-counted) — this table ranks failure combinations
by likelihood; it is not a decomposition of the top probability.
"""

import math
from typing import Dict, FrozenSet, Optional, Set

from app.services.quantify import FIT_PER_HOUR, _clamp01, calculate_tree

DEFAULT_MAX_ORDER = 4
DEFAULT_MAX_TERMS = 50_000


def _q_to_fit(q: float, t_hours: float) -> Optional[float]:
    """Equivalent constant failure rate (FIT) for a cut set probability."""
    if q <= 0.0 or t_hours <= 0.0:
        return 0.0
    if q >= 1.0:
        return None
    return (-math.log(1.0 - q) / t_hours) / FIT_PER_HOUR


def enumerate_cut_sets(tree: dict, t_hours: float,
                       max_order: int = DEFAULT_MAX_ORDER,
                       max_terms: int = DEFAULT_MAX_TERMS) -> dict:
    nodes: Dict[str, dict] = tree.get("nodes", {}) or {}
    top_id = tree.get("top_event_id")
    max_order = max(1, int(max_order))

    # exact per-atom probabilities come from the BDD engine's per-node Q
    calc = calculate_tree(tree, t_hours)
    node_q = calc["node_q"]

    atom_prob: Dict[object, float] = {}
    atom_label: Dict[object, str] = {}
    memo: Dict[str, Set[FrozenSet]] = {}
    truncated = [False]

    def label_of(nid):
        return (nodes.get(nid, {}) or {}).get("label") or nid

    def cap(s: Set[FrozenSet]) -> Set[FrozenSet]:
        if len(s) > max_terms:
            truncated[0] = True
            return set(list(s)[:max_terms])
        return s

    def terms(nid, stack) -> Set[FrozenSet]:
        if not nid or nid not in nodes:
            return set()                       # missing → false → no cut sets
        if nid in memo:
            return memo[nid]
        if nid in stack:                       # loop guard → false
            return set()
        node = nodes[nid]
        kind = node.get("kind")
        ns = stack | {nid}

        if kind == "basic_event":
            atom_prob[nid] = _clamp01(node_q.get(nid, 0.0))
            atom_label[nid] = label_of(nid)
            res: Set[FrozenSet] = {frozenset([nid])}

        elif kind == "reference":
            res = terms(node.get("ref"), ns)

        else:
            gate = node.get("gate") or {}
            gtype = gate.get("type", "OR")

            if gtype in ("VOTING", "PRIORITY_AND"):
                atom_prob[nid] = _clamp01(node_q.get(nid, 0.0))
                tag = "voting" if gtype == "VOTING" else "priority-AND"
                atom_label[nid] = f"{label_of(nid)} [{tag}]"
                res = {frozenset([nid])}       # module inhibit already in node_q
            else:
                child_sets = [terms(c, ns) for c in (node.get("children") or [])]
                if gtype == "AND":
                    res = {frozenset()}
                    for cs in child_sets:
                        nxt: Set[FrozenSet] = set()
                        for a in res:
                            for b in cs:
                                u = a | b
                                if len(u) <= max_order:
                                    nxt.add(u)
                        res = cap(nxt)
                else:                          # OR
                    res = set()
                    for cs in child_sets:
                        res |= cs
                    res = cap({s for s in res if len(s) <= max_order})
                # inhibit conditioning atom on OR/AND nodes
                inh = node.get("inhibit")
                if inh is not None and float(inh) < 1.0:
                    a = ("inh", nid)
                    atom_prob[a] = _clamp01(float(inh))
                    atom_label[a] = f"condition: {label_of(nid)}"
                    res = {s | {a} for s in res if len(s) + 1 <= max_order}

        res.discard(frozenset())
        res = cap(res)
        memo[nid] = res
        return res

    top_terms = terms(top_id, frozenset())

    rows = []
    for cs in top_terms:
        q = 1.0
        for a in cs:
            q *= atom_prob.get(a, 0.0)
        rows.append({
            "order": len(cs),
            "members": sorted(atom_label.get(a, str(a)) for a in cs),
            "q": q,
            "fit": _q_to_fit(q, t_hours),
        })
    # rank by FIT (then Q) descending; assign stable display ids
    rows.sort(key=lambda r: (r["fit"] if r["fit"] is not None else float("inf"), r["q"]),
              reverse=True)
    for i, r in enumerate(rows, 1):
        r["id"] = f"CS{i:04d}"

    return {
        "cut_sets": rows,
        "top_q": calc["top_q"],
        "system_fit": calc["system_fit"],
        "t_hours": t_hours,
        "max_order": max_order,
        "total": len(rows),
        "truncated": truncated[0],
    }
