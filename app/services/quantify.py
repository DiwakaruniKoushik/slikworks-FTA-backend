# app/services/quantify.py

"""
FTA quantification — EXACT, BDD-based.

A fault tree is a boolean function of its basic events. We build a Reduced
Ordered Binary Decision Diagram (ROBDD) for the top event (and every node) and
read the EXACT failure probability off it by Shannon expansion:

    P(node) = q(var)·P(high) + (1 − q(var))·P(low)

This is exact for trees with SHARED / repeated events (where a bottom-up gate
combine over-/under-counts) and scales to hundreds of nodes, because the BDD
shares identical sub-functions instead of expanding a sum-of-products.

Gate handling
-------------
  OR / AND      boolean `apply` on the ROBDD.
  INHIBIT       a node-level conditioning probability `inhibit` ∈ [0,1) is
                modelled as AND(conditioning_event, subtree) with the
                conditioning event an independent variable P = inhibit — so it
                stays exact even when the subtree shares events with siblings.
  VOTING (K/N)  one redundant-unit probability q with K-of-N → a "module" with
                P = C(N, N−K+1)·q^(N−K+1), an independent pseudo-event.
  PRIORITY_AND  order-dependent (not boolean) → a "module" with P = Πq / n!,
                an independent pseudo-event.

Modules (VOTING / PRIORITY_AND) are treated as independent of the rest of the
tree, which matches how those gate types are defined. Basic events with no FIT
contribute 0 and are flagged "incomplete". References resolve to the referenced
node; loops contribute 0 (cycle guard).

The result shape is unchanged from the previous engine
({node_q, top_q, system_fit, t_hours, incomplete}) so the API/UI are untouched.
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


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _voting_prob(q: float, n: int, k: int) -> float:
    """K-of-N: system fails when N−K+1 of N identical units fail (P = C·q^m)."""
    q = _clamp01(q)
    if n <= 0:
        return q  # not configured → behaves as the single event
    m = n - k + 1
    if not (0 <= m <= n):
        return 0.0
    return _clamp01(math.comb(n, m) * (q ** m))


# ── minimal reduced-ordered BDD (no complemented edges) ───────────────────────
class _BDD:
    """Ids 0 and 1 are the false / true terminals; internal nodes start at 2.

    Variables are integer indices; a node's variable index is strictly smaller
    than those of its children (ordered). `mk` reduces (collapses lo==hi and
    hash-conses), so the diagram is canonical.
    """

    def __init__(self, cap: int = 3_000_000):
        self.var: List[int] = [-1, -1]
        self.lo: List[int] = [-1, -1]
        self.hi: List[int] = [-1, -1]
        self._unique: Dict[tuple, int] = {}
        self._app: Dict[tuple, int] = {}
        self.cap = cap
        self.exploded = False

    def mk(self, v: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (v, lo, hi)
        u = self._unique.get(key)
        if u is not None:
            return u
        if len(self.var) >= self.cap:
            self.exploded = True
            return lo
        u = len(self.var)
        self.var.append(v)
        self.lo.append(lo)
        self.hi.append(hi)
        self._unique[key] = u
        return u

    def var_node(self, v: int) -> int:
        return self.mk(v, 0, 1)

    def ap(self, op: int, a: int, b: int) -> int:
        """op: 0 = AND, 1 = OR. Standard memoised recursive apply."""
        if op == 0:
            if a == 0 or b == 0:
                return 0
            if a == 1:
                return b
            if b == 1:
                return a
        else:
            if a == 1 or b == 1:
                return 1
            if a == 0:
                return b
            if b == 0:
                return a
        if a == b:
            return a
        ka, kb = (a, b) if a <= b else (b, a)
        key = (op, ka, kb)
        m = self._app.get(key)
        if m is not None:
            return m
        va, vb = self.var[a], self.var[b]
        v = va if va <= vb else vb
        alo = self.lo[a] if va == v else a
        ahi = self.hi[a] if va == v else a
        blo = self.lo[b] if vb == v else b
        bhi = self.hi[b] if vb == v else b
        r = self.mk(v, self.ap(op, alo, blo), self.ap(op, ahi, bhi))
        self._app[key] = r
        return r

    def prob(self, u: int, qv: List[float], memo: Dict[int, float]) -> float:
        if u <= 1:
            return float(u)
        c = memo.get(u)
        if c is not None:
            return c
        q = qv[self.var[u]]
        r = q * self.prob(self.hi[u], qv, memo) + (1.0 - q) * self.prob(self.lo[u], qv, memo)
        memo[u] = r
        return r


def calculate_tree(tree: dict, t_hours: float) -> dict:
    """(tree, T) → { node_q, top_q, system_fit, t_hours, incomplete } — exact."""
    nodes: Dict[str, dict] = tree.get("nodes", {}) or {}
    top_id = tree.get("top_event_id")
    stats = {"missing": 0, "basic": 0}

    bdd = _BDD()
    qv: List[float] = []                  # probability per BDD variable index
    var_index: Dict[tuple, int] = {}      # (kind, node-id) → variable index
    node_bdd: Dict[str, int] = {}

    def add_var(key: tuple, q: float) -> int:
        idx = var_index.get(key)
        if idx is None:
            idx = len(qv)
            var_index[key] = idx
            qv.append(_clamp01(q))
        return idx

    def build(nid: Optional[str], stack: frozenset) -> int:
        if not nid or nid not in nodes:
            return 0                       # missing child → false
        if nid in node_bdd:
            return node_bdd[nid]
        if nid in stack:                   # loop guard → false
            return 0
        node = nodes[nid]
        kind = node.get("kind")
        nstack = stack | {nid}

        if kind == "basic_event":
            stats["basic"] += 1
            fr = node.get("failure_rate")
            if fr is None:
                stats["missing"] += 1
            q = fit_to_q(fr, node.get("diagnostic"), t_hours)
            u = 0 if q <= 0.0 else bdd.var_node(add_var(("b", nid), q))

        elif kind == "reference":
            u = build(node.get("ref"), nstack)

        else:
            gate = node.get("gate") or {}
            gtype = gate.get("type", "OR")
            inh = node.get("inhibit")
            inh = None if inh is None else _clamp01(float(inh))

            if gtype == "VOTING":
                child = (node.get("children") or [None])[0]
                qc = bdd.prob(build(child, nstack), qv, {})
                mp = _voting_prob(qc, int(gate.get("n") or 0), int(gate.get("k") or 0))
                if inh is not None and inh < 1.0:
                    mp *= inh
                u = 0 if mp <= 0.0 else bdd.var_node(add_var(("m", nid), mp))

            elif gtype == "PRIORITY_AND":
                qs = [bdd.prob(build(c, nstack), qv, {}) for c in (node.get("children") or [])]
                if qs:
                    p = 1.0
                    for x in qs:
                        p *= x
                    mp = _clamp01(p / math.factorial(len(qs)))
                else:
                    mp = 0.0
                if inh is not None and inh < 1.0:
                    mp *= inh
                u = 0 if mp <= 0.0 else bdd.var_node(add_var(("m", nid), mp))

            else:                          # OR / AND — coherent boolean
                op = 0 if gtype == "AND" else 1
                child_us = [build(c, nstack) for c in (node.get("children") or [])]
                if not child_us:
                    u = 0
                else:
                    u = child_us[0]
                    for cu in child_us[1:]:
                        u = bdd.ap(op, u, cu)
                # inhibit conditioning event (independent) ANDed onto the subtree
                if inh is not None and inh < 1.0 and u != 0:
                    cond = bdd.var_node(add_var(("i", nid), inh))
                    u = bdd.ap(0, cond, u)

        node_bdd[nid] = u
        return u

    top_u = build(top_id, frozenset())

    pmemo: Dict[int, float] = {}
    node_q = {nid: _clamp01(bdd.prob(u, qv, pmemo)) for nid, u in node_bdd.items()}
    top_q = node_q.get(top_id, _clamp01(bdd.prob(top_u, qv, pmemo)))

    incomplete = {"missing_fit": stats["missing"], "basic_events": stats["basic"]}
    if bdd.exploded:                       # safety net for pathological trees
        node_q, top_q = _bottom_up_fallback(nodes, top_id, t_hours)
        incomplete["exact"] = False

    if t_hours > 0 and 0.0 <= top_q < 1.0:
        lam = (-math.log(1.0 - top_q) / t_hours) if top_q > 0 else 0.0
        system_fit: Optional[float] = lam / FIT_PER_HOUR
    else:
        system_fit = None

    return {
        "node_q": node_q,
        "top_q": top_q,
        "system_fit": system_fit,
        "t_hours": t_hours,
        "incomplete": incomplete,
    }


def _bottom_up_fallback(nodes: Dict[str, dict], top_id, t_hours: float):
    """Degraded rare-event estimate, used ONLY if the exact BDD exceeds its node
    cap (essentially never for real trees). Flagged via incomplete['exact']=False."""
    node_q: Dict[str, float] = {}

    def q_of(nid, stack):
        if not nid or nid not in nodes:
            return 0.0
        if nid in node_q:
            return node_q[nid]
        if nid in stack:
            return 0.0
        node = nodes[nid]
        kind = node.get("kind")
        ns = stack | {nid}
        if kind == "basic_event":
            q = fit_to_q(node.get("failure_rate"), node.get("diagnostic"), t_hours)
        elif kind == "reference":
            q = q_of(node.get("ref"), ns)
        else:
            gate = node.get("gate") or {}
            g = gate.get("type", "OR")
            cs = [_clamp01(q_of(c, ns)) for c in (node.get("children") or [])]
            if g == "AND":
                q = 1.0
                for x in cs:
                    q *= x
            elif g == "PRIORITY_AND":
                q = 1.0
                for x in cs:
                    q *= x
                q = (q / math.factorial(len(cs))) if cs else 0.0
            elif g == "VOTING":
                q = _voting_prob(cs[0] if cs else 0.0,
                                 int(gate.get("n") or 0), int(gate.get("k") or 0))
            else:
                p = 1.0
                for x in cs:
                    p *= (1.0 - x)
                q = 1.0 - p
            inh = node.get("inhibit")
            if inh is not None:
                q *= _clamp01(float(inh))
        q = _clamp01(q)
        node_q[nid] = q
        return q

    top_q = q_of(top_id, frozenset())
    return node_q, top_q
