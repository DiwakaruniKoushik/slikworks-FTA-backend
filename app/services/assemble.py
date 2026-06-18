# app/services/assemble.py

"""
PURE deterministic FTA substrate — NO anthropic, NO Mongo, NO I/O.

This module is the foundation the regen feature depends on. It owns:

  * STABLE SEMANTIC IDS (decision D2) — every node id is a deterministic function
    of source ids (component/signal/failure-mode ids), never of names or assembly
    order. See the id helpers below for the exact scheme.
  * the DETERMINISTIC ASSEMBLER (`build_fault_tree`) — same inputs produce a
    byte-identical `{top_event_id, nodes}` dict, refs always resolve, no nulls.
  * `merge_user_data` — re-apply user-owned fields from an old tree onto a freshly
    generated one BY STABLE ID (the regen merge contract).
  * `tree_diff` — structural diff by stable id (added / removed / changed).
  * `referential_integrity` — sanity check that every child/ref resolves.

The pydantic AI-output models (Gate / BoxAnalysis / …) live HERE so the assembler
can consume `BoxAnalysis` objects without importing the anthropic SDK. generation.py
imports the models, `SIGNAL_FAULT_CATALOG`, `_gate`, `_feeder_of` and
`build_fault_tree` back from this module. Importing `anthropic` happens only in
generation.py (for `analyze_box`/`_aclient`), never here — so tests import this
module in milliseconds with no API key.
"""

import copy
import re
from typing import Dict, List, Optional, Tuple

import networkx as nx
from pydantic import BaseModel, Field


# ── catalogs ──────────────────────────────────────────────────────────────────
SIGNAL_FAULT_CATALOG = [
    {"id": "sf_loss", "name": "loss of signal"},
    {"id": "sf_stuck", "name": "stuck / frozen value"},
    {"id": "sf_offset", "name": "offset / drift"},
    {"id": "sf_noise", "name": "noise / EMI"},
    {"id": "sf_range", "name": "out of range"},
    {"id": "sf_delay", "name": "excessive delay"},
    {"id": "sf_short", "name": "short to power / ground"},
    {"id": "sf_open", "name": "open circuit / disconnect"},
]
DEFAULT_FAILURE_MODES = [
    {"id": "fm_loss", "name": "no output (loss of function)"},
    {"id": "fm_err", "name": "incorrect output (erroneous function)"},
    {"id": "fm_excess", "name": "out-of-range / excessive output"},
    {"id": "fm_interm", "name": "intermittent output"},
    {"id": "fm_stuck", "name": "stuck / frozen output"},
    {"id": "fm_delay", "name": "delayed output"},
]


def _slug(s: str) -> str:
    return "fm_" + re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")[:40]


def failure_modes_for(component: dict, catalog_map: Dict[str, list]) -> List[dict]:
    """A component's candidate failure modes — from the shared catalog if its type
    matches, else a generic default set. Always returns a non-empty list."""
    fms = catalog_map.get((component.get("type") or "").strip())
    out: List[dict] = []
    for fm in fms or []:
        if isinstance(fm, str):
            out.append({"id": _slug(fm), "name": fm})
        elif isinstance(fm, dict):
            name = fm.get("name") or fm.get("failureMode") or fm.get("mode") or fm.get("description")
            if name:
                out.append({"id": str(fm.get("id") or fm.get("_id") or _slug(name)), "name": str(name)})
    return out or [dict(m) for m in DEFAULT_FAILURE_MODES]


# ── AI output schema (BoxAnalysis) ─────────────────────────────────────────────
# These pure pydantic models live here (not in generation.py) so the assembler can
# consume BoxAnalysis objects without dragging in the anthropic SDK at import time.
class Gate(BaseModel):
    type: str = "OR"  # AI emits OR | AND | PRIORITY_AND only; VOTING is user-set, INHIBIT removed
    confidence: float = 0.8
    rationale: str = ""
    k: Optional[int] = None
    n: Optional[int] = None
    condition: Optional[str] = None
    # Recorded ONLY for an AI-derived AND/PRIORITY_AND node_gate (P2-T2, §3): the child
    # set the AI claims must co-occur, so a reviewer can see WHY the gate is not OR. None
    # (the default for every OR gate) is excluded by _gate()'s exclude_none dump, so it
    # never appears on an OR node and never perturbs the assembled-tree byte-equality.
    justifying_children: Optional[List[str]] = None


class Selected(BaseModel):
    id: str
    confidence: float = 0.7
    rationale: str = ""
    uncertain: bool = False


class ComponentError(BaseModel):
    applicable_failure_modes: List[Selected] = Field(default_factory=list)
    gate: Gate = Field(default_factory=Gate)


class SelfCorruption(BaseModel):
    applicable_signal_faults: List[Selected] = Field(default_factory=list)
    gate: Gate = Field(default_factory=Gate)


class Propagation(BaseModel):
    propagates: str = "no"  # yes | no | uncertain
    confidence: float = 0.5
    rationale: str = ""


class InputAnalysis(BaseModel):
    signal_id: str
    self_corruption: SelfCorruption = Field(default_factory=SelfCorruption)
    propagation: Propagation = Field(default_factory=Propagation)
    gate: Gate = Field(default_factory=Gate)


class BoxAnalysis(BaseModel):
    node_gate: Gate = Field(default_factory=Gate)
    component_error: ComponentError = Field(default_factory=ComponentError)
    input_analysis: List[InputAnalysis] = Field(default_factory=list)
    overall_confidence: float = 0.7
    notes: str = ""


# ── id helpers (decision D2 — STABLE SEMANTIC IDS) ────────────────────────────--
# Every node id is a pure function of source ids. ":" is the field separator and
# "->" is the ref separator; cid/sigId/fmId/sfId are slug/id-safe (never contain
# ":" or "->"). A component fault has exactly 2 colon-fields, a signal fault 3 —
# so the two BE forms are unambiguous.
def top_id(tid: str) -> str:
    return f"TOP:{tid}"


def evt_id(cid: str) -> str:
    return f"EVT:{cid}"


def ce_id(cid: str) -> str:
    return f"CE:{cid}"


def sig_id(cid: str, sigId: str) -> str:
    return f"SIG:{cid}:{sigId}"


def sint_id(cid: str, sigId: str) -> str:
    return f"SINT:{cid}:{sigId}"


def be_comp_id(cid: str, fmId: str) -> str:
    return f"BE:{cid}:{fmId}"


def be_sig_id(cid: str, sigId: str, sfId: str) -> str:
    return f"BE:{cid}:{sigId}:{sfId}"


def ref_id(ownerCid: Optional[str], homeCid: str) -> str:
    return f"REF:{ownerCid}->{homeCid}"


# ── gate normaliser ───────────────────────────────────────────────────────────
def _gate(g) -> dict:
    d = g.model_dump(exclude_none=True) if hasattr(g, "model_dump") else dict(g or {"type": "OR"})
    if d.get("type") not in ("OR", "AND", "PRIORITY_AND"):
        d = {"type": "OR"}  # INHIBIT/VOTING are user-set only — the AI must not emit them
    return d


# ── graph helpers ───────────────────────────────────────────────────────────--
def _feeder_of(graph: nx.DiGraph, comp_id: str, signal_name) -> Optional[str]:
    """The graph predecessor that feeds `comp_id` via the given signal name.

    Deterministic: when no edge matches the signal name, fall back to the
    lexicographically-smallest predecessor (NOT insertion order)."""
    matches = [
        pred for pred in graph.predecessors(comp_id)
        if graph.get_edge_data(pred, comp_id, default={}).get("signal") == signal_name
    ]
    if matches:
        return sorted(matches)[0]
    preds = sorted(graph.predecessors(comp_id))
    return preds[0] if preds else None


# ── deterministic assembler ─────────────────────────────────────────────────--
# Home / expansion is a SINGLE deterministic first-arrival DFS:
#   * The FIRST time (in the fully-sorted DFS order) a component cid is reached, it
#     is EXPANDED — EVT:{cid} (+ CE + SIG/SINT subtrees) is created under the parent
#     that reached it (that parent always exists, because we are mid-expansion of it).
#     This is cid's HOME and recursion continues into its feeders.
#   * EVERY later arrival at an already-expanded cid, AND every cycle-close (cid is
#     already on the current DFS path), becomes a node REF:{owner}->{cid} whose
#     `ref` is the STRING f"EVT:{cid}" (derived from the id, never a map lookup), and
#     does NOT recurse.
# Because first-arrival always expands EVT:{cid} under a live parent, and every REF
# targets the derived string EVT:{cid}, the target always exists by the end — so
# referential_integrity is [] on every topology (pure cycles, no-sink graphs,
# circular-home chains). Determinism holds because the DFS order is fully sorted.


def build_fault_tree(top_event: dict, graph: "nx.DiGraph",
                     components_by_id: dict, fm_by_comp: dict, analyses: dict) -> dict:
    """Pure deterministic assembler — same signature as the old counter-based one
    so `generate_for_top_event` is unchanged.

    Guarantees: same inputs → BYTE-IDENTICAL `{top_event_id, nodes}`;
    `referential_integrity(result) == []`; every reference.ref resolves to a real
    EVT node (never None); quantify.py / cutsets.py run unchanged.
    """
    tid = str(top_event["_id"])
    troot = top_id(tid)

    def name(cid):
        return components_by_id.get(cid, {}).get("name", cid)

    def fm_name(cid, fid):
        for fm in fm_by_comp.get(cid, []):
            if fm["id"] == fid:
                return fm["name"]
        return fid

    sf_name = {s["id"]: s["name"] for s in SIGNAL_FAULT_CATALOG}
    sig_name = {
        cid: {i.get("id"): i.get("name", "") for i in (components_by_id[cid].get("inputs", []) or [])}
        for cid in components_by_id
    }

    def _ba(cid) -> Optional[BoxAnalysis]:
        return analyses.get(cid)

    # The inputs of a box, deterministically ordered (the InputAnalysis list sorted
    # by signal_id), each resolved to its upstream feeder.  Returns
    # [(signal_id, signal_name, feeder_cid, propagates, InputAnalysis), ...].
    def _box_inputs(cid):
        ba = _ba(cid)
        if not ba:
            return []
        out = []
        for ia in sorted(ba.input_analysis, key=lambda x: x.signal_id):
            sname = sig_name.get(cid, {}).get(ia.signal_id, ia.signal_id)
            feeder = _feeder_of(graph, cid, sname)
            out.append((ia.signal_id, sname, feeder, ia.propagation.propagates, ia))
        return out

    # ── single deterministic first-arrival DFS ────────────────────────────────
    # `expanded` tracks which feeder cids already own an EVT home. `path` is the set
    # of cids on the current DFS path (for cycle detection). The first arrival at a
    # cid expands it under the reaching parent; every later arrival / cycle-close is
    # a REF to the derived string EVT:{cid}.
    nodes: Dict[str, dict] = {}
    expanded: set = set()               # feeder cids whose EVT has been emitted

    nodes[troot] = {
        "id": troot,
        "label": top_event.get("hazardous_event") or "Hazard",
        "kind": "top",
        "gate": {"type": "OR"},
        "children": [],
        "asil": top_event.get("asil"),
        "provenance": "ai",
    }

    sinks = sorted(n for n in graph.nodes if graph.out_degree(n) == 0)
    seeds = sinks or sorted(graph.nodes)

    def _attach(cid, host_parent, owner, path):
        """Attach an occurrence of `cid` under `host_parent`. The FIRST arrival (cid
        not yet expanded and not on the current path) becomes the expanded EVT home;
        every later arrival and every cycle-close becomes a REF -> EVT:{cid}."""
        if cid not in expanded and cid not in path:
            _expand(cid, host_parent, path)
        else:
            rid = ref_id(owner, cid)
            if rid not in nodes:
                nodes[rid] = {
                    "id": rid,
                    "label": f"-> {name(cid)}",
                    "kind": "reference",
                    "component_id": cid,
                    "owner_id": owner,
                    "ref": evt_id(cid),  # STRING derived from cid — never a map lookup
                    "children": [],
                    "provenance": "ai",
                }
            # idempotent child link (a duplicate ref from the same owner collapses)
            kids = nodes[host_parent]["children"]
            if rid not in kids:
                kids.append(rid)

    def _expand(cid, host_parent, path):
        expanded.add(cid)
        npath = path | {cid}
        ba = _ba(cid)
        box = evt_id(cid)
        nodes[box] = {
            "id": box,
            "label": name(cid),
            "kind": "intermediate",
            "gate": _gate(ba.node_gate) if ba else {"type": "OR"},
            "component_id": cid,
            "confidence": ba.overall_confidence if ba else None,
            "children": [],
            "provenance": "ai",
        }
        nodes[host_parent]["children"].append(box)
        if not ba:
            return

        # (1) component error grouping — BEs sorted by fmId
        if ba.component_error.applicable_failure_modes:
            ce = ce_id(cid)
            nodes[ce] = {
                "id": ce,
                "label": f"Error in {name(cid)}",
                "kind": "component_error",
                "component_id": cid,
                "gate": _gate(ba.component_error.gate),
                "children": [],
                "provenance": "ai",
            }
            nodes[box]["children"].append(ce)
            for s in sorted(ba.component_error.applicable_failure_modes, key=lambda x: x.id):
                be = be_comp_id(cid, s.id)
                nodes[be] = {
                    "id": be,
                    "label": fm_name(cid, s.id),
                    "kind": "basic_event",
                    "component_id": cid,
                    "failure_mode_id": s.id,
                    "fault_scope": "component",
                    "confidence": s.confidence,
                    "uncertain": s.uncertain,
                    "failure_rate": None,
                    "diagnostic": None,
                    "children": [],
                    "provenance": "ai",
                }
                nodes[ce]["children"].append(be)

        # (2) per input signal — SIG nodes sorted by signal_id
        for sigId, sname, feeder, propagates, ia in _box_inputs(cid):
            se = sig_id(cid, sigId)
            nodes[se] = {
                "id": se,
                "label": f"Error in '{sname}'",
                "kind": "signal_error",
                "component_id": cid,
                "signal_id": sigId,
                "gate": _gate(ia.gate),
                "children": [],
                "provenance": "ai",
            }
            nodes[box]["children"].append(se)

            faults = ia.self_corruption.applicable_signal_faults
            # (a) internal signal faults grouped under SINT — BEs sorted by sfId
            if faults:
                is_comm = (
                    components_by_id.get(cid, {}).get("type") == "Data transmission"
                    or (feeder and components_by_id.get(feeder, {}).get("type") == "Data transmission")
                )
                internal = sint_id(cid, sigId)
                nodes[internal] = {
                    "id": internal,
                    "label": "Communication internal error" if is_comm else "Internal signal fault",
                    "kind": "signal_internal",
                    "component_id": cid,
                    "signal_id": sigId,
                    "gate": {"type": "OR"},
                    "children": [],
                    "provenance": "ai",
                }
                nodes[se]["children"].append(internal)
                for s in sorted(faults, key=lambda x: x.id):
                    be = be_sig_id(cid, sigId, s.id)
                    nodes[be] = {
                        "id": be,
                        "label": f"{sname}: {sf_name.get(s.id, s.id)}",
                        "kind": "basic_event",
                        "component_id": cid,
                        "signal_id": sigId,
                        "failure_mode_id": s.id,
                        "fault_scope": "signal",
                        "confidence": s.confidence,
                        "uncertain": s.uncertain,
                        "failure_rate": None,
                        "diagnostic": None,
                        "children": [],
                        "provenance": "ai",
                    }
                    nodes[internal]["children"].append(be)

            # (b) propagation to the upstream feeder (sibling of the internal node)
            if propagates in ("yes", "uncertain") and feeder and feeder in components_by_id:
                _attach(feeder, se, cid, npath)

    for s in seeds:
        _attach(s, troot, None, frozenset())

    return {"top_event_id": troot, "nodes": nodes}


# ── user-owned field set (the merge contract) ─────────────────────────────────
# Fields the USER may set that must survive a regen, copied old→new BY STABLE ID.
_USER_BASIC_FIELDS = ("failure_rate", "diagnostic")


def _is_user_gate(gate: Optional[dict]) -> bool:
    """A stored VOTING / INHIBIT gate is provably user-set — the AI only ever emits
    OR / AND / PRIORITY_AND, so these gate types can only come from a user edit."""
    return bool(gate) and gate.get("type") in ("VOTING", "INHIBIT")


def merge_user_data(old_tree: dict, new_tree: dict) -> Tuple[dict, dict]:
    """Re-apply user-owned fields from `old_tree` onto a freshly generated
    `new_tree` BY STABLE ID.

    Returns (merged_tree, report). For every new node whose id EXISTS in old, copy
    user-owned fields (failure_rate/diagnostic, inhibit, user-set VOTING/INHIBIT
    gate + k/n, custom label, root t_hours). Nodes whose id is ABSENT in old are
    genuinely new/changed → their user fields stay at AI defaults (a "reset").
    Manual nodes from old (marked `manual: true`) are carried over and re-linked;
    if their old parent did not survive the rebuild they are re-homed under the
    nearest surviving ancestor (else the top event) so they never silently vanish.

    report = {preserved, new_node_count, user_data_reset_count, manual_carried,
              manual_reparented, lost_fit, lost_fit_count}.
    """
    merged = copy.deepcopy(new_tree)
    old_nodes: Dict[str, dict] = old_tree.get("nodes", {}) or {}
    new_nodes: Dict[str, dict] = merged.get("nodes", {}) or {}

    preserved = 0
    new_node_count = 0          # every new id absent from old (structural + user-data)
    user_data_reset_count = 0   # only new ids that CAN hold user data (basic_event)

    for nid, node in new_nodes.items():
        old = old_nodes.get(nid)
        if old is None:
            # genuinely new/changed id → user fields stay at AI defaults (reset).
            new_node_count += 1
            if node.get("kind") == "basic_event":
                user_data_reset_count += 1
            continue

        touched = False

        # basic-event user fields
        if node.get("kind") == "basic_event":
            for f in _USER_BASIC_FIELDS:
                if old.get(f) is not None:
                    node[f] = old.get(f)
                    touched = True

        # node-level inhibit conditioning probability
        if old.get("inhibit") is not None:
            node["inhibit"] = old.get("inhibit")
            touched = True

        # user-set gate (VOTING / INHIBIT only — AI gates are left as derived)
        if _is_user_gate(old.get("gate")):
            node["gate"] = copy.deepcopy(old.get("gate"))
            touched = True

        # custom label (marked via the label_custom flag)
        if old.get("label_custom"):
            node["label"] = old.get("label")
            node["label_custom"] = True
            touched = True

        # provenance — a SURVIVOR keeps its prior manual/edited provenance rather
        # than being reset to the freshly-stamped "ai". Genuinely-new ids (handled
        # in the `old is None` branch above) keep their fresh "ai".
        if old.get("provenance") in ("manual", "edited"):
            node["provenance"] = old.get("provenance")
            touched = True

        if touched:
            preserved += 1

    # tree-root t_hours — a user mission-time set on the TOP node / top level
    old_top_id = old_tree.get("top_event_id")
    new_top_id = merged.get("top_event_id")
    old_t = None
    if old_top_id and old_top_id in old_nodes and old_nodes[old_top_id].get("t_hours") is not None:
        old_t = old_nodes[old_top_id].get("t_hours")
    elif old_tree.get("t_hours") is not None:
        old_t = old_tree.get("t_hours")
    if old_t is not None:
        if new_top_id and new_top_id in new_nodes:
            new_nodes[new_top_id]["t_hours"] = old_t
        merged["t_hours"] = old_t

    # manual nodes — carry over unchanged and re-link to a surviving parent. If the
    # old parent did NOT survive the rebuild, re-home under the nearest surviving
    # ancestor (walk the old parent chain); if none survive, attach under the top
    # event. Without this, an orphaned manual node lands in `nodes` but is
    # unreachable from TOP and silently vanishes.
    def _nearest_surviving_ancestor(start_parent_id):
        seen: set = set()
        pid = start_parent_id
        while pid and pid not in seen:
            if pid in new_nodes:
                return pid
            seen.add(pid)
            pid = old_nodes.get(pid, {}).get("parent_id")
        return new_top_id if new_top_id in new_nodes else None

    manual_carried = 0
    manual_reparented: List[str] = []
    for nid, old in old_nodes.items():
        if not old.get("manual"):
            continue
        if nid not in new_nodes:
            new_nodes[nid] = copy.deepcopy(old)
            manual_carried += 1
        parent_id = old.get("parent_id")
        if parent_id and parent_id in new_nodes:
            # old parent survived — re-link there directly (dedup)
            host = parent_id
        else:
            # old parent gone — re-home under nearest surviving ancestor / top
            host = _nearest_surviving_ancestor(parent_id)
            if host is not None:
                manual_reparented.append(nid)
                new_nodes[nid]["parent_id"] = host
        if host is not None and host in new_nodes:
            kids = new_nodes[host].setdefault("children", [])
            if nid not in kids:
                kids.append(nid)
    manual_reparented.sort()

    # lost FIT — basic events that HAD a non-None failure_rate in old but whose id
    # is ABSENT from new (the node no longer exists, so its FIT was dropped).
    lost_fit = sorted(
        nid for nid, old in old_nodes.items()
        if old.get("kind") == "basic_event"
        and old.get("failure_rate") is not None
        and nid not in new_nodes
    )

    report = {
        "preserved": preserved,
        "new_node_count": new_node_count,
        "user_data_reset_count": user_data_reset_count,
        "manual_carried": manual_carried,
        "manual_reparented": manual_reparented,
        "lost_fit": lost_fit,
        "lost_fit_count": len(lost_fit),
    }
    return merged, report


# ── structural diff ───────────────────────────────────────────────────────────
def _ai_signature(node: dict) -> tuple:
    """Canonical AI-OWNED structure of a node — IGNORES user-owned fields so a pure
    user edit (failure_rate / diagnostic / inhibit / user VOTING-INHIBIT gate /
    custom label) is NOT counted as a structural change."""
    gate = node.get("gate") or {}
    gtype = gate.get("type")
    ai_gate = gtype if gtype in ("OR", "AND", "PRIORITY_AND") else None
    return (
        node.get("kind"),
        tuple(sorted(node.get("children") or [])),
        ai_gate,
        node.get("component_id"),
        node.get("signal_id"),
        node.get("failure_mode_id"),
        node.get("fault_scope"),
        node.get("ref"),
    )


def tree_diff(old_tree: dict, new_tree: dict) -> dict:
    """{added, removed, changed} by STABLE id (sorted lists).

    added = ids in new not in old; removed = ids in old not in new;
    changed = ids in BOTH whose AI-owned structure (kind / sorted children /
    AI gate / source ids / ref) differs. User-only edits are NOT 'changed'.
    """
    old_nodes: Dict[str, dict] = old_tree.get("nodes", {}) or {}
    new_nodes: Dict[str, dict] = new_tree.get("nodes", {}) or {}
    old_ids = set(old_nodes)
    new_ids = set(new_nodes)

    added = sorted(new_ids - old_ids)
    removed = sorted(old_ids - new_ids)
    changed = sorted(
        nid for nid in (old_ids & new_ids)
        if _ai_signature(old_nodes[nid]) != _ai_signature(new_nodes[nid])
    )
    return {"added": added, "removed": removed, "changed": changed}


# ── referential integrity ─────────────────────────────────────────────────────
def _expected_id(node: dict) -> Optional[str]:
    """Re-derive a node's id from its stamped source ids (None if not derivable —
    e.g. the TOP node, whose topId is not stored on the node)."""
    kind = node.get("kind")
    cid = node.get("component_id")
    sigId = node.get("signal_id")
    fmId = node.get("failure_mode_id")
    if kind == "intermediate" and cid is not None:
        return evt_id(cid)
    if kind == "component_error" and cid is not None:
        return ce_id(cid)
    if kind == "signal_error" and cid is not None and sigId is not None:
        return sig_id(cid, sigId)
    if kind == "signal_internal" and cid is not None and sigId is not None:
        return sint_id(cid, sigId)
    if kind == "basic_event" and node.get("fault_scope") == "component" and cid is not None and fmId is not None:
        return be_comp_id(cid, fmId)
    if kind == "basic_event" and node.get("fault_scope") == "signal" and cid is not None and sigId is not None and fmId is not None:
        return be_sig_id(cid, sigId, fmId)
    if kind == "reference" and cid is not None:
        return ref_id(node.get("owner_id"), cid)
    return None


def referential_integrity(tree: dict) -> List[dict]:
    """List of problem dicts (empty == clean). `build_fault_tree` output MUST yield
    []. Checks: dangling children, null/dangling refs, missing top, and id-mismatch
    against the stamped source ids."""
    nodes: Dict[str, dict] = tree.get("nodes", {}) or {}
    problems: List[dict] = []

    top = tree.get("top_event_id")
    if not top or top not in nodes:
        problems.append({"type": "missing_top", "top": top})

    for nid, node in nodes.items():
        for child in node.get("children") or []:
            if child not in nodes:
                problems.append({"type": "dangling_child", "node": nid, "missing": child})

        if node.get("kind") == "reference":
            ref = node.get("ref")
            if not ref:
                problems.append({"type": "null_ref", "node": nid})
            elif ref not in nodes:
                problems.append({"type": "dangling_ref", "node": nid, "missing": ref})

        expected = _expected_id(node)
        if expected is not None and expected != nid:
            problems.append({"type": "id_mismatch", "node": nid, "expected": expected})

    return problems
