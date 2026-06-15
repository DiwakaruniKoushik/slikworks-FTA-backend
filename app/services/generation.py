# app/services/generation.py

"""
Step 3-4 — fault-tree generation engine.

Per hazard: build the Step-1 graph, fire ONE AI call per component in the hazard's
upstream cone (in PARALLEL — boxes are independent given the graph), then assemble a
FaultTree deterministically from the graph + the per-box verdicts. Persist the raw
BoxAnalysis collection (`fta_box_analyses`) and the assembled tree (`fta_trees`).

The AI uses forced tool-use so the response is a guaranteed-shape structured object.
The assembler (`build_fault_tree`) is pure code — no AI, fully deterministic.
"""

import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

import anthropic
import networkx as nx
from pydantic import BaseModel, Field

from app.config import settings
from app.services.graph import build_graph

_aclient = (
    anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    if settings.ANTHROPIC_API_KEY
    else None
)
_MAX_CONCURRENCY = 6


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
class Gate(BaseModel):
    type: str = "OR"  # AI emits OR | AND | PRIORITY_AND only; VOTING is user-set, INHIBIT removed
    confidence: float = 0.8
    rationale: str = ""
    k: Optional[int] = None
    n: Optional[int] = None
    condition: Optional[str] = None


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


_TOOL = {
    "name": "emit_fault_analysis",
    "description": "Return the structured fault analysis for this one component.",
    "input_schema": BoxAnalysis.model_json_schema(),
}

SYSTEM_PROMPT = """You are a fault-tree analysis (FTA) engine for automotive functional safety (ISO 26262).
You are given ONE component, the hazard we are explaining, the component's own failure modes, and for each
input signal the upstream feeder + a signal-fault catalog. Reason about THIS component only.

1. COMPONENT ERROR: from `component_failure_modes`, select EVERY mode that could, on its own, make this
   component contribute to the hazard. Choose ONLY from the provided ids.
2. PER INPUT SIGNAL: (a) from `signal_fault_modes` select corruptions of that signal that could contribute;
   (b) decide whether the problem can PROPAGATE from the upstream feeder (propagates = yes | no | uncertain).
3. GATES: choose the gate that reflects what is NEEDED for the contribution — OR (any one suffices),
   AND (several together), or PRIORITY_AND (a specific order). Use ONLY these three gate types. Set
   node_gate (combining component-error + the inputs) and every sub-gate.

Bias toward RECALL: if unsure, INCLUDE the cause with uncertain=true and a low confidence — never silently
drop a possible cause. Return ONLY ids that were provided. Give confidence in [0,1] and a one-line rationale.
Always call the emit_fault_analysis tool."""


async def analyze_box(payload: dict) -> BoxAnalysis:
    """One AI call for one box → the validated BoxAnalysis (forced tool-use)."""
    if _aclient is None:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    resp = await _aclient.messages.create(
        model=settings.FTA_MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[_TOOL],
        tool_choice={"type": "tool", "name": "emit_fault_analysis"},
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "emit_fault_analysis":
            return BoxAnalysis.model_validate(block.input)
    raise RuntimeError("AI did not return the emit_fault_analysis tool call")


# ── graph helpers ───────────────────────────────────────────────────────────--
def _feeder_of(graph: nx.DiGraph, comp_id: str, signal_name) -> Optional[str]:
    """The graph predecessor that feeds `comp_id` via the given signal name."""
    for pred in graph.predecessors(comp_id):
        if graph.get_edge_data(pred, comp_id, default={}).get("signal") == signal_name:
            return pred
    preds = list(graph.predecessors(comp_id))
    return preds[0] if preds else None


def build_box_payload(graph, comp_id, components_by_id, fm_by_comp, hazard_ctx) -> dict:
    c = components_by_id[comp_id]
    inputs = []
    for inp in c.get("inputs", []) or []:
        feeder = _feeder_of(graph, comp_id, inp.get("name"))
        inputs.append({
            "signal_id": inp.get("id"),
            "signal_name": inp.get("name", ""),
            "from_component_id": feeder,
            "from_component_name": components_by_id.get(feeder, {}).get("name", "") if feeder else None,
            "signal_fault_modes": SIGNAL_FAULT_CATALOG,
        })
    return {
        "component": {"id": comp_id, "name": c.get("name", comp_id), "type": c.get("type", "")},
        "problem": f"contributes to the hazard: {hazard_ctx['top_event']}",
        "component_failure_modes": fm_by_comp[comp_id],
        "inputs": inputs,
        "hazard_context": hazard_ctx,
    }


# ── deterministic assembler ─────────────────────────────────────────────────--
def _gate(g) -> dict:
    d = g.model_dump(exclude_none=True) if hasattr(g, "model_dump") else dict(g or {"type": "OR"})
    if d.get("type") not in ("OR", "AND", "PRIORITY_AND"):
        d = {"type": "OR"}  # INHIBIT/VOTING are user-set only — the AI must not emit them
    return d


def build_fault_tree(top_event, graph, components_by_id, fm_by_comp, analyses) -> dict:
    """Pure transform: per-box verdicts + the graph → one FaultTree { top_event_id, nodes }."""
    nodes: Dict[str, dict] = {}
    counter = [0]

    def nid(p):
        counter[0] += 1
        return f"{p}{counter[0]:04d}"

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

    top_id = str(top_event["_id"])
    nodes[top_id] = {
        "id": top_id,
        "label": top_event.get("hazardous_event") or "Hazard",
        "kind": "top",
        "gate": {"type": "OR"},
        "children": [],
        "asil": top_event.get("asil"),
    }

    done: Dict[str, str] = {}

    def expand(cid, parent_id, path):
        if cid in path:  # loop closes → reference
            r = nid("REF")
            nodes[r] = {"id": r, "label": f"loop -> {name(cid)}", "kind": "reference",
                        "children": [], "ref": done.get(cid), "component_id": cid}
            nodes[parent_id]["children"].append(r)
            return
        if cid in done:  # shared cause → reference
            r = nid("REF")
            nodes[r] = {"id": r, "label": f"shared -> {name(cid)}", "kind": "reference",
                        "children": [], "ref": done[cid], "component_id": cid}
            nodes[parent_id]["children"].append(r)
            return

        ba: Optional[BoxAnalysis] = analyses.get(cid)
        box = nid("EVT")
        nodes[box] = {
            "id": box, "label": name(cid), "kind": "intermediate",
            "gate": _gate(ba.node_gate) if ba else {"type": "OR"},
            "component_id": cid,
            "confidence": ba.overall_confidence if ba else None,
            "children": [],
        }
        nodes[parent_id]["children"].append(box)
        done[cid] = box
        if not ba:
            return

        if ba.component_error.applicable_failure_modes:
            ce = nid("CE")
            nodes[ce] = {"id": ce, "label": f"Error in {name(cid)}", "kind": "component_error",
                         "gate": _gate(ba.component_error.gate), "children": []}
            nodes[box]["children"].append(ce)
            for s in ba.component_error.applicable_failure_modes:
                be = nid("BE")
                nodes[be] = {"id": be, "label": fm_name(cid, s.id), "kind": "basic_event",
                             "component_id": cid, "failure_mode_id": s.id,
                             "confidence": s.confidence, "uncertain": s.uncertain,
                             "failure_rate": None, "diagnostic": None, "children": []}
                nodes[ce]["children"].append(be)

        for ia in ba.input_analysis:
            sname = sig_name.get(cid, {}).get(ia.signal_id, ia.signal_id)
            se = nid("SIG")
            nodes[se] = {"id": se, "label": f"Error in '{sname}'", "kind": "signal_error",
                         "gate": _gate(ia.gate), "children": []}
            nodes[box]["children"].append(se)

            feeder = _feeder_of(graph, cid, sname)
            faults = ia.self_corruption.applicable_signal_faults

            # (a) internal signal faults grouped under a dedicated node
            if faults:
                is_comm = (
                    components_by_id.get(cid, {}).get("type") == "Data transmission"
                    or (feeder and components_by_id.get(feeder, {}).get("type") == "Data transmission")
                )
                internal = nid("SINT")
                nodes[internal] = {
                    "id": internal,
                    "label": "Communication internal error" if is_comm else "Internal signal fault",
                    "kind": "signal_internal",
                    "gate": {"type": "OR"},
                    "children": [],
                }
                nodes[se]["children"].append(internal)
                for s in faults:
                    be = nid("BE")
                    nodes[be] = {"id": be, "label": f"{sname}: {sf_name.get(s.id, s.id)}",
                                 "kind": "basic_event", "failure_mode_id": s.id,
                                 "confidence": s.confidence, "uncertain": s.uncertain,
                                 "failure_rate": None, "diagnostic": None, "children": []}
                    nodes[internal]["children"].append(be)

            # (b) propagation to the upstream feeder (sibling of the internal node)
            if ia.propagation.propagates in ("yes", "uncertain") and feeder and feeder in components_by_id:
                expand(feeder, se, path + [cid])

    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    seeds = sinks or list(graph.nodes)
    for s in seeds:
        expand(s, top_id, [])

    return {"top_event_id": top_id, "nodes": nodes}


# ── orchestration ───────────────────────────────────────────────────────────--
async def _load_fm_catalog(db) -> Dict[str, list]:
    out: Dict[str, list] = {}
    async for d in db.component_types.find({}, {"typeName": 1, "failureModes": 1}):
        if d.get("typeName"):
            out[d["typeName"]] = d.get("failureModes") or []
    return out


async def generate_for_top_event(db, analysis: dict, components: List[dict], top_event: dict) -> dict:
    """Generate + persist the fault tree for ONE hazardous event."""
    analysis_id = str(analysis["_id"])
    top_id = str(top_event["_id"])
    components_by_id = {c["id"]: c for c in components}
    graph = build_graph(components)

    catalog_map = await _load_fm_catalog(db)
    fm_by_comp = {cid: failure_modes_for(components_by_id[cid], catalog_map) for cid in components_by_id}

    scenario = top_event.get("scenario") or {}
    hazard_ctx = {
        "top_event": top_event.get("hazardous_event") or "the hazard",
        "asil": top_event.get("asil") or "",
        "scenario": scenario.get("scenario") or scenario.get("type") or "",
    }

    # the upstream cone of all output components (everything that can reach a sink)
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    cone = set(sinks)
    for s in sinks:
        cone |= nx.ancestors(graph, s)
    if not cone:
        cone = set(graph.nodes)

    sem = asyncio.Semaphore(_MAX_CONCURRENCY)

    async def _one(cid):
        async with sem:
            try:
                ba = await analyze_box(build_box_payload(graph, cid, components_by_id, fm_by_comp, hazard_ctx))
                return cid, ba
            except Exception:
                return cid, None

    results = await asyncio.gather(*[_one(cid) for cid in cone])
    analyses = {cid: ba for cid, ba in results if ba is not None}

    # persist the raw BoxAnalysis collection (the "one big JSON")
    await db.fta_box_analyses.delete_many({"analysis_id": analysis_id, "top_event_id": top_id})
    docs = [
        {"analysis_id": analysis_id, "top_event_id": top_id, "component_id": cid, "analysis": ba.model_dump()}
        for cid, ba in analyses.items()
    ]
    if docs:
        await db.fta_box_analyses.insert_many(docs)

    # assemble + persist the tree (pure transform)
    tree = build_fault_tree(top_event, graph, components_by_id, fm_by_comp, analyses)
    now = datetime.now(timezone.utc)
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_id},
        {
            "$set": {
                "analysis_id": analysis_id, "top_event_id": top_id, "project_id": analysis["project_id"],
                "tree": tree, "model": settings.FTA_MODEL, "node_count": len(tree["nodes"]),
                "boxes_analysed": len(analyses), "generated_at": now, "edited": False,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
    await db.fta_top_events.update_one({"_id": top_event["_id"]}, {"$set": {"has_tree": True}})
    return tree
