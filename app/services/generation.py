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
from datetime import datetime, timezone
from typing import Dict, List

import anthropic
import networkx as nx

from app.config import settings
from app.services.arch_diff import arch_revision
from app.services.graph import build_graph
from app.services.regen import stamp_arch_revision

# The pure substrate (id helpers, deterministic assembler, merge/diff/integrity,
# the AI-output pydantic models, the signal-fault catalog, _gate, _feeder_of) lives
# in assemble.py so it can be imported WITHOUT the anthropic SDK. Re-export the names
# the rest of the codebase imports from here (e.g. generate.py keeps working).
from app.services.assemble import (  # noqa: F401  (re-exported)
    DEFAULT_FAILURE_MODES,
    SIGNAL_FAULT_CATALOG,
    BoxAnalysis,
    ComponentError,
    Gate,
    InputAnalysis,
    Propagation,
    Selected,
    SelfCorruption,
    _feeder_of,
    _gate,
    _slug,
    build_fault_tree,
    failure_modes_for,
)

_aclient = (
    anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    if settings.ANTHROPIC_API_KEY
    else None
)
_MAX_CONCURRENCY = 6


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
# _feeder_of lives in assemble.py (imported above) so the assembler and the
# payload builder share one implementation.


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
# build_fault_tree (and _gate) live in assemble.py and are imported/re-exported at
# the top of this module — keeping `from app.services.generation import
# build_fault_tree` working for generate.py while the implementation stays
# anthropic-free and unit-testable.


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

    # assemble + persist the tree (pure transform). Stamp the tree's provenance
    # arch revision at generation time so drift can be detected against later
    # architecture edits (regen.py owns the stamp convention).
    tree = build_fault_tree(top_event, graph, components_by_id, fm_by_comp, analyses)
    stamp_arch_revision(tree, components)
    now = datetime.now(timezone.utc)
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_id},
        {
            "$set": {
                "analysis_id": analysis_id, "top_event_id": top_id, "project_id": analysis["project_id"],
                "tree": tree, "model": settings.FTA_MODEL, "node_count": len(tree["nodes"]),
                "boxes_analysed": len(analyses), "generated_at": now, "edited": False,
                # stamp the doc-level provenance revision too (mirrors the tree stamp),
                # so a stale-accept's rev guard and drift checks have a doc-level anchor.
                "built_against_arch_revision": arch_revision(components),
                # a (re)generation REPLACES the live tree, so any pending proposed
                # draft is stale — clear it.
                "draft": None,
            },
            # the live tree just changed, so the rev MUST advance: a reviewer holding a
            # draft against the old rev (or its old draft_id) will now fail the accept CAS.
            "$inc": {"rev": 1},
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
    await db.fta_top_events.update_one({"_id": top_event["_id"]}, {"$set": {"has_tree": True}})
    return tree
