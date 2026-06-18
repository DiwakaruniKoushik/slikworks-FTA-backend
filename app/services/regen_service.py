# app/services/regen_service.py

"""
Phase-1 regen SERVICE — the thin async I/O shell around the pure regen core.

This is the ONLY regen layer that touches Mongo. It:

  1. loads the current LIVE tree from `fta_trees` (keyed by analysis_id+top_event_id),
  2. recomputes the per-component AI analyses for the affected cone (the SAME cone
     `generate_for_top_event` uses — "smart full regen" over everything that can
     reach a sink) by awaiting the injected `analyzer`,
  3. feeds those analyses + the loaded live tree into the PURE `compute_regen`,
  4. persists the result as a `draft` sub-document (tagged with a UNIQUE `draft_id`)
     on the `fta_trees` doc WITHOUT ever mutating the live `tree` or bumping `rev`,
  5. returns {draft, diff, merge_report, drift, partial, draft_id, rev}.

PARTIAL-FAILURE CONTRACT: a per-box analyzer call that raises does NOT abort the
regen and is NOT silently dropped to an empty box. The failing component id is
recorded, the draft is flagged `partial=true`, and the box is simply omitted from
the analyses map (so `build_fault_tree` renders it as a bare EVT with no analysis,
exactly like a never-analysed component — visibly incomplete, not silently wrong).
The accept endpoint refuses to promote a `partial` draft unless explicitly forced.

The `analyzer` parameter is INJECTABLE: production passes the real `analyze_box`
(AI, forced tool-use); tests pass a fake so the whole service runs with no API key
and no real Mongo (an in-memory async DB fake suffices).
"""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import networkx as nx

from app.services.assemble import BoxAnalysis
from app.services.generation import analyze_box, build_box_payload
from app.services.graph import build_graph
from app.services.regen import compute_regen

_MAX_CONCURRENCY = 6


def _hazard_ctx(top_event: dict) -> dict:
    """The per-box hazard context — IDENTICAL shape to generate_for_top_event."""
    scenario = top_event.get("scenario") or {}
    return {
        "top_event": top_event.get("hazardous_event") or "the hazard",
        "asil": top_event.get("asil") or "",
        "scenario": scenario.get("scenario") or scenario.get("type") or "",
    }


def _cone(graph: "nx.DiGraph") -> set:
    """The upstream cone of every sink — everything that can reach an output
    component. Mirrors generate_for_top_event so the regen analyses the SAME boxes
    a fresh generation would."""
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    cone = set(sinks)
    for s in sinks:
        cone |= nx.ancestors(graph, s)
    if not cone:
        cone = set(graph.nodes)
    return cone


async def regenerate_top_event(
    db,
    analysis: dict,
    components: List[dict],
    top_event: dict,
    fm_by_comp: Dict[str, list],
    analyzer: Callable = analyze_box,
    use_cache: bool = True,
) -> dict:
    """Recompute the fault tree for ONE top event and store it as a DRAFT.

    NEVER mutates the live `tree` and NEVER bumps `rev`. Returns {draft, diff,
    merge_report, drift, partial, draft_id, rev}.

    INCREMENTAL BY CACHE (the P2 pivot): by default (`use_cache=True` AND `analyzer` left
    at its `analyze_box` default) each box is analysed through the per-piece CACHE via
    `cached_analyze_box`. Because `generate_for_top_event` populated the cache on the first
    generate, an UNCHANGED box (every per-piece fingerprint matches) is a 0-AI cache HIT
    and only a box whose AI input moved (fingerprint changed) re-runs the AI. This IS a
    smart FULL regen (re-run the deterministic assembler over the current architecture,
    analysing each box), so the result EQUALS a full rebuild — the §5.4 oracle holds by
    construction — but it is cheap because unchanged boxes pay no AI.

    `analyzer` stays injectable and ALWAYS wins when overridden: tests pass a fake (the
    in-memory hermetic path) and `use_cache=False` (or passing the non-cached `analyze_box`
    explicitly while disabling cache) selects the non-cached oracle reference. The holistic
    single-call fallback (`analyze_box_holistic`) is untouched.
    """
    analysis_id = str(analysis["_id"])
    top_id = str(top_event["_id"])

    # Bind the cache-backed analyzer only when the caller left `analyzer` at its default
    # AND opted into caching — an explicit fake/oracle analyzer is honoured verbatim.
    # Deferred import keeps cached_analyze.py's one-way import (it imports FROM generation
    # / assemble; regen_service importing it at function scope introduces no cycle).
    if use_cache and analyzer is analyze_box:
        from app.services.cached_analyze import cached_analyze_box

        async def analyzer(payload):  # noqa: F811  (default cache-backed analyzer)
            return await cached_analyze_box(db, analysis_id, top_id, payload)

    # 1) load the current LIVE tree (None == never built → first-build path in core)
    existing = await db.fta_trees.find_one(
        {"analysis_id": analysis_id, "top_event_id": top_id}
    )
    current_tree: Optional[dict] = (existing or {}).get("tree")

    # 2) recompute per-component analyses over the cone — partial-failure tolerant
    components_by_id = {c["id"]: c for c in components}
    graph = build_graph(components)
    hazard_ctx = _hazard_ctx(top_event)
    cone = _cone(graph)

    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    failed: List[str] = []

    async def _one(cid):
        async with sem:
            try:
                payload = build_box_payload(
                    graph, cid, components_by_id, fm_by_comp, hazard_ctx
                )
                ba = await analyzer(payload)
                # tolerate a fake/real analyzer that returns a dict instead of a model
                if not isinstance(ba, BoxAnalysis):
                    ba = BoxAnalysis.model_validate(ba)
                return cid, ba
            except Exception:
                # KEEP going, MARK the box failed — do NOT silently emit an empty box.
                return cid, None

    results = await asyncio.gather(*[_one(cid) for cid in cone])
    analyses: Dict[str, BoxAnalysis] = {}
    for cid, ba in results:
        if ba is None:
            failed.append(cid)
        else:
            analyses[cid] = ba
    partial = bool(failed)
    failed.sort()

    # 3) PURE core: build/merge/diff/stamp against the loaded live tree
    core = compute_regen(top_event, components, fm_by_comp, analyses, current_tree)

    now = datetime.now(timezone.utc)
    # A UNIQUE id for THIS draft. The accept CAS matches on it so a concurrently
    # REPLACED draft (a second regenerate ran between this review and the accept)
    # can never be promoted — its draft_id no longer matches what the reviewer saw.
    draft_id = uuid.uuid4().hex
    draft_doc = {
        "draft_id": draft_id,
        "tree": core["draft"],
        "diff": core["diff"],
        "merge_report": core["merge_report"],
        "arch_revision": core["draft"].get("built_against_arch_revision"),
        "partial": partial,
        "failed_components": failed,
        "created_at": now,
        "created_by": (analysis.get("_regen_actor") or None),
    }

    # 4) persist the draft sub-doc WITHOUT touching the live `tree`. Upsert so a
    #    never-built top event still gets a doc that holds only the draft. Creating a
    #    draft does NOT change the live tree, so it must NOT bump `rev` — otherwise it
    #    would falsely conflict with concurrent live-tree edits. The accept CAS is what
    #    guards correctness (rev catches a live edit, draft_id catches a replaced draft).
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_id},
        {
            "$set": {
                "analysis_id": analysis_id,
                "top_event_id": top_id,
                "project_id": analysis.get("project_id"),
                "draft": draft_doc,
            },
            "$setOnInsert": {"created_at": now, "rev": 0},
        },
        upsert=True,
    )

    # read back the doc's current rev so the caller can echo a coherent (draft_id, rev)
    # pair for the reviewer to accept against.
    fresh = await db.fta_trees.find_one(
        {"analysis_id": analysis_id, "top_event_id": top_id}
    )
    rev = (fresh or {}).get("rev", 0)

    return {
        "draft": core["draft"],
        "diff": core["diff"],
        "merge_report": core["merge_report"],
        "drift": core["drift"],
        "partial": partial,
        "failed_components": failed,
        "draft_id": draft_id,
        "rev": rev,
    }
