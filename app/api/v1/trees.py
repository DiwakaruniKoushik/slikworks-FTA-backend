# app/api/v1/trees.py

"""
Step 5 (data side) — read / edit / REGENERATE the generated FaultTree + export.

Edits are ABSOLUTE: PUT overwrites the live tree and marks it edited. Regeneration
(Phase 1) is the controlled exception: it NEVER mutates the live tree — it proposes
a `draft` sub-doc, and a separate accept step promotes that draft under an
optimistic-concurrency (rev) guard.

OPTIMISTIC CONCURRENCY: every fta_trees doc carries an integer `rev` (default 0).
The mutating endpoints (PUT save, accept) compare-and-swap on the `base_rev` the
client read; a mismatch means another writer won the race → 409 "stale - reload".
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.arch_diff import arch_revision
from app.services.audit import list_changes, record_change
from app.services.assemble import failure_modes_for, referential_integrity
from app.services.cutsets import enumerate_cut_sets
from app.services.generation import _load_fm_catalog
from app.services.graphviz_export import to_dot, to_svg
from app.services.quantify import calculate_tree
from app.services.regen import is_drifted, stamp_arch_revision
from app.services.regen_service import regenerate_top_event
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class SaveTreeRequest(BaseModel):
    tree: Dict[str, Any]
    # optimistic-concurrency token (the rev the client read). None == unconditional
    # write (lost-update risk accepted — see save_tree).
    base_rev: Optional[int] = None


class CalcRequest(BaseModel):
    tree: Dict[str, Any]
    t_hours: float = 8760.0


class CutSetRequest(BaseModel):
    tree: Dict[str, Any]
    t_hours: float = 8760.0
    max_order: int = 4


class AcceptRequest(BaseModel):
    # the draft_id the reviewer saw (returned by /regenerate). The accept CAS matches
    # on it so a draft REPLACED by a concurrent regenerate is never promoted.
    draft_id: str
    base_rev: Optional[int] = None
    # promote a partial regeneration anyway (default: refuse with 409).
    force: bool = False


async def _get_tree_doc(db, analysis_id: str, top_event_id: str) -> dict:
    doc = await db.fta_trees.find_one({"analysis_id": analysis_id, "top_event_id": top_event_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Fault tree not found — generate it first")
    return doc


async def _current_components(db, analysis_id: str) -> list:
    arch = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    return (arch or {}).get("components", []) or []


def _draft_summary(draft_doc: Optional[dict]) -> Optional[dict]:
    """A compact, tree-free summary of a stored draft sub-doc (the live tree and the
    full draft tree are big; the regenerate endpoints return only this + the diff)."""
    if not draft_doc:
        return None
    tree = draft_doc.get("tree") or {}
    return {
        "draft_id": draft_doc.get("draft_id"),
        "node_count": len(tree.get("nodes") or {}),
        "arch_revision": draft_doc.get("arch_revision"),
        "partial": draft_doc.get("partial", False),
        "failed_components": draft_doc.get("failed_components", []),
        "created_at": draft_doc["created_at"].isoformat()
        if draft_doc.get("created_at") else None,
        "created_by": draft_doc.get("created_by"),
    }


def _diff_summary(diff: Optional[dict]) -> Optional[dict]:
    """Compact {added, removed, changed} counts from a regen diff, for the audit
    trail. Defensive: a None/missing diff or missing key never throws."""
    if not diff:
        return None
    return {
        "added": len(diff.get("added") or []),
        "removed": len(diff.get("removed") or []),
        "changed": len(diff.get("changed") or []),
    }


@router.get("/analyses/{analysis_id}/trees/{top_event_id}")
async def get_tree(analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    # drift: is the live tree's stamped arch revision stale vs the CURRENT architecture?
    components = await _current_components(db, analysis_id)
    provenance = doc.get("provenance")
    # A hand-built (manual) tree is never regenerated, so it never "drifts" — suppress the
    # drift banner / regen affordance for it (regenerate also refuses manual trees).
    drift = False if provenance == "manual" else is_drifted(doc.get("tree"), components)
    return {
        "tree": doc.get("tree"),
        "model": doc.get("model"),
        "node_count": doc.get("node_count"),
        "boxes_analysed": doc.get("boxes_analysed"),
        "edited": doc.get("edited", False),
        "generated_at": doc["generated_at"].isoformat() if doc.get("generated_at") else None,
        "rev": doc.get("rev", 0),
        "drift": drift,
        "provenance": provenance,
        "arch_revision": arch_revision(components),
        "has_draft": bool(doc.get("draft")),
    }


@router.put("/analyses/{analysis_id}/trees/{top_event_id}")
async def save_tree(
    analysis_id: str, top_event_id: str, data: SaveTreeRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Persist human edits. Edits are absolute.

    Optimistic concurrency: when `base_rev` is supplied, the write is a
    compare-and-swap on that rev (409 "stale - reload" on mismatch). When omitted
    the write is unconditional (lost-update risk accepted).

    Integrity backstop (D2.3): the tree is validated with `referential_integrity`
    BEFORE the CAS write / audit. A tree with problems (dangling child/ref, missing
    top, id mismatch) is REJECTED with 422 — never silently repaired (a safety tool
    must not mutate a reviewer's tree), and the doc/rev/audit are left untouched.
    """
    db = await get_database()
    existing = await _get_tree_doc(db, analysis_id, top_event_id)
    tree = data.tree
    # Defense in depth: refuse to persist a tree that would dangle (the quantifier
    # treats a dangling ref as zero-probability — silently under-estimating risk).
    problems = referential_integrity(tree)
    if problems:
        raise HTTPException(
            status_code=422,
            detail={"error": "referential_integrity", "problems": problems},
        )
    now = datetime.now(timezone.utc)
    set_fields = {
        "tree": tree, "node_count": len(tree.get("nodes", {})), "edited": True,
        "edited_by": user["email"], "updated_at": now,
    }
    key = {"analysis_id": analysis_id, "top_event_id": top_event_id}
    if data.base_rev is None:
        await db.fta_trees.update_one(key, {"$set": set_fields, "$inc": {"rev": 1}})
        doc = await db.fta_trees.find_one(key)
        new_rev = (doc or {}).get("rev", 1)
    else:
        result = await db.fta_trees.update_one(
            {**key, "rev": data.base_rev}, {"$set": set_fields, "$inc": {"rev": 1}}
        )
        if result.matched_count == 0:
            raise HTTPException(status_code=409, detail="stale - reload")
        new_rev = data.base_rev + 1

    await record_change(
        db,
        action="save_tree",
        analysis_id=analysis_id,
        top_event_id=top_event_id,
        project_id=existing.get("project_id"),
        actor=user["email"],
        rev_before=existing.get("rev"),
        rev_after=new_rev,
    )

    if ObjectId.is_valid(top_event_id):
        te = await db.fta_top_events.find_one({"_id": ObjectId(top_event_id)})
        if te:
            await trigger_fta_update_webhook(
                project_id=te["project_id"], user_email=user["email"],
                update_type="tree", analysis_id=analysis_id,
            )
    return {"tree": tree, "edited": True, "rev": new_rev}


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/seed", status_code=201)
async def seed_manual_tree(
    analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)
):
    """Create an empty (TOP-only) fault tree so a top event can be built BY HAND.

    "Generate without AI": inserts a single TOP node (labelled with the hazard name),
    stamps the CURRENT arch revision so the tree is NOT immediately drift-flagged, and
    flips `has_tree`. After this, the normal get/PUT-autosave path works because the
    `fta_trees` doc now exists. 409 if a tree already exists — never clobber a built one.
    """
    db = await get_database()
    try:
        analysis = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not analysis:
        raise HTTPException(status_code=404, detail="FTA analysis not found")
    if not ObjectId.is_valid(top_event_id):
        raise HTTPException(status_code=400, detail="Invalid top event ID")
    top_event = await db.fta_top_events.find_one({"_id": ObjectId(top_event_id)})
    if not top_event:
        raise HTTPException(status_code=404, detail="Top event not found")

    existing = await db.fta_trees.find_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id}
    )
    if existing and existing.get("tree"):
        raise HTTPException(status_code=409, detail="A fault tree already exists for this top event")

    components = await _current_components(db, analysis_id)
    # canonical TOP id (matches the assembler's top_id(str(_id)) so a seeded tree's TOP
    # node merges BY ID if it is ever regenerated — see assemble.build_fault_tree).
    troot = f"TOP:{str(top_event['_id'])}"
    tree: Dict[str, Any] = {
        "top_event_id": troot,
        "nodes": {
            troot: {
                "id": troot,
                "label": top_event.get("hazardous_event") or "Hazard",
                "kind": "top",
                "gate": {"type": "OR"},
                "children": [],
                "asil": top_event.get("asil"),
                "provenance": "manual",
            }
        },
    }
    stamp_arch_revision(tree, components)  # so is_drifted() is False against current arch
    now = datetime.now(timezone.utc)
    # ATOMIC create: put the whole body under $setOnInsert and let the upsert itself be the
    # guard — if a doc already exists (a concurrent generate/seed won the race) nothing is
    # inserted (upserted_id is None) and we 409 instead of clobbering it / resetting rev.
    result = await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id},
        {
            "$setOnInsert": {
                "analysis_id": analysis_id, "top_event_id": top_event_id,
                "project_id": analysis["project_id"], "tree": tree, "model": None,
                "node_count": 1, "boxes_analysed": 0, "generated_at": now, "created_at": now,
                "edited": False, "built_against_arch_revision": arch_revision(components),
                "draft": None, "rev": 0, "provenance": "manual",
            },
        },
        upsert=True,
    )
    if result.upserted_id is None:
        raise HTTPException(status_code=409, detail="A fault tree already exists for this top event")
    await db.fta_top_events.update_one(
        {"_id": ObjectId(top_event_id)}, {"$set": {"has_tree": True}}
    )

    await record_change(
        db, action="seed_manual_tree", analysis_id=analysis_id, top_event_id=top_event_id,
        project_id=analysis["project_id"], actor=user["email"], rev_before=None, rev_after=0,
    )
    await trigger_fta_update_webhook(
        project_id=analysis["project_id"], user_email=user["email"],
        update_type="tree", analysis_id=analysis_id,
    )

    return {
        "tree": tree, "model": None, "node_count": 1, "boxes_analysed": 0,
        "edited": False, "generated_at": now.isoformat(), "rev": 0,
        "drift": False, "provenance": "manual",
        "arch_revision": arch_revision(components), "has_draft": False,
    }


# ── REGENERATION (draft-vs-live) ──────────────────────────────────────────────--
async def _load_regen_inputs(db, analysis_id: str, top_event_id: str):
    """Resolve (analysis, components, top_event, fm_by_comp) for a regen run. Raises
    the appropriate HTTPException on any missing/invalid piece."""
    try:
        analysis = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not analysis:
        raise HTTPException(status_code=404, detail="FTA analysis not found")

    components = await _current_components(db, analysis_id)
    if not components:
        raise HTTPException(status_code=400, detail="architecture has no components — build it first")

    if not ObjectId.is_valid(top_event_id):
        raise HTTPException(status_code=400, detail="Invalid top event ID")
    top_event = await db.fta_top_events.find_one({"_id": ObjectId(top_event_id)})
    if not top_event:
        raise HTTPException(status_code=404, detail="Top event not found")

    catalog_map = await _load_fm_catalog(db)
    components_by_id = {c["id"]: c for c in components}
    fm_by_comp = {cid: failure_modes_for(components_by_id[cid], catalog_map) for cid in components_by_id}
    return analysis, components, top_event, fm_by_comp


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/regenerate")
async def regenerate(
    analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)
):
    """Propose a regenerated tree as a DRAFT — does NOT touch the live tree.

    Runs the smart full-regen (AI over the whole upstream cone), stores the result
    on the fta_trees doc as `draft`, and returns the change summary. A per-box AI
    failure does not abort the run — it flags the draft `partial` (and accept will
    refuse a partial draft unless forced).
    """
    db = await get_database()
    analysis, components, top_event, fm_by_comp = await _load_regen_inputs(
        db, analysis_id, top_event_id
    )
    # A hand-built (manual) tree has no AI box-analyses behind it — regenerating would
    # REPLACE the user's hand-built structure with an AI tree. Refuse rather than destroy it.
    live = await db.fta_trees.find_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id}, {"provenance": 1}
    )
    if live and live.get("provenance") == "manual":
        raise HTTPException(
            status_code=409,
            detail="A hand-built (manual) fault tree is not regenerated — edit it directly.",
        )
    # carry the acting user into the draft sub-doc's created_by (regen_service reads
    # analysis["_regen_actor"]).
    analysis = {**analysis, "_regen_actor": user["email"]}
    result = await regenerate_top_event(db, analysis, components, top_event, fm_by_comp)
    await record_change(
        db,
        action="regen_propose",
        analysis_id=analysis_id,
        top_event_id=top_event_id,
        project_id=analysis.get("project_id"),
        actor=user["email"],
        rev_after=result.get("rev"),
        draft_id=result.get("draft_id"),
        summary=_diff_summary(result.get("diff")),
        partial=result.get("partial"),
    )
    return {
        "draft_id": result["draft_id"],
        "rev": result["rev"],
        "diff": result["diff"],
        "merge_report": result["merge_report"],
        "drift": result["drift"],
        "partial": result["partial"],
        "failed_components": result["failed_components"],
        "draft": _draft_summary(
            (await _get_tree_doc(db, analysis_id, top_event_id)).get("draft")
        ),
    }


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/regenerate/accept")
async def regenerate_accept(
    analysis_id: str, top_event_id: str, data: AcceptRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Promote the proposed draft to the live tree under a draft-id compare-and-swap.

    Refuses a `partial` draft with 409 unless `force=true`. The promotion is ONE
    atomic update_one whose filter pins BOTH the live-tree `rev` (when base_rev is
    supplied) AND the `draft.draft_id`. A single matched_count==0 therefore catches
    BOTH races at once:
      * a concurrent live-tree edit (rev moved), and
      * a concurrent regenerate that REPLACED the draft (draft_id moved).
    On success: live tree = draft.tree, built_against_arch_revision set, draft
    cleared, rev incremented, edited marked, fta-updated webhook fired.
    """
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    draft_doc = doc.get("draft")
    if not draft_doc or not draft_doc.get("tree"):
        raise HTTPException(status_code=404, detail="No pending draft to accept — regenerate first")
    # enforce the partial-refusal BEFORE the CAS (read the draft we're being asked to
    # accept; the CAS below re-pins draft_id so a swap between here and the write fails).
    if draft_doc.get("partial") and not data.force:
        raise HTTPException(status_code=409, detail="cannot accept a partial regeneration")

    draft_tree = draft_doc["tree"]
    now = datetime.now(timezone.utc)
    set_fields = {
        "tree": draft_tree,
        "node_count": len(draft_tree.get("nodes", {})),
        # the draft was already stamped against the architecture it was built on.
        "built_against_arch_revision": draft_tree.get("built_against_arch_revision"),
        "edited": True,
        "edited_by": user["email"],
        "updated_at": now,
        "draft": None,
    }
    # ONE atomic compare-and-swap. The filter ALWAYS pins the draft_id the reviewer
    # accepted; when base_rev is supplied it ALSO pins the live rev. base_rev=None is
    # the unconditional-rev case ONLY — the draft_id match is never optional.
    cas_filter = {
        "analysis_id": analysis_id,
        "top_event_id": top_event_id,
        "draft.draft_id": data.draft_id,
    }
    if data.base_rev is not None:
        cas_filter["rev"] = data.base_rev
    result = await db.fta_trees.update_one(
        cas_filter, {"$set": set_fields, "$inc": {"rev": 1}}
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=409, detail="stale or draft changed - re-review")
    fresh = await db.fta_trees.find_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id}
    )
    new_rev = (fresh or {}).get("rev", 1)
    # audit ONLY on a successful promotion (never on the 409 stale path above).
    await record_change(
        db,
        action="regen_accept",
        analysis_id=analysis_id,
        top_event_id=top_event_id,
        project_id=doc.get("project_id"),
        actor=user["email"],
        rev_before=doc.get("rev"),  # true prior rev (doc read pre-CAS); base_rev may be None on an unconditional accept
        rev_after=new_rev,
        draft_id=data.draft_id,
        forced=bool(data.force),
        partial=bool(draft_doc.get("partial")),
    )

    if ObjectId.is_valid(top_event_id):
        te = await db.fta_top_events.find_one({"_id": ObjectId(top_event_id)})
        if te:
            await trigger_fta_update_webhook(
                project_id=te["project_id"], user_email=user["email"],
                update_type="tree", analysis_id=analysis_id,
            )
    return {"tree": draft_tree, "edited": True, "rev": new_rev}


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/regenerate/reject")
async def regenerate_reject(
    analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)
):
    """Discard the proposed draft. The live tree is untouched. Idempotent."""
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    # capture the draft id BEFORE clearing it so the audit row records WHICH draft
    # was rejected (None when there was no pending draft — reject is idempotent).
    draft = doc.get("draft") or {}
    rejected_draft_id = draft.get("draft_id")
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id},
        {"$set": {"draft": None}},
    )
    await record_change(
        db,
        action="regen_reject",
        analysis_id=analysis_id,
        top_event_id=top_event_id,
        project_id=doc.get("project_id"),
        actor=user["email"],
        draft_id=rejected_draft_id,
    )
    return {"ok": True}


@router.get("/analyses/{analysis_id}/trees/{top_event_id}/audit")
async def tree_audit(
    analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)
):
    """The append-only change log for one fault tree, newest-first (ISO 26262 evidence)."""
    db = await get_database()
    await _get_tree_doc(db, analysis_id, top_event_id)  # auth + existence
    return {"changes": await list_changes(db, analysis_id, top_event_id)}


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/calculate")
async def calculate(
    analysis_id: str, top_event_id: str, data: CalcRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Exact BDD quantification: (sent tree + mission time T) → per-node Q + top-event Q + system FIT."""
    db = await get_database()
    await _get_tree_doc(db, analysis_id, top_event_id)  # auth + existence
    return calculate_tree(data.tree, data.t_hours)


@router.post("/analyses/{analysis_id}/trees/{top_event_id}/cutsets")
async def cutsets(
    analysis_id: str, top_event_id: str, data: CutSetRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Cut-set enumeration: (sent tree + T + max order) → ranked cut-set table."""
    db = await get_database()
    await _get_tree_doc(db, analysis_id, top_event_id)  # auth + existence
    return enumerate_cut_sets(data.tree, data.t_hours, data.max_order)


@router.get("/analyses/{analysis_id}/trees/{top_event_id}/export.dot")
async def export_dot(analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    return Response(content=to_dot(doc["tree"]), media_type="text/vnd.graphviz")


@router.get("/analyses/{analysis_id}/trees/{top_event_id}/export.svg")
async def export_svg(analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    try:
        svg = to_svg(doc["tree"])
    except Exception as e:
        raise HTTPException(status_code=501, detail=f"SVG export unavailable (Graphviz 'dot' not installed): {e}")
    return Response(content=svg, media_type="image/svg+xml")
