# app/api/v1/trees.py

"""
Step 5 (data side) — read / edit the generated FaultTree + export.

Edits are ABSOLUTE: PUT overwrites the tree and marks it edited; there is no
regenerate after editing (the edited tree is the final, human-owned artifact).
"""

from datetime import datetime, timezone
from typing import Any, Dict

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.cutsets import enumerate_cut_sets
from app.services.graphviz_export import to_dot, to_svg
from app.services.quantify import calculate_tree
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class SaveTreeRequest(BaseModel):
    tree: Dict[str, Any]


class CalcRequest(BaseModel):
    tree: Dict[str, Any]
    t_hours: float = 8760.0


class CutSetRequest(BaseModel):
    tree: Dict[str, Any]
    t_hours: float = 8760.0
    max_order: int = 4


async def _get_tree_doc(db, analysis_id: str, top_event_id: str) -> dict:
    doc = await db.fta_trees.find_one({"analysis_id": analysis_id, "top_event_id": top_event_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Fault tree not found — generate it first")
    return doc


@router.get("/analyses/{analysis_id}/trees/{top_event_id}")
async def get_tree(analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    doc = await _get_tree_doc(db, analysis_id, top_event_id)
    return {
        "tree": doc.get("tree"),
        "model": doc.get("model"),
        "node_count": doc.get("node_count"),
        "boxes_analysed": doc.get("boxes_analysed"),
        "edited": doc.get("edited", False),
        "generated_at": doc["generated_at"].isoformat() if doc.get("generated_at") else None,
    }


@router.put("/analyses/{analysis_id}/trees/{top_event_id}")
async def save_tree(
    analysis_id: str, top_event_id: str, data: SaveTreeRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Persist human edits. Edits are absolute — no regenerate after this."""
    db = await get_database()
    await _get_tree_doc(db, analysis_id, top_event_id)
    tree = data.tree
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_event_id},
        {"$set": {
            "tree": tree, "node_count": len(tree.get("nodes", {})), "edited": True,
            "edited_by": user["email"], "updated_at": datetime.now(timezone.utc),
        }},
    )
    if ObjectId.is_valid(top_event_id):
        te = await db.fta_top_events.find_one({"_id": ObjectId(top_event_id)})
        if te:
            await trigger_fta_update_webhook(
                project_id=te["project_id"], user_email=user["email"],
                update_type="tree", analysis_id=analysis_id,
            )
    return {"tree": tree, "edited": True}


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
