# app/api/v1/architecture.py

"""
FTA architecture (component list) + the derived graph — Step 1.

The frontend renders an FMEA-style component list; signals and the "connects to"
link are chosen from dropdowns. That list is stored verbatim (one doc per analysis)
and the graph is derived on demand — no AI in this layer.
"""

from datetime import datetime, timezone
from typing import List

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.graph import graph_summary
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class Signal(BaseModel):
    id: str
    name: str = ""


class OutputSignal(BaseModel):
    id: str
    name: str = ""
    connectsTo: List[str] = Field(default_factory=list)  # downstream component ids


class Component(BaseModel):
    id: str
    name: str = ""
    type: str = ""
    inputs: List[Signal] = Field(default_factory=list)
    outputs: List[OutputSignal] = Field(default_factory=list)


class ArchitecturePayload(BaseModel):
    components: List[Component] = Field(default_factory=list)


async def _load_analysis(db, analysis_id: str) -> dict:
    try:
        analysis = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not analysis:
        raise HTTPException(status_code=404, detail="FTA analysis not found")
    return analysis


@router.get("/analyses/{analysis_id}/architecture")
async def get_architecture(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Return the saved component list + the derived graph/validation."""
    db = await get_database()
    await _load_analysis(db, analysis_id)
    doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    components = doc.get("components", []) if doc else []
    return {"components": components, "graph": graph_summary(components)}


@router.put("/analyses/{analysis_id}/architecture")
async def save_architecture(
    analysis_id: str,
    payload: ArchitecturePayload,
    user: dict = Depends(verify_supabase_token),
):
    """Replace the whole component list for an analysis."""
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)
    components = [c.model_dump() for c in payload.components]
    now = datetime.now(timezone.utc)

    await db.fta_architecture.update_one(
        {"analysis_id": analysis_id},
        {
            "$set": {
                "analysis_id": analysis_id,
                "project_id": analysis["project_id"],
                "components": components,
                "updated_by": user["email"],
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )

    await trigger_fta_update_webhook(
        project_id=analysis["project_id"],
        user_email=user["email"],
        update_type="architecture",
        analysis_id=analysis_id,
    )
    return {"components": components, "graph": graph_summary(components)}


@router.get("/analyses/{analysis_id}/architecture/graph")
async def get_graph(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Just the derived directed graph + validation issues."""
    db = await get_database()
    await _load_analysis(db, analysis_id)
    doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    components = doc.get("components", []) if doc else []
    return graph_summary(components)


@router.get("/component-types")
async def list_component_types(user: dict = Depends(verify_supabase_token)):
    """Read the shared component-type catalog (populates the type dropdown)."""
    db = await get_database()
    cursor = db.component_types.find({}, {"_id": 0, "typeName": 1, "description": 1})
    types = await cursor.to_list(None)
    return {"component_types": types, "total": len(types)}
