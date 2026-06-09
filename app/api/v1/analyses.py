# app/api/v1/analyses.py

"""
FTA Analysis CRUD.

An FTA analysis is the project-scoped container that holds the architecture, the
imported top events, and the generated fault trees. Multiple analyses per project.
"""

from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class CreateAnalysisRequest(BaseModel):
    project_id: str
    name: str = "Untitled FTA Analysis"


class UpdateAnalysisRequest(BaseModel):
    name: Optional[str] = None


def _format(a: dict) -> dict:
    return {
        "id": str(a["_id"]),
        "project_id": a["project_id"],
        "name": a.get("name", "Untitled FTA Analysis"),
        "status": a.get("status", "draft"),
        "created_at": a["created_at"].isoformat(),
        "updated_at": a["updated_at"].isoformat(),
    }


@router.get("/projects/{project_id}/analyses")
async def list_analyses(project_id: str, user: dict = Depends(verify_supabase_token)):
    """List all FTA analyses for a project."""
    db = await get_database()
    cursor = db.fta_analyses.find({"project_id": project_id}).sort("updated_at", -1)
    analyses = [_format(a) async for a in cursor]
    return {"analyses": analyses, "total": len(analyses)}


@router.get("/analyses/{analysis_id}")
async def get_analysis(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Get a single FTA analysis by its ID."""
    db = await get_database()
    try:
        a = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not a:
        raise HTTPException(status_code=404, detail="FTA analysis not found")
    return {"analysis": _format(a)}


@router.post("/projects/{project_id}/analyses", status_code=201)
async def create_analysis(
    project_id: str,
    data: CreateAnalysisRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Create a new FTA analysis for a project."""
    db = await get_database()
    now = datetime.now(timezone.utc)
    doc = {
        "project_id": project_id,
        "name": data.name,
        "status": "draft",
        "created_by": user["email"],
        "created_at": now,
        "updated_at": now,
    }
    result = await db.fta_analyses.insert_one(doc)
    analysis_id = str(result.inserted_id)

    await trigger_fta_update_webhook(
        project_id=project_id,
        user_email=user["email"],
        update_type="general",
        analysis_id=analysis_id,
    )

    doc["_id"] = result.inserted_id
    return {"analysis": _format(doc)}


@router.patch("/analyses/{analysis_id}")
async def update_analysis(
    analysis_id: str,
    data: UpdateAnalysisRequest,
    user: dict = Depends(verify_supabase_token),
):
    """Rename / update an FTA analysis."""
    db = await get_database()
    updates = {"updated_at": datetime.now(timezone.utc)}
    if data.name is not None:
        updates["name"] = data.name

    try:
        a = await db.fta_analyses.find_one_and_update(
            {"_id": ObjectId(analysis_id)},
            {"$set": updates},
            return_document=True,
        )
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not a:
        raise HTTPException(status_code=404, detail="FTA analysis not found")

    await trigger_fta_update_webhook(
        project_id=a["project_id"],
        user_email=user["email"],
        update_type="general",
        analysis_id=analysis_id,
    )
    return {"analysis": _format(a)}


@router.delete("/analyses/{analysis_id}")
async def delete_analysis(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Delete an FTA analysis and all of its child data."""
    db = await get_database()
    try:
        a = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not a:
        raise HTTPException(status_code=404, detail="FTA analysis not found")

    await db.fta_architecture.delete_many({"analysis_id": analysis_id})
    await db.fta_top_events.delete_many({"analysis_id": analysis_id})
    await db.fta_trees.delete_many({"analysis_id": analysis_id})
    await db.fta_box_analyses.delete_many({"analysis_id": analysis_id})
    await db.fta_analyses.delete_one({"_id": ObjectId(analysis_id)})

    await trigger_fta_update_webhook(
        project_id=a["project_id"],
        user_email=user["email"],
        update_type="general",
        analysis_id=analysis_id,
    )
    return {"message": "Analysis deleted", "analysis_id": analysis_id}
