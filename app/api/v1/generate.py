# app/api/v1/generate.py

"""
Step 3-4 — generation as a background job.

POST starts a job (the per-box AI batch + assembly run in an asyncio task so the
HTTP request returns immediately); GET polls progress. Generation is one-shot per
hazard — once a tree is edited it is the final artifact (see Step 5 / trees router).
"""

import asyncio
from datetime import datetime, timezone
from typing import List, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.config import settings
from app.db import get_database
from app.services.generation import generate_for_top_event
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class GenerateRequest(BaseModel):
    top_event_ids: Optional[List[str]] = None  # omit = all not-yet-built top events


async def _load_analysis(db, analysis_id: str) -> dict:
    try:
        a = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not a:
        raise HTTPException(status_code=404, detail="FTA analysis not found")
    return a


async def _run_job(job_id: str, analysis_id: str, top_event_oids: List[ObjectId], user_email: str):
    db = await get_database()
    try:
        analysis = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
        arch = await db.fta_architecture.find_one({"analysis_id": analysis_id})
        components = (arch or {}).get("components", [])
        if not components:
            raise RuntimeError("architecture has no components — build the architecture first")

        completed = 0
        for oid in top_event_oids:
            te = await db.fta_top_events.find_one({"_id": oid})
            if not te:
                continue
            await db.fta_jobs.update_one(
                {"_id": ObjectId(job_id)}, {"$set": {"current": te.get("code") or str(oid)}}
            )
            await generate_for_top_event(db, analysis, components, te)
            completed += 1
            await db.fta_jobs.update_one({"_id": ObjectId(job_id)}, {"$set": {"completed": completed}})
            await trigger_fta_update_webhook(
                project_id=analysis["project_id"], user_email=user_email,
                update_type="tree", analysis_id=analysis_id,
            )

        await db.fta_jobs.update_one(
            {"_id": ObjectId(job_id)},
            {"$set": {"status": "done", "current": None, "finished_at": datetime.now(timezone.utc)}},
        )
    except Exception as e:
        await db.fta_jobs.update_one(
            {"_id": ObjectId(job_id)},
            {"$set": {"status": "error", "error": str(e), "finished_at": datetime.now(timezone.utc)}},
        )


@router.post("/analyses/{analysis_id}/generate", status_code=202)
async def start_generation(
    analysis_id: str, data: GenerateRequest, user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured on the FTA backend")

    te_docs = await db.fta_top_events.find({"analysis_id": analysis_id}).to_list(None)
    if data.top_event_ids:
        wanted = set(data.top_event_ids)
        te_docs = [t for t in te_docs if str(t["_id"]) in wanted]
    else:
        te_docs = [t for t in te_docs if not t.get("has_tree")]
    if not te_docs:
        raise HTTPException(status_code=400, detail="No top events to generate")

    now = datetime.now(timezone.utc)
    job = {
        "analysis_id": analysis_id, "project_id": analysis["project_id"], "status": "running",
        "total": len(te_docs), "completed": 0, "current": None,
        "started_by": user["email"], "started_at": now,
    }
    res = await db.fta_jobs.insert_one(job)
    job_id = str(res.inserted_id)
    asyncio.create_task(_run_job(job_id, analysis_id, [t["_id"] for t in te_docs], user["email"]))
    return {"job_id": job_id, "status": "running", "total": len(te_docs)}


@router.get("/analyses/{analysis_id}/generate/{job_id}")
async def generation_status(
    analysis_id: str, job_id: str, user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    try:
        job = await db.fta_jobs.find_one({"_id": ObjectId(job_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid job ID")
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id, "status": job.get("status"), "total": job.get("total", 0),
        "completed": job.get("completed", 0), "current": job.get("current"), "error": job.get("error"),
    }
