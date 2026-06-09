# app/api/v1/hazards.py

"""
Step 2 — import hazardous events from HARA as FTA top events.

Mirrors the HAZOP->HARA importer: a snapshot-with-provenance over a DIRECT read of
the shared MongoDB (no HTTP). The import unit is the hazardous event = one
`hara_risk_assessments` row, joined up to its hazard (`hara_hazards`) and operating
scenario (`hara_operating_scenarios`). One imported hazardous event -> one fault tree later.
"""

from datetime import datetime, timezone
from typing import List, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class ImportFromHaraRequest(BaseModel):
    hara_study_id: str
    # Specific risk-assessment object ids to import; omit to import everything available.
    risk_assessment_ids: Optional[List[str]] = None


async def _load_analysis(db, analysis_id: str) -> dict:
    try:
        a = await db.fta_analyses.find_one({"_id": ObjectId(analysis_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    if not a:
        raise HTTPException(status_code=404, detail="FTA analysis not found")
    return a


async def _load_study_data(db, hara_study_id: str):
    """
    Read the *assessed* hazardous events of a HARA study + the join maps —
    a direct read of the shared `hara_*` collections (no HTTP).
    """
    ras = await db.hara_risk_assessments.find({
        "hara_study_id": hara_study_id,
        "not_applicable": {"$ne": True},
        "$or": [{"hazardous_event": {"$nin": [None, ""]}}, {"asil": {"$ne": None}}],
    }).to_list(None)

    hazards = await db.hara_hazards.find({"hara_study_id": hara_study_id}).to_list(None)
    scenarios = await db.hara_operating_scenarios.find({"hara_study_id": hara_study_id}).to_list(None)
    hazards_by_id = {h.get("hazard_id"): h for h in hazards}
    scenarios_by_id = {s.get("operating_scenario_id"): s for s in scenarios}
    return ras, hazards_by_id, scenarios_by_id


def _hazardous_event_view(ra: dict, hazards_by_id: dict, scenarios_by_id: dict) -> dict:
    """Join a risk-assessment row with its hazard + scenario into one hazardous-event record."""
    hazard = hazards_by_id.get(ra.get("hazard_id")) or {}
    scenario = scenarios_by_id.get(ra.get("scenario_id")) or {}

    he = ra.get("hazardous_event")
    if not he:
        scen_txt = scenario.get("scenario") or scenario.get("type") or ""
        he = f"{hazard.get('name', '')}{(' @ ' + scen_txt) if scen_txt else ''}".strip() or hazard.get("name", "")

    return {
        "source_risk_assessment_object_id": str(ra["_id"]),
        "source_hazard_object_id": str(hazard["_id"]) if hazard.get("_id") else None,
        "source_scenario_object_id": str(scenario["_id"]) if scenario.get("_id") else None,
        "hazardous_event": he,
        "asil": ra.get("asil"),
        "safety_goal": ra.get("safety_goal"),
        "severity": ra.get("severity"),
        "exposure": ra.get("exposure"),
        "controllability": ra.get("controllability"),
        "hazard": {
            "hazard_id": ra.get("hazard_id"),
            "name": hazard.get("name", ""),
            "description": hazard.get("description", ""),
            "severity": hazard.get("severity"),
        },
        "scenario": {
            "operating_scenario_id": ra.get("scenario_id"),
            "type": scenario.get("type", ""),
            "scenario": scenario.get("scenario", ""),
            "exposure": scenario.get("exposure"),
        },
    }


def _format_top_event(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "code": doc.get("code", ""),
        "analysis_id": doc.get("analysis_id"),
        "hazardous_event": doc.get("hazardous_event", ""),
        "asil": doc.get("asil"),
        "safety_goal": doc.get("safety_goal"),
        "hazard": doc.get("hazard", {}),
        "scenario": doc.get("scenario", {}),
        "severity": doc.get("severity"),
        "exposure": doc.get("exposure"),
        "controllability": doc.get("controllability"),
        "is_synced": doc.get("is_synced", True),
        "has_tree": doc.get("has_tree", False),
        "source": {
            "hara_study_id": doc.get("source_hara_study_id"),
            "risk_assessment_object_id": doc.get("source_risk_assessment_object_id"),
        },
        "imported_at": doc["imported_at"].isoformat() if doc.get("imported_at") else None,
    }


@router.get("/projects/{project_id}/hara-studies")
async def list_hara_studies(project_id: str, user: dict = Depends(verify_supabase_token)):
    """List HARA studies for the project (the user picks one to import from)."""
    db = await get_database()
    studies = []
    async for d in db.hara_studies.find({"project_id": project_id}).sort("updated_at", -1):
        studies.append({
            "id": str(d["_id"]),
            "name": d.get("name", "Untitled HARA"),
            "study_type": d.get("study_type", "iso26262"),
            "status": d.get("status", "draft"),
            "updated_at": d.get("updated_at"),
        })
    return {"studies": studies, "total": len(studies)}


@router.get("/analyses/{analysis_id}/top-events")
async def list_top_events(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """List the imported top events (hazardous events) for an analysis."""
    db = await get_database()
    await _load_analysis(db, analysis_id)

    tree_ids = set()
    async for t in db.fta_trees.find({"analysis_id": analysis_id}, {"top_event_id": 1}):
        tree_ids.add(t.get("top_event_id"))

    items = []
    async for d in db.fta_top_events.find({"analysis_id": analysis_id}).sort("imported_at", 1):
        view = _format_top_event(d)
        view["has_tree"] = str(d["_id"]) in tree_ids
        items.append(view)
    return {"top_events": items, "total": len(items)}


@router.get("/analyses/{analysis_id}/top-events/available-from-hara/{hara_study_id}")
async def available_from_hara(
    analysis_id: str, hara_study_id: str, user: dict = Depends(verify_supabase_token)
):
    """Hazardous events in a HARA study NOT yet imported into this analysis."""
    db = await get_database()
    await _load_analysis(db, analysis_id)

    imported = set()
    async for t in db.fta_top_events.find(
        {"analysis_id": analysis_id}, {"source_risk_assessment_object_id": 1}
    ):
        if t.get("source_risk_assessment_object_id"):
            imported.add(t["source_risk_assessment_object_id"])

    ras, hazards_by_id, scenarios_by_id = await _load_study_data(db, hara_study_id)
    events = [
        _hazardous_event_view(ra, hazards_by_id, scenarios_by_id)
        for ra in ras
        if str(ra["_id"]) not in imported
    ]
    return {"hazardous_events": events, "total": len(events)}


@router.post("/analyses/{analysis_id}/top-events/from-hara", status_code=201)
async def import_from_hara(
    analysis_id: str, data: ImportFromHaraRequest, user: dict = Depends(verify_supabase_token)
):
    """Snapshot selected hazardous events from HARA into `fta_top_events` (dedup by source id)."""
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)

    ras, hazards_by_id, scenarios_by_id = await _load_study_data(db, data.hara_study_id)
    if data.risk_assessment_ids is not None:
        wanted = set(data.risk_assessment_ids)
        ras = [ra for ra in ras if str(ra["_id"]) in wanted]

    imported = set()
    async for t in db.fta_top_events.find(
        {"analysis_id": analysis_id}, {"source_risk_assessment_object_id": 1}
    ):
        if t.get("source_risk_assessment_object_id"):
            imported.add(t["source_risk_assessment_object_id"])

    seq = await db.fta_top_events.count_documents({"analysis_id": analysis_id})
    now = datetime.now(timezone.utc)
    inserted, skipped = [], 0

    for ra in ras:
        src_id = str(ra["_id"])
        if src_id in imported:
            skipped += 1
            continue
        view = _hazardous_event_view(ra, hazards_by_id, scenarios_by_id)
        seq += 1
        doc = {
            "analysis_id": analysis_id,
            "project_id": analysis["project_id"],
            "code": f"TE{seq:03d}",
            "hazardous_event": view["hazardous_event"],
            "asil": view["asil"],
            "safety_goal": view["safety_goal"],
            "severity": view["severity"],
            "exposure": view["exposure"],
            "controllability": view["controllability"],
            "hazard": view["hazard"],
            "scenario": view["scenario"],
            "source_hara_study_id": data.hara_study_id,
            "source_risk_assessment_object_id": view["source_risk_assessment_object_id"],
            "source_hazard_object_id": view["source_hazard_object_id"],
            "source_scenario_object_id": view["source_scenario_object_id"],
            "upload_method": "hara_import",
            "is_synced": True,
            "has_tree": False,
            "imported_by": user["email"],
            "imported_at": now,
        }
        result = await db.fta_top_events.insert_one(doc)
        doc["_id"] = result.inserted_id
        imported.add(src_id)
        inserted.append(_format_top_event(doc))

    await trigger_fta_update_webhook(
        project_id=analysis["project_id"],
        user_email=user["email"],
        update_type="hazards",
        analysis_id=analysis_id,
    )
    return {"imported": inserted, "imported_count": len(inserted), "skipped": skipped}


@router.delete("/analyses/{analysis_id}/top-events/{top_event_id}")
async def delete_top_event(
    analysis_id: str, top_event_id: str, user: dict = Depends(verify_supabase_token)
):
    """Remove an imported top event (and any generated tree / box analyses for it)."""
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)
    try:
        oid = ObjectId(top_event_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid top event ID")

    result = await db.fta_top_events.delete_one({"_id": oid, "analysis_id": analysis_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Top event not found")

    await db.fta_trees.delete_many({"analysis_id": analysis_id, "top_event_id": top_event_id})
    await db.fta_box_analyses.delete_many({"analysis_id": analysis_id, "top_event_id": top_event_id})

    await trigger_fta_update_webhook(
        project_id=analysis["project_id"],
        user_email=user["email"],
        update_type="hazards",
        analysis_id=analysis_id,
    )
    return {"message": "Top event deleted", "top_event_id": top_event_id}
