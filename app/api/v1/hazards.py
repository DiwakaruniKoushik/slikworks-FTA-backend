# app/api/v1/hazards.py

"""
Step 2 — import HAZARDS from HARA as FTA top events.

A snapshot-with-provenance over a DIRECT read of the shared MongoDB (no HTTP). The
import unit is the HAZARD = one `hara_hazards` row. We carry its id, name/description
and the **highest (worst-case) ASIL** across the hazard's assessed risk-assessments
(`hara_risk_assessments`, one per operating scenario). One imported hazard -> one
fault tree later, whose TOP node is labelled with the hazard name.

(Previously the import unit was the hazardous event = hazard x scenario; switched to
hazards per the FTA backlog. Dedup/identity is the HARA `hazard_id` business key.)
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
    # Specific HARA hazard_ids to import; omit to import everything available.
    hazard_ids: Optional[List[str]] = None


# ── ASIL ordering (ISO 26262): QM < A < B < C < D ────────────────────────────
# HARA stores ASIL as "QM" / "ASIL A".."ASIL D" (see HARA compute_asil), but we
# tolerate the bare-letter form too. _highest_asil returns the canonical string.
_ASIL_BY_RANK = ["QM", "ASIL A", "ASIL B", "ASIL C", "ASIL D"]
_ASIL_RANK = {"QM": 0, "A": 1, "B": 2, "C": 3, "D": 4}


def _asil_rank(asil: Optional[str]) -> int:
    """Rank an ASIL string (QM<A<B<C<D), tolerating 'ASIL C' or 'C'. -1 if blank/unknown."""
    if not asil:
        return -1
    key = asil.strip().upper().replace("ASIL", "").strip()  # "ASIL C"->"C", "QM"->"QM"
    return _ASIL_RANK.get(key, -1)


def _highest_asil(asils: List[Optional[str]]) -> Optional[str]:
    """Highest (worst-case) ASIL across a hazard's assessments, canonicalized; None if none assessed."""
    best = max((_asil_rank(a) for a in asils), default=-1)
    return _ASIL_BY_RANK[best] if best >= 0 else None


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
    Read a HARA study's hazards + their *assessed* risk-assessments grouped by hazard —
    a direct read of the shared `hara_*` collections (no HTTP). Only risk-assessments that
    carry an ASIL are kept, so a hazard's highest-ASIL is computed over real assessments.
    Returns (hazards, ras_by_hazard) where ras_by_hazard maps hazard_id -> [risk_assessment].
    """
    hazards = await db.hara_hazards.find({"hara_study_id": hara_study_id}).to_list(None)
    ras = await db.hara_risk_assessments.find({
        "hara_study_id": hara_study_id,
        "not_applicable": {"$ne": True},
        "asil": {"$nin": [None, ""]},
    }).to_list(None)

    ras_by_hazard: dict = {}
    for ra in ras:
        ras_by_hazard.setdefault(ra.get("hazard_id"), []).append(ra)
    return hazards, ras_by_hazard


def _hazard_view(hazard: dict, ras_for_hazard: list) -> dict:
    """Join a hazard with its assessments into one import-candidate record (highest ASIL)."""
    return {
        "source_hazard_id": hazard.get("hazard_id"),
        "source_hazard_object_id": str(hazard["_id"]) if hazard.get("_id") else None,
        "hazard_id": hazard.get("hazard_id"),
        "name": hazard.get("name", ""),
        "description": hazard.get("description", ""),
        "severity": hazard.get("severity"),
        "asil": _highest_asil([ra.get("asil") for ra in ras_for_hazard]),
    }


def _format_top_event(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "code": doc.get("code", ""),
        "analysis_id": doc.get("analysis_id"),
        # `hazardous_event` is the top-event display label = the hazard name (kept for the
        # tree's TOP node + frontend, which read this field).
        "hazardous_event": doc.get("hazardous_event", ""),
        "asil": doc.get("asil"),
        "hazard": doc.get("hazard", {}),
        "severity": doc.get("severity"),
        "is_synced": doc.get("is_synced", True),
        "has_tree": doc.get("has_tree", False),
        "source": {
            "hara_study_id": doc.get("source_hara_study_id"),
            "hazard_id": doc.get("source_hazard_id"),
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
    """List the imported top events (hazards) for an analysis."""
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
    """Assessed hazards in a HARA study NOT yet imported into this analysis (dedup by hazard_id)."""
    db = await get_database()
    await _load_analysis(db, analysis_id)

    imported = set()
    async for t in db.fta_top_events.find(
        {"analysis_id": analysis_id}, {"source_hazard_id": 1}
    ):
        if t.get("source_hazard_id"):
            imported.add(t["source_hazard_id"])

    hazards, ras_by_hazard = await _load_study_data(db, hara_study_id)
    items = [
        _hazard_view(h, ras_by_hazard.get(h.get("hazard_id"), []))
        for h in hazards
        if h.get("hazard_id") in ras_by_hazard  # only hazards with >=1 assessed risk-assessment
        and h.get("hazard_id") not in imported
    ]
    return {"hazards": items, "total": len(items)}


@router.post("/analyses/{analysis_id}/top-events/from-hara", status_code=201)
async def import_from_hara(
    analysis_id: str, data: ImportFromHaraRequest, user: dict = Depends(verify_supabase_token)
):
    """Snapshot selected hazards from HARA into `fta_top_events` (dedup by hazard_id)."""
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)

    hazards, ras_by_hazard = await _load_study_data(db, data.hara_study_id)
    candidates = [h for h in hazards if h.get("hazard_id") in ras_by_hazard]
    if data.hazard_ids is not None:
        wanted = set(data.hazard_ids)
        candidates = [h for h in candidates if h.get("hazard_id") in wanted]

    imported = set()
    async for t in db.fta_top_events.find(
        {"analysis_id": analysis_id}, {"source_hazard_id": 1}
    ):
        if t.get("source_hazard_id"):
            imported.add(t["source_hazard_id"])

    seq = await db.fta_top_events.count_documents({"analysis_id": analysis_id})
    now = datetime.now(timezone.utc)
    inserted, skipped = [], 0

    for h in candidates:
        view = _hazard_view(h, ras_by_hazard.get(h.get("hazard_id"), []))
        hid = view["source_hazard_id"]
        if hid in imported:
            skipped += 1
            continue
        seq += 1
        doc = {
            "analysis_id": analysis_id,
            "project_id": analysis["project_id"],
            "code": f"TE{seq:03d}",
            # Top-event display label = hazard name (the tree TOP node + frontend read this).
            "hazardous_event": view["name"],
            "asil": view["asil"],
            "severity": view["severity"],
            "hazard": {
                "hazard_id": view["hazard_id"],
                "name": view["name"],
                "description": view["description"],
                "severity": view["severity"],
            },
            "source_hara_study_id": data.hara_study_id,
            "source_hazard_id": view["source_hazard_id"],
            "source_hazard_object_id": view["source_hazard_object_id"],
            "upload_method": "hara_hazard_import",
            "is_synced": True,
            "has_tree": False,
            "imported_by": user["email"],
            "imported_at": now,
        }
        result = await db.fta_top_events.insert_one(doc)
        doc["_id"] = result.inserted_id
        imported.add(hid)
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
