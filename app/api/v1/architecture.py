# app/api/v1/architecture.py

"""
FTA architecture (component list) + the derived graph — Step 1.

The frontend renders an FMEA-style component list; signals and the "connects to"
link are chosen from dropdowns. That list is stored verbatim (one doc per analysis)
and the graph is derived on demand — no AI in this layer.
"""

import base64
from datetime import datetime, timezone
from typing import List, Optional

from bson import Binary, ObjectId
from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.architecture_extract import extract_architecture, resolve_to_components
from app.services.graph import graph_summary
from app.utils.webhook_helper import trigger_fta_update_webhook

router = APIRouter()


class Signal(BaseModel):
    id: str
    name: str = ""


class OutputSignal(BaseModel):
    # `connectsTo` was removed (D4.2): the graph is now derived from signal-name
    # matching (see services/graph.py), so an explicit downstream link is no longer
    # part of the model. We stay tolerant of legacy stored docs — a lingering
    # `connectsTo` field is ignored on read rather than rejected.
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str = ""


class FailureMode(BaseModel):
    # Mirrors the `component_types` DB shape ({name, description?, causes?}); these
    # are the project-local, editable candidate causes the AI scores (Topic 1/D4.3).
    name: str
    description: Optional[str] = None
    causes: List[str] = Field(default_factory=list)


class Component(BaseModel):
    id: str
    name: str = ""
    type: str = ""
    inputs: List[Signal] = Field(default_factory=list)
    outputs: List[OutputSignal] = Field(default_factory=list)
    failureModes: List[FailureMode] = Field(default_factory=list)


class ArchitecturePayload(BaseModel):
    components: List[Component] = Field(default_factory=list)
    # Optimistic-concurrency token: the `rev` the client read with GET. The writer
    # compare-and-swaps on it (see save_architecture). When omitted (None) the write
    # is unconditional — convenient for first-time callers, but it skips the
    # lost-update guard, so a concurrent edit can be silently overwritten. Clients
    # that read an existing architecture SHOULD echo its rev back.
    base_rev: Optional[int] = None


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
    rev = (doc or {}).get("rev", 0)
    return {"components": components, "graph": graph_summary(components), "rev": rev}


@router.put("/analyses/{analysis_id}/architecture")
async def save_architecture(
    analysis_id: str,
    payload: ArchitecturePayload,
    user: dict = Depends(verify_supabase_token),
):
    """Replace the whole component list for an analysis.

    Optimistic concurrency: when the request carries `base_rev`, the write is a
    compare-and-swap on that rev — if another writer has bumped it since the client
    read, the write is rejected with 409 ("stale - reload"). When `base_rev` is
    omitted the write is unconditional (lost-update risk — see ArchitecturePayload).
    """
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)
    components = [c.model_dump() for c in payload.components]
    now = datetime.now(timezone.utc)
    set_fields = {
        "analysis_id": analysis_id,
        "project_id": analysis["project_id"],
        "components": components,
        "updated_by": user["email"],
        "updated_at": now,
    }

    if payload.base_rev is None:
        # unconditional path (lost-update risk accepted): upsert + ensure a rev exists.
        await db.fta_architecture.update_one(
            {"analysis_id": analysis_id},
            {
                "$set": set_fields,
                "$inc": {"rev": 1},
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )
        doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
        new_rev = (doc or {}).get("rev", 1)
    else:
        # compare-and-swap on the rev the client read.
        result = await db.fta_architecture.update_one(
            {"analysis_id": analysis_id, "rev": payload.base_rev},
            {"$set": set_fields, "$inc": {"rev": 1}},
        )
        if result.matched_count == 0:
            raise HTTPException(status_code=409, detail="stale - reload")
        new_rev = payload.base_rev + 1

    await trigger_fta_update_webhook(
        project_id=analysis["project_id"],
        user_email=user["email"],
        update_type="architecture",
        analysis_id=analysis_id,
    )
    return {"components": components, "graph": graph_summary(components), "rev": new_rev}


@router.get("/analyses/{analysis_id}/architecture/graph")
async def get_graph(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Just the derived directed graph + validation issues."""
    db = await get_database()
    await _load_analysis(db, analysis_id)
    doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    components = doc.get("components", []) if doc else []
    return graph_summary(components)


# ── AI first-pass: upload an architecture image, then extract the component list ──

_ALLOWED_IMG = {"image/png", "image/jpeg", "image/gif", "image/webp"}
_MAX_IMG_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/analyses/{analysis_id}/architecture/diagram")
async def upload_diagram(
    analysis_id: str,
    file: UploadFile = File(...),
    user: dict = Depends(verify_supabase_token),
):
    """Store the uploaded architecture image (one per analysis) for AI extraction + preview."""
    if file.content_type not in _ALLOWED_IMG:
        raise HTTPException(status_code=415, detail=f"Unsupported image type: {file.content_type}")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > _MAX_IMG_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    db = await get_database()
    analysis = await _load_analysis(db, analysis_id)
    now = datetime.now(timezone.utc)
    await db.fta_architecture.update_one(
        {"analysis_id": analysis_id},
        {
            "$set": {
                "analysis_id": analysis_id,
                "project_id": analysis["project_id"],
                "diagram_data": Binary(data),
                "diagram_mime": file.content_type,
                "diagram_size": len(data),
                "diagram_uploaded_by": user["email"],
                "diagram_uploaded_at": now,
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
    return {"ok": True, "mime": file.content_type, "size": len(data)}


@router.get("/analyses/{analysis_id}/architecture/diagram")
async def get_diagram(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Serve the stored architecture image bytes (used for preview + the Architecture pane)."""
    db = await get_database()
    await _load_analysis(db, analysis_id)
    doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    if not doc or not doc.get("diagram_data"):
        raise HTTPException(status_code=404, detail="No architecture diagram uploaded")
    return Response(
        content=bytes(doc["diagram_data"]),
        media_type=doc.get("diagram_mime", "image/png"),
    )


@router.post("/analyses/{analysis_id}/architecture/extract")
async def extract_from_diagram(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Vision first-pass over the uploaded diagram → resolved component list (NOT persisted)."""
    db = await get_database()
    await _load_analysis(db, analysis_id)
    doc = await db.fta_architecture.find_one({"analysis_id": analysis_id})
    if not doc or not doc.get("diagram_data"):
        raise HTTPException(status_code=400, detail="Upload an architecture diagram first")
    image_b64 = base64.b64encode(bytes(doc["diagram_data"])).decode()
    media_type = doc.get("diagram_mime", "image/png")
    type_names: List[str] = []
    async for t in db.component_types.find({}, {"_id": 0, "typeName": 1}):
        if t.get("typeName"):
            type_names.append(t["typeName"])
    try:
        extracted = await extract_architecture(image_b64, media_type, type_names)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"AI extraction failed: {e}")
    components = resolve_to_components(extracted, type_names)
    return {"components": components, "graph": graph_summary(components)}


@router.get("/component-types")
async def list_component_types(user: dict = Depends(verify_supabase_token)):
    """Read the shared component-type catalog (populates the type dropdown).

    Unlike the FMEA list endpoint (which trims `failureModes` for its summary view),
    the FTA side reads `component_types` directly and needs the per-type failure
    modes so Tab 1 can pre-fill a component's project-local `failureModes` on type
    selection (D4.3 / OI-4.2). We return them here, with `causes` included.
    """
    db = await get_database()
    cursor = db.component_types.find(
        {}, {"_id": 0, "typeName": 1, "description": 1, "failureModes": 1}
    )
    types = await cursor.to_list(None)
    # Defensive default: a type doc with no failureModes returns an empty list so
    # the frontend can rely on the field being present.
    for t in types:
        t.setdefault("failureModes", [])
    return {"component_types": types, "total": len(types)}
