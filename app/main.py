# app/main.py

"""
FTA Backend — FastAPI Application.

Fault Tree Analysis service for the SLIKWORKS platform (ISO 26262).
Routers are mounted under /api/v1/fta. Design: ../FTA_PLAN.md · Build map: ../FTA_BUILD.md.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import connect_to_mongo, close_mongo_connection, get_database
from app.api.v1 import analyses, architecture, hazards, generate, trees


async def ensure_indexes():
    """Create MongoDB indexes for the FTA collections (shared platform database)."""
    db = await get_database()
    await db.fta_analyses.create_index("project_id")
    await db.fta_architecture.create_index("analysis_id", unique=True)
    await db.fta_top_events.create_index("analysis_id")
    await db.fta_top_events.create_index(
        [("analysis_id", 1), ("source_risk_assessment_object_id", 1)]
    )
    await db.fta_trees.create_index([("analysis_id", 1), ("top_event_id", 1)])
    await db.fta_box_analyses.create_index([("analysis_id", 1), ("top_event_id", 1)])
    await db.fta_jobs.create_index("analysis_id")
    print("  MongoDB indexes ensured")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    await connect_to_mongo()
    await ensure_indexes()
    yield
    await close_mongo_connection()


app = FastAPI(
    title="FTA Backend API",
    description="FastAPI + MongoDB backend for Fault Tree Analysis (ISO 26262)",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(analyses.router, prefix="/api/v1/fta", tags=["analyses"])
app.include_router(architecture.router, prefix="/api/v1/fta", tags=["architecture"])
app.include_router(hazards.router, prefix="/api/v1/fta", tags=["hazards"])
app.include_router(generate.router, prefix="/api/v1/fta", tags=["generate"])
app.include_router(trees.router, prefix="/api/v1/fta", tags=["trees"])


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "fta-backend"}
