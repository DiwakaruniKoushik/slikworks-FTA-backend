# slikworks-FTA-backend

Fault Tree Analysis (FTA) service for the **SLIKWORKS** platform (ISO 26262).
FastAPI + MongoDB (shared platform database) + Supabase-JWT auth, mirroring the STPA
backend pattern. All routes are under `/api/v1/fta`.

> Design & decisions: `../FTA_PLAN.md` · Build map: `../FTA_BUILD.md`

## Run (Windows / PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in SUPABASE_*, ANTHROPIC_API_KEY, etc.
python -m uvicorn app.main:app --reload --port 5008
```

- Health: <http://localhost:5008/health>
- Interactive docs: <http://localhost:5008/docs>
- Requires a local **MongoDB** running (same shared instance as the other services).

## Build status

- [x] Scaffold — config · db · auth · main · collaboration webhook
- [x] **Step 1** — architecture component list (`fta_architecture`) + derived directed graph (`networkx`) + validation
- [x] Analysis CRUD (`fta_analyses`)
- [x] **Step 2** — HARA hazardous-event import (`fta_top_events`, direct shared-Mongo read, snapshot + dedup)
- [x] **Steps 3–4** — generation: parallel per-box AI → assemble `FaultTree` → persist (`fta_box_analyses`, `fta_trees`); background job + status poll
- [x] **Step 5** — tree get / edit (edits absolute) + Graphviz DOT/SVG export (frontend renders via React Flow)
- [ ] **Step 6** — quantification (later)

## API (so far)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/fta/projects/{project_id}/analyses` | list analyses |
| POST | `/api/v1/fta/projects/{project_id}/analyses` | create analysis |
| GET/PATCH/DELETE | `/api/v1/fta/analyses/{id}` | get / rename / delete |
| GET/PUT | `/api/v1/fta/analyses/{id}/architecture` | component list (+ derived graph) |
| GET | `/api/v1/fta/analyses/{id}/architecture/graph` | derived graph + validation |
| GET | `/api/v1/fta/component-types` | shared component-type catalog (dropdowns) |
| GET | `/api/v1/fta/projects/{project_id}/hara-studies` | HARA studies to import from |
| GET | `/api/v1/fta/analyses/{id}/top-events/available-from-hara/{hara_study_id}` | importable hazardous events |
| POST | `/api/v1/fta/analyses/{id}/top-events/from-hara` | snapshot-import selected hazardous events |
| GET | `/api/v1/fta/analyses/{id}/top-events` | list imported top events |
| DELETE | `/api/v1/fta/analyses/{id}/top-events/{top_event_id}` | remove an imported top event |
| POST | `/api/v1/fta/analyses/{id}/generate` | start generation (background job) |
| GET | `/api/v1/fta/analyses/{id}/generate/{job_id}` | generation job status |
| GET/PUT | `/api/v1/fta/analyses/{id}/trees/{top_event_id}` | get / save (edit) the fault tree |
| GET | `/api/v1/fta/analyses/{id}/trees/{top_event_id}/export.dot` (or `.svg`) | export |
| GET | `/health` | health check |
