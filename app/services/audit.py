# app/services/audit.py

"""
Append-only AUDIT TRAIL for FTA fault-tree change events (ISO 26262).

Every controlled change to a fault tree — propose/accept/reject a regeneration,
save a manual edit — drops ONE immutable record into the `fta_change_log`
collection. The record is the functional-safety evidence that a change happened,
who made it, and how the tree moved (rev before/after, draft id, diff summary).

Two design rules govern this module:

  * IMMUTABLE + COMPLETE: records are only ever INSERTED, never updated or deleted,
    and each carries a SERVER-side `at` timestamp (never client-supplied) so the
    trail cannot be back-dated.
  * BEST-EFFORT WRITE: recording the audit event must NEVER break the user action
    it describes. `record_change` swallows every exception — a failure to write the
    audit row can never propagate into the request path. (The GET-side `list_changes`
    may raise normally.)
"""

import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


async def record_change(
    db,
    *,
    action: str,
    analysis_id: str,
    top_event_id: str,
    project_id=None,
    actor=None,
    rev_before=None,
    rev_after=None,
    draft_id=None,
    summary=None,
    arch_revision=None,
    partial=None,
    forced=None,
) -> None:
    """Append ONE change event to `fta_change_log`. BEST-EFFORT: any failure to write
    is swallowed so an audit-write error can never break the user's action.

    The `at` timestamp is stamped SERVER-side (UTC) here — never accepted from the
    caller — so the append-only trail cannot be back-dated.
    """
    try:
        doc = {
            "action": action,
            "analysis_id": analysis_id,
            "top_event_id": top_event_id,
            "project_id": project_id,
            "actor": actor,
            "rev_before": rev_before,
            "rev_after": rev_after,
            "draft_id": draft_id,
            "summary": summary,
            "arch_revision": arch_revision,
            "partial": partial,
            "forced": forced,
            "at": datetime.now(timezone.utc),
        }
        await db.fta_change_log.insert_one(doc)
    except Exception:
        # An audit-write failure must NOT propagate into the request path — swallow it.
        # Emit a PAYLOAD-FREE warning (action only, never the record contents) so dropped
        # audit rows are observable in production instead of failing completely silently.
        logger.warning("fta audit write failed for action=%s (swallowed)", action)


async def list_changes(db, analysis_id: str, top_event_id: str, limit: int = 100) -> list:
    """Return the `fta_change_log` records for one tree, NEWEST-first (sort by `at`
    descending), capped at `limit`. JSON-safe: `_id` is stringified and `at` is
    rendered as an ISO-8601 string. May raise normally (this backs a GET).
    """
    cursor = (
        db.fta_change_log.find(
            {"analysis_id": analysis_id, "top_event_id": top_event_id}
        )
        .sort("at", -1)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)
    out = []
    for d in docs:
        if "_id" in d:
            d["_id"] = str(d["_id"])
        at = d.get("at")
        if isinstance(at, datetime):
            d["at"] = at.isoformat()
        out.append(d)
    return out
