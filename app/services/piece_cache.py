# app/services/piece_cache.py

"""
Per-piece cache for incremental fault-tree regeneration (P2-T3, design §2).

This module is the CACHE SUBSTRATE for the per-piece regen path: it owns the
`fta_piece_cache` collection, the `ai_input_hash` fingerprints, and the tiny async
CRUD the dirty-block runner (Chunk D) will sit on top of. It does NOT call the AI,
it does NOT touch the tree, and it is NOT wired into `analyze_box` yet (Chunk D).

Three concepts, kept strictly apart:

  * THE KEY — the stable 5-tuple (analysis_id, top_event_id, component_id, piece_kind,
    piece_key) that locates ONE document. `piece_key` = the signal_id for an
    input_analysis green, "" for the component_error yellow and the node_gate.

  * THE FINGERPRINT (`ai_input_hash`, §2.2) — a sha256 over a canonical sorted JSON of
    the EXACT inputs that feed the AI for THAT piece. The two piece kinds hash
    DIFFERENT input sets — that is what makes the caches independent:
      - yellow (component_error): component NAME+type + its failure modes + a catalog
        hash + hazard_ctx + the CE prompt-version tag + FTA_MODEL. NAME IS HASHED
        (R2): a component rename busts the yellow and re-runs emit_component_error.
        An input/feeder/signal-catalog change does NOT appear here, so a yellow is a
        guaranteed hit on an input-only architecture change.
      - green (input_analysis): the CONSUMER component {name,type} + signal NAME + the
        RESOLVED feeder {id,name} + the EFFECTIVE per-call signal-fault catalog (the menu
        actually sent to the AI for THIS piece, D3.1 — NOT a module-import constant) +
        hazard_ctx + the IA prompt-version tag + FTA_MODEL. signal_name IS HASHED (R2): an
        input rename busts THIS green. The catalog is hashed as a sorted [{id,name}] (like
        the failure-mode list), so editing the DB signal-fault catalog (fta_signal_fault_
        catalog) busts every green computed against the old menu. The consumer component {name,type} is hashed too because
        emit_input_analysis SENDS the consumer component to the AI — so a consumer
        rename/retype also busts the green (review-found under-inclusion fix; the
        fingerprint hashes exactly the bytes the AI receives). A SIBLING signal on the
        same component never appears here (per-signal isolation), so adding/removing/
        renaming a sibling leaves this green a hit.
      - node_gate: the component {name,type} + the child set (has_component_error + the
        sorted input_signal_ids) + hazard_ctx + the NG prompt-version tag + FTA_MODEL.

  * THE user_dirty MARKER (§2.4) — STRICTLY SEPARATE from `ai_input_hash`. It records
    that a user edited the rendered node for this piece (FIT/DC, a VOTING/INHIBIT gate,
    a custom label). It NEVER affects the hit/miss decision — a hit is decided ONLY by
    (stored.ai_input_hash == recomputed hash AND stored.status == "ok"). user_dirty is
    read only by the splice/merge layer later. So a user edit never forces a re-call,
    and a real AI-input change never clears/sets user_dirty.

The prompt-version tags are sha256 of the actual system-prompt text imported from
generation.py, so editing a prompt busts every piece of that kind (D12 out-of-band
invalidation) without anyone remembering to bump a constant.

The async API takes a Motor-like db handle and uses only `find_one` (read) and
`update_one(..., upsert=True)` with `$set`/`$setOnInsert` (write) — exactly the slice
the in-memory FakeDB harness (test_regen_endpoints.py) implements, so the tests run
with no real Mongo and no AI. The collection is reached by attribute access
(`db.fta_piece_cache`), which both real Motor and the FakeDB harness support.
"""

import hashlib
import json
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.services.assemble import SIGNAL_FAULT_CATALOG
# The system prompts are the AI-input the per-piece tools send; hashing the real text
# means a prompt edit (Chunk A or later) automatically busts the matching caches.
from app.services.generation import (
    SYSTEM_PROMPT_CE,
    SYSTEM_PROMPT_IA,
    SYSTEM_PROMPT_NG,
)


# ── collection + piece-kind vocabulary ────────────────────────────────────────--
PIECE_CACHE_COLLECTION = "fta_piece_cache"

# piece_kind values (design §2.1 uses "input"; the P2-T3 task pins "input_analysis" —
# we use the task's spelling and expose the kinds as constants so callers never
# hardcode the literal). piece_key is the signal_id for an input_analysis green and ""
# for the component_error yellow + the node_gate (one per component).
KIND_COMPONENT_ERROR = "component_error"
KIND_INPUT_ANALYSIS = "input_analysis"
KIND_NODE_GATE = "node_gate"
PIECE_KINDS = (KIND_COMPONENT_ERROR, KIND_INPUT_ANALYSIS, KIND_NODE_GATE)

# status values stored on a cache row (design §2.1 / §6).
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


# ── canonical JSON + sha256 helpers ───────────────────────────────────────────--
def _canonical_json(obj) -> str:
    """A canonical, key-sorted, whitespace-free JSON string — the SAME bytes for the
    same logical content regardless of dict insertion order. This is the serialization
    every fingerprint hashes, so two structurally-equal fingerprints always digest to
    the same hex."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(obj) -> str:
    """sha256 hex of the canonical JSON of `obj` (a str is hashed as itself)."""
    text = obj if isinstance(obj, str) else _canonical_json(obj)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── stable version stamps folded into every fingerprint ───────────────────────--
# The prompt-version tags are a hash of the ACTUAL prompt text, so a prompt change
# busts the cache automatically (no manual version bump to forget). Computed once at
# import time — they are constants for a given deploy.
SYSTEM_PROMPT_CE_TAG = _sha(SYSTEM_PROMPT_CE)
SYSTEM_PROMPT_IA_TAG = _sha(SYSTEM_PROMPT_IA)
SYSTEM_PROMPT_NG_TAG = _sha(SYSTEM_PROMPT_NG)
# NOTE: there is intentionally NO module-level signal-fault-catalog hash. The green
# fingerprint hashes the EFFECTIVE per-call catalog (the menu actually sent to the AI for
# that piece, D3.1), threaded in by the caller — see input_analysis_fingerprint. Hashing a
# constant here would NOT bust a green when the DB catalog (fta_signal_fault_catalog) is
# edited, serving a stale green.


def _hazard_ctx_hash(hazard_ctx: Optional[dict]) -> str:
    """Hash the hazard context the AI sees (top_event + asil + scenario, §2.2). Only the
    three fields that actually feed the prompt are hashed, so an unrelated key on the
    dict never moves the fingerprint."""
    hz = hazard_ctx or {}
    return _sha({
        "top_event": hz.get("top_event"),
        "asil": hz.get("asil"),
        "scenario": hz.get("scenario"),
    })


def _sorted_modes(modes) -> list:
    """The failure-mode / catalog list reduced to a sorted [{id,name}] — order- and
    extra-field-independent, so the same modes always hash the same."""
    out = []
    for m in modes or []:
        out.append({"id": str(m.get("id", "")), "name": str(m.get("name", ""))})
    return sorted(out, key=lambda d: (d["id"], d["name"]))


# ── the cache key (the stable 5-tuple) ────────────────────────────────────────--
def make_key(analysis_id: str, top_event_id: str, component_id: str,
             piece_kind: str, piece_key: str = "") -> dict:
    """Build the 5-tuple key document that locates ONE cache row.

    piece_key = the signal_id for an input_analysis green; "" for the component_error
    yellow and the node_gate (one per component). Returned as the plain dict used both
    as the unique-index filter and as the $setOnInsert seed on upsert."""
    if piece_kind not in PIECE_KINDS:
        raise ValueError(f"unknown piece_kind {piece_kind!r}; expected one of {PIECE_KINDS}")
    return {
        "analysis_id": str(analysis_id),
        "top_event_id": str(top_event_id),
        "component_id": str(component_id),
        "piece_kind": piece_kind,
        "piece_key": str(piece_key or ""),
    }


# ── the ai_input_hash fingerprints (§2.2) — one pure function per kind ─────────--
def component_error_fingerprint(component: dict, component_failure_modes: list,
                                hazard_ctx: dict, catalog_hash: Optional[str] = None) -> str:
    """YELLOW fingerprint (component_error). Hashes the EXACT inputs emit_component_error
    sees: component NAME (R2 — a rename busts the yellow) + type + the sorted failure-mode
    {id,name} list + a catalog hash + the hazard context + the CE prompt-version tag +
    FTA_MODEL. Does NOT depend on any input/feeder/signal-catalog/sibling — so an
    input-only architecture change leaves the yellow a guaranteed hit."""
    fingerprint = {
        "piece": KIND_COMPONENT_ERROR,
        "component_id": str(component.get("id", "")),
        "component_name": str(component.get("name", "")),   # LOCKED R2: rename busts yellow
        "component_type": str(component.get("type", "")),
        "failure_modes": _sorted_modes(component_failure_modes),
        "catalog_hash": catalog_hash or _sha(_sorted_modes(component_failure_modes)),
        "hazard_ctx_hash": _hazard_ctx_hash(hazard_ctx),
        "system_prompt_hash": SYSTEM_PROMPT_CE_TAG,
        "fta_model": settings.FTA_MODEL,
    }
    return _sha(fingerprint)


def input_analysis_fingerprint(signal: dict, feeder: Optional[dict],
                               hazard_ctx: dict, component: dict,
                               signal_fault_modes: Optional[list] = None) -> str:
    """GREEN fingerprint (input_analysis). Hashes the EXACT inputs emit_input_analysis
    sees for ONE signal: signal NAME (R2 — a rename busts THIS green) + the RESOLVED
    feeder {id,name} + the EFFECTIVE signal-fault catalog + the hazard context + the IA
    prompt-version tag + FTA_MODEL — PLUS the CONSUMER component {name,type}.

    SIGNAL-FAULT CATALOG (D3.1): the catalog hashed is the EFFECTIVE per-call menu — the
    list emit_input_analysis actually sends to the AI for this piece, NOT a module-import
    constant. It is resolved as `signal_fault_modes` (the explicit arg) → the signal dict's
    `signal_fault_modes` → the hardcoded SIGNAL_FAULT_CATALOG, and hashed as a sorted
    [{id,name}] (mirroring _sorted_modes for failure modes). So once the DB catalog
    (fta_signal_fault_catalog) is edited to differ from the constant, this green busts and
    re-runs against the new menu — without this, a stale green computed against the OLD menu
    would be served (the dangerous under-inclusion direction) and the §5.4 oracle breaks.

    The consumer component is REQUIRED and hashed because emit_input_analysis sends the
    consumer `component:{id,name,type}` block to the AI (generation.py) and the IA prompt
    reasons about "ONE component and ONE of its input signals". So a consumer rename or
    type-change DOES change this green's AI input and MUST bust it — otherwise a stale
    green is served and the §5.4 oracle breaks, since full-regen re-feeds the new name/type.
    (`component` has no default so a caller can never silently drop it.)

    Per-signal isolation still holds: a SIBLING signal on the same component never appears
    here, so adding/removing/renaming a sibling does NOT move this green's hash. A feeder
    rename/repoint moves resolved_feeder_* and busts ONLY this one green. The signal_id is
    part of the cache KEY (not the fingerprint)."""
    feeder = feeder or {}
    comp = component or {}
    # The EFFECTIVE signal-fault menu for THIS piece, in the same precedence emit_input_analysis
    # uses: the explicit per-call catalog, else the one carried on the signal dict, else the
    # hardcoded default. Reduced to a sorted [{id,name}] so order/extra-field changes don't move
    # the hash but a real id/name edit (DB catalog divergence) does.
    catalog = signal_fault_modes
    if catalog is None:
        catalog = signal.get("signal_fault_modes")
    if catalog is None:
        catalog = SIGNAL_FAULT_CATALOG
    fingerprint = {
        "piece": KIND_INPUT_ANALYSIS,
        "component_id": str(comp.get("id", "")),
        "component_name": str(comp.get("name", "")),   # consumer name — sent to the AI, so hashed
        "component_type": str(comp.get("type", "")),   # consumer type — sent to the AI, so hashed
        "signal_id": str(signal.get("signal_id", "")),
        "signal_name": str(signal.get("signal_name", "")),   # LOCKED R2: rename busts this green
        "resolved_feeder_id": (str(feeder.get("id")) if feeder.get("id") is not None else None),
        "resolved_feeder_name": (str(feeder.get("name")) if feeder.get("name") is not None else None),
        "signal_fault_catalog": _sorted_modes(catalog),   # EFFECTIVE per-call menu (D3.1), not a constant
        "hazard_ctx_hash": _hazard_ctx_hash(hazard_ctx),
        "system_prompt_hash": SYSTEM_PROMPT_IA_TAG,
        "fta_model": settings.FTA_MODEL,
    }
    return _sha(fingerprint)


def node_gate_fingerprint(child_summary: dict, hazard_ctx: dict, component: dict) -> str:
    """node_gate fingerprint. Hashes the child SET — has_component_error +
    the SORTED input_signal_ids — plus the hazard context + the NG prompt-version tag +
    FTA_MODEL, PLUS the component {name,type}. The gate is re-derived only when the child
    set changes; the sort makes the digest independent of discovery order.

    The component {name,type} is REQUIRED and hashed because emit_node_gate sends the
    `component:{id,name,type}` block to the AI (generation.py), so a rename/retype changes
    its AI input and must bust it (same under-inclusion guard as the green). This is
    currently latent — §3 makes node_gate default-OR / not AI-cached — but the substrate
    must be correct before Chunk D/H ever caches an AI gate. (`component` has no default.)"""
    cs = child_summary or {}
    comp = component or {}
    fingerprint = {
        "piece": KIND_NODE_GATE,
        "component_id": str(comp.get("id", "")),
        "component_name": str(comp.get("name", "")),   # sent to the AI, so hashed
        "component_type": str(comp.get("type", "")),
        "has_component_error": bool(cs.get("has_component_error", False)),
        "input_signal_ids": sorted(str(s) for s in (cs.get("input_signal_ids") or [])),
        "hazard_ctx_hash": _hazard_ctx_hash(hazard_ctx),
        "system_prompt_hash": SYSTEM_PROMPT_NG_TAG,
        "fta_model": settings.FTA_MODEL,
    }
    return _sha(fingerprint)


def fingerprint_for(piece_kind: str, **inputs) -> str:
    """Dispatch helper → the right fingerprint function for `piece_kind`.

    component_error: component=, component_failure_modes=, hazard_ctx=, [catalog_hash=]
    input_analysis : signal=, feeder=, hazard_ctx=, component=, [signal_fault_modes=]
                     (component is the CONSUMER; signal_fault_modes is the EFFECTIVE per-call
                      catalog — it falls back to the signal dict / the constant if omitted)
    node_gate      : child_summary=, hazard_ctx=, component=

    `component` is REQUIRED for input_analysis + node_gate (KeyError if omitted) — it is
    part of the AI input for those pieces, so it must always be in the fingerprint.
    """
    if piece_kind == KIND_COMPONENT_ERROR:
        return component_error_fingerprint(
            inputs["component"], inputs.get("component_failure_modes"),
            inputs.get("hazard_ctx"), inputs.get("catalog_hash"),
        )
    if piece_kind == KIND_INPUT_ANALYSIS:
        return input_analysis_fingerprint(
            inputs["signal"], inputs.get("feeder"), inputs.get("hazard_ctx"),
            inputs["component"], inputs.get("signal_fault_modes"),
        )
    if piece_kind == KIND_NODE_GATE:
        return node_gate_fingerprint(
            inputs["child_summary"], inputs.get("hazard_ctx"), inputs["component"],
        )
    raise ValueError(f"unknown piece_kind {piece_kind!r}; expected one of {PIECE_KINDS}")


# ── async cache CRUD (take a Motor-like db handle) ────────────────────────────--
async def get_cached_piece(db, key: dict, ai_input_hash: str) -> Optional[dict]:
    """Return the stored `output` dict IFF a row exists at `key` whose
    `ai_input_hash` == the supplied fingerprint AND whose `status` == "ok"; else None
    (a miss).

    The hit decision is ONLY (hash match AND status ok). `user_dirty` is NEVER consulted
    here (§2.4) — it is read by the splice/merge layer later. A miss therefore occurs
    exactly when a hashed input changed (rename/feeder/prompt/model/catalog/hazard_ctx)
    or the prior attempt did not succeed."""
    doc = await getattr(db, PIECE_CACHE_COLLECTION).find_one(key)
    if doc is None:
        return None
    if doc.get("ai_input_hash") != ai_input_hash:
        return None
    if doc.get("status") != STATUS_OK:
        return None
    return doc.get("output")


async def put_piece(db, key: dict, ai_input_hash: str, output: Optional[dict],
                    status: str = STATUS_OK, model: Optional[str] = None) -> None:
    """Upsert ONE cache row at `key` with the recomputed fingerprint + the serialized
    piece output + status + model. Idempotent on the 5-tuple (unique index).

    `user_dirty` is preserved across writes (it is owned by the merge layer, not by an
    AI re-derive): it is seeded False ONLY on first insert ($setOnInsert) and is NEVER
    overwritten by $set here — so re-deriving a piece never clears a user-edit marker,
    keeping the marker STRICTLY SEPARATE from `ai_input_hash` (§2.4)."""
    now = datetime.now(timezone.utc)
    await getattr(db, PIECE_CACHE_COLLECTION).update_one(
        key,
        {
            "$set": {
                "ai_input_hash": ai_input_hash,
                "output": output,
                "status": status,
                "model": model if model is not None else settings.FTA_MODEL,
                "updated_at": now,
            },
            # user_dirty defaults False on first insert and is left untouched on update;
            # the key fields are seeded so a fresh upsert is a complete document.
            "$setOnInsert": {
                **key,
                "user_dirty": False,
                "created_at": now,
            },
        },
        upsert=True,
    )


async def set_user_dirty(db, key: dict, value: bool) -> None:
    """Set the `user_dirty` marker on the cache row at `key` (§2.4). STRICTLY SEPARATE
    from `ai_input_hash`: this touches ONLY `user_dirty` (and `updated_at`), never the
    fingerprint or the output — so marking a piece user-dirty can never look like an
    AI-input change, and never affects a later hit/miss decision. Upserts the row if it
    does not exist yet so the marker is not lost on an as-yet-uncached piece."""
    now = datetime.now(timezone.utc)
    await getattr(db, PIECE_CACHE_COLLECTION).update_one(
        key,
        {
            "$set": {"user_dirty": bool(value), "updated_at": now},
            "$setOnInsert": {**key, "created_at": now},
        },
        upsert=True,
    )
