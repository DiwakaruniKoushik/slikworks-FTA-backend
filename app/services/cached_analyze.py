# app/services/cached_analyze.py

"""
Cache-aware wrappers over the per-piece AI primitives (P2-T4 / Chunk D, design §2.3).

This is the ONLY entry point the dirty-block runner (Chunk F/H) calls to obtain a
per-piece AI result: each wrapper recomputes the piece's `ai_input_hash` fingerprint,
consults `fta_piece_cache`, and returns the cached output on a HIT (ZERO AI calls) or
calls the matching primitive on a MISS and stores the fresh output.

WHY A SEPARATE MODULE (import direction, no cycle):
  piece_cache.py imports the system-prompt TEXT from generation.py (to fold a prompt
  hash into every fingerprint), so generation.py must NOT import piece_cache. This
  module sits ON TOP of BOTH and imports one-way from each:
        generation.py  ──┐
                         ├──>  cached_analyze.py
        piece_cache.py ──┘
  generation.py never imports cached_analyze, so no import cycle is introduced.

THE HIT RULE (design §2.3, enforced by piece_cache.get_cached_piece):
  A cache hit skips the AI call IFF stored.ai_input_hash == recomputed ai_input_hash
  AND stored.status == "ok". `user_dirty` is IRRELEVANT to the hit/miss decision.

FINGERPRINT FIDELITY (the Chunk-C review lock):
  The inputs handed to each *_fingerprint MUST be EXACTLY the inputs the matching
  primitive sends to the AI — same `component`, same failure_modes / signal / feeder /
  hazard_ctx. The wrappers therefore pass the IDENTICAL objects to both the fingerprint
  and the primitive, so the cache key always reflects the real AI input. In particular
  the green fingerprint REQUIRES the CONSUMER `component` (Chunk C, R2 under-inclusion
  fix), and emit_input_analysis sends that same consumer component — so they match.

node_gate is NOT wrapped here: it defaults to deterministic OR (Chunk B,
derive_node_gate) and is NOT an AI/cached piece in the default path (design §3).

ON A MISS the primitive may raise — it is allowed to PROPAGATE (retry / keep-old-on-
failure is Chunk H). Because put_piece runs only AFTER the primitive returns, a raised
primitive NEVER writes a STATUS_OK row.
"""

import asyncio
from typing import Optional

from app.services.assemble import BoxAnalysis, ComponentError, InputAnalysis, SIGNAL_FAULT_CATALOG
from app.services.generation import (
    _mean_conf,
    derive_node_gate,
    emit_component_error,
    emit_input_analysis,
)
from app.services.piece_cache import (
    KIND_COMPONENT_ERROR,
    KIND_INPUT_ANALYSIS,
    STATUS_OK,
    component_error_fingerprint,
    get_cached_piece,
    input_analysis_fingerprint,
    make_key,
    put_piece,
)


async def cached_component_error(db, analysis_id: str, top_event_id: str,
                                 component: dict, component_failure_modes: list,
                                 hazard_ctx: dict,
                                 catalog_hash: Optional[str] = None) -> ComponentError:
    """YELLOW wrapper — return the component-error piece for ONE component, reusing the
    cache when its AI input is unchanged.

    HIT (stored hash == fp AND status ok): return ComponentError.model_validate(cached)
    with NO AI call. MISS: call emit_component_error, store the fresh output STATUS_OK,
    return it. The fingerprint hashes the SAME (component, failure_modes, hazard_ctx,
    catalog_hash) the primitive sends — so a component rename/retype/failure-mode change
    busts the yellow and an input-only change leaves it a guaranteed hit (§2.2)."""
    fp = component_error_fingerprint(component, component_failure_modes, hazard_ctx, catalog_hash)
    key = make_key(analysis_id, top_event_id, component["id"], KIND_COMPONENT_ERROR)

    cached = await get_cached_piece(db, key, fp)
    if cached is not None:
        return ComponentError.model_validate(cached)  # HIT — 0 AI calls

    # MISS — the primitive may raise; let it propagate (Chunk H owns retry/keep-old),
    # and because put_piece runs only after a successful return, a raise NEVER writes ok.
    ce = await emit_component_error(component, component_failure_modes, hazard_ctx)
    await put_piece(db, key, fp, ce.model_dump(), status=STATUS_OK)
    return ce


async def cached_input_analysis(db, analysis_id: str, top_event_id: str,
                                component: dict, input_signal: dict,
                                feeder: Optional[dict], hazard_ctx: dict) -> InputAnalysis:
    """GREEN wrapper — return the input-analysis piece for ONE input signal of ONE
    consumer component, reusing the cache when its AI input is unchanged.

    `input_signal` = {signal_id, signal_name, from_component_id, from_component_name,
    signal_fault_modes}; `feeder` = the RESOLVED upstream feeder {id,name}|None (supplied
    by the caller / dirty-block runner). The fingerprint is computed with the CONSUMER
    `component` (REQUIRED by Chunk C — emit_input_analysis sends it to the AI, so a
    consumer rename/retype must bust this green) AND the EFFECTIVE signal-fault catalog
    (`input_signal["signal_fault_modes"]`, D3.1 — the menu emit_input_analysis actually
    sends to the AI). Threading the catalog into the fingerprint means a DB-catalog edit
    (fta_signal_fault_catalog) busts this green instead of serving one computed against the
    old menu. The cache KEY carries the signal_id as its piece_key, so each signal is isolated.

    HIT: return InputAnalysis.model_validate(cached) with NO AI call. MISS: call
    emit_input_analysis (which stamps signal_id server-side), store STATUS_OK, return it.
    """
    fp = input_analysis_fingerprint(input_signal, feeder, hazard_ctx, component,
                                    input_signal.get("signal_fault_modes"))
    key = make_key(analysis_id, top_event_id, component["id"],
                   KIND_INPUT_ANALYSIS, input_signal["signal_id"])

    cached = await get_cached_piece(db, key, fp)
    if cached is not None:
        return InputAnalysis.model_validate(cached)  # HIT — 0 AI calls

    # MISS — primitive may raise (propagates; no ok row written on failure).
    # emit_input_analysis stamps ia.signal_id from input_signal["signal_id"] server-side.
    ia = await emit_input_analysis(component, input_signal, hazard_ctx)
    await put_piece(db, key, fp, ia.model_dump(), status=STATUS_OK)
    return ia


async def cached_analyze_box(db, analysis_id: str, top_event_id: str, payload: dict) -> BoxAnalysis:
    """Cache-backed equivalent of generation.analyze_box — the per-piece composition that
    POPULATES the cache on first generate and REUSES it on regenerate.

    Same shape + node_gate policy as analyze_box (the non-cached oracle): it fires the
    yellow (component_error) + one green (input_analysis) per input CONCURRENTLY, derives
    the deterministic OR node_gate, and assembles the SAME BoxAnalysis the holistic call
    returns — so the assembled tree is field-for-field equivalent and the §5.4
    full-vs-incremental oracle holds. The ONLY difference is that each piece goes through
    the per-piece CACHE: an UNCHANGED box (every fingerprint matches) is a 0-AI cache hit,
    and a box whose AI input moved (fingerprint changed) re-runs only the affected pieces.

    `payload` is exactly the dict build_box_payload produces:
        {component, problem, component_failure_modes, inputs:[{signal_id, signal_name,
         from_component_id, from_component_name, signal_fault_modes}], hazard_context}.

    FEEDER CONSISTENCY (Chunk-D carry-forward): build_box_payload sets each input's
    from_component_id/from_component_name via the SAME _feeder_of resolution it uses to
    populate the AI payload, and here `feeder` is derived from exactly those two fields —
    so the feeder HASHED by cached_input_analysis is the feeder the AI actually sees (no
    drift).

    CATALOG CONSISTENCY (D3.1): each input's `signal_fault_modes` is the EFFECTIVE per-call
    signal-fault menu build_box_payload put on the payload (the DB catalog from
    generation._load_signal_fault_catalog, or the hardcoded fallback). It is carried into
    input_signal here and HASHED by cached_input_analysis — so the menu the green fingerprint
    pins is exactly the menu the AI receives, and a DB-catalog edit busts the green.

    Concurrent cached_* calls touch DISTINCT cache keys (the yellow key has piece_kind
    component_error/piece_key ""; each green key carries its own signal_id), so the
    asyncio.gather is safe.
    """
    comp = payload["component"]
    hz = payload["hazard_context"]
    fms = payload["component_failure_modes"]
    inputs = payload.get("inputs", []) or []

    ce = await cached_component_error(db, analysis_id, top_event_id, comp, fms, hz)
    ias = await asyncio.gather(*[
        cached_input_analysis(
            db, analysis_id, top_event_id, comp,
            {
                "signal_id": i["signal_id"],
                "signal_name": i.get("signal_name", ""),
                "from_component_id": i.get("from_component_id"),
                "from_component_name": i.get("from_component_name"),
                "signal_fault_modes": i.get("signal_fault_modes", SIGNAL_FAULT_CATALOG),
            },
            {"id": i.get("from_component_id"), "name": i.get("from_component_name")},
            hz,
        )
        for i in inputs
    ])

    ng = derive_node_gate(bool(ce.applicable_failure_modes), [ia.signal_id for ia in ias])
    return BoxAnalysis(
        node_gate=ng,
        component_error=ce,
        input_analysis=list(ias),
        overall_confidence=_mean_conf(ce, ias),
        notes="",
    )
