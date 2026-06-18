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

from typing import Optional

from app.services.assemble import ComponentError, InputAnalysis
from app.services.generation import emit_component_error, emit_input_analysis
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
    consumer rename/retype must bust this green). The cache KEY carries the signal_id as
    its piece_key, so each signal is isolated.

    HIT: return InputAnalysis.model_validate(cached) with NO AI call. MISS: call
    emit_input_analysis (which stamps signal_id server-side), store STATUS_OK, return it.
    """
    fp = input_analysis_fingerprint(input_signal, feeder, hazard_ctx, component)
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
