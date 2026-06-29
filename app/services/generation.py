# app/services/generation.py

"""
Step 3-4 — fault-tree generation engine.

Per hazard: build the Step-1 graph, fire ONE AI call per component in the hazard's
upstream cone (in PARALLEL — boxes are independent given the graph), then assemble a
FaultTree deterministically from the graph + the per-box verdicts. Persist the raw
BoxAnalysis collection (`fta_box_analyses`) and the assembled tree (`fta_trees`).

The AI uses forced tool-use so the response is a guaranteed-shape structured object.
The assembler (`build_fault_tree`) is pure code — no AI, fully deterministic.
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

import anthropic
import networkx as nx

from app.config import settings
from app.services.arch_diff import arch_revision
from app.services.graph import build_graph
from app.services.regen import stamp_arch_revision

# The pure substrate (id helpers, deterministic assembler, merge/diff/integrity,
# the AI-output pydantic models, the signal-fault catalog, _gate, _feeder_of) lives
# in assemble.py so it can be imported WITHOUT the anthropic SDK. Re-export the names
# the rest of the codebase imports from here (e.g. generate.py keeps working).
from app.services.assemble import (  # noqa: F401  (re-exported)
    DEFAULT_FAILURE_MODES,
    SIGNAL_FAULT_CATALOG,
    BoxAnalysis,
    ComponentError,
    Gate,
    InputAnalysis,
    Propagation,
    Selected,
    SelfCorruption,
    _feeder_of,
    _gate,
    _slug,
    build_fault_tree,
    failure_modes_for,
)

_aclient = (
    anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    if settings.ANTHROPIC_API_KEY
    else None
)
_MAX_CONCURRENCY = 6


# ── holistic tool (Phase-1 fallback + parity oracle) ─────────────────────────--
_TOOL = {
    "name": "emit_fault_analysis",
    "description": "Return the structured fault analysis for this one component.",
    "input_schema": BoxAnalysis.model_json_schema(),
}

SYSTEM_PROMPT = """You are a fault-tree analysis (FTA) engine for automotive functional safety (ISO 26262).
You are given ONE component, the hazard we are explaining, the component's own failure modes, and for each
input signal the upstream feeder + a signal-fault catalog. Reason about THIS component only. Your job is
PRECISION, not recall: judge how plausibly each candidate cause produces THIS specific top event.

1. COMPONENT ERROR: for each mode in `component_failure_modes`, return it in applicable_failure_modes with a
   confidence in [0,1] for how plausibly THAT mode, on its own, makes this component contribute to the hazard.
   Reserve high scores (>= 0.85) for genuinely plausible direct contributors; do not pad. Use the provided ids
   for catalog selections. In ai_proposed, add any NOVEL component causes NOT in the catalog (each with a
   `label`, confidence, rationale), or leave it empty.
2. PER INPUT SIGNAL: (a) in self_corruption, score corruptions of the SIGNAL LINK itself (EMI/short/open/
   offset/stuck on the wire) from `signal_fault_modes`, and add NOVEL link corruptions in ai_proposed. Do NOT
   restate "the producer itself failed" here — that is handled by propagation (no double-count). (b) decide
   whether the problem can PROPAGATE from the upstream feeder (propagates = yes | no | uncertain).
3. GATES: choose the gate that reflects what is NEEDED for the contribution — OR (any one suffices),
   AND (several together), or PRIORITY_AND (a specific order). Use ONLY these three gate types. Set
   node_gate (combining component-error + the inputs) and every sub-gate.

Give every cause a one-line rationale. The confidence you assign is USED downstream (high renders live, low is
filed as a reviewable candidate), so score honestly. Always call the emit_fault_analysis tool."""


# ── per-piece tools + thin focused prompts (P2-T1, design §1.1) ──────────────--
# Each primitive REUSES an existing pydantic model as its tool input_schema, so the
# assembled BoxAnalysis is field-for-field equivalent to the holistic shape and
# build_fault_tree + every model stay UNCHANGED.

# YELLOW — component error. Depends ONLY on component {name,type}, its failure modes,
# and hazard_ctx. (An input/feeder/signal-catalog change does NOT affect it — §2.2.)
_TOOL_CE = {
    "name": "emit_component_error",
    "description": "Return the component-error analysis for this one component.",
    "input_schema": ComponentError.model_json_schema(),
}
SYSTEM_PROMPT_CE = """You are a fault-tree analysis (FTA) engine for automotive functional safety (ISO 26262).
You are given ONE component, the hazard we are explaining, and the component's OWN failure modes. Your job is
PRECISION, not recall: judge how PLAUSIBLY each candidate cause, on its own, produces THIS specific top event.

1. SCORE THE CATALOG. For each mode in `component_failure_modes`, return it in applicable_failure_modes with a
   confidence in [0,1] that expresses how plausibly THAT mode directly makes this component contribute to THIS
   top event. Reserve high scores (>= 0.85) for genuinely plausible direct contributors; give an implausible or
   only-loosely-related mode a low score. Do NOT inflate scores to "be safe" and do NOT pad the list — a wrong
   high score is worse than a low one (the analyst reviews everything below the cutoff). Use the provided ids
   only for these catalog selections.
2. PROPOSE NOVEL CAUSES. In ai_proposed, list any ADDITIONAL causes NOT in `component_failure_modes` that you
   believe could plausibly produce this top event, each with a short `label`, a confidence in [0,1], and a
   one-line rationale. Leave it empty if you have none. (Do not restate catalog modes here.)
3. GATE. Choose the component-error gate — OR (any one suffices), AND (several together), or PRIORITY_AND (a
   specific order). Use ONLY these three gate types.

Give every cause a one-line rationale. The confidence you assign is USED downstream (a high-confidence cause
renders live; a low one is filed as a reviewable candidate), so score honestly. Always call the
emit_component_error tool."""

# GREEN — one input signal. Depends ONLY on that signal + its resolved feeder + the
# signal-fault catalog + hazard_ctx (NOT on the component's own failure modes, NOT on
# sibling inputs — §2.2). One call per input.
_TOOL_IA = {
    "name": "emit_input_analysis",
    "description": "Return the fault analysis for ONE input signal of this component.",
    "input_schema": InputAnalysis.model_json_schema(),
}
SYSTEM_PROMPT_IA = """You are a fault-tree analysis (FTA) engine for automotive functional safety (ISO 26262).
You are given ONE input signal of ONE component and its full context: the CONSUMING component {name,type} that
reads the signal, the PRODUCING (upstream feeder) component {name,type} that drives it, the signal name, the
hazard we are explaining, and a signal-fault catalog. Reason about THIS one input link only. Your job is
PRECISION, not recall: judge how plausibly each candidate fault produces THIS specific top event.

SCOPE — internal signal corruption vs propagation (do NOT double-count):
  * self_corruption is for INTRINSIC corruption of the link/transmission itself between producer and consumer
    — EMI/noise on the wire, a short, an open/disconnect, a stuck/frozen line, an offset/drift introduced on
    the channel. These are faults of the SIGNAL PATH, independent of the producer being healthy.
  * The PRODUCER ITSELF failing (it computes/outputs the wrong value) is NOT a self_corruption fault — that is
    handled by PROPAGATION, which recurses into the producer's own component box. Do not restate "the producer
    failed" as a signal-internal fault; that would double-count it.

1. SCORE THE CATALOG. For each fault in `signal_fault_modes`, return it in applicable_signal_faults with a
   confidence in [0,1] for how plausibly THAT intrinsic link corruption contributes to THIS top event. Reserve
   high scores (>= 0.85) for genuinely plausible faults; score an implausible one low. Use the provided ids
   only for these catalog selections; do not pad the list.
2. PROPOSE NOVEL CAUSES. In ai_proposed, list any ADDITIONAL intrinsic-link corruptions NOT in
   `signal_fault_modes` that you believe could plausibly produce this top event, each with a short `label`, a
   confidence in [0,1], and a one-line rationale. Leave it empty if you have none.
3. PROPAGATION. Decide whether the problem can PROPAGATE from the upstream producer (propagates = yes | no |
   uncertain).
4. GATE. Choose the per-input gate — OR (any one suffices), AND (several together), or PRIORITY_AND (a specific
   order). Use ONLY these three gate types.

Give every cause a one-line rationale. The confidence you assign is USED downstream (high renders live, low is
filed as a reviewable candidate), so score honestly. Always call the emit_input_analysis tool."""

# node_gate — the only piece that sees yellow + greens together. Combines the
# component-error + per-input branches. Defaults deterministically to OR; the AI may
# only return OR | AND | PRIORITY_AND (a stray VOTING/INHIBIT is coerced away by
# _gate() at assembly — §3).
_TOOL_NG = {
    "name": "emit_node_gate",
    "description": "Return only the top gate combining the component-error + input branches.",
    "input_schema": Gate.model_json_schema(),
}
SYSTEM_PROMPT_NG = """You are a fault-tree analysis (FTA) engine for automotive functional safety (ISO 26262).
Given a component and the set of its child branches (the component-error branch + one branch per input
signal), return ONLY the gate that combines them: OR (any one branch suffices), AND (all branches needed),
or PRIORITY_AND (a specific order). Use ONLY these three gate types. Default to OR unless several branches
must clearly co-occur. Give confidence in [0,1] and a one-line rationale. Always call the
emit_node_gate tool."""


async def _call_tool(tool: dict, system: str, payload: dict, model_cls, max_tokens: int = 1024):
    """One forced-tool-use AI call → the validated pydantic object.

    Shared call shape behind every primitive (and the holistic fallback): same
    AsyncAnthropic client, model=settings.FTA_MODEL, forced single-tool choice,
    parse the tool_use block by name. Per design §1.2 each per-piece payload is a
    fraction of the holistic one, so max_tokens defaults low (~1024)."""
    if _aclient is None:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    tool_name = tool["name"]
    resp = await _aclient.messages.create(
        model=settings.FTA_MODEL,
        max_tokens=max_tokens,
        system=system,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool_name},
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
            return model_cls.model_validate(block.input)
    raise RuntimeError(f"AI did not return the {tool_name} tool call")


# ── the three per-piece primitives (independently importable/callable) ────────--
async def emit_component_error(component: dict, component_failure_modes: list,
                               hazard_ctx: dict) -> ComponentError:
    """YELLOW piece — select which of this component's OWN failure modes contribute
    to the hazard (forced tool-use → ComponentError). Depends ONLY on the component
    {id,name,type}, its failure modes, and hazard_ctx."""
    payload = {
        "component": {
            "id": component.get("id"),
            "name": component.get("name", component.get("id", "")),
            "type": component.get("type", ""),
        },
        "problem": f"contributes to the hazard: {hazard_ctx['top_event']}",
        "component_failure_modes": component_failure_modes,
        "hazard_context": hazard_ctx,
    }
    return await _call_tool(_TOOL_CE, SYSTEM_PROMPT_CE, payload, ComponentError)


async def emit_input_analysis(component: dict, input_signal: dict, hazard_ctx: dict) -> InputAnalysis:
    """ONE GREEN piece — for a SINGLE input signal: select its signal-fault modes +
    the propagation verdict from the resolved feeder (forced tool-use → InputAnalysis).
    Depends ONLY on that signal + its resolved feeder + the catalog + hazard_ctx.

    `input_signal` = {signal_id, signal_name, from_component_id, from_component_name,
    from_component_type, signal_fault_modes}. The CONSUMING component {id,name,type} is
    `component`; the PRODUCING (feeder) component {name,type} is the from_component_*
    fields (D3.3). The returned InputAnalysis.signal_id is stamped SERVER-SIDE from the
    given signal (it is required, and must never be trusted to the model)."""
    sig_id = input_signal["signal_id"]
    payload = {
        "component": {
            "id": component.get("id"),
            "name": component.get("name", component.get("id", "")),
            "type": component.get("type", ""),
        },
        "problem": f"contributes to the hazard: {hazard_ctx['top_event']}",
        "input": {
            "signal_id": sig_id,
            "signal_name": input_signal.get("signal_name", ""),
            # PRODUCING (feeder) component {name,type} — D3.3 enrichment so the IA
            # prompt sees both signal endpoints + their types.
            "from_component_id": input_signal.get("from_component_id"),
            "from_component_name": input_signal.get("from_component_name"),
            "from_component_type": input_signal.get("from_component_type"),
            "signal_fault_modes": input_signal.get("signal_fault_modes", SIGNAL_FAULT_CATALOG),
        },
        "hazard_context": hazard_ctx,
    }
    ia = await _call_tool(_TOOL_IA, SYSTEM_PROMPT_IA, payload, InputAnalysis)
    # signal_id is required + identity-bearing — set it from the request, do not trust
    # the model (the assembler keys the SIG/SINT/BE ids off it).
    ia.signal_id = sig_id
    return ia


async def emit_node_gate(component: dict, component_error: ComponentError,
                         inputs_analysis: list, hazard_ctx: dict) -> Gate:
    """node_gate piece — pick the gate combining the yellow + greens. Sees the child
    set only (which CE/SIGs exist), defaults deterministically to OR, and may emit
    AND/PRIORITY_AND only. This produces the AI gate SUGGESTION; the gate-non-clobber
    (never touch a user gate) is a later splice concern (§3)."""
    child_summary = {
        "has_component_error": bool(component_error.applicable_failure_modes),
        "input_signal_ids": [ia.signal_id for ia in inputs_analysis],
    }
    payload = {
        "component": {
            "id": component.get("id"),
            "name": component.get("name", component.get("id", "")),
            "type": component.get("type", ""),
        },
        "child_summary": child_summary,
        "hazard_context": hazard_ctx,
    }
    return await _call_tool(_TOOL_NG, SYSTEM_PROMPT_NG, payload, Gate)


def derive_node_gate(has_component_error: bool, input_signal_ids: list,
                     ai_gate: Optional[Gate] = None) -> Gate:
    """The node_gate POLICY (P2-T2, design §3) — a PURE function, no AI call.

    DEFAULT (ai_gate is None): return the deterministic, conservative {"type":"OR"}.
    For a safety tree OR is the safe top gate (any one child suffices) and is exactly
    what build_fault_tree already emits for an OR node_gate — so the default path pays
    ZERO node_gate AI calls. This is the SAME policy on both the full-regen
    (analyze_box) and the incremental paths, so the §5.4 oracle tree_diff(full,
    incremental) stays empty.

    AI MODE (ai_gate given, opt-in): run the AI gate through assemble._gate() so it can
    only become OR / AND / PRIORITY_AND — a stray VOTING/INHIBIT (a user-gate type the
    AI must NEVER emit) collapses to OR. If it coerces to AND or PRIORITY_AND, record
    the justifying child set (the children the AI claims must co-occur) on
    Gate.justifying_children so a reviewer can see why it is not OR. If it coerces back
    to OR, it is treated as the default (no justification recorded).

    This function only PRODUCES the OR/AI gate SUGGESTION. It NEVER touches or coerces a
    USER gate (VOTING/INHIBIT) — the "never overwrite a user gate" + gate-revert `~`
    diff row are SPLICE-time concerns (Chunk G, via merge_user_data's overlay)."""
    if ai_gate is None:
        return Gate(type="OR")

    coerced = _gate(ai_gate)  # -> {"type": OR|AND|PRIORITY_AND, ...}; VOTING/INHIBIT -> OR
    gate = Gate.model_validate(coerced)
    if gate.type in ("AND", "PRIORITY_AND"):
        justifying = ["component_error"] if has_component_error else []
        justifying.extend(input_signal_ids)
        gate.justifying_children = justifying
    return gate


# ── holistic fallback (single call) — retained verbatim ──────────────────────--
async def analyze_box_holistic(payload: dict) -> BoxAnalysis:
    """One AI call for one box → the validated BoxAnalysis (forced tool-use).

    The ORIGINAL single-call implementation, kept as the Phase-1 full-rebuild
    fallback + per-piece parity oracle. Anything depending on the one-shot path keeps
    working by calling this directly."""
    return await _call_tool(_TOOL, SYSTEM_PROMPT, payload, BoxAnalysis, max_tokens=4096)


def _mean_conf(component_error: ComponentError, inputs_analysis: list) -> float:
    """Overall confidence for the assembled box — mean of the component-error gate
    confidence and each input's gate confidence (a deterministic recomposition of the
    scalar the holistic call returns)."""
    confs = [component_error.gate.confidence]
    confs.extend(ia.gate.confidence for ia in inputs_analysis)
    return sum(confs) / len(confs) if confs else 0.7


async def analyze_box(payload: dict, use_gate_ai: bool = False) -> BoxAnalysis:
    """Per-piece composition (the default path) → the validated BoxAnalysis.

    Fires emit_component_error + one emit_input_analysis per input concurrently
    (asyncio.gather), then assembles the SAME BoxAnalysis the holistic call returns
    (component_error, inputs[InputAnalysis], node_gate). Field-for-field equivalent to
    the holistic shape, so build_fault_tree + every model stay UNTOUCHED.

    node_gate POLICY (P2-T2, §3): by DEFAULT node_gate = derive_node_gate(...) = OR,
    derived DETERMINISTICALLY with NO emit_node_gate AI round-trip — the conservative
    safe top gate for a safety tree, and exactly what build_fault_tree emits for an OR
    node_gate. This closes the Chunk-A reviewer minor (every box used to pay an extra
    node_gate AI call) and is the SAME policy the incremental path applies, so the §5.4
    oracle holds. `use_gate_ai=True` is the OPT-IN gate-AI mode (defaulted OFF, for a
    future gate-AI mode): it consults emit_node_gate and feeds that AI gate through
    derive_node_gate (which coerces to OR/AND/PRIORITY_AND only). emit_node_gate is kept
    available for that path — analyze_box_holistic still carries the holistic AI gate as
    a fallback.

    The holistic single-call path remains available as analyze_box_holistic."""
    comp = payload["component"]
    hz = payload["hazard_context"]

    ce_task = emit_component_error(comp, payload["component_failure_modes"], hz)
    ia_tasks = [
        emit_input_analysis(
            comp,
            {
                "signal_id": i["signal_id"],
                "signal_name": i.get("signal_name", ""),
                "from_component_id": i.get("from_component_id"),
                "from_component_name": i.get("from_component_name"),
                "signal_fault_modes": i.get("signal_fault_modes", SIGNAL_FAULT_CATALOG),
            },
            hz,
        )
        for i in payload.get("inputs", []) or []
    ]
    component_error, *input_analysis = await asyncio.gather(ce_task, *ia_tasks)

    has_component_error = bool(component_error.applicable_failure_modes)
    input_signal_ids = [ia.signal_id for ia in input_analysis]
    if use_gate_ai:
        ai_gate = await emit_node_gate(comp, component_error, input_analysis, hz)
        node_gate = derive_node_gate(has_component_error, input_signal_ids, ai_gate)
    else:
        node_gate = derive_node_gate(has_component_error, input_signal_ids)

    return BoxAnalysis(
        node_gate=node_gate,
        component_error=component_error,
        input_analysis=input_analysis,
        overall_confidence=_mean_conf(component_error, input_analysis),
        notes="",
    )


# ── graph helpers ───────────────────────────────────────────────────────────--
# _feeder_of lives in assemble.py (imported above) so the assembler and the
# payload builder share one implementation.


def build_box_payload(graph, comp_id, components_by_id, fm_by_comp, hazard_ctx,
                      signal_fault_catalog=None) -> dict:
    """Assemble the per-box AI payload from the architecture graph.

    `signal_fault_catalog` (D3.1) is the candidate signal-fault menu fed to each
    input's analysis. It defaults to the hardcoded SIGNAL_FAULT_CATALOG so existing
    callers (e.g. regen_service) are unchanged; `generate_for_top_event` passes the
    DB-backed catalog (`fta_signal_fault_catalog`, falling back to the same constant),
    so behavior is identical until the collection's contents diverge.

    Each input dict carries BOTH endpoints + their types (D3.3): the CONSUMING
    component is on the top-level `component`, and the PRODUCING (feeder) component's
    {name,type} is added here as from_component_name / from_component_type so the IA
    prompt can reason about the actual signal context."""
    catalog = signal_fault_catalog if signal_fault_catalog is not None else SIGNAL_FAULT_CATALOG
    c = components_by_id[comp_id]
    inputs = []
    for inp in c.get("inputs", []) or []:
        feeder = _feeder_of(graph, comp_id, inp.get("name"))
        feeder_comp = components_by_id.get(feeder, {}) if feeder else {}
        inputs.append({
            "signal_id": inp.get("id"),
            "signal_name": inp.get("name", ""),
            "from_component_id": feeder,
            "from_component_name": feeder_comp.get("name", "") if feeder else None,
            "from_component_type": feeder_comp.get("type", "") if feeder else None,
            "signal_fault_modes": catalog,
        })
    return {
        "component": {"id": comp_id, "name": c.get("name", comp_id), "type": c.get("type", "")},
        "problem": f"contributes to the hazard: {hazard_ctx['top_event']}",
        "component_failure_modes": fm_by_comp[comp_id],
        "inputs": inputs,
        "hazard_context": hazard_ctx,
    }


# ── deterministic assembler ─────────────────────────────────────────────────--
# build_fault_tree (and _gate) live in assemble.py and are imported/re-exported at
# the top of this module — keeping `from app.services.generation import
# build_fault_tree` working for generate.py while the implementation stays
# anthropic-free and unit-testable.


# ── orchestration ───────────────────────────────────────────────────────────--
# The FTA-OWNED signal-fault catalog collection (D3.1). Seeded by
# scripts/populate_signal_fault_catalog.py with the 8 dummy faults that equal the
# hardcoded SIGNAL_FAULT_CATALOG, so the runtime read is a zero-behavior-change
# cutover until the collection's contents are edited. No other service reads it.
SIGNAL_FAULT_CATALOG_COLLECTION = "fta_signal_fault_catalog"


async def _load_fm_catalog(db) -> Dict[str, list]:
    out: Dict[str, list] = {}
    async for d in db.component_types.find({}, {"typeName": 1, "failureModes": 1}):
        if d.get("typeName"):
            out[d["typeName"]] = d.get("failureModes") or []
    return out


async def _load_signal_fault_catalog(db) -> List[dict]:
    """Read the global signal-fault menu from `fta_signal_fault_catalog` (D3.1),
    reduced to the [{id,name}] shape the AI payload + assembler expect. FALLS BACK to
    the hardcoded SIGNAL_FAULT_CATALOG when the collection is absent/empty (fresh DB,
    or the seed script has not run), so generation never loses its candidate menu.
    Results are sorted by id for a deterministic payload."""
    out: List[dict] = []
    try:
        cursor = getattr(db, SIGNAL_FAULT_CATALOG_COLLECTION).find(
            {}, {"id": 1, "name": 1, "_id": 0}
        )
        async for d in cursor:
            fid = d.get("id")
            if fid:
                out.append({"id": str(fid), "name": str(d.get("name", ""))})
    except Exception:
        out = []
    out.sort(key=lambda m: m["id"])
    return out or [dict(m) for m in SIGNAL_FAULT_CATALOG]


async def generate_for_top_event(db, analysis: dict, components: List[dict], top_event: dict,
                                 box_analyzer=None) -> dict:
    """Generate + persist the fault tree for ONE hazardous event.

    Each box is analysed through the per-piece CACHE (cached_analyze_box) by default, so
    this first generate POPULATES fta_piece_cache — a later regenerate over an unchanged
    box is then a 0-AI cache hit and only boxes whose AI inputs moved re-run the AI.

    `box_analyzer` is injectable for tests (a fake that takes the build_box_payload dict).
    When None, the default cache-backed analyzer (cached_analyze_box bound to this db +
    analysis + top event) is used. The cache-backed path is deferred-imported here to keep
    cached_analyze.py's one-way import (it imports FROM generation, so generation must not
    import it at module load — no cycle)."""
    analysis_id = str(analysis["_id"])
    top_id = str(top_event["_id"])

    if box_analyzer is None:
        from app.services.cached_analyze import cached_analyze_box

        async def box_analyzer(payload):  # noqa: F811  (default cache-backed analyzer)
            return await cached_analyze_box(db, analysis_id, top_id, payload)
    components_by_id = {c["id"]: c for c in components}
    graph = build_graph(components)

    catalog_map = await _load_fm_catalog(db)
    fm_by_comp = {cid: failure_modes_for(components_by_id[cid], catalog_map) for cid in components_by_id}
    signal_fault_catalog = await _load_signal_fault_catalog(db)

    scenario = top_event.get("scenario") or {}
    hazard_ctx = {
        "top_event": top_event.get("hazardous_event") or "the hazard",
        "asil": top_event.get("asil") or "",
        "scenario": scenario.get("scenario") or scenario.get("type") or "",
    }

    # the upstream cone of all output components (everything that can reach a sink)
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    cone = set(sinks)
    for s in sinks:
        cone |= nx.ancestors(graph, s)
    if not cone:
        cone = set(graph.nodes)

    sem = asyncio.Semaphore(_MAX_CONCURRENCY)

    async def _one(cid):
        async with sem:
            try:
                ba = await box_analyzer(build_box_payload(
                    graph, cid, components_by_id, fm_by_comp, hazard_ctx, signal_fault_catalog))
                if not isinstance(ba, BoxAnalysis):
                    ba = BoxAnalysis.model_validate(ba)
                return cid, ba
            except Exception:
                return cid, None

    results = await asyncio.gather(*[_one(cid) for cid in cone])
    analyses = {cid: ba for cid, ba in results if ba is not None}

    # persist the raw BoxAnalysis collection (the "one big JSON")
    await db.fta_box_analyses.delete_many({"analysis_id": analysis_id, "top_event_id": top_id})
    docs = [
        {"analysis_id": analysis_id, "top_event_id": top_id, "component_id": cid, "analysis": ba.model_dump()}
        for cid, ba in analyses.items()
    ]
    if docs:
        await db.fta_box_analyses.insert_many(docs)

    # assemble + persist the tree (pure transform). Stamp the tree's provenance
    # arch revision at generation time so drift can be detected against later
    # architecture edits (regen.py owns the stamp convention).
    tree = build_fault_tree(top_event, graph, components_by_id, fm_by_comp, analyses)
    stamp_arch_revision(tree, components)
    now = datetime.now(timezone.utc)
    await db.fta_trees.update_one(
        {"analysis_id": analysis_id, "top_event_id": top_id},
        {
            "$set": {
                "analysis_id": analysis_id, "top_event_id": top_id, "project_id": analysis["project_id"],
                "tree": tree, "model": settings.FTA_MODEL, "node_count": len(tree["nodes"]),
                "boxes_analysed": len(analyses), "generated_at": now, "edited": False,
                # stamp the doc-level provenance revision too (mirrors the tree stamp),
                # so a stale-accept's rev guard and drift checks have a doc-level anchor.
                "built_against_arch_revision": arch_revision(components),
                # a (re)generation REPLACES the live tree, so any pending proposed
                # draft is stale — clear it.
                "draft": None,
            },
            # the live tree just changed, so the rev MUST advance: a reviewer holding a
            # draft against the old rev (or its old draft_id) will now fail the accept CAS.
            "$inc": {"rev": 1},
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
    await db.fta_top_events.update_one({"_id": top_event["_id"]}, {"$set": {"has_tree": True}})
    return tree
