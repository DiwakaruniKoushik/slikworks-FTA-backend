# app/services/regen.py

"""
PURE regen orchestration core — NO anthropic, NO Mongo, NO endpoints, NO frontend.

This is the heart of the smart full-regen. It composes the Phase-0 substrate
(assemble.py, arch_diff.py, graph.py) into a single deterministic orchestration
step and reimplements NONE of build / merge / diff / arch_revision — it only wires
them together and stamps provenance.

The AI is INJECTED here: callers pass `analyses` (the per-component BoxAnalysis
map the AI would emit). compute_regen never calls analyze_box. The thin AI wrapper
that produces real analyses is a later layer that feeds this core, so this module
is pure + deterministic + testable with no API key.

Public surface:
  * compute_regen(top_event, components, fm_by_comp, analyses, current_tree)
        -> {draft, diff, merge_report, drift}
  * is_drifted(current_tree, components) -> bool
  * stamp_arch_revision(tree, components) -> tree

THE ARCH-REVISION STAMP CONVENTION (decided here, uniform across the feature):
A built tree carries its provenance arch hash at TWO places, mirroring how
merge_user_data already mirrors t_hours (TOP node + tree top-level):
  * tree["built_against_arch_revision"]                       — canonical location
  * tree["nodes"][top_event_id]["built_against_arch_revision"] — TOP-node mirror
build_fault_tree does NOT set this key; stamping is exclusively regen.py's job.
is_drifted reads the top-level key first, falling back to the TOP-node mirror, and
treats a tree with NEITHER (a never-built / first-time tree) as drifted.
"""

from typing import Dict, List, Optional

from app.services.assemble import build_fault_tree, merge_user_data, tree_diff
from app.services.graph import build_graph
from app.services.arch_diff import arch_revision

_STAMP_KEY = "built_against_arch_revision"


def stamp_arch_revision(tree: dict, components: List[dict]) -> dict:
    """Stamp `tree` with the arch_revision of `components` at the top level and
    mirror it onto the TOP node (when present). Mutates `tree` in place AND returns
    it (fluent). compute_regen only ever stamps the freshly-built draft it owns,
    never a caller-owned tree. Reads `components` only — pure w.r.t. it."""
    rev = arch_revision(components)
    tree[_STAMP_KEY] = rev
    top_id = tree.get("top_event_id")
    nodes = tree.get("nodes") or {}
    if top_id is not None and top_id in nodes:
        nodes[top_id][_STAMP_KEY] = rev
    return tree


def is_drifted(current_tree: Optional[dict], components: List[dict]) -> bool:
    """True iff `current_tree`'s stamped arch revision does not equal
    arch_revision(components). A None tree, or a tree with no stamp at either
    location (top-level absent AND TOP-node mirror absent), counts as drifted.
    Pure; does not mutate."""
    if current_tree is None:
        return True

    stamp = current_tree.get(_STAMP_KEY)
    if stamp is None:
        top_id = current_tree.get("top_event_id")
        nodes = current_tree.get("nodes") or {}
        if top_id is not None and top_id in nodes:
            stamp = nodes[top_id].get(_STAMP_KEY)

    if stamp is None:
        # never built / unstamped — counts as drifted.
        return True

    return stamp != arch_revision(components)


def compute_regen(top_event: dict, components: List[dict], fm_by_comp: dict,
                  analyses: dict, current_tree: Optional[dict]) -> dict:
    """Pure regen orchestration core.

    Builds a fresh deterministic tree from the (injected) analyses, merges the
    user's data from `current_tree` onto it by stable id, diffs old-vs-merged,
    stamps the draft against the current architecture, and reports whether the
    tree the caller HAD was stale relative to that architecture.

    Returns {draft, diff, merge_report, drift}:
      * draft        — the new tree (fresh on first build, else old⊕fresh merged),
                       stamped built_against_arch_revision = arch_revision(components),
                       with the merge-carried tree-root t_hours left intact.
      * diff         — tree_diff over OLD-vs-MERGED (everything 'added' on first build).
      * merge_report — Phase-0 merge_user_data report ({} on first build).
      * drift        — is_drifted(current_tree, components): whether the BEFORE-state
                       tree was stale relative to the architecture regen'd against.

    Deterministic. Does not mutate `components` or `current_tree`. Reuses the
    Phase-0 build / merge / diff / arch_revision functions verbatim.
    """
    # 1) graph + components_by_id (build_fault_tree takes them as separate args).
    graph = build_graph(components)
    components_by_id: Dict[str, dict] = {c["id"]: c for c in components}

    # 2) fresh deterministic tree — integrity-clean, every node provenance "ai".
    fresh = build_fault_tree(top_event, graph, components_by_id, fm_by_comp, analyses)

    # 3) drift reports the BEFORE state — compute it against the INPUT current_tree
    #    (before the draft is stamped to the new revision).
    drift = is_drifted(current_tree, components)

    # 4) branch on first-build vs merge.
    if current_tree is None:
        draft = fresh
        merge_report: dict = {}
        # "everything added" comes straight from the Phase-0 diff against an
        # empty-nodes old tree (tree_diff reads .get("nodes", {})).
        diff = tree_diff({"nodes": {}}, fresh)
    else:
        draft, merge_report = merge_user_data(current_tree, fresh)
        # diff is OLD-vs-MERGED so manual/re-homed nodes carried by the merge are
        # reflected and user-only edits are correctly NOT flagged changed.
        diff = tree_diff(current_tree, draft)

    # 5) stamp the draft against the architecture it was built against. This adds
    #    only scalar keys, so referential_integrity(draft) is unaffected.
    stamp_arch_revision(draft, components)

    # 6) t_hours is CARRIED, never computed — GUARDRAIL. On the merge branch
    #    merge_user_data already mirrored the old user t_hours onto both the TOP
    #    node and draft["t_hours"]; this is load-bearing for quantification, so we
    #    ASSERT the carry actually happened rather than merely documenting it. The
    #    old "user t_hours" is the current_tree's TOP-node value, falling back to
    #    its top-level (the same precedence merge_user_data reads it with). When the
    #    user never set a mission time (old_t is None) there is nothing to carry and
    #    the assertion is vacuous. On the None (first-build) branch there is no
    #    current_tree to carry from, so the guardrail does not apply.
    if current_tree is not None:
        old_top_id = current_tree.get("top_event_id")
        old_nodes = current_tree.get("nodes") or {}
        old_t = None
        if old_top_id is not None and old_top_id in old_nodes:
            old_t = old_nodes[old_top_id].get("t_hours")
        if old_t is None:
            old_t = current_tree.get("t_hours")
        if old_t is not None:
            top_id = draft.get("top_event_id")
            draft_top_t = None
            if top_id is not None:
                draft_top_t = (draft.get("nodes") or {}).get(top_id, {}).get("t_hours")
            assert draft_top_t == old_t, (
                "regen t_hours carry violated: draft TOP-node t_hours "
                f"{draft_top_t!r} != carried user t_hours {old_t!r}"
            )

    return {
        "draft": draft,
        "diff": diff,
        "merge_report": merge_report,
        "drift": drift,
    }
