# app/services/arch_diff.py

"""
PURE architecture-diff substrate — NO AI, NO Mongo, NO endpoints, NO frontend.

This is the producer the regen feature keys off. Two public functions:

  * `arch_revision(components) -> str` — a STABLE content hash of the canonicalized
    component list. An unchanged architecture (even fully reordered) hashes to the
    SAME digest; any real change (add/remove/rename/retype a component, add/remove/
    rename a signal, add/remove/rewire a connection) hashes to a DIFFERENT digest.
  * `diff_architectures(prev, next) -> list[dict]` — a DETERMINISTIC, sorted, typed
    change-set: one change dict per atomic mutation, carrying enough info for a
    downstream per-change -> per-block mapper to act on.

PRECONDITION (TRUSTED, NOT VALIDATED): component ids are UNIQUE within an
architecture, and signal ids (inputs and outputs) are UNIQUE within a single
component. arch_revision and diff_architectures assume this and match by id; if a
caller supplies a duplicate component id (or a duplicate input/output id within one
component) the canonical `_by_id` / `_signals_by_id` maps keep only the
last-seen entry for that id, so the earlier duplicate is silently shadowed. The
upstream architecture editor (app/api/v1/architecture.py) guarantees uniqueness, so
this substrate does not re-validate it.

The component model (see app/api/v1/architecture.py + app/services/graph.py):
    component = {id, name="", type="", inputs:[{id,name}],
                 outputs:[{id,name,connectsTo:[componentId,...]}]}
Connections are PER-OUTPUT-SIGNAL edges derived from outputs[].connectsTo.
`connectsTo` may contain duplicates and ids that are not present in the component
set — a rewire to a deleted / typo'd component is still a real change the user must
see, so we do NOT silently drop unknown targets (unlike graph._edges, which filters
to known ids for *graph* construction).

These two functions agree exactly: arch_revision(prev) == arch_revision(next)
IFF diff_architectures(prev, next) == []. The hash includes precisely the fields
the diff enumerates (id, name, type, input ids/names, output ids/names, and the SET
of connectsTo targets per output) — nothing more, nothing less.

STDLIB ONLY (hashlib, json). Pure, deterministic, no mutation of inputs.
"""

import hashlib
import json
from typing import List


# ── canonicalization ──────────────────────────────────────────────────────────
def _canonical_components(components: List[dict]) -> List[dict]:
    """Return a NEW, fully-sorted, key-normalized component list.

    For each component, keep EXACTLY the identity-bearing fields:
        {id, name, type, inputs, outputs}
    with name/type coerced to str (default ""). inputs are [{id,name}] sorted by id;
    outputs are [{id,name,connectsTo}] sorted by id, where connectsTo is the SORTED
    set of stringified targets (so reorder/duplicate is a no-op, but a genuinely
    new/removed target is visible). Components are sorted by id.

    Deterministic, no mutation of the input. Shared by arch_revision and the
    component_added/removed snapshots.
    """
    canon: List[dict] = []
    for c in components or []:
        inputs = sorted(
            (
                {"id": str(i.get("id")), "name": str(i.get("name", ""))}
                for i in (c.get("inputs") or [])
            ),
            key=lambda d: d["id"],
        )
        outputs = sorted(
            (
                {
                    "id": str(o.get("id")),
                    "name": str(o.get("name", "")),
                    "connectsTo": sorted({str(t) for t in (o.get("connectsTo") or [])}),
                }
                for o in (c.get("outputs") or [])
            ),
            key=lambda d: d["id"],
        )
        canon.append({
            "id": str(c.get("id")),
            "name": str(c.get("name", "")),
            "type": str(c.get("type", "")),
            "inputs": inputs,
            "outputs": outputs,
        })
    canon.sort(key=lambda d: d["id"])
    return canon


def arch_revision(components: List[dict]) -> str:
    """STABLE sha256 hex digest of the canonicalized component list.

    Reordered components / inputs / outputs / connectsTo and dict-key order all
    yield the IDENTICAL digest. Any add/remove/rename/retype of a component,
    add/remove/rename of an input or output signal, or add/remove/rewire of a
    connection yields a DIFFERENT digest. Pure, deterministic, stdlib only.

    PRECONDITION: component ids are unique within `components`, and signal ids are
    unique within each component (see module docstring). Duplicate ids are not
    validated here and would be collapsed during canonicalization.
    """
    canon = _canonical_components(components)
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ── deterministic ordering of the change-set ──────────────────────────────────
def _sort_key(change: dict):
    """Total ordering key for a change dict. All values coerced to str so the
    heterogeneous change kinds sort together without TypeError, guaranteeing a
    byte-stable diff_architectures output."""
    return (
        str(change.get("kind", "")),
        str(change.get("component_id", "")),
        str(change.get("signal_id", "")),
        str(change.get("from", "")),
        str(change.get("to", "")),
        str(change.get("old_name", change.get("old_type", ""))),
        str(change.get("new_name", change.get("new_type", ""))),
    )


# ── per-component signal/connection helpers (operate on CANONICAL components) ──
def _by_id(canon_components: List[dict]) -> dict:
    return {c["id"]: c for c in canon_components}


def _signals_by_id(signal_list: List[dict]) -> dict:
    """{signal_id: {id, name, ...}} for a canonical inputs/outputs list."""
    return {s["id"]: s for s in signal_list}


# ── the typed change-set ──────────────────────────────────────────────────────
def diff_architectures(prev_components: List[dict], next_components: List[dict]) -> List[dict]:
    """DETERMINISTIC, sorted, typed change-set between two component lists.

    Matches components by id, inputs/outputs by id within a matched component, and
    connections by per-output connectsTo membership. PRECONDITION: this id-matching
    trusts that component ids are unique within each list, and that signal ids are
    unique within a component (see module docstring) — duplicate ids are not
    validated and would be collapsed in canonicalization. Emits one change dict per
    atomic mutation. Change kinds:

        component_added, component_removed, component_renamed, component_retyped,
        input_added, input_removed, input_renamed,
        output_added, output_removed, output_renamed,
        connection_added, connection_removed, connection_rewired

    Distinguishes rename/retype from add+remove via id-match on SURVIVING
    components. Collapses a 1->1 single-target output change into one
    connection_rewired (instead of an add+remove pair). Only surviving outputs get
    connection deltas — connections on an added/removed output are reported once via
    output_added/output_removed (no double-reporting).

    Returns [] for canonically-equal (including reordered) inputs. The list is
    sorted by _sort_key so output is reproducible regardless of dict iteration
    order. Pure, stdlib only.
    """
    prev_canon = _canonical_components(prev_components)
    next_canon = _canonical_components(next_components)
    prev_by_id = _by_id(prev_canon)
    next_by_id = _by_id(next_canon)

    changes: List[dict] = []

    prev_ids = set(prev_by_id)
    next_ids = set(next_by_id)

    # ── added / removed whole components (full canonical snapshot carried) ──
    for cid in sorted(next_ids - prev_ids):
        changes.append({
            "kind": "component_added",
            "component_id": cid,
            "component": next_by_id[cid],
        })
    for cid in sorted(prev_ids - next_ids):
        changes.append({
            "kind": "component_removed",
            "component_id": cid,
            "component": prev_by_id[cid],
        })

    # ── surviving components (id present in BOTH) ──
    for cid in sorted(prev_ids & next_ids):
        p = prev_by_id[cid]
        n = next_by_id[cid]

        # rename / retype
        if p["name"] != n["name"]:
            changes.append({
                "kind": "component_renamed",
                "component_id": cid,
                "old_name": p["name"],
                "new_name": n["name"],
            })
        if p["type"] != n["type"]:
            changes.append({
                "kind": "component_retyped",
                "component_id": cid,
                "old_type": p["type"],
                "new_type": n["type"],
            })

        # ── input signals (match by id) ──
        p_inputs = _signals_by_id(p["inputs"])
        n_inputs = _signals_by_id(n["inputs"])
        for sid in sorted(set(n_inputs) - set(p_inputs)):
            changes.append({
                "kind": "input_added",
                "component_id": cid,
                "signal_id": sid,
                "name": n_inputs[sid]["name"],
            })
        for sid in sorted(set(p_inputs) - set(n_inputs)):
            changes.append({
                "kind": "input_removed",
                "component_id": cid,
                "signal_id": sid,
                "name": p_inputs[sid]["name"],
            })
        for sid in sorted(set(p_inputs) & set(n_inputs)):
            if p_inputs[sid]["name"] != n_inputs[sid]["name"]:
                changes.append({
                    "kind": "input_renamed",
                    "component_id": cid,
                    "signal_id": sid,
                    "old_name": p_inputs[sid]["name"],
                    "new_name": n_inputs[sid]["name"],
                })

        # ── output signals (match by id) ──
        p_outputs = _signals_by_id(p["outputs"])
        n_outputs = _signals_by_id(n["outputs"])
        for sid in sorted(set(n_outputs) - set(p_outputs)):
            changes.append({
                "kind": "output_added",
                "component_id": cid,
                "signal_id": sid,
                "name": n_outputs[sid]["name"],
            })
        for sid in sorted(set(p_outputs) - set(n_outputs)):
            changes.append({
                "kind": "output_removed",
                "component_id": cid,
                "signal_id": sid,
                "name": p_outputs[sid]["name"],
            })
        for sid in sorted(set(p_outputs) & set(n_outputs)):
            po = p_outputs[sid]
            no = n_outputs[sid]
            if po["name"] != no["name"]:
                changes.append({
                    "kind": "output_renamed",
                    "component_id": cid,
                    "signal_id": sid,
                    "old_name": po["name"],
                    "new_name": no["name"],
                })

            # ── connections: per SURVIVING output, compare target sets ──
            prev_set = set(po["connectsTo"])  # already deduped+sorted in canon
            next_set = set(no["connectsTo"])
            if prev_set == next_set:
                continue
            added = next_set - prev_set
            removed = prev_set - next_set
            # 1 -> 1 single-target retarget collapses to a single rewire
            if len(prev_set) == 1 and len(next_set) == 1:
                changes.append({
                    "kind": "connection_rewired",
                    "component_id": cid,
                    "signal_id": sid,
                    "from": next(iter(prev_set)),
                    "to": next(iter(next_set)),
                })
            else:
                for to in sorted(added):
                    changes.append({
                        "kind": "connection_added",
                        "component_id": cid,
                        "signal_id": sid,
                        "to": to,
                    })
                for frm in sorted(removed):
                    changes.append({
                        "kind": "connection_removed",
                        "component_id": cid,
                        "signal_id": sid,
                        "from": frm,
                    })

    changes.sort(key=_sort_key)
    return changes
