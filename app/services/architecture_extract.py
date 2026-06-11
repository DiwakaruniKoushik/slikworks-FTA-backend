# app/services/architecture_extract.py

"""
AI first-pass extraction of a component architecture from an uploaded diagram image.

Mirrors the forced-tool-use pattern in generation.py. The model returns the
architecture BY NAME (it has no stable ids); `resolve_to_components` assigns
component + signal ids and maps `connects_to` names → component ids into the
ArchitecturePayload shape the rest of the FTA service already uses.
"""

from typing import List

import anthropic
from pydantic import BaseModel, Field

from app.config import settings

_aclient = (
    anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    if settings.ANTHROPIC_API_KEY
    else None
)


class ExtractedOutput(BaseModel):
    name: str = ""
    connects_to: List[str] = Field(default_factory=list)  # downstream component NAMES


class ExtractedComponent(BaseModel):
    name: str = ""
    type: str = ""  # should match one of the provided catalog typeNames
    inputs: List[str] = Field(default_factory=list)  # input signal names
    outputs: List[ExtractedOutput] = Field(default_factory=list)


class ExtractedArchitecture(BaseModel):
    components: List[ExtractedComponent] = Field(default_factory=list)


_EXTRACT_TOOL = {
    "name": "emit_architecture",
    "description": "Return the components, signals and connections read from the diagram.",
    "input_schema": ExtractedArchitecture.model_json_schema(),
}

SYSTEM_PROMPT = """You read a system-architecture / block diagram for an automotive or machinery
system and extract its structure for a Fault Tree Analysis tool.

For EVERY block/box in the diagram return:
- name: the box label, verbatim and unique.
- type: choose the single closest match from the provided component-type catalog (use the exact
  typeName string). If nothing fits, use "".
- inputs: the names of the signals/arrows coming INTO the box.
- outputs: each signal/arrow leaving the box, with `connects_to` = the names of the destination
  box(es) that arrow points to.

CRITICAL: when an output of box A feeds box B, the output's signal name MUST equal the matching
input name you list on box B (use one consistent name for the same wire) so the wiring connects.
Only use box names that you actually emit. Do not invent failure modes or hazards. Always call the
emit_architecture tool."""


async def extract_architecture(
    image_b64: str, media_type: str, type_names: List[str]
) -> ExtractedArchitecture:
    """One vision call → the structured architecture (forced tool-use)."""
    if _aclient is None:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    catalog = ", ".join(type_names) or "(none)"
    resp = await _aclient.messages.create(
        model=settings.FTA_MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[_EXTRACT_TOOL],
        tool_choice={"type": "tool", "name": "emit_architecture"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"Component-type catalog: {catalog}\n\nExtract the architecture.",
                    },
                ],
            }
        ],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "emit_architecture":
            return ExtractedArchitecture.model_validate(block.input)
    raise RuntimeError("AI did not return the emit_architecture tool call")


def resolve_to_components(
    extracted: ExtractedArchitecture, type_names: List[str]
) -> List[dict]:
    """Names → ids: assign component/signal ids, resolve connects_to, snap type to the catalog."""
    comps = [c for c in extracted.components if (c.name or "").strip()]
    ids = {c.name.strip().lower(): f"c{i + 1}" for i, c in enumerate(comps)}
    type_lookup = {t.lower(): t for t in type_names}
    out: List[dict] = []
    for i, c in enumerate(comps):
        cid = f"c{i + 1}"
        ctype = type_lookup.get((c.type or "").strip().lower(), "")
        inputs = [
            {"id": f"{cid}_in{j + 1}", "name": (n or "").strip()}
            for j, n in enumerate(c.inputs)
            if (n or "").strip()
        ]
        outputs = []
        for j, o in enumerate(c.outputs):
            targets = [
                ids[t.strip().lower()]
                for t in o.connects_to
                if t.strip().lower() in ids
            ]
            outputs.append(
                {
                    "id": f"{cid}_out{j + 1}",
                    "name": (o.name or "").strip(),
                    "connectsTo": targets,
                }
            )
        out.append(
            {
                "id": cid,
                "name": c.name.strip(),
                "type": ctype,
                "inputs": inputs,
                "outputs": outputs,
            }
        )
    return out
