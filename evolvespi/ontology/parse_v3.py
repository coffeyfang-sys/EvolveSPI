from __future__ import annotations

from graph_memory.entity_manager.schemas import VALID_CLUE_SUBTYPES, VALID_ENTITY_TYPES
from graph_memory.pipeline.entity_extraction.parse import (
    _NAME_MODIFIER_PREFIXES,
    _ACTION_OBJECT_SUFFIXES,
)
from graph_memory.pipeline.entity_extraction.parse_v2 import (
    _purify_action_name,
    _purify_scene_or_person,
    _GENERIC_ACTIONS,
)

def _norm_type_v3(raw: str) -> str | None:
    t = (raw or "").strip()
    if t in VALID_ENTITY_TYPES:
        return t
    mapping = {
        " ": "scene_type",
        " ": "person_object",
        " ": " ",
        " ": "situational_cue",
        " ": "situational_cue",
        "scene": "scene_type",
        "person": "person_object",
        "action": " ",
        "clue": "situational_cue",
    }
    return mapping.get(t)

def _norm_clue_subtype(raw: str) -> str | None:
    s = (raw or "").strip()
    if s in VALID_CLUE_SUBTYPES:
        return s
    return None

def _purify_clue_name(name: str) -> str:
    n = name.strip()
    for sep in (" ", "(", " ", "["):
        if sep in n:
            n = n.split(sep, 1)[0].strip()
    return n

def parse_entities_payload_v3(data: dict) -> list[dict]:
    raw_list = data.get("entities") or data.get("extracted") or []
    if not isinstance(raw_list, list):
        return []

    out: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        etype = _norm_type_v3(str(item.get("entity_type", "")))
        if not name or not etype:
            continue

        clue_subtype = ""
        if etype == "situational_cue":
            st = _norm_clue_subtype(str(item.get("clue_subtype", "")))
            if not st:
                continue
            clue_subtype = st
            name = _purify_clue_name(name)
            if len(name) < 2 or len(name) > 10:
                continue
        elif etype == " ":
            name = _purify_action_name(name)
            if len(name) < 4 or len(name) > 14:
                continue
        else:
            name = _purify_scene_or_person(name, etype)
            if len(name) > 16:
                continue

        key = (name, etype, clue_subtype)
        if key in seen:
            continue
        seen.add(key)

        row = {
            "name": name,
            "entity_type": etype,
            "description": "",
            "aliases": [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()],
            "eq_relevance": "",
        }
        if clue_subtype:
            row["clue_subtype"] = clue_subtype
        out.append(row)
    return out

def validate_extraction_v3(entities: list[dict], *, raw_entities: list[dict] | None = None) -> list[str]:
    warnings: list[str] = []
    types = {e["entity_type"] for e in entities}
    core = {"scene_type", "person_object", " "}
    clues = [e for e in entities if e["entity_type"] == "situational_cue"]

    if not types & core or types == {"situational_cue"}:
        warnings.append("   / /   situational_cue")
    if "scene_type" not in types:
        warnings.append(" scene_type ")
    if "person_object" not in types:
        warnings.append(" person_object ")
    if " " not in types:
        warnings.append("  v3   1   ")
    if not entities:
        warnings.append("entities  ")
    if len(clues) > 4:
        warnings.append(f"situational_cue  {len(clues)}>4 ")
    if len(entities) > 10:
        warnings.append(f"  {len(entities)}>10 ")

    if raw_entities:
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            for field in ("description", "eq_relevance"):
                val = str(item.get(field, "")).strip()
                if val:
                    warnings.append(f"  {item.get('name')}   {field}   ")

    for e in entities:
        if e["entity_type"] == " ":
            name = e["name"]
            if len(name) < 6:
                warnings.append(f"  {name}   <6   ")
            if len(name) > 12:
                warnings.append(f"  {name}   12    ")
            if name in _GENERIC_ACTIONS:
                warnings.append(f"  {name}  ")
        if e["entity_type"] == "situational_cue" and not e.get("clue_subtype"):
            warnings.append(f"situational_cue {e.get('name')}   clue_subtype")
    return warnings
