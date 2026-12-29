from __future__ import annotations
import json
from pathlib import Path

ONTOLOGY_V3_PATH = Path(__file__).with_name("ontology_v3.yaml")


def _load_ontology_rules():
    import yaml
    with open(ONTOLOGY_V3_PATH, encoding="utf-8") as f:
        onto = yaml.safe_load(f)
    types_block = json.dumps(onto.get("entity_types", []), indent=2)
    clues_block = json.dumps(onto.get("clue_subtypes", []), indent=2)
    rules = "\n".join(f"- {r}" for r in onto.get("rules", []))
    return types_block, clues_block, rules


SYSTEM_PROMPT_V3 = """You extract entities for EvolveSPI ontology O(v3).
Output the core triple plus visible situational cues as JSON only.
Types: scene_type, person_object, action (required), situational_cue with clue_subtype
in {age, expression, gaze, gesture, mood}.
"""


def build_entity_extraction_prompt_v3(question: str, actions: list) -> str:
    types_block, clues_block, rules = _load_ontology_rules()
    lines = "\n".join(f"  action {a.get('id')}: {a.get('text')}" for a in (actions or []))
    return f"""Extract O(v3) entities.
[types]
{types_block}
[clue_subtype]
{clues_block}
[rules]
{rules}
[role]
{question}
[actions]
{lines}
JSON only.
"""
