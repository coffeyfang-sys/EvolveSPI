from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

OUTER = Path(__file__).resolve().parent
SHARED = OUTER / "shared"
HINTS_PATH = SHARED / "coordinator_hints.json"
SIGNOFF_PATH = SHARED / "coordinator_signoff.json"

REASON_CODES = (
    "ok",
    "incomplete_report",
    "protocol_violation",
    "quality",
    "other",
)

def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def build_norm_report(round_idx: int, ng_metrics: dict) -> dict[str, Any]:
    status = str(ng_metrics.get("status") or "")
    return {
        "schema": "cycle_report.v1",
        "phase": "norm_gen",
        "round": int(round_idx),
        "engine": "code",
        "complete": status == "done",
        "status": status or "unknown",
        "metrics": {
            "best_fitness": ng_metrics.get("best_fitness"),
            "inner_rounds": ng_metrics.get("inner_rounds"),
            "heldout": ng_metrics.get("heldout") or ng_metrics.get("val_fitness"),
            "error": (ng_metrics.get("error") or "")[:400],
        },
        "leader_task": (
            "  accept   reject "
            "accept=  gen_lib + retr "
            "reject=  Engine   reject   versions/rN "
        ),
        "forbidden": [
            "  Worker  ",
            "  retr_guidance.md  ",
            "  keep/tune/focus/revert",
            "    ",
        ],
    }

def build_inject_report(
    round_idx: int,
    *,
    re_metrics: dict,
    paths_test: dict,
    ng_metrics: dict | None = None,
    proposed_meta: dict | None = None,
) -> dict[str, Any]:
    status = str(re_metrics.get("status") or "")
    incomplete = bool(re_metrics.get("incomplete")) or status == "timeout"
    ranking = paths_test.get("ranking") or []
    if isinstance(ranking, list):
        ranking = ranking[:8]
    return {
        "schema": "cycle_report.v1",
        "phase": "inject_retr",
        "round": int(round_idx),
        "engine": "code",
        "complete": (status == "done") and not incomplete,
        "status": status or "unknown",
        "incomplete": incomplete,
        "retr": {
            "dev_macro_f1": re_metrics.get("dev_macro_f1"),
            "winner": re_metrics.get("winner"),
            "merged": re_metrics.get("merged"),
            "val_macro_f1": re_metrics.get("val_macro_f1"),
            "val_bm_f1": re_metrics.get("val_bm_f1"),
            "champion_ok": re_metrics.get("champion_ok"),
            "error": (re_metrics.get("error") or "")[:400],
        },
        "paths_test": {
            "n_test": paths_test.get("n_test"),
            "n_nonempty_recall": paths_test.get("n_nonempty_recall"),
            "bm_f1": paths_test.get("bm_f1"),
            "best_path_nonempty": paths_test.get("best_path_nonempty"),
            "best_f1_nonempty": paths_test.get("best_f1_nonempty"),
            "best_path_full": paths_test.get("best_path_full"),
            "best_f1_full": paths_test.get("best_f1_full"),
            "ranking": ranking,
        },
        "norm_ref": {
            "best_fitness": (ng_metrics or {}).get("best_fitness"),
        },
        "engine_proposed_meta": {
            "action": (proposed_meta or {}).get("action"),
            "reason": (proposed_meta or {}).get("reason"),
            "focus_paths": (proposed_meta or {}).get("focus_paths"),
            "revert_to_round": (proposed_meta or {}).get("revert_to_round"),
            "note": "  Engine       accept   Engine     action ",
        },
        "leader_task": (
            "  accept   reject "
            "accept=  Engine   proposed_meta "
            "reject=  best   revert/focus "
        ),
        "forbidden": [
            "  Worker  ",
            "  A1/A2/A3   merged",
            "  Engine   winner",
            "  val   val   Engine   incomplete ",
        ],
    }

def load_hints() -> list[dict]:
    if not HINTS_PATH.exists():
        return []
    try:
        raw = json.loads(HINTS_PATH.read_text("utf-8"))
    except Exception:
        return []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("hints"), list):
        return [x for x in raw["hints"] if isinstance(x, dict)]
    return []

def append_hint(*, target: str, message: str, edge: str = "", evidence: str = "",
                phase: str = "") -> dict:
    msg = (message or "").strip()
    if len(msg) > 200:
        raise ValueError("write_hint.message   200     guidance ")
    if not msg:
        raise ValueError("write_hint.message  ")
    if target not in ("norm_gen", "retr_evo"):
        raise ValueError("write_hint.target   norm_gen   retr_evo")
    rec = {
        "ts": _ts(),
        "phase": phase,
        "target": target,
        "edge": (edge or "").strip(),
        "message": msg,
        "evidence": (evidence or "").strip(),
    }
    hints = load_hints()
    hints.append(rec)
    hints = hints[-16:]
    SHARED.mkdir(parents=True, exist_ok=True)
    HINTS_PATH.write_text(json.dumps(hints, ensure_ascii=False, indent=2), "utf-8")
    return rec

def format_hints_text(target: str) -> str:
    """  Worker prompt     retr_guidance.md """
    items = [h for h in load_hints() if h.get("target") == target]
    if not items:
        return ""
    lines = [" Leader hint     guidance "]
    for h in items[-8:]:
        edge = h.get("edge") or "-"
        ev = h.get("evidence") or "-"
        lines.append(f"- [{edge}] {h.get('message')} (evidence={ev})")
    return "\n".join(lines)

def write_signoff(payload: dict) -> None:
    SHARED.mkdir(parents=True, exist_ok=True)
    rec = dict(payload)
    rec["ts"] = _ts()
    SIGNOFF_PATH.write_text(json.dumps(rec, ensure_ascii=False, indent=2), "utf-8")
