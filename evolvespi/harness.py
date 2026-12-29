from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

OUTER = Path(__file__).resolve().parent
SHARED = OUTER / "shared"
META_PATH = SHARED / "meta_decision.json"
_FW = Path(os.environ["OUTER_FRAMEWORK_DIR"]) if (os.environ.get("OUTER_FRAMEWORK_DIR") or "").strip() else OUTER

def retr_backend() -> str:
    b = (os.environ.get("OUTER_RETR_BACKEND") or "").strip().lower()
    if b in ("gate", "retr_evo", "v1"):
        return "gate"
    return "v2"

def retr_evo_dir() -> Path:
    raw = (os.environ.get("RETR_EVO_SANDBOX_DIR") or "").strip()
    if raw:
        return Path(raw)
    if retr_backend() == "gate":
        return _FW / "sandboxes" / "retr_evo"
    return _FW / "sandboxes" / "retr_evo_v2"

def norm_gen_dir() -> Path:
    """norm_gen   NORM_GEN_SANDBOX_DIR     sandboxes/norm_gen """
    raw = (os.environ.get("NORM_GEN_SANDBOX_DIR") or "").strip()
    return Path(raw) if raw else (_FW / "sandboxes" / "norm_gen")

RETR_EVO_DIR = retr_evo_dir()
SHARED_BEST_CFG_V2 = SHARED / "current_best_config_v2.json"

def versions_dir() -> Path:
    """  versions/ held-out   OUTER_VERSIONS_DIR   r1–r6 """
    raw = (os.environ.get("OUTER_VERSIONS_DIR") or "").strip()
    return Path(raw) if raw else (OUTER / "versions")

def _copy_if(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return True

def snapshot_round(
    round_idx: int,
    *,
    ng_metrics: dict | None = None,
    re_metrics: dict | None = None,
    paths_test: dict | None = None,
    gen_out_dir: Path | None = None,
) -> Path:
    """①   versions/rN/   """
    slot = versions_dir() / f"r{int(round_idx)}"
    slot.mkdir(parents=True, exist_ok=True)
    ng_out = norm_gen_dir() / "output"
    re_out = RETR_EVO_DIR / "output"
    copied = {}
    for name, src in [
        ("best_prompts.py", ng_out / "best_prompts.py"),
        ("best_fitness.json", ng_out / "best_fitness.json"),
        ("norm_metrics.json", ng_out / "metrics.json"),
        ("retr_metrics.json", re_out / "metrics.json"),
        ("best_config.json", re_out / "best_config.json"),
        ("cycle_report.json", re_out / "cycle_report.json"),
        ("gold_gate_config.json", re_out / "gold_gate_config.json"),
        ("gate_path_specs.json", re_out / "gate_path_specs.json"),
        ("weight_loop_result.json", re_out / "weight_loop_result.json"),
    ]:
        copied[name] = _copy_if(src, slot / name)
    if SHARED_BEST_CFG_V2.exists():
        copied["current_best_config_v2.json"] = _copy_if(
            SHARED_BEST_CFG_V2, slot / "current_best_config_v2.json")

    pt = paths_test or {}
    latest_pt = SHARED / "paths_test_latest.json"
    if latest_pt.exists():
        _copy_if(latest_pt, slot / "paths_test_latest.json")
    (slot / "summary.json").write_text(
        json.dumps({
            "round": int(round_idx),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "copied": copied,
            "norm_gen": {
                "best_fitness": (ng_metrics or {}).get("best_fitness"),
                "inner_rounds": (ng_metrics or {}).get("inner_rounds"),
            },
            "retr_evo": {
                "status": (re_metrics or {}).get("status"),
                "dev_macro_f1": (re_metrics or {}).get("dev_macro_f1"),
                "val_macro_f1": (re_metrics or {}).get("val_macro_f1"),
                "val_lift": (re_metrics or {}).get("val_lift"),
                "winner": (re_metrics or {}).get("winner"),
                "champion_ok": (re_metrics or {}).get("champion_ok"),
                "best_round": (re_metrics or {}).get("best_round"),
                "incomplete": (re_metrics or {}).get("incomplete"),
            },
            "paths_test": {
                "best_path_nonempty": pt.get("best_path_nonempty"),
                "best_f1_nonempty": pt.get("best_f1_nonempty"),
                "best_path_full": pt.get("best_path_full"),
                "best_f1_full": pt.get("best_f1_full"),
                "bm_f1": pt.get("bm_f1"),
                "n_empty_recall": pt.get("n_empty_recall"),
                "n_test": pt.get("n_test"),
            },
            "gen_out_dir": str(gen_out_dir) if gen_out_dir else None,
            "rulers": {
                "config_select": "val_macro_f1",
                "progress_patience": "test_nonempty_f1",
                "dev_role": "mutation_tournament_only",
            },
            "coordinator_accepted": None,
        }, ensure_ascii=False, indent=2),
        "utf-8",
    )
    return slot

def current_pointer() -> int | None:
    p = versions_dir() / "CURRENT"
    if not p.exists():
        return None
    raw = (p.read_text("utf-8") or "").strip().lstrip("rR")
    try:
        return int(raw)
    except ValueError:
        return None

def mark_snapshot_signoff(round_idx: int, *, accepted: bool) -> None:
    """Coordinator-R   accepted   CURRENT   reject   CURRENT """
    slot = versions_dir() / f"r{int(round_idx)}"
    summary_p = slot / "summary.json"
    data = {}
    if summary_p.exists():
        try:
            data = json.loads(summary_p.read_text("utf-8"))
        except Exception:
            data = {"round": int(round_idx)}
    else:
        data = {"round": int(round_idx)}
    data["coordinator_accepted"] = bool(accepted)
    data["coordinator_signoff_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    slot.mkdir(parents=True, exist_ok=True)
    summary_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    if accepted:
        (versions_dir() / "CURRENT").write_text(f"r{int(round_idx)}\n", "utf-8")

def activate_version(round_idx: int) -> dict[str, Any]:
    """  versions/rN   live sandbox / shared revert   """
    slot = versions_dir() / f"r{int(round_idx)}"
    if not slot.exists():
        return {"ok": False, "error": f"missing {slot}"}
    ng_out = norm_gen_dir() / "output"
    re_out = RETR_EVO_DIR / "output"
    ng_out.mkdir(parents=True, exist_ok=True)
    re_out.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("best_prompts.py", ng_out / "best_prompts.py"),
        ("best_fitness.json", ng_out / "best_fitness.json"),
        ("best_config.json", re_out / "best_config.json"),
        ("cycle_report.json", re_out / "cycle_report.json"),
    ]
    done = []
    SHARED.mkdir(parents=True, exist_ok=True)
    for name, dst in mapping:
        src = slot / name
        if src.exists():
            shutil.copy2(src, dst)
            done.append(name)
            if name == "best_config.json":
                v2_src = slot / "current_best_config_v2.json"
                shutil.copy2(v2_src if v2_src.exists() else src, SHARED_BEST_CFG_V2)
    (versions_dir() / "CURRENT").write_text(f"r{int(round_idx)}\n", "utf-8")
    return {"ok": True, "activated": f"r{int(round_idx)}", "restored": done}

def _bm_delta_nonempty(pt: dict) -> float | None:
    bm = pt.get("bm_f1")
    ne = pt.get("best_f1_nonempty")
    if ne is None or bm is None:
        return None
    bm_ne = None
    for row in pt.get("ranking") or []:
        if row.get("path") in ("BM", "A0_bare"):
            bm_ne = row.get("nonempty_f1")
            if row.get("path") == "BM":
                break
    if bm_ne is None:
        bm_ne = bm
    try:
        return float(ne) - float(bm_ne)
    except (TypeError, ValueError):
        return None

def decide_meta(
    *,
    round_idx: int,
    paths_test: dict,
    re_metrics: dict,
    best_test_f1: float,
    no_improve: int,
    patience: int,
    history: list | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """⑥ Engine   meta   keep|tune|focus|revert|explore

    persist=False     meta_decision.json   Coordinator-R
    persist=True Leader accept     no_coordinator
    """
    test_f1 = paths_test.get("best_f1_nonempty")
    if test_f1 is None:
        test_f1 = paths_test.get("best_f1_full")
    try:
        test_f1_f = float(test_f1) if test_f1 is not None else None
    except (TypeError, ValueError):
        test_f1_f = None

    improved = (
        test_f1_f is not None
        and test_f1_f > float(best_test_f1) + 1e-6
        and float(best_test_f1) >= 0
    ) or (
        test_f1_f is not None and float(best_test_f1) < 0 and test_f1_f >= 0
    )

    d_bm = _bm_delta_nonempty(paths_test)
    champion_ok = bool(re_metrics.get("champion_ok", True))
    incomplete = bool(re_metrics.get("incomplete")) or re_metrics.get("status") == "timeout"
    focus_path = paths_test.get("best_path_nonempty") or paths_test.get("best_path_full")

    action = "tune"
    reason = []

    if incomplete:
        action = "tune"
        reason.append("retr incomplete/timeout → tune   ")
    elif improved:
        action = "keep"
        reason.append(f"test nonempty   {test_f1_f:.4f} > {best_test_f1:.4f}")
    elif no_improve + (0 if improved else 1) >= max(3, patience):
        action = "revert"
        reason.append(f" ≥{max(3, patience)} → revert  ")
    elif no_improve + (0 if improved else 1) >= 2:
        action = "focus"
        reason.append(f" ≥2 → focus   {focus_path}")
    elif d_bm is not None and d_bm < 0 and not champion_ok:
        action = "explore"
        reason.append(f"testΔBM={d_bm:.4f}<0   val champion_ok=False → explore")
    elif d_bm is not None and d_bm < 0:
        action = "explore"
        reason.append(f"test   BM   lift ({d_bm:.4f}) → explore")
    else:
        action = "tune"
        reason.append(" /  → tune   ")

    revert_to = None
    if action == "revert" and versions_dir().exists():
        best_r, best_v = None, -1.0
        for p in versions_dir().glob("r*/summary.json"):
            try:
                s = json.loads(p.read_text("utf-8"))
                v = s.get("paths_test", {}).get("best_f1_nonempty")
                if v is None:
                    continue
                if "coordinator_accepted" in s and s.get("coordinator_accepted") is not True:
                    continue
                v = float(v)
                if v > best_v:
                    best_v = v
                    best_r = s.get("round")
            except Exception:
                continue
        revert_to = best_r

    focus_paths = [focus_path] if action == "focus" and focus_path else []

    decision = {
        "round": int(round_idx),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "action": action,
        "reason": "; ".join(reason),
        "focus_paths": focus_paths,
        "revert_to_round": revert_to,
        "test_f1_nonempty": test_f1_f,
        "best_test_f1_before": best_test_f1,
        "delta_vs_bm_nonempty": d_bm,
        "champion_ok": champion_ok,
        "incomplete": incomplete,
        "no_improve": no_improve,
        "rulers": {
            "config_select": "val_macro_f1",
            "progress_patience": "test_nonempty_f1",
        },
        "persisted": bool(persist),
    }
    if persist:
        SHARED.mkdir(parents=True, exist_ok=True)
        META_PATH.write_text(json.dumps(decision, ensure_ascii=False, indent=2), "utf-8")
        hist_p = SHARED / "meta_decision_history.jsonl"
        with hist_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(decision, ensure_ascii=False) + "\n")
    return decision

def load_meta() -> dict:
    if not META_PATH.exists():
        return {}
    try:
        return json.loads(META_PATH.read_text("utf-8"))
    except Exception:
        return {}

_V2_FOCUS_ALIAS = {
    "A1": "pipeline",
    "A2": "pipeline",
    "A4_out": "A4_direct",
    "merged": "pipeline",
    "BM": "A0_bare",
}

def apply_meta_to_env(env: dict[str, str]) -> dict[str, str]:
    """  meta   sandbox env focus → RETR_EVO_PATHS   A1/A2   pipeline """
    m = load_meta()
    action = m.get("action")
    out = dict(env)
    if action == "focus" and m.get("focus_paths"):
        mapped = []
        for x in m["focus_paths"]:
            if not x:
                continue
            mapped.append(_V2_FOCUS_ALIAS.get(str(x), str(x)))
        mapped = [p for p in mapped if p in ("pipeline", "A3", "A4_direct", "A0_bare")]
        if mapped:
            out["RETR_EVO_PATHS"] = ",".join(mapped)
    elif action == "explore":
        out.pop("RETR_EVO_PATHS", None)
        out["RETR_EVO_EXPLORE"] = "1"
    if action == "tune":
        out["RETR_EVO_MUTATE_TEMP_SCALE"] = "0.7"
    return out
