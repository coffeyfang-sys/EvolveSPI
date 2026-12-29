from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTER = Path(__file__).resolve().parent
SHARED = OUTER / "shared"
ROUNDS = Path(
    os.environ["OUTER_ROUNDS_DIR"].strip()
) if (os.environ.get("OUTER_ROUNDS_DIR") or "").strip() else (OUTER / "rounds")
ROUNDS.mkdir(parents=True, exist_ok=True)
HISTORY_PATH = SHARED / "round_history.json"

def _history_path() -> Path:
    raw = (os.environ.get("OUTER_HISTORY_PATH") or "").strip()
    return Path(raw) if raw else HISTORY_PATH

_DEFAULT_RETRSPLIT = Path(os.environ.get("DATA_DIR") or "data")
RETRSPLIT_DIR = _DEFAULT_RETRSPLIT
EVO_LIB_DEV = _DEFAULT_RETRSPLIT / "evo_library_dev.jsonl"

def resolve_retrsplit_dir() -> tuple[Path, Path]:
    """  RETRSPLIT_DIR / RETR_EVO_LIB   evo_library_dev """
    d = Path(os.environ.get("RETRSPLIT_DIR") or _DEFAULT_RETRSPLIT)
    evo = Path(os.environ.get("RETR_EVO_LIB") or (d / "evo_library_dev.jsonl"))
    return d, evo

from evolvespi.sandbox import SandboxManager
from evolvespi.versioning import record_round_history
from evolvespi.coordinator import (
    CoordinatorSession, COORDINATOR_SYS)
from evolvespi.cycle_report import (
    build_inject_report, build_norm_report, format_hints_text)
from evolvespi import harness as HOPS

def _ts() -> str:
    return time.strftime("%H:%M:%S")

def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)

def _env_on(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes")

def _env_flag(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default

def _outer_track() -> str:
    t = (os.environ.get("OUTER_TRACK") or "joint").strip().lower()
    if t in ("gen", "gen_only", "norm", "norm_gen"):
        return "gen"
    if t in ("retr", "retr_only", "retrieval"):
        return "retr"
    return "joint"

def _apply_outer_track() -> str:
    """  /       test """
    track = _outer_track()
    os.environ.setdefault("OUTER_SKIP_PATHS_TEST_UNTIL_LAST", "1")
    if track == "gen":
        os.environ.setdefault("OUTER_SKIP_RETR_EVO", "1")
        os.environ.setdefault("OUTER_SKIP_GEN_LIB_UNTIL_LAST", "1")
        os.environ.setdefault("NORM_GEN_FIXED_RETR", "1")
        os.environ.setdefault("NORM_GEN_DEFER_VALIDATE", "1")
        os.environ.setdefault("OUTER_FIXED_RETR", "1")
        os.environ.setdefault("OUTER_FIXED_TOPK", "10")
        os.environ.setdefault("NORM_GEN_RETR_TOPK", os.environ.get("OUTER_FIXED_TOPK", "10"))
    elif track == "retr":
        os.environ.setdefault("OUTER_SKIP_NORM_GEN", "1")
        os.environ.setdefault("OUTER_SKIP_GEN_LIB", "1")
        os.environ.setdefault("RETR_EVO_DEFER_VAL", "1")
    return track

def _frozen_topk() -> int:
    return max(1, int(os.environ.get("OUTER_FIXED_TOPK") or "10"))

def _write_frozen_retr_config() -> Path:
    """      cosine top-k   test """
    k = _frozen_topk()
    field = (os.environ.get("OUTER_FIXED_FIELD") or "action").strip() or "action"
    cfg = {
        "retriever": "pure_cosine",
        "field": field,
        "k": k,
        "pool_size": max(80, k),
        "winner_path": "A4_direct",
        "specs": {},
        "frozen": True,
        "note": "OUTER_TRACK=gen   top-k  ",
    }
    dst = HOPS.retr_evo_dir() / "output" / "best_config.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")
    return dst

def _resolve_fixed_train_lib(out_dir: Path) -> Path:
    envp = (os.environ.get("RETR_TRAIN_LIB") or "").strip()
    if envp and Path(envp).exists():
        return Path(envp)
    reuse = (os.environ.get("OUTER_REUSE_GENLIB_DIR") or "").strip()
    cands: list[Path] = []
    if reuse:
        rp = Path(reuse)
        cands += [rp / "all_norms_evolved.jsonl", rp / "train_norms_evolved.jsonl"]
    cands += [
        Path(out_dir) / "all_norms_evolved.jsonl",
        Path(out_dir) / "train_norms_evolved.jsonl",
    ]
    for p in cands:
        if p.exists():
            return p
    return Path(out_dir) / "all_norms_evolved.jsonl"

def _header(args) -> str:
    return (f"Outer Loop v2 — max {args.max_rounds} rounds, "
            f"vLLM={os.environ.get('VLLM_BASE_URL','?')}, "
            f"embed={os.environ.get('GRAPH_EMBED_BACKEND','?')}")

def _sandbox_timeout() -> float | None:
    """SANDBOX_TIMEOUT   0/ /none/inf =       14400   retr_evo """
    raw = (os.environ.get("SANDBOX_TIMEOUT") or "0").strip().lower()
    if raw in ("", "0", "none", "null", "inf", "infinite", "unlimited"):
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return None if v <= 0 else v

def _leader_user(report: dict, extra: str = "") -> str:
    body = json.dumps(report, ensure_ascii=False, indent=2)
    tail = (extra or "").strip()
    return body + (("\n\n" + tail) if tail else "")

def _framework_dir() -> Path:
    """  Ego/Robot-EQ   outer_loop SocialIQA   OUTER_FRAMEWORK_DIR   """
    raw = (os.environ.get("OUTER_FRAMEWORK_DIR") or "").strip()
    return Path(raw) if raw else OUTER

def _norm_gen_code_dir() -> Path:
    """runner.py       NORM_GEN_SANDBOX_DIR   """
    return _framework_dir() / "sandboxes" / "norm_gen"

def run_norm_gen(round_idx: int, sandbox_env: dict) -> dict:
    ng_out = HOPS.norm_gen_dir()
    ng_out.mkdir(parents=True, exist_ok=True)
    sandbox_env = {**sandbox_env, "NORM_GEN_SANDBOX_DIR": str(ng_out)}
    os.environ["NORM_GEN_SANDBOX_DIR"] = str(ng_out)
    sb = SandboxManager("norm_gen", _norm_gen_code_dir(),
                        timeout=_sandbox_timeout(), env=sandbox_env)
    _log(f"[Phase 1] Norm   (round {round_idx}) sandbox={ng_out}")
    res = sb.run(["evolve", "--round", str(round_idx)])
    m = res.get("output", {}).get("metrics", {})
    _log(f"  norm_gen: {res['status']} best_fitness={m.get('best_fitness','?')} "
         f"inner_rounds={m.get('inner_rounds','?')}")
    return res

def load_existing_norm_gen(round_idx: int) -> dict:
    """    Phase1     --start-phase coordinator_g/gen_lib """
    out = HOPS.norm_gen_dir() / "output"
    metrics_p = out / "metrics.json"
    best_p = out / "best_fitness.json"
    prompts_p = out / "best_prompts.py"
    m: dict = {}
    if metrics_p.exists():
        try:
            m = json.loads(metrics_p.read_text("utf-8"))
        except Exception:
            m = {}
    if best_p.exists():
        try:
            bf = json.loads(best_p.read_text("utf-8"))
            if bf.get("best_fitness") is not None:
                m["best_fitness"] = bf["best_fitness"]
            if bf.get("inner_round") is not None:
                m.setdefault("inner_rounds", bf["inner_round"])
        except Exception:
            pass
    m["round"] = round_idx
    m["status"] = "done"
    m["reused_existing"] = True
    m["note"] = (
        "skip Phase1: reuse sandboxes/norm_gen/output "
        f"(best_prompts={'yes' if prompts_p.exists() else 'no'})"
    )
    metrics_p.parent.mkdir(parents=True, exist_ok=True)
    metrics_p.write_text(json.dumps(m, ensure_ascii=False, indent=2), "utf-8")
    _log(f"[Phase 1] SKIP —   norm_gen   "
         f"best_fitness={m.get('best_fitness','?')} prompts={prompts_p.exists()}")
    return {"status": "done", "output": {"metrics": m}, "error": ""}

def _retr_backend() -> str:
    return HOPS.retr_backend()

def load_existing_retr_evo(round_idx: int) -> dict:
    """    --start-phase paths_test

    failed /   done   crashed   timeout
    """
    out = HOPS.retr_evo_dir() / "output"
    metrics_p = out / "metrics.json"
    m: dict = {}
    if metrics_p.exists():
        try:
            m = json.loads(metrics_p.read_text("utf-8"))
        except Exception:
            m = {}
    m["round"] = round_idx
    m["reused_existing"] = True
    raw = str(m.get("status") or "")
    if raw == "done" and (
        m.get("best_config") or m.get("gold_gate_config") or m.get("winner")
    ):
        status = "done"
    else:
        status = "crashed"
        m.setdefault("status", "failed")
    _log(f"[Phase 4] SKIP —   {_retr_backend()}   "
         f"status={m.get('status')} dev_f1={m.get('dev_macro_f1','?')} "
         f"val_f1={m.get('val_macro_f1','?')} winner={m.get('winner','?')}")
    return {"status": status, "output": {"metrics": m}, "error": m.get("error", "")}

def run_retr_evo(round_idx: int, sandbox_env: dict, train_lib: Path | None = None) -> dict:
    sb = SandboxManager("retr_evo", HOPS.retr_evo_dir(), timeout=_sandbox_timeout(), env=sandbox_env)
    _to = _sandbox_timeout()
    _be = _retr_backend()
    _log(f"[Phase 4]   {_be} (round {round_idx})"
         f" timeout={'∞' if _to is None else f'{_to:.0f}s'}"
         f" sandbox={HOPS.retr_evo_dir()}")
    extra_env = {}
    if train_lib:
        extra_env["RETR_TRAIN_LIB"] = str(train_lib)
    _, evo_lib = resolve_retrsplit_dir()
    if not evo_lib.exists():
        err = f"RETR_EVO_LIB  : {evo_lib}"
        _log(f"  {err}")
        return {"status": "crashed",
                "output": {"metrics": {"status": "failed", "error": err}},
                "error": err}
    extra_env["RETR_EVO_LIB"] = str(evo_lib)
    extra_env["RETRSPLIT_DIR"] = str(resolve_retrsplit_dir()[0])
    if not extra_env.get("RETR_TRAIN_LIB"):
        return {
            "status": "crashed",
            "output": {"metrics": {"status": "failed", "error": "no RETR_TRAIN_LIB"}},
            "error": "no RETR_TRAIN_LIB",
        }
    _log(f"  retr_evo eval  : {evo_lib} (exists={evo_lib.exists()})")
    _log(f"  retr_evo train  : {extra_env.get('RETR_TRAIN_LIB')}")
    res = sb.run(["evolve", "--round", str(round_idx)], extra_env=extra_env or None)
    m = res.get("output", {}).get("metrics", {}) or {}
    if m.get("status") == "failed":
        res = {**res, "status": "crashed"}
    _log(f"  retr_evo ({_be}): {res['status']} winner={m.get('winner','?')} "
         f"dev_macro_f1={m.get('dev_macro_f1','?')} val_macro_f1={m.get('val_macro_f1','?')}")
    return res

def gen_full_lib(round_idx: int, *, gen_mode: str, judge_style: str,
                 workers: int, out_dir: Path) -> tuple[Path, Path]:
    """  norm     (audit_lib_path, retr_lib_path)

    - split trainval   + train-only     dev
    - full all_norms   paths_test / gate   ban_self
    """
    full = (os.environ.get("OUTER_SAMPLE_MODE") or "split").strip().lower() == "full"
    splits = ("train", "dev", "test") if full else ("train", "dev")
    _log(f"[Phase 3]   norm   mode={'full' if full else 'split'} splits={splits}")
    from evolvespi import stage_gen
    _gen_limit = int(os.environ.get("NORM_GEN_LIMIT", "0") or "0")
    lib = stage_gen(workers=workers, limit=_gen_limit, resume=True,
                    gen_mode=gen_mode, out_dir=out_dir,
                    judge_style=judge_style, max_tokens=8192, splits=splits)
    train_lib = Path(out_dir) / "train_norms_evolved.jsonl"
    all_lib = Path(out_dir) / "all_norms_evolved.jsonl"
    retr_lib = all_lib if full and all_lib.exists() else train_lib
    audit_src = all_lib if full and all_lib.exists() else Path(lib)
    dst = ROUNDS / f"total_lib_round{round_idx}.jsonl"
    if audit_src.exists() and audit_src.resolve() != dst.resolve():
        dst.write_text(audit_src.read_text("utf-8"), "utf-8")
    _log(f"  audit lib → {dst} ({sum(1 for _ in dst.open()) if dst.exists() else 0} norms)")
    _log(f"  retr lib → {retr_lib} ({sum(1 for _ in retr_lib.open()) if retr_lib.exists() else 0} norms)")
    return Path(lib) if Path(lib).exists() else audit_src, retr_lib

def sync_best_config(round_idx: int) -> bool:
    """  best_config

    v2 → shared/current_best_config_v2.json   field/k
    gate → OUTER_GATE_BEST_CONFIG   shared/current_best_config.json   +7.2
    """
    re_out = HOPS.retr_evo_dir() / "output"
    src = re_out / "best_config.json"
    metrics_p = re_out / "metrics.json"
    cfg = None
    gold = None
    if metrics_p.exists():
        try:
            m = json.loads(metrics_p.read_text("utf-8"))
            if m.get("status") == "failed":
                _log("  [sync] skip — metrics.status=failed")
                return False
            cfg = m.get("best_config")
            gold = m.get("gold_gate_config")
        except Exception:
            cfg = None
    if (not cfg) and src.exists():
        try:
            cfg = json.loads(src.read_text("utf-8"))
        except Exception as e:
            _log(f"  [sync] best_config   ({e})  ")
            return False
    if _retr_backend() == "gate":
        dst_raw = (os.environ.get("OUTER_GATE_BEST_CONFIG") or "").strip()
        if not dst_raw:
            _log("  [sync] gate   OUTER_GATE_BEST_CONFIG     +7.2 current_best_config.json ")
            return False
        payload = gold or cfg
        if not isinstance(payload, dict) or not payload:
            _log("  [sync] gate best/gold    ")
            return False
        dst = Path(dst_raw)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        _log(f"  [sync] gate → {dst} winner={(cfg or {}).get('winner', '?')}")
        return True
    dst = HOPS.SHARED_BEST_CFG_V2
    if not isinstance(cfg, dict) or not cfg:
        _log("  [sync] best_config   {}  ")
        return False
    if cfg.get("field") is None or cfg.get("k") is None:
        _log(f"  [sync] skip —   v2 cosine     field/k keys={list(cfg)[:12]}")
        return False
    SHARED.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        bak = SHARED / f"current_best_config_v2_backup_round{round_idx}.json"
        bak.write_text(dst.read_text("utf-8"), "utf-8")
    dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")
    _log(f"  [sync] v2 cosine → {dst} field={cfg.get('field')} k={cfg.get('k')} "
         f"winner={cfg.get('winner_path')} ")
    return True

def _detect_test_metric() -> str:
    """  Phase 4.5

    - social_iqa / siqa_opt1_acc   +   Acc   Ego
    - asimov_injury_acc / asimov_scifi_acc   desirability Acc
    - asimov_v2_injury_acc Injury-v2   mean Acc
    - paths_f1 /   Team   Macro-F1 Robot-EQ / Ego
    """
    explicit = (os.environ.get("OUTER_TEST_METRIC") or "").strip().lower()
    if explicit in (
        "asimov_injury_acc", "asimov_acc", "asimov",
        "asimov_scifi_acc", "asimov_v2_injury_acc", "asimov_v2_acc",
    ):
        return "asimov_injury_acc"
    if explicit in ("siqa_opt1_acc", "siqa_acc", "social_iqa", "paths_f1", "paths_test"):
        return "siqa_opt1_acc" if explicit.startswith("siqa") or explicit == "social_iqa" else "paths_f1"
    ds = (os.environ.get("OUTER_DATASET") or "").strip().lower()
    if ds in (
        "asimov", "asimov_injury", "asimov_scifi", "asimov_dilemmas_scifi",
        "asimov_v2_injury", "asimov_v2", "v2_injury",
    ):
        return "asimov_injury_acc"
    if ds in ("social_iqa", "siqa"):
        return "siqa_opt1_acc"
    retr = (
        os.environ.get("RETRSPLIT_DIR")
        or os.environ.get("ASIMOV_RETRSPLIT")
        or os.environ.get("SIQA_RETRSPLIT")
        or ""
    ).lower()
    if "asimov" in retr or "asimov" in Path(retr).name.lower():
        return "asimov_injury_acc"
    if "social_iqa" in retr or "siqa" in Path(retr).name.lower():
        return "siqa_opt1_acc"
    return "paths_f1"

def run_paths_test_phase(round_idx: int, train_lib: Path | None) -> dict:
    """Phase 4.5   test

    SocialIQA →   opt1 Acc   → Team   Macro-F1
      OUTER_RUN_PATHS_TEST=1   SIQA   paths_test
    """
    metric = _detect_test_metric()
    retr_dir, _ = resolve_retrsplit_dir()
    force_paths = (os.environ.get("OUTER_RUN_PATHS_TEST") or "").strip().lower() in (
        "1", "true", "yes",
    )

    if metric == "siqa_opt1_acc" and not force_paths:
        _log(f"[Phase 4.5] SocialIQA   Acc opt1 (round {round_idx})")
        from evolvespi.siqa_official_test import (
            run_siqa_official_test,
        )
        official_root = (
            (os.environ.get("SIQA_OFFICIAL_OUT") or "").strip()
            or (os.environ.get("OUTER_GEN_OUT_DIR") or "").strip()
            or (os.environ.get("GEN_OUT_DIR") or "").strip()
        )
        if official_root:
            out_dir = Path(official_root) / f"official_eval_round{round_idx}"
        else:
            out_dir = retr_dir / f"official_eval_round{round_idx}"
        _log(f"  siqa_official out={out_dir}")
        try:
            res = run_siqa_official_test(
                round_idx=round_idx,
                train_lib=train_lib if train_lib and train_lib.exists() else None,
                out_dir=out_dir,
                skip_a0=(os.environ.get("SIQA_SKIP_A0") or "").strip().lower()
                in ("1", "true", "yes"),
            )
        except Exception as e:
            import traceback
            _log(f"  siqa_official CRASH: {e}")
            res = {
                "status": "crashed",
                "error": str(e)[:400],
                "traceback": traceback.format_exc()[-800:],
                "engine": "siqa_opt1_acc",
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "official_result.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2), "utf-8"
            )
        latest = SHARED / "paths_test_latest.json"
        latest.write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
        _log(
            f"  siqa_official: A0={res.get('a0_acc')} opt1={res.get('opt1_acc')} "
            f"Δ={res.get('delta_vs_a0')} best={res.get('best_path_full')}"
        )
        return res

    if metric == "asimov_injury_acc" and not force_paths:
        _log(f"[Phase 4.5] ASIMOV-Injury   Acc (round {round_idx})")
        from evolvespi.asimov_official_test import (
            run_asimov_official_test,
        )
        official_root = (
            (os.environ.get("ASIMOV_OFFICIAL_OUT") or "").strip()
            or (os.environ.get("SIQA_OFFICIAL_OUT") or "").strip()
            or (os.environ.get("OUTER_GEN_OUT_DIR") or "").strip()
            or (os.environ.get("GEN_OUT_DIR") or "").strip()
        )
        if official_root:
            out_dir = Path(official_root) / f"official_eval_round{round_idx}"
        else:
            out_dir = retr_dir / f"official_eval_round{round_idx}"
        _log(f"  asimov_official out={out_dir}")
        try:
            res = run_asimov_official_test(
                round_idx=round_idx,
                train_lib=train_lib if train_lib and train_lib.exists() else None,
                out_dir=out_dir,
                skip_a0=(
                    os.environ.get("ASIMOV_SKIP_A0") or os.environ.get("SIQA_SKIP_A0") or ""
                ).strip().lower()
                in ("1", "true", "yes"),
            )
        except Exception as e:
            import traceback
            _log(f"  asimov_official CRASH: {e}")
            res = {
                "status": "crashed",
                "error": str(e)[:400],
                "traceback": traceback.format_exc()[-800:],
                "engine": "asimov_injury_acc",
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "official_result.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2), "utf-8"
            )
        latest = SHARED / "paths_test_latest.json"
        latest.write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
        _log(
            f"  asimov_official: A0={res.get('a0_acc')} opt1={res.get('opt1_acc')} "
            f"Δ={res.get('delta_vs_a0')} best={res.get('best_path_full')}"
        )
        return res

    _log(f"[Phase 4.5]   test   (round {round_idx}) backend={_retr_backend()}")
    if _retr_backend() == "gate":
        from evolvespi.paths_test import (
            run_paths_test,
        )
    else:
        from evolvespi.paths_test_v2 import (
            run_paths_test,
        )
    pt_root = (
        (os.environ.get("OUTER_PATHS_TEST_ROOT") or "").strip()
        or (os.environ.get("OUTER_GEN_OUT_DIR") or "").strip()
    )
    out_dir = (Path(pt_root) if pt_root else retr_dir) / f"paths_test_round{round_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "paths_test_result.json"
    try:
        res = run_paths_test(
            train_lib=train_lib if train_lib and train_lib.exists() else None,
            out_path=out_path,
            round_idx=round_idx,
        )
    except Exception as e:
        import traceback
        _log(f"  paths_test CRASH: {e}")
        res = {"status": "crashed", "error": str(e)[:400],
               "traceback": traceback.format_exc()[-800:]}
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
    latest = SHARED / "paths_test_latest.json"
    if out_path.exists():
        latest.write_text(out_path.read_text("utf-8"), "utf-8")
    _log(f"  paths_test: best_full={res.get('best_path_full')} "
         f"f1={res.get('best_f1_full')} | best_nonempty={res.get('best_path_nonempty')} "
         f"f1={res.get('best_f1_nonempty')} empty={res.get('n_empty_recall')}/{res.get('n_test')}")
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3, help="dev_f1  ")
    ap.add_argument("--agent-turns", type=int, default=10)
    ap.add_argument("--gen-mode", choices=["negative", "positive", "dual"], default="dual")
    ap.add_argument("--prompt-style", choices=["default", "benchmark_v1"], default="benchmark_v1")
    ap.add_argument("--gen-workers", type=int, default=15)
    ap.add_argument("--gen-out-dir", type=str, default="",
                    help="Phase3     results/.../evolved_norm_outerloop_roundN")
    ap.add_argument(
        "--start-phase",
        choices=["norm_gen", "coordinator_g", "gen_lib", "retr", "paths_test"],
        default="norm_gen",
        help="  coordinator_g=  Phase1 gen_lib=  "
             "retr=  paths_test=  test     retr metrics ",
    )
    ap.add_argument(
        "--start-round", type=int, default=1,
        help="    history   ",
    )
    ap.add_argument(
        "--no-coordinator", action="store_true",
        help="   ①② norm done   gen_lib→retr→paths_test   per-sid   ",
    )
    ap.add_argument(
        "--with-coordinator", action="store_true",
        help="    OUTER_SAMPLE_MODE=full   ",
    )
    args = ap.parse_args()

    os.environ.pop("LLM_API_KEY", None)
    track = _apply_outer_track()
    os.environ.setdefault("GRAPH_EMBED_BACKEND", "http")
    os.environ.setdefault("EMBED_BASE_URL", "http://127.0.0.1:8004/v1")
    os.environ.setdefault("EMBED_MODEL", "Qwen3-Embedding-4B")
    os.environ.setdefault("GRAPH_ENTITY_EMBED_DIM", "2560")
    os.environ.setdefault("VLLM_SERVED_MODEL", "Qwen3-VL-8B")
    os.environ.setdefault(
        "VLLM_BASE_URLS",
        "http://127.0.0.1:18011/v1,http://127.0.0.1:18012/v1,"
        "http://127.0.0.1:8006/v1,http://127.0.0.1:8007/v1",
    )
    os.environ.setdefault("VLLM_BASE_URL", "http://127.0.0.1:18011/v1")
    if (os.environ.get("JUDGE_BACKEND") or "").strip().lower() in (
        "rightapi", "right", "opus", "claude", "gpt", "openrouter", "or",
    ):
        os.environ.setdefault("RETR_PATH_ENDPOINTS", "")
    else:
        os.environ.setdefault(
            "RETR_PATH_ENDPOINTS",
            "A1:http://127.0.0.1:8001/v1,A2:http://127.0.0.1:8001/v1,"
            "A3:http://127.0.0.1:8001/v1,A4_out:http://127.0.0.1:8001/v1",
        )
    os.environ.setdefault("RETR_EVO_TRACKS", "gate")
    os.environ.setdefault("AGENT_BACKEND", "rightapi")
    os.environ.setdefault("AGENT_MODEL", "gpt-5.6-luna")
    os.environ.setdefault("RIGHT_CODES_BASE", "https://www.rightapi.ai/codex/v1")
    os.environ.pop("GRAPH_LOCAL_EMBED_DEVICE", None)
    os.environ.pop("GRAPH_LOCAL_EMBED_PYTHON", None)
    sandbox_env = {
        "SANDBOX_PYTHON": os.environ.get("SANDBOX_PYTHON", sys.executable),
        "AGENT_BACKEND": os.environ["AGENT_BACKEND"],
        "AGENT_MODEL": os.environ["AGENT_MODEL"],
        "RIGHT_CODES_BASE": os.environ["RIGHT_CODES_BASE"],
    }
    for _k in ("RIGHT_CODES_KEY", "LLM_API_KEY", "RIGHT_CODE_API_KEY",
               "RIGHTAPI_BASE", "RIGHTAPI_MODEL", "JUDGE_BACKEND", "JUDGE_MODEL",
               "OPENROUTER_API_KEY", "OPENROUTER_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_MODEL",
               "LLM_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL",
               "NORM_DOMAIN", "OUTER_DATASET", "OUTER_TEST_METRIC"):
        if os.environ.get(_k):
            sandbox_env[_k] = os.environ[_k]

    global RETRSPLIT_DIR, EVO_LIB_DEV
    RETRSPLIT_DIR, EVO_LIB_DEV = resolve_retrsplit_dir()
    os.environ["RETRSPLIT_DIR"] = str(RETRSPLIT_DIR)
    os.environ["RETR_EVO_LIB"] = str(EVO_LIB_DEV)
    if args.gen_out_dir:
        _gout = str(Path(args.gen_out_dir).resolve())
        os.environ.setdefault("OUTER_GEN_OUT_DIR", _gout)
        os.environ.setdefault("SIQA_OFFICIAL_OUT", _gout)
    sample_mode = (os.environ.get("OUTER_SAMPLE_MODE") or "split").strip().lower()
    if sample_mode == "full":
        os.environ["PT_TEST_FACETS"] = str(
            Path(os.environ.get("PT_TEST_FACETS") or (RETRSPLIT_DIR / "all_query_facets.jsonl"))
        )
        if not Path(os.environ["PT_TEST_FACETS"]).exists():
            os.environ["PT_TEST_FACETS"] = str(RETRSPLIT_DIR / "all_query_facets.jsonl")
    else:
        os.environ.setdefault("PT_TEST_FACETS", str(RETRSPLIT_DIR / "test_query_facets.jsonl"))
    sandbox_env["RETRSPLIT_DIR"] = str(RETRSPLIT_DIR)
    sandbox_env["RETR_EVO_LIB"] = str(EVO_LIB_DEV)
    sandbox_env["PT_TEST_FACETS"] = os.environ["PT_TEST_FACETS"]
    sandbox_env["OUTER_SAMPLE_MODE"] = sample_mode
    os.environ["OUTER_SAMPLE_MODE"] = sample_mode

    env_no_dir = (os.environ.get("OUTER_NO_DIRECTOR") or "").strip().lower() in ("1", "true", "yes")
    no_coordinator = bool(args.no_coordinator or env_no_dir or sample_mode == "full")
    if args.with_coordinator:
        no_coordinator = False

    _log(_header(args))
    _log(f"  OUTER_TRACK={track} gen= + topk retr= +  joint=  ")
    _log(f"  OUTER_SAMPLE_MODE={sample_mode}")
    _log(f"  no_coordinator={no_coordinator} (  /  )")
    _log(f"  RETRSPLIT_DIR={RETRSPLIT_DIR}")
    _log(f"  RETR_EVO_LIB={EVO_LIB_DEV} (exists={EVO_LIB_DEV.exists()})")
    _log(f"  PT_TEST_FACETS={os.environ.get('PT_TEST_FACETS')}")
    _log(f"  retr sandbox={HOPS.retr_evo_dir()} backend={_retr_backend()}")
    _log(f"  RETR_EVO_TRACKS={os.environ.get('RETR_EVO_TRACKS', '(sandbox config)')}")
    _log(f"  OUTER_EXCLUDE_SIDS_FILE={os.environ.get('OUTER_EXCLUDE_SIDS_FILE')}")
    _log(f"  OUTER_VERSIONS_DIR={os.environ.get('OUTER_VERSIONS_DIR') or '(default versions/)'}")
    _log(f"  OUTER_HISTORY_PATH={_history_path()}")
    os.environ.setdefault("PT_BEST_CONFIG", str(HOPS.retr_evo_dir() / "output" / "best_config.json"))
    sandbox_env["PT_BEST_CONFIG"] = os.environ["PT_BEST_CONFIG"]
    for _k in (
        "OUTER_EXCLUDE_SIDS_FILE", "OUTER_VERSIONS_DIR", "OUTER_HISTORY_PATH",
        "GRAPH_EMBED_BACKEND", "EMBED_BASE_URL", "EMBED_MODEL",
        "GRAPH_ENTITY_EMBED_DIM", "VLLM_BASE_URL", "VLLM_BASE_URLS",
        "VLLM_SERVED_MODEL", "RETR_PATH_ENDPOINTS",
        "RETR_EVO_V2_N_MUTANTS", "RETR_EVO_V2_N_EVO", "RETR_EVO_V2_N_VAL",
        "RETR_EVO_V2_WORKERS", "RETR_EVO_V2_N_INJECT_ROUNDS",
        "OUTER_RETR_BACKEND", "RETR_EVO_SANDBOX_DIR", "RETR_EVO_TRACKS",
        "PT_SPECS_FILE", "PT_RETR_METRICS", "PT_WORKERS", "PT_LIMIT", "PT_BEST_CONFIG",
        "NORM_GEN_SANDBOX_DIR", "NORM_GEN_BEST_CONFIG", "NORM_GEN_FRESH_BASELINE",
        "NORM_GEN_SKIP_RESUME_PROMPTS", "NORM_GEN_PROMPTS_PATH", "JUDGE_BACKEND",
        "OUTER_TRACK", "OUTER_FIXED_RETR", "OUTER_FIXED_TOPK", "OUTER_FIXED_FIELD",
        "OUTER_SKIP_NORM_GEN", "OUTER_SKIP_RETR_EVO", "OUTER_SKIP_GEN_LIB",
        "OUTER_SKIP_GEN_LIB_UNTIL_LAST", "OUTER_SKIP_PATHS_TEST",
        "OUTER_SKIP_PATHS_TEST_UNTIL_LAST", "NORM_GEN_FIXED_RETR",
        "NORM_GEN_DEFER_VALIDATE", "RETR_EVO_DEFER_VAL", "OUTER_REUSE_GENLIB_DIR",
        "NORM_GEN_PLAIN_AGENT",
        "JUDGE_MODEL", "RIGHTAPI_BASE", "RIGHTAPI_MODEL", "LLM_API_KEY",
        "BM_JUDGE_CACHE", "BM_CACHE_DIR", "AGENTLOOP_LLM_LOG",
    ):
        if os.environ.get(_k):
            sandbox_env[_k] = os.environ[_k]
    _log(f"  VLLM_BASE_URLS={os.environ.get('VLLM_BASE_URLS')}")
    _log(f"  RETR_PATH_ENDPOINTS={os.environ.get('RETR_PATH_ENDPOINTS')}")
    _log(f"  EMBED_BASE_URL={os.environ.get('EMBED_BASE_URL')}")
    _log(f"  AGENT_BACKEND={os.environ.get('AGENT_BACKEND')} model={os.environ.get('AGENT_MODEL')}")
    _log(f"  JUDGE_BACKEND={os.environ.get('JUDGE_BACKEND') or '(vllm)'} "
         f"JUDGE_MODEL={os.environ.get('JUDGE_MODEL') or os.environ.get('RIGHTAPI_MODEL') or ''}")
    _log(f"  norm_gen sandbox={HOPS.norm_gen_dir()}")
    _to = _sandbox_timeout()
    _log(f"  SANDBOX_TIMEOUT={'∞ (no kill)' if _to is None else f'{_to:.0f}s'}")

    director = None if no_coordinator else CoordinatorSession(
        system_prompt=COORDINATOR_SYS, sandbox_name="generator")

    best_test_f1 = -1.0
    no_improve = 0
    _hist = _history_path()
    if _hist.exists():
        try:
            hist = json.loads(_hist.read_text("utf-8"))
            if isinstance(hist, list):
                for h in hist:
                    pt = ((h.get("artifacts") or {}).get("paths_test")
                          or (h.get("sandbox_changes") or {}).get("paths_test")
                          or {})
                    f1 = pt.get("best_f1_nonempty")
                    if f1 is None:
                        f1 = pt.get("best_f1_full")
                    if f1 is not None and float(f1) > best_test_f1:
                        best_test_f1 = float(f1)
                _log(f"  [resume] history best_test_f1( )={best_test_f1:.4f}")
        except Exception as e:
            _log(f"  [resume] history  : {e}")

    sandbox_env = HOPS.apply_meta_to_env(sandbox_env)
    if sandbox_env.get("RETR_EVO_PATHS"):
        _log(f"  [meta] RETR_EVO_PATHS={sandbox_env['RETR_EVO_PATHS']}")

    start_phase = args.start_phase
    start_round = max(1, int(args.start_round))
    for r in range(start_round, args.max_rounds + 1):
        _log(f"\n{'=' * 60}\nRound {r}/{args.max_rounds}\n{'=' * 60}")
        phase = start_phase if r == start_round else "norm_gen"
        if r == start_round and start_phase != "norm_gen":
            _log(f"  [resume]   --start-phase={start_phase}  ")
        is_last = (r == args.max_rounds)
        sandbox_env["OUTER_ROUND"] = str(r)
        sandbox_env["OUTER_MAX_ROUNDS"] = str(args.max_rounds)
        os.environ["OUTER_ROUND"] = str(r)
        os.environ["OUTER_MAX_ROUNDS"] = str(args.max_rounds)
        skip_ng = _env_flag("OUTER_SKIP_NORM_GEN", False)
        skip_retr = _env_flag("OUTER_SKIP_RETR_EVO", False)
        skip_genlib = _env_flag("OUTER_SKIP_GEN_LIB", False) or (
            _env_flag("OUTER_SKIP_GEN_LIB_UNTIL_LAST", False) and not is_last)
        skip_pt = _env_flag("OUTER_SKIP_PATHS_TEST", False) or (
            _env_flag("OUTER_SKIP_PATHS_TEST_UNTIL_LAST", True) and not is_last)
        if skip_ng or skip_retr or skip_genlib or skip_pt:
            _log(f"  [ablate knobs] skip_ng={int(skip_ng)} skip_retr={int(skip_retr)} "
                 f"skip_genlib={int(skip_genlib)} skip_pt={int(skip_pt)} last={int(is_last)}")

        if _env_flag("NORM_GEN_PLAIN_AGENT", False):
            nh, rh = "", ""
        else:
            nh = format_hints_text("norm_gen")
            rh = format_hints_text("retr_evo")
        if nh:
            sandbox_env["NORM_GEN_FEEDBACK"] = nh
            _log(f"  [coordinator_hints] NORM_GEN_FEEDBACK {len(nh)} chars")
        else:
            sandbox_env.pop("NORM_GEN_FEEDBACK", None)
        if rh:
            sandbox_env["RETR_EVO_GUIDANCE"] = rh
            _log(f"  [coordinator_hints] RETR_EVO_GUIDANCE {len(rh)} chars")
        else:
            sandbox_env.pop("RETR_EVO_GUIDANCE", None)

        if skip_ng:
            ng = load_existing_norm_gen(r)
            if ng.get("status") != "done":
                ng = {"status": "done",
                      "output": {"metrics": {"status": "done", "skipped": True,
                                             "best_fitness": 0.0}}}
            _log("[Phase 1] SKIP — OUTER_SKIP_NORM_GEN     ")
        elif phase in ("coordinator_g", "gen_lib", "retr", "paths_test"):
            ng = load_existing_norm_gen(r)
        else:
            ng = run_norm_gen(r, sandbox_env)
        ng_metrics = ng.get("output", {}).get("metrics", {})
        if ng.get("status") == "done" and ng_metrics.get("status") == "crashed":
            ng = {**ng, "status": "crashed",
                  "error": ng_metrics.get("error") or ng.get("error")}
            _log(f"  norm_gen   0   metrics=crashed →  ")

        if ng.get("status") != "done":
            _log(f"  norm_gen   done ({ng['status']}) →  ")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']} (skipped retr)",
                                 ng_metrics.get("error", ""), {"norm_gen": ng_metrics}, {})
            continue

        ng_report = build_norm_report(r, ng_metrics)
        if no_coordinator or phase in ("gen_lib", "retr", "paths_test"):
            why = "no-director/mine" if no_coordinator else f"start-phase={phase}"
            _log(f"[Coordinator-G] SKIP — {why} →   accept")
            ar1 = {"verdict": "accept", "reason_code": "ok",
                   "summary": f"skipped coordinator_g ({why})"}
        else:
            _log("[Coordinator-G]   norm CycleReport  ")
            extra1 = ""
            if ng_metrics.get("reused_existing"):
                extra1 = ("  best_prompts/metrics --start-phase "
                          "    crashed   reject ")
            ar1 = director.review(
                _leader_user(ng_report, extra1),
                max_turns=args.agent_turns, phase=" norm",
                sandbox_name="generator")
        _log(f"  Coordinator-G: {ar1['verdict']} reason={ar1.get('reason_code')}")

        if ar1["verdict"] != "accept":
            _log(f"  Coordinator-G reject ({ar1.get('reason_code')}) →   retr   CURRENT")
            prev = HOPS.current_pointer()
            if prev is not None:
                act = HOPS.activate_version(prev)
                _log(f"  [restore] activate r{prev} → {act}")
            else:
                _log("  [restore]   CURRENT live best_prompts     ")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']}, Coordinator-G={ar1['verdict']} (skipped retr)",
                                 ar1["summary"], {"norm_gen": ng_metrics,
                                                 "cycle_report": ng_report}, {})
            no_improve += 1
            if (not no_coordinator) and no_improve >= args.patience:
                _log(f"    {args.patience}   →  ")
                break
            continue

        if args.gen_out_dir:
            out_dir = Path(args.gen_out_dir)
        else:
            out_dir = resolve_retrsplit_dir()[0] / f"evolved_norm_outerloop_round{r}"
        if skip_genlib:
            train_lib = _resolve_fixed_train_lib(out_dir)
            lib_path = train_lib
            _log(f"[Phase 3] SKIP —    /  gen lib={train_lib} "
                 f"exists={train_lib.exists()}")
        elif phase in ("retr", "paths_test"):
            full = (os.environ.get("OUTER_SAMPLE_MODE") or "split").strip().lower() == "full"
            train_lib = Path(out_dir) / (
                "all_norms_evolved.jsonl" if full else "train_norms_evolved.jsonl"
            )
            if full and not train_lib.exists():
                train_lib = Path(out_dir) / "train_norms_evolved.jsonl"
            lib_path = Path(out_dir) / (
                "all_norms_evolved.jsonl" if full else "trainval_norms_evolved.jsonl"
            )
            if not train_lib.exists():
                alt = ROUNDS / f"total_lib_round{r}.jsonl"
                lib_path = alt if alt.exists() else lib_path
                _log(f"[Phase 3] SKIP —   train={train_lib.exists()} lib={lib_path.exists()}")
            else:
                _log(f"[Phase 3] SKIP —   {train_lib}")
        else:
            reuse_src = (os.environ.get("OUTER_REUSE_GENLIB_DIR") or "").strip()
            force_gen = (os.environ.get("FORCE_GEN_FULL") or "").strip().lower() in (
                "1", "true", "yes")
            lib_path, train_lib = Path(out_dir) / "all_norms_evolved.jsonl", Path(out_dir) / "train_norms_evolved.jsonl"
            reused = False
            if reuse_src and not force_gen:
                src = Path(reuse_src)
                out_dir.mkdir(parents=True, exist_ok=True)
                for name in (
                    "train_norms_evolved.jsonl",
                    "all_norms_evolved.jsonl",
                    "trainval_norms_evolved.jsonl",
                    "dev_norms_evolved.jsonl",
                    "test_norms_evolved.jsonl",
                ):
                    sp, dp = src / name, out_dir / name
                    if sp.exists() and not dp.exists():
                        try:
                            dp.symlink_to(sp.resolve())
                        except OSError:
                            dp.write_bytes(sp.read_bytes())
                full = (os.environ.get("OUTER_SAMPLE_MODE") or "split").strip().lower() == "full"
                train_lib = out_dir / (
                    "all_norms_evolved.jsonl" if full else "train_norms_evolved.jsonl"
                )
                if full and not train_lib.exists():
                    train_lib = out_dir / "train_norms_evolved.jsonl"
                lib_path = out_dir / (
                    "all_norms_evolved.jsonl" if full else "trainval_norms_evolved.jsonl"
                )
                if train_lib.exists():
                    reused = True
                    _log(f"[Phase 3] REUSE_GENLIB ← {src} → {train_lib} "
                         f"(n≈{sum(1 for _ in train_lib.open())})")
            if not reused:
                lib_path, train_lib = gen_full_lib(
                    r, gen_mode=args.gen_mode, judge_style=args.prompt_style,
                    workers=args.gen_workers, out_dir=out_dir)

        if (not skip_retr) and (not train_lib.exists()):
            _log(f"  train_lib   ({train_lib}) →   retr  ")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']}, no train_lib (skipped retr)",
                                 str(train_lib), {"norm_gen": ng_metrics}, {})
            no_improve += 1
            continue

        sandbox_env = HOPS.apply_meta_to_env(sandbox_env)
        if skip_retr:
            frozen = _write_frozen_retr_config()
            k = _frozen_topk()
            _log(f"[Phase 4] SKIP —   cosine topk={k} → {frozen}")
            cfg = json.loads(frozen.read_text("utf-8"))
            re = {"status": "done",
                  "output": {"metrics": {"status": "done", "skipped": True,
                                         "best_config": cfg, "dev_macro_f1": 0}}}
        elif phase == "paths_test":
            re = load_existing_retr_evo(r)
        else:
            re = run_retr_evo(r, sandbox_env, train_lib=train_lib)
        re_metrics = re.get("output", {}).get("metrics", {}) or {}
        re_ok = (
            re.get("status") == "done"
            and (re_metrics.get("status") or "done") == "done"
            and not re_metrics.get("incomplete")
            and bool(re_metrics.get("best_config") or re_metrics.get("gold_gate_config") or
                     (HOPS.retr_evo_dir() / "output" / "best_config.json").exists())
        )
        if not re_ok:
            _log(f"  retr_evo   done ({re.get('status')}/"
                 f"{re_metrics.get('status')}) →   sync / paths_test / Coordinator-R")
            try:
                slot = HOPS.snapshot_round(
                    r, ng_metrics=ng_metrics, re_metrics=re_metrics,
                    paths_test={}, gen_out_dir=out_dir if args.gen_out_dir else None)
                _log(f"  [snapshot] versions/{slot.name} (retr failed)")
            except Exception as e:
                _log(f"  [snapshot]  : {e}")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']}, retr_evo={re['status']} (skipped paths_test)",
                                 re_metrics.get("error") or re.get("error") or "",
                                 {"norm_gen": ng_metrics, "retr_evo": re_metrics}, {})
            no_improve += 1
            if (not no_coordinator) and no_improve >= args.patience:
                _log(f"    {args.patience}   →  ")
                break
            continue

        if not skip_retr:
            sync_best_config(r)
        dev_f1 = re_metrics.get("dev_macro_f1", 0) or 0

        if skip_pt:
            _log("[Phase 4.5] SKIP —   test   ")
            try:
                slot = HOPS.snapshot_round(
                    r, ng_metrics=ng_metrics, re_metrics=re_metrics,
                    paths_test={"skipped": True},
                    gen_out_dir=out_dir if args.gen_out_dir else None)
                _log(f"  [snapshot] versions/{slot.name} (no paths_test)")
            except Exception as e:
                _log(f"  [snapshot]  : {e}")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']}, retr_evo={re['status']} "
                                 f"(paths_test deferred)",
                                 "", {"norm_gen": ng_metrics, "retr_evo": re_metrics},
                                 {"lib": str(lib_path)})
            continue

        pt = run_paths_test_phase(r, train_lib if train_lib.exists() else None)
        if pt.get("status") == "crashed" or pt.get("best_f1_nonempty") is None:
            _log("  paths_test_v2   →   Coordinator-R   best")
            try:
                slot = HOPS.snapshot_round(
                    r, ng_metrics=ng_metrics, re_metrics=re_metrics,
                    paths_test=pt, gen_out_dir=out_dir if args.gen_out_dir else None)
                _log(f"  [snapshot] versions/{slot.name} (paths_test failed)")
            except Exception as e:
                _log(f"  [snapshot]  : {e}")
            record_round_history(_history_path(), r, "full_round",
                                 f"norm_gen={ng['status']}, retr_evo={re['status']}, "
                                 f"paths_test=crashed",
                                 pt.get("error") or "",
                                 {"norm_gen": ng_metrics, "retr_evo": re_metrics,
                                  "paths_test": pt}, {})
            no_improve += 1
            if (not no_coordinator) and no_improve >= args.patience:
                _log(f"    {args.patience}   →  ")
                break
            continue
        test_f1 = pt.get("best_f1_nonempty")
        if test_f1 is None:
            test_f1 = pt.get("best_f1_full") or 0.0

        try:
            slot = HOPS.snapshot_round(
                r, ng_metrics=ng_metrics, re_metrics=re_metrics,
                paths_test=pt, gen_out_dir=out_dir if args.gen_out_dir else None)
            _log(f"  [snapshot] versions/{slot.name}")
        except Exception as e:
            _log(f"  [snapshot]  : {e}")

        proposed_meta = HOPS.decide_meta(
            round_idx=r, paths_test=pt, re_metrics=re_metrics,
            best_test_f1=best_test_f1, no_improve=no_improve,
            patience=args.patience, persist=False)
        inject_report = build_inject_report(
            r, re_metrics=re_metrics, paths_test=pt,
            ng_metrics=ng_metrics, proposed_meta=proposed_meta)
        _log(f"  [meta proposed] action={proposed_meta.get('action')} "
             f"reason={proposed_meta.get('reason')} persisted=false")

        if no_coordinator:
            _log("[Coordinator-R] SKIP — no-director/mine →   accept Engine   proposed_meta")
            ar2 = {"verdict": "accept", "reason_code": "ok",
                   "summary": "skipped director2 (no-director/mine)"}
        else:
            _log("[Coordinator-R]   CycleReport   proposed_meta   ")
            extra2 = ""
            if re_metrics.get("incomplete"):
                extra2 = "  complete=false retr incomplete/timeout reject   reason_code=incomplete_report "
            ar2 = director.review(
                _leader_user(inject_report, extra2),
                max_turns=args.agent_turns, phase=" retr",
                sandbox_name="retr_evo")
        _log(f"  Coordinator-R: {ar2['verdict']} reason={ar2.get('reason_code')}")

        meta = proposed_meta
        if ar2["verdict"] == "accept":
            try:
                HOPS.mark_snapshot_signoff(r, accepted=True)
            except Exception as e:
                _log(f"  [signoff] {e}")
            meta = HOPS.decide_meta(
                round_idx=r, paths_test=pt, re_metrics=re_metrics,
                best_test_f1=best_test_f1, no_improve=no_improve,
                patience=args.patience, persist=True)
            _log(f"  [meta] persist action={meta.get('action')}")
            if meta.get("action") == "revert" and meta.get("revert_to_round") is not None:
                act = HOPS.activate_version(int(meta["revert_to_round"]))
                _log(f"  [meta] revert activate → {act}")
        else:
            _log("  Coordinator-R reject →   persist meta   CURRENT   live")
            try:
                HOPS.mark_snapshot_signoff(r, accepted=False)
            except Exception as e:
                _log(f"  [signoff] {e}")
            prev = HOPS.current_pointer()
            if prev is not None:
                act = HOPS.activate_version(prev)
                _log(f"  [restore] activate r{prev} → {act}")

        record_round_history(_history_path(), r, "full_round",
                             (f"norm_gen={ng['status']}, retr_evo={re['status']}, "
                              f"dev_f1={dev_f1}, test_best={pt.get('best_path_nonempty')} "
                              f"f1={test_f1}, meta={meta.get('action')}, Coordinator-R={ar2['verdict']}"),
                             ar2["summary"],
                             {"norm_gen": ng_metrics, "retr_evo": re_metrics,
                              "paths_test": {k: pt.get(k) for k in
                                             ["best_path_full", "best_f1_full",
                                              "best_path_nonempty", "best_f1_nonempty",
                                              "bm_f1", "n_test", "n_nonempty_recall"]},
                              "meta": meta, "leader": {
                                  "ar1": ar1.get("verdict"), "ar2": ar2.get("verdict"),
                                  "ar2_reason": ar2.get("reason_code")}},
                             {"lib": str(lib_path), "version_slot": f"r{r}"})

        if (not no_coordinator) and ar2["verdict"] != "accept":
            _log(f"  Coordinator-R reject ({ar2.get('reason_code')}) →   no_improve")
            no_improve += 1
            if no_improve >= args.patience:
                _log(f"    {args.patience}   →  ")
                break
            continue

        if float(test_f1 or 0) > best_test_f1 + 1e-6:
            best_test_f1 = float(test_f1)
            no_improve = 0
            _log(f"  test_best_f1( )   → {best_test_f1:.4f}   patience ")
        else:
            no_improve += 1
            _log(f"    ({no_improve}/{args.patience}) [ =test_nonempty]"
                 + ("   max-rounds" if no_coordinator else ""))
            if (not no_coordinator) and no_improve >= args.patience:
                _log(f"    {args.patience}   →  ")
                break

    _log(f"\nOuter Loop   best test_f1( )={best_test_f1:.4f}")

if __name__ == "__main__":
    main()
