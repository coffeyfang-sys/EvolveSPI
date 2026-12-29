import argparse, json, os, sys, time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SANDBOX_DIR / "output"; OUTPUT_DIR.mkdir(exist_ok=True)
STATE_FILE = SANDBOX_DIR / "state.json"
def _find_proj() -> Path:
    env = (os.environ.get("COFFEY_ROOT") or "").strip()
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "evolvespi").is_dir() and (p / ".venv").exists():
            return p
    return Path("WORKSPACE")
_PROJ = _find_proj()
sys.path.insert(0, str(_PROJ))

def evolve(round_idx: int) -> dict:
    print(f"[retr_evo] round={round_idx}", flush=True)
    t0 = time.time()
    try:
        config = {}
        cp = SANDBOX_DIR / "config.json"
        if cp.exists():
            config = json.loads(cp.read_text("utf-8"))
        from evolvespi.cycle_report import (
            format_hints_text)
        htxt = format_hints_text("retr_evo")
        if htxt:
            os.environ["RETR_EVO_GUIDANCE"] = htxt
            print(f"[retr_evo]   coordinator_hints ({len(htxt)} chars) → RETR_EVO_GUIDANCE",
                  flush=True)
        else:
            os.environ.pop("RETR_EVO_GUIDANCE", None)
        from evolvespi.retriever.tracks import (
            run_evolution)
        if (os.environ.get("RETR_EVO_LEAN_CLOSED") or "").strip().lower() in (
                "1", "true", "yes"):
            os.environ.setdefault("RETR_EVO_MAX_ROUNDS", "1")
            os.environ.setdefault("RETR_EVO_N_EVAL", "80")
            os.environ.setdefault("RETR_EVO_N_GATE", "80")
            os.environ.setdefault("RETR_EVO_GATE_TUNE_MAX_ROUNDS", "3")
            os.environ.setdefault("RETR_EVO_GATE_TUNE_PATIENCE", "2")
            os.environ.setdefault("RETR_EVO_N_VAL", "80")
            print("[retr_evo] LEAN_CLOSED: rounds=1 n_eval/n_gate→80 "
                  f"gate_tune_max→{os.environ.get('RETR_EVO_GATE_TUNE_MAX_ROUNDS')} "
                  f"n_val→{os.environ.get('RETR_EVO_N_VAL')}", flush=True)
        lib_path = os.environ.get("RETR_TRAIN_LIB") or config.get("lib_path")
        if lib_path:
            print(f"[retr_evo]  : {lib_path}", flush=True)
        r = run_evolution(rounds=int(os.environ.get("RETR_EVO_MAX_ROUNDS", config.get("max_rounds", 1))),
                          patience=config.get("patience", 2),
                          n_grid=int(os.environ.get("RETR_EVO_N_GRID", config.get("n_grid", 20))),
                          n_gate=int(os.environ.get("RETR_EVO_N_GATE", config.get("n_gate", 40))),
                          tracks=config.get("tracks"),
                          lib_path=lib_path)
        metrics = {
            "round": round_idx,
            "status": r.get("status", "done"),
            "best_config": r.get("best_config", {}),
            "best_fitness": r.get("best_fitness", 0),
            "grid_winner": r.get("grid_winner"),
            "grid_kept": r.get("grid_kept"),
            "grid_results": r.get("grid_results", {}),
            "grid_evolved_specs": r.get("grid_evolved_specs", {}),
            "gate_winner": r.get("gate_winner"),
            "gate_kept": r.get("gate_kept"),
            "gate_results": r.get("gate_results", {}),
            "gate_evolved_specs": r.get("gate_evolved_specs", {}),
            "gold_gate_config": r.get("gold_gate_config", {}),
            "gate_macro_f1": r.get("gate_macro_f1", 0),
            "dev_macro_f1": r.get("dev_macro_f1", 0),
            "bm_f1": r.get("bm_f1"),
            "lift_vs_bm": r.get("lift_vs_bm"),
            "merged": r.get("merged"),
            "winner": r.get("winner"),
            "val_macro_f1": r.get("val_macro_f1"),
            "val_bm_f1": r.get("val_bm_f1"),
            "val_lift": r.get("val_lift"),
            "n_val_q": r.get("n_val_q"),
            "best_round": r.get("best_round"),
            "selection_rule": r.get("selection_rule", "val_macro_f1"),
            "champion_ok": r.get("champion_ok"),
            "explore_only_winner": r.get("explore_only_winner"),
            "n_rounds": r.get("n_rounds", 0),
            "n_grid_q": r.get("n_grid_q"),
            "n_gate_q": r.get("n_gate_q"),
            "history": r.get("history", []),
            "history_path": r.get("history_path", ""),
            "error": r.get("error"),
            "elapsed_s": r.get("elapsed_s", round(time.time() - t0, 1)),
        }
    except Exception as e:
        import traceback
        metrics = {"round": round_idx, "status": "crashed",
                   "error": str(e)[:500], "traceback": traceback.format_exc()[-1200:],
                   "elapsed_s": round(time.time() - t0, 1)}
        print(f"[retr_evo] CRASH: {e}", file=sys.stderr)

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    cfg = metrics.get("best_config") or {}
    gold = metrics.get("gold_gate_config") or {}
    if gold and (not cfg):
        cfg = gold
        metrics["best_config"] = cfg
    (OUTPUT_DIR / "best_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")
    if gold:
        (OUTPUT_DIR / "gold_gate_config.json").write_text(
            json.dumps(gold, ensure_ascii=False, indent=2), "utf-8")
    for name in ("gate_path_specs.json", "grid_path_specs.json"):
        src = OUTPUT_DIR / name
        if not src.exists():
            alt = Path(__file__).resolve().parents[2] / "recall_weight_3p1" / name
            if alt.exists():
                src = alt
    STATE_FILE.write_text(json.dumps(
        {"status": metrics["status"], "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
        ensure_ascii=False), "utf-8")
    return metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["evolve"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.action == "evolve":
        r = evolve(a.round)
        print(f"[retr_evo] {'OK' if r['status']=='done' else 'FAILED'}: "
              f"dev_f1={r.get('dev_macro_f1','?')}")

if __name__ == "__main__":
    main()
