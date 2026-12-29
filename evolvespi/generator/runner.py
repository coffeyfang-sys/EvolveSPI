import argparse
import json
import sys
import time
from pathlib import Path

import os
SANDBOX_DIR = Path(
    os.environ["NORM_GEN_SANDBOX_DIR"].strip()
) if (os.environ.get("NORM_GEN_SANDBOX_DIR") or "").strip() else Path(__file__).resolve().parent
OUTPUT_DIR = SANDBOX_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = SANDBOX_DIR / "state.json"

_PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJ))

def evolve(round_idx: int) -> dict:
    t_start = time.time()
    try:
        from evolvespi.runtime.utils import vllm_reachable
        if not vllm_reachable():
            raise SystemExit("vLLM  ")

        import os
        from evolvespi.cycle_report import (
            format_hints_text)
        fb = format_hints_text("norm_gen")
        if fb:
            os.environ["NORM_GEN_FEEDBACK"] = fb
            print(f"[norm_gen]   coordinator_hints ({len(fb)} chars) → NORM_GEN_FEEDBACK",
                  flush=True)
        else:
            os.environ.pop("NORM_GEN_FEEDBACK", None)

        from evolvespi.sandboxes.norm_gen.evolve import (
            inner_evolve_loop,
        )
        import os as _os
        _mr = int(_os.environ.get("NORM_GEN_MAX_ROUNDS", "6"))
        result = inner_evolve_loop(round_idx, max_rounds=_mr)
        result["elapsed_s"] = round(time.time() - t_start, 1)

    except Exception as e:
        import traceback
        result = {"round": round_idx, "status": "crashed",
                  "error": str(e)[:500], "traceback": traceback.format_exc()[-1500:]}
        print(f"[norm_gen] CRASH: {e}", file=sys.stderr)

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    STATE_FILE.write_text(json.dumps(
        {"status": result.get("status", "done"),
         "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
        ensure_ascii=False), "utf-8")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["evolve"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.action == "evolve":
        result = evolve(a.round)
        ok = result.get("status") == "done"
        print(f"[norm_gen] {'OK' if ok else 'FAILED'}: "
              f"best_fitness={result.get('best_fitness','?')} "
              f"inner_rounds={result.get('inner_rounds','?')}")

if __name__ == "__main__":
    main()
