from __future__ import annotations

import json
import threading
import time
from pathlib import Path

def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def _summarize(obj, n: int = 200) -> str:
    try:
        s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    except Exception:
        s = str(obj)
    return s[:n]

class TraceLogger:
    
    def __init__(self, sandbox_dir: Path):
        self.sandbox_dir = Path(sandbox_dir)
        self.out_dir = self.sandbox_dir / "output"
        self.steps_dir = self.out_dir / "steps"
        self.trace_path = self.out_dir / "trace.jsonl"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.steps_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, *, step_id: str, phase: str, round: int,
            input_obj=None, output_obj=None,
            summary_in: str | None = None, summary_out: str | None = None,
            inline: bool = False) -> dict:
        """  inline=True   trace     steps/   """
        rec = {
            "step_id": step_id,
            "phase": phase,
            "round": round,
            "ts": _ts(),
            "input_summary": summary_in or _summarize(input_obj),
            "output_summary": summary_out or _summarize(output_obj),
        }
        if inline and input_obj is not None and output_obj is not None:
            rec["input"] = input_obj
            rec["output"] = output_obj
        else:
            if input_obj is not None:
                p = self.steps_dir / f"{step_id}_in.json"
                p.write_text(json.dumps(input_obj, ensure_ascii=False, indent=2), "utf-8")
                rec["input_ref"] = f"steps/{step_id}_in.json"
            if output_obj is not None:
                p = self.steps_dir / f"{step_id}_out.json"
                p.write_text(json.dumps(output_obj, ensure_ascii=False, indent=2), "utf-8")
                rec["output_ref"] = f"steps/{step_id}_out.json"
        with self._lock:
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def clear(self):
        if self.trace_path.exists():
            self.trace_path.unlink()
        if self.steps_dir.exists():
            for p in self.steps_dir.glob("*.json"):
                p.unlink()

def read_trace(sandbox_dir: Path) -> list[dict]:
        tp = Path(sandbox_dir) / "output" / "trace.jsonl"
    if not tp.exists():
        return []
    out = []
    for line in tp.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out.append({k: r.get(k) for k in
                    ("step_id", "phase", "round", "ts", "input_summary", "output_summary")})
    return out

def read_step_io(sandbox_dir: Path, step_id: str) -> dict:
        base = Path(sandbox_dir) / "output"
    tp = base / "trace.jsonl"
    rec = None
    if tp.exists():
        for line in tp.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("step_id") == step_id:
                rec = r
                break
    if rec is None:
        return {"error": f"step_id not found: {step_id}"}
    res = {"step_id": step_id, "phase": rec.get("phase"), "round": rec.get("round")}
    if "input" in rec:
        res["input"] = rec["input"]
    elif rec.get("input_ref"):
        p = base / rec["input_ref"]
        res["input"] = json.loads(p.read_text("utf-8")) if p.exists() else {"error": f"missing {p}"}
    else:
        res["input"] = None
    if "output" in rec:
        res["output"] = rec["output"]
    elif rec.get("output_ref"):
        p = base / rec["output_ref"]
        res["output"] = json.loads(p.read_text("utf-8")) if p.exists() else {"error": f"missing {p}"}
    else:
        res["output"] = None
    return res

def read_artifact(sandbox_dir: Path, relpath: str) -> dict | str:
    """  output/   checkpoint   ..   output/ """
    root = (Path(sandbox_dir) / "output").resolve()
    p = (root / (relpath or "")).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return {"error": "path escapes output/"}
    if not p.exists():
        return {"error": f"not found: {p}"}
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return p.read_text("utf-8")[:4000]
