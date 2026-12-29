from __future__ import annotations

import json
import os
import time
from pathlib import Path

from evolvespi.failure_db import (
    query_failure_db as _qfdb,
)
from evolvespi import trace_log as TL
from evolvespi.cycle_report import (
    REASON_CODES,
    append_hint,
    write_signoff,
)

_CODE_OUTER = Path(__file__).resolve().parent

def _framework_dir() -> Path:
    raw = (os.environ.get("OUTER_FRAMEWORK_DIR") or "").strip()
    return Path(raw) if raw else _CODE_OUTER

def _shared_dir() -> Path:
    return _framework_dir() / "shared"

def _history_path() -> Path:
    raw = (os.environ.get("OUTER_HISTORY_PATH") or "").strip()
    return Path(raw) if raw else (_shared_dir() / "round_history.json")

OUTER = _CODE_OUTER
SHARED = _CODE_OUTER / "shared"
NORM_GEN = _CODE_OUTER / "sandboxes" / "norm_gen"
RETR_EVO = _CODE_OUTER / "sandboxes" / "retr_evo_v2"
KB_PATH = SHARED / "knowledge_base.md"
HISTORY_PATH = SHARED / "round_history.json"
NORM_GEN_RECORD = SHARED / "norm_gen_record.json"
RETR_EVO_RECORD = SHARED / "retr_evo_record.json"

def _ts() -> str:
    return time.strftime("%H:%M:%S")

def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)

TOOL_SCHEMA = [
    {"type": "function", "function": {
        "name": "read_knowledge_base",
        "description": "  E1-E6   ",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "read_metrics",
        "description": "  output/metrics.json",
        "parameters": {"type": "object",
                       "properties": {"sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]}},
                       "required": ["sandbox"]},
    }},
    {"type": "function", "function": {
        "name": "read_history",
        "description": "  N  ",
        "parameters": {"type": "object", "properties": {"rounds": {"type": "integer"}}},
    }},
    {"type": "function", "function": {
        "name": "think",
        "description": "    ",
        "parameters": {"type": "object", "properties": {"thought": {"type": "string"}},
                       "required": ["thought"]},
    }},
    {"type": "function", "function": {
        "name": "query_failure_db",
        "description": " ",
        "parameters": {"type": "object", "properties": {
            "case_type": {"type": "string", "enum": ["norm_neg", "baseline_fail", "norm_divergent"]},
            "keyword": {"type": "string"},
            "max_results": {"type": "integer"},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_records",
        "description": "  norm_gen_record / retr_evo_record   +    ",
        "parameters": {"type": "object", "properties": {
            "sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_evolution_trace",
        "description": "  +   step_id/ / /  ",
        "parameters": {"type": "object", "properties": {
            "sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
        }, "required": ["sandbox"]},
    }},
    {"type": "function", "function": {
        "name": "read_step_io",
        "description": "  +     + gate  /   ",
        "parameters": {"type": "object", "properties": {
            "sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
            "step_id": {"type": "string"},
        }, "required": ["sandbox", "step_id"]},
    }},
    {"type": "function", "function": {
        "name": "read_artifact",
        "description": "  output/   checkpoint     cross_test / map / reduce   ",
        "parameters": {"type": "object", "properties": {
            "sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
            "path": {"type": "string", "description": "  output/  "},
        }, "required": ["sandbox", "path"]},
    }},
    {"type": "function", "function": {
        "name": "read_norm_quality",
        "description": "  norm   n_norms/ / /neg    ",
        "parameters": {"type": "object", "properties": {
            "lib_path": {"type": "string", "description": "  jsonl     retrsplit evolved   "},
            "evo_lib_path": {"type": "string", "description": "evo_library jsonl     neg     "},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_val_eval",
        "description": "  val_macro_f1 / val_bm_f1 / val_lift  50      ",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "read_paths_test",
        "description": "  test   Team   pipeline / A3 / A4_direct / A0_bare=BM   f1 + ranking + best_path   merged",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "paths_test_result.json     shared/paths_test_latest.json "},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_sid_vs_bm",
        "description": "  paths_test   vs BM   rescued/hurt/both_fail/both_ok    ",
        "parameters": {"type": "object", "properties": {
            "path_name": {"type": "string", "description": "    A4_out"},
            "max_examples": {"type": "integer", "description": "    20"},
        }},
    }},
    {"type": "function", "function": {
        "name": "complete_phase",
        "description": "  CycleReport     accept   reject   reject ",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": ["accept", "reject"]},
            "reason_code": {"type": "string", "enum": list(REASON_CODES)},
            "summary": {"type": "string", "description": "≤200        "},
        }, "required": ["verdict", "reason_code", "summary"]},
    }},
    {"type": "function", "function": {
        "name": "write_hint",
        "description": "  Worker   ≤200    md   target=norm_gen|retr_evo ",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
            "message": {"type": "string"},
            "edge": {"type": "string", "description": "  pipeline|A3|A2|A1|gate"},
            "evidence": {"type": "string", "description": "  step_id   metrics  "},
        }, "required": ["target", "message"]},
    }},
    {"type": "function", "function": {
        "name": "write_record",
        "description": "Leader     mutator ",
        "parameters": {"type": "object", "properties": {
            "sandbox": {"type": "string", "enum": ["norm_gen", "retr_evo"]},
            "text": {"type": "string"},
        }, "required": ["sandbox", "text"]},
    }},
]

def _sandbox_dir(name: str) -> Path:
    fw = _framework_dir()
    return fw / "sandboxes" / ("norm_gen" if name == "norm_gen" else "retr_evo_v2")

def _record_path(sandbox: str) -> Path:
    shared = _shared_dir()
    shared.mkdir(parents=True, exist_ok=True)
    return (
        shared / "norm_gen_record.json"
        if sandbox == "norm_gen"
        else shared / "retr_evo_record.json"
    )

def _kb_path() -> Path:
    p = _shared_dir() / "knowledge_base.md"
    return p if p.exists() else (_CODE_OUTER / "shared" / "knowledge_base.md")

def _read_metrics(sandbox: str) -> dict:
    p = _sandbox_dir(sandbox) / "output" / "metrics.json"
    if not p.exists():
        return {"error": f"metrics not found: {p}"}
    out = json.loads(p.read_text("utf-8"))
    out["_path"] = str(p)
    out["_framework_dir"] = str(_framework_dir())
    return out

def _read_history(rounds: int) -> list[dict]:
    hp = _history_path()
    if not hp.exists():
        return []
    hist = json.loads(hp.read_text("utf-8"))
    n = rounds if rounds and rounds > 0 else len(hist)
    return hist[-n:]

def _normalize_verdict(raw) -> str:
    v = str(raw or "").strip().lower()
    if v == "accept":
        return "accept"
    return "reject"

def _dispatch_tool(call, sandbox_name: str, pending_hints: list | None = None) -> tuple[str, object]:
    name = call.function.name
    args = {}
    if call.function.arguments:
        try:
            args = json.loads(call.function.arguments)
        except json.JSONDecodeError:
            args = {}

    try:
        if name == "read_knowledge_base":
            kb = _kb_path()
            res = ({"knowledge_base": kb.read_text("utf-8")[:6000]}
                   if kb.exists() else {"error": "no kb"})
        elif name == "read_metrics":
            res = _read_metrics(args.get("sandbox", sandbox_name))
        elif name == "read_history":
            res = _read_history(int(args.get("rounds", 0) or 0))
        elif name == "think":
            _log(f"  [think] {str(args.get('thought', ''))[:160]}")
            res = {"status": "recorded"}
        elif name == "query_failure_db":
            res = {"results": _qfdb(case_type=args.get("case_type"),
                                   keyword=args.get("keyword"),
                                   max_results=int(args.get("max_results", 10)))}
        elif name == "read_records":
            sb = args.get("sandbox", sandbox_name)
            p = _record_path(sb)
            res = (json.loads(p.read_text("utf-8")) if p.exists()
                   else {"error": f"no record: {p}"})
        elif name == "read_evolution_trace":
            res = {"trace": TL.read_trace(_sandbox_dir(args["sandbox"]))}
        elif name == "read_step_io":
            res = TL.read_step_io(_sandbox_dir(args["sandbox"]), args["step_id"])
        elif name == "read_artifact":
            res = TL.read_artifact(_sandbox_dir(args["sandbox"]), args["path"])
        elif name == "read_norm_quality":
            from evolvespi.norm_quality import (
                norm_quality_light, TOTAL_LIB)
            lib_path = args.get("lib_path") or ""
            evo_lib_path = args.get("evo_lib_path") or ""
            if not lib_path:
                lib_path = os.environ.get("RETR_TRAIN_LIB", "") or str(TOTAL_LIB)
            if not evo_lib_path:
                evo_lib_path = str(_shared_dir() / "evo_library.jsonl")
            res = norm_quality_light(lib_path, evo_lib_path if Path(evo_lib_path).exists() else None)
        elif name == "read_val_eval":
            mp = _sandbox_dir("retr_evo") / "output" / "metrics.json"
            if not mp.exists():
                res = {"error": f"no retr_evo metrics: {mp}"}
            else:
                m = json.loads(mp.read_text("utf-8"))
                res = {k: m.get(k) for k in
                       ["val_macro_f1", "val_bm_f1", "val_lift", "n_val_q",
                        "dev_macro_f1", "bm_f1", "lift_vs_bm", "winner", "merged"]}
                res["_note"] = (
                    "val_*   Engine   Leader   val   "
                    "incomplete/timeout   complete=false "
                )
                res["_path"] = str(mp)
        elif name == "read_paths_test":
            shared = _shared_dir()
            p = Path(args.get("path") or "") if args.get("path") else (shared / "paths_test_latest.json")
            if not p.exists():
                alt0 = _CODE_OUTER / "shared" / "paths_test_latest.json"
                alt = (Path(__file__).resolve().Path(os.environ.get("DATA_DIR") or "data") / "paths_test_result.json")
                if alt0.exists():
                    p = alt0
                elif alt.exists():
                    p = alt
            if not p.exists():
                res = {"error": f"no paths_test result: {p}"}
            else:
                d = json.loads(p.read_text("utf-8"))
                compact = {}
                for pn, r in (d.get("results") or {}).items():
                    compact[pn] = {
                        "macro_f1": r.get("macro_f1"), "n": r.get("n"),
                        "n_ambiguous": r.get("n_ambiguous"),
                        "nonempty": r.get("nonempty"),
                        "best_k": r.get("best_k"),
                    }
                res = {
                    "round": d.get("round"), "n_test": d.get("n_test"),
                    "n_nonempty_recall": d.get("n_nonempty_recall"),
                    "n_empty_recall": d.get("n_empty_recall"),
                    "bm_f1": d.get("bm_f1"),
                    "best_path_full": d.get("best_path_full"),
                    "best_f1_full": d.get("best_f1_full"),
                    "best_path_nonempty": d.get("best_path_nonempty"),
                    "best_f1_nonempty": d.get("best_f1_nonempty"),
                    "ranking": d.get("ranking"),
                    "results": compact,
                    "path": str(p),
                }
        elif name == "read_sid_vs_bm":
            from evolvespi.sid_vs_bm import (
                load_latest, format_brief,
            )
            payload = load_latest(_shared_dir())
            if not payload:
                payload = load_latest(_CODE_OUTER / "shared")
            if not payload:
                res = {"error": "no sid_vs_bm_latest.json   paths_test   "}
            else:
                pn = (args.get("path_name") or "").strip()
                max_ex = int(args.get("max_examples") or 20)
                if pn:
                    bp = (payload.get("by_path") or {}).get(pn)
                    if not bp:
                        res = {"error": f"path not in sid_vs_bm: {pn}",
                               "paths": payload.get("paths")}
                    else:
                        slim = {
                            "round": payload.get("round"),
                            "path": pn,
                            "n_rescued": bp.get("n_rescued"),
                            "n_hurt": bp.get("n_hurt"),
                            "n_both_fail": bp.get("n_both_fail"),
                            "n_both_ok": bp.get("n_both_ok"),
                            "n_scored": bp.get("n_scored"),
                            "hurt": (bp.get("hurt") or [])[:max_ex],
                            "both_fail": (bp.get("both_fail") or [])[:max_ex],
                            "rescued": (bp.get("rescued") or [])[:max_ex],
                        }
                        res = slim
                else:
                    res = {
                        "round": payload.get("round"),
                        "n_nonempty": payload.get("n_nonempty"),
                        "summary": {
                            p: {k: (payload["by_path"][p] or {}).get(k)
                                for k in ("n_rescued", "n_hurt", "n_both_fail",
                                          "n_both_ok", "n_scored")}
                            for p in (payload.get("paths") or [])
                        },
                        "brief": format_brief(payload, max_examples=max_ex)[:4000],
                    }
        elif name == "complete_phase":
            v = _normalize_verdict(args.get("verdict"))
            rc = str(args.get("reason_code") or "other")
            if rc not in REASON_CODES:
                rc = "other"
            summary = str(args.get("summary") or "")[:200]
            if v == "accept" and rc != "ok":
                v, rc = "reject", "protocol_violation"
            if v == "reject" and rc == "ok":
                rc = "other"
            res = {"status": "recorded", "verdict": v, "reason_code": rc, "summary": summary}
            write_signoff({"verdict": v, "reason_code": rc, "summary": summary,
                           "sandbox": sandbox_name})
        elif name == "write_hint":
            target = str(args.get("target") or "")
            if sandbox_name == "norm_gen" and target == "retr_evo":
                raise ValueError(" norm   CycleReport   retr_evo   hint")
            rec = {
                "target": target,
                "message": str(args.get("message") or ""),
                "edge": str(args.get("edge") or ""),
                "evidence": str(args.get("evidence") or ""),
                "phase": sandbox_name,
            }
            msg = rec["message"].strip()
            if not msg:
                raise ValueError("write_hint.message  ")
            if len(msg) > 200:
                raise ValueError("write_hint.message   200     guidance ")
            if rec["target"] not in ("norm_gen", "retr_evo"):
                raise ValueError("write_hint.target   norm_gen   retr_evo")
            rec["message"] = msg
            (pending_hints if pending_hints is not None else []).append(rec)
            _log(f"  [LEADER] write_hint queued → {rec['target']} {rec['message'][:80]}")
            res = {"status": "queued", "hint": rec, "note": "complete_phase(accept)  "}
        elif name == "write_record":
            sb = args.get("sandbox", sandbox_name)
            p = _record_path(sb)
            cur = []
            if p.exists():
                try:
                    cur = json.loads(p.read_text("utf-8"))
                    if not isinstance(cur, list):
                        cur = [cur]
                except Exception:
                    cur = []
            import time as _t
            cur.append({"ts": _t.strftime("%Y-%m-%dT%H:%M:%S"), "text": str(args.get("text", ""))})
            p.write_text(json.dumps(cur, ensure_ascii=False, indent=2), "utf-8")
            _log(f"  [LEADER] wrote {p.name} (entry #{len(cur)})")
            res = {"status": "written", "path": str(p), "n_entries": len(cur)}
        else:
            res = {"error": f"unknown tool {name} Leader   Worker   prose guidance "}
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}"}
    return name, res

def _run_loop(*, client, model, messages, sandbox_name: str, max_turns: int, phase: str) -> dict:
    """    reject   complete_phase(accept)   """
    verdict, summary, reason_code = "reject", "no_complete_phase", "protocol_violation"
    signed = False
    pending_hints: list = []
    _log(f"  [LEADER {_ts()}] {phase} max {max_turns} turns msgs={len(messages)}")

    for turn in range(1, max_turns + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=TOOL_SCHEMA,
                tool_choice="auto", temperature=0.2, max_tokens=4096,
            )
        except Exception as e:
            _log(f"  [LEADER] turn {turn} API  : {e} → reject   accept ")
            return {"verdict": "reject", "reason_code": "other",
                    "summary": f"api_error: {e}"[:200]}

        msg = resp.choices[0].message
        if msg.content:
            _log(f"  [LEADER] turn {turn}  : {msg.content[:200]}")
        tool_calls = msg.tool_calls or []
        if not tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            _log(f"  [LEADER] turn {turn}   tool call →   {verdict}")
            break

        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                for tc in tool_calls
            ],
        })
        names = [tc.function.name for tc in tool_calls]
        _log(f"  [LEADER] turn {turn}  : {names}")

        for tc in tool_calls:
            tname, res = _dispatch_tool(tc, sandbox_name, pending_hints)
            rj = json.dumps(res, ensure_ascii=False)[:6000]
            _log(f"  [LEADER]   → {tname}({(tc.function.arguments or '')[:80]})")
            _log(f"  [LEADER]   ← {rj[:300]}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": rj})
            if tname == "complete_phase" and isinstance(res, dict) and res.get("verdict") in ("accept", "reject"):
                verdict = res["verdict"]
                summary = res.get("summary") or ""
                reason_code = res.get("reason_code") or "other"
                signed = True
        if signed:
            if verdict == "accept":
                for h in pending_hints:
                    try:
                        rec = append_hint(
                            target=h["target"], message=h["message"],
                            edge=h.get("edge") or "", evidence=h.get("evidence") or "",
                            phase=h.get("phase") or sandbox_name,
                        )
                        _log(f"  [LEADER] hint flushed → {rec['target']} {rec['message'][:80]}")
                    except Exception as e:
                        _log(f"  [LEADER] hint flush  : {e}")
            else:
                _log(f"  [LEADER] reject   queued hints ×{len(pending_hints)}")
            break

    if not signed:
        write_signoff({"verdict": "reject", "reason_code": "protocol_violation",
                       "summary": "no_complete_phase", "sandbox": sandbox_name, "phase": phase})
    _log(f"  [LEADER]  : verdict={verdict} reason={reason_code} summary={summary[:120]}")
    return {"verdict": verdict, "reason_code": reason_code, "summary": summary}

def agent_review(*, phase: str, sandbox_name: str, system_prompt: str,
                 user_prompt: str, max_turns: int) -> dict:
    from evolvespi.runtime.utils import get_agent_client

    try:
        client, model, backend = get_agent_client()
        _log(f"  [LEADER] client backend={backend} model={model}")
    except Exception as e:
        _log(f"  [LEADER]   Agent LLM: {e} → reject")
        return {"verdict": "reject", "reason_code": "other", "summary": f"no_llm_client: {e}"[:200]}

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _run_loop(client=client, model=model, messages=messages,
                     sandbox_name=sandbox_name, max_turns=max_turns, phase=phase)

COORDINATOR_SYS = """You are the EvolveSPI Coordinator. The Engine already wrote a CycleReport.
Do not rewrite scores, edit worker code, merge A1/A2/A3, or choose keep/tune/focus/revert.
Read tools if needed, optionally write_hint (<=200 chars), then call complete_phase.
accept+ok adopts the Engine output. reject voids the round. Missing complete_phase is reject.
"""

class CoordinatorSession:
    """Coordinator session for generation and retrieval sign-off."""

    def __init__(self, *, system_prompt: str | None = None, sandbox_name: str = "generator",
                 max_messages: int = 60):
        self.system_prompt = system_prompt or COORDINATOR_SYS
        self.sandbox_name = sandbox_name
        self.max_messages = max_messages
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self._client = None
        self._model = None

    def _get_client(self):
        if self._client is None:
            from evolvespi.runtime.utils import get_agent_client
            self._client, self._model, backend = get_agent_client()
            _log(f"  [LEADER] client backend={backend} model={self._model}")
        return self._client, self._model

    def review(self, user_prompt: str, *, max_turns: int = 12, phase: str = "review",
               sandbox_name: str | None = None) -> dict:
        if sandbox_name:
            self.sandbox_name = sandbox_name
        try:
            client, model = self._get_client()
        except Exception as e:
            _log(f"  [LEADER]   Agent LLM: {e} → reject")
            return {"verdict": "reject", "reason_code": "other",
                    "summary": f"no_llm_client: {e}"[:200]}

        if len(self.messages) > self.max_messages:
            sys_msg = self.messages[0]
            recent = self.messages[-self.max_messages + 1:]
            self.messages = [sys_msg] + recent
            _log(f"  [LEADER]   messages → {len(self.messages)}  ")

        self.messages.append({"role": "user", "content": user_prompt})
        return _run_loop(client=client, model=model, messages=self.messages,
                         sandbox_name=self.sandbox_name, max_turns=max_turns, phase=phase)
