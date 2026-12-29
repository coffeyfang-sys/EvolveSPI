from __future__ import annotations

import json
import os
import time
from pathlib import Path

from evolvespi.runtime.prompts import A4_OUT_DEFAULT_USER_TEMPLATE
from evolvespi import RETR_SCENE622

OUT_DIR = RETR_SCENE622 / "recall_weight_3p1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAND_POOL = 80   #     30→80   4
INJECT_K = 10    #
CLOSE_EPS = 0.01  #  " "

def _ts(): return time.strftime("%H:%M:%S")
def _log(m): print(f"[{_ts()}] {m}", flush=True)

def _question_context(sid, title_recs):
    r = title_recs.get(sid) or {}
    acts = "; ".join(a.get("text", "") for a in (r.get("actions") or [])[:6])
    base = (f" : {r.get('scene','')}\n : {r.get('question','')}\n"
            f" : {acts}\n : {sorted(r.get('clues') or [], key=lambda x: x.get('name','') if isinstance(x,dict) else str(x))}\n"
            f" : {sorted(r.get('scene_ent') or [], key=lambda x: x.get('name','') if isinstance(x,dict) else str(x))}")
    sd = r.get("scene_desc") or ""
    if sd:
        base += f"\n : {sd}"
    return base

def _qctx(sid, recs):
    return _question_context(sid, recs)

def _llm_call(messages, *, max_tokens=2048, temperature=0.2):
    """  A1/A2/A3     → vLLM
        vLLM   httpx read timeout   streaming   """
    import queue, threading
    from evolvespi.runtime.utils import (
        get_llm_client, _clamp_max_tokens, judge_omit_temperature,
    )
    max_tokens = _clamp_max_tokens(max_tokens)
    c, m, _ = get_llm_client()
    _deadline = float(os.environ.get("LLM_CALL_TIMEOUT", "180"))
    _q: queue.Queue = queue.Queue()
    def _do():
        try:
            kwargs = {
                "model": m,
                "messages": messages,
                "max_tokens": max_tokens,
                "timeout": float(os.environ.get("LLM_REQUEST_TIMEOUT", "120")),
            }
            if not judge_omit_temperature(m):
                kwargs["temperature"] = temperature
            r = c.chat.completions.create(**kwargs)
            _q.put(r.choices[0].message.content or "")
        except Exception as e:
            _q.put(e)
    t = threading.Thread(target=_do, daemon=True)
    t.start()
    try:
        res = _q.get(timeout=_deadline)
        if isinstance(res, Exception):
            raise res
        return res
    except queue.Empty:
        _log(f"  [_llm_call]   {_deadline}s vLLM  /   ")
        return ""

def _agent_llm_call(messages, *, max_tokens=2048, temperature=0.2):
    """  Agent path   / gate   / merge → RightAPI Opus
        RightAPI   streaming httpx read timeout
      →     threading+Queue   deadline """
    import queue, threading
    from evolvespi.runtime.utils import (
        get_agent_client, _clamp_max_tokens, judge_omit_temperature,
    )
    max_tokens = _clamp_max_tokens(max_tokens)
    c, m, _ = get_agent_client()
    _deadline = float(os.environ.get("AGENT_CALL_TIMEOUT", "180"))
    _q: queue.Queue = queue.Queue()
    def _do():
        try:
            kwargs = {
                "model": m,
                "messages": messages,
                "max_tokens": max_tokens,
                "timeout": float(os.environ.get("LLM_REQUEST_TIMEOUT", "120")),
            }
            if not judge_omit_temperature(m):
                kwargs["temperature"] = temperature
            r = c.chat.completions.create(**kwargs)
            _q.put(r.choices[0].message.content or "")
        except Exception as e:
            _q.put(e)
    t = threading.Thread(target=_do, daemon=True)
    t.start()
    try:
        res = _q.get(timeout=_deadline)
        if isinstance(res, Exception):
            raise res
        return res
    except queue.Empty:
        _log(f"  [_agent_llm_call]   {_deadline}s RightAPI   streaming  ")
        return ""

def _parse_json_loose(s):
    s = (s or "").strip()
    for pre, suf in (("{", "}"), ("[", "]")):
        i, j = s.find(pre), s.rfind(suf)
        if i != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except Exception:
                pass
    return None

def _guidance_hint():
    """Leader   hint +   paths_test vs BM   Engine     guidance """
    import os as _os
    parts = []
    g = (_os.environ.get("RETR_EVO_GUIDANCE") or "").strip()
    if g:
        if g.startswith(" Leader"):
            parts.append(g)
        else:
            parts.append(f" Leader hint {g}")
    try:
        from evolvespi.sid_vs_bm import (
            SHARED as _SID_SHARED, format_brief, load_latest,
        )
        brief_p = _SID_SHARED / "sid_vs_bm_brief.md"
        if brief_p.exists() and brief_p.read_text("utf-8").strip():
            parts.append("   paths_test vs BM     hurt \n"
                         + brief_p.read_text("utf-8").strip()[:12000])
        else:
            payload = load_latest()
            if payload:
                parts.append("   paths_test vs BM     hurt \n"
                             + format_brief(payload, max_examples=20)[:12000])
    except Exception:
        pass
    return ("\n" + "\n".join(parts)) if parts else ""

RERANK_SYS = (
    "You are retrieval worker A1 (rerank), not the judge. "
    "Select exactly k candidate keys most useful for proper/improper labeling. "
    "JSON {\"keys\": [...], \"reason\": \"...\"}."
)

REWRITE_SYS = (
    "You are retrieval worker A2 (rewrite), not the judge. "
    "Rewrite every candidate into a mechanism plus applicability bound. "
    "JSON {\"rewrites\": [{\"key\": \"...\", \"text\": \"...\"}, ...]}."
)

A3_DEFAULT_SYS = (
    "You are retrieval worker A3: rewrite then select k items. "
    "JSON {\"items\": [{\"key\": \"...\", \"text\": \"...\"}, ...], \"reason\": \"...\"}."
)

A3_EVOLVED_SYS = A3_DEFAULT_SYS

def path_rerank(ctx, cand_keys, cand_texts, spec=None):
    sp = spec or {}
    sys_ = sp.get("sys") or RERANK_SYS
    top_k = int(sp.get("top_k") or INJECT_K)
    temp = float(sp.get("temperature") if sp.get("temperature") is not None else 0.2)
    cands = "\n".join(f"- {k}: {t[:120]}" for k, t in zip(cand_keys, cand_texts))
    usr = (
        f"{ctx}\n\n  norms key   :\n{cands}\n\n"
        f"  {top_k}     Worker     JSON "
    )
    out = _llm_call(                     [{"role": "system", "content": sys_},
                      {"role": "user", "content": usr}], temperature=temp)
    obj = _parse_json_loose(out) or {}
    if isinstance(obj, list):  #   Kimi-VL
        obj = {"keys": obj}
    raw_keys = [k.get("key") if isinstance(k, dict) else k for k in (obj.get("keys") or [])]
    ks = [k for k in raw_keys if isinstance(k, str) and k in set(cand_keys)]
    if not ks:
        ks = cand_keys[:top_k]
    return ks[:top_k], obj.get("reason", "")

def path_rewrite(ctx, cand_keys, cand_texts, spec=None):
    sp = spec or {}
    sys_ = sp.get("sys") or REWRITE_SYS
    temp = float(sp.get("temperature") if sp.get("temperature") is not None else 0.2)
    cands = "\n".join(f"- {k}: {t[:140]}" for k, t in zip(cand_keys, cand_texts))
    usr = (
        f"{ctx}\n\n  norms   {len(cand_keys)}     :\n{cands}\n\n"
        f"  key   text   Worker     JSON "
    )
    out = _llm_call([{"role": "system", "content": sys_},
                     {"role": "user", "content": usr}], temperature=temp)
    obj = _parse_json_loose(out) or {}
    if isinstance(obj, list):  #   Kimi-VL
        obj = {"rewrites": obj}
    rw = obj.get("rewrites") or []
    cand_set = set(cand_keys)
    key2new = {}
    for item in rw:
        if isinstance(item, str):
            if item in cand_set:
                key2new[item] = ""
        elif isinstance(item, dict):
            k = item.get("key")
            if k:
                key2new[k] = item.get("text", "")
    return key2new, obj.get("reason", "")

def path_rerank_rewrite(ctx, cand_keys, cand_texts, spec=None):
    """A3   LLM   +     top-k   norm """
    sp = spec or {}
    top_k = int(sp.get("top_k") or INJECT_K)
    temp = float(sp.get("temperature") if sp.get("temperature") is not None else 0.2)
    sys_ = sp.get("sys") or A3_DEFAULT_SYS
    cands = "\n".join(f"- {k}: {t[:140]}" for k, t in zip(cand_keys, cand_texts))
    usr = (
        f"{ctx}\n\n  norms:\n{cands}\n\n"
        f"  {top_k}     text     A3       JSON "
    )
    out = _llm_call([{"role": "system", "content": sys_}, {"role": "user", "content": usr}],
                    max_tokens=3072, temperature=temp)
    obj = _parse_json_loose(out) or {}
    if isinstance(obj, list):  #   Kimi-VL
        obj = {"items": obj}
    items = obj.get("items") or []
    cand_set = set(cand_keys)
    picked = []
    for it in items:
        if isinstance(it, str):
            k, t = it, ""
        elif isinstance(it, dict):
            k, t = it.get("key"), it.get("text", "")
        else:
            continue
        if k in cand_set:
            picked.append((k, t))
    if not picked:
        picked = [(k, "") for k in cand_keys[:top_k]]
    return picked[:top_k], obj.get("reason", "")

def path_both(ctx, cand_keys, cand_texts, spec=None):
    return path_rerank_rewrite(ctx, cand_keys, cand_texts, spec)

SUM_SYS = ("  social norm     social norm "
           " applicability_bounds 1-2       "
           "  JSON: {\"summaries\": [{\"key\": \"...\", \"text\": \" ...\"}, ...]} ")

def path_summarize(ctx, cand_keys, cand_texts, spec=None):
    """A3_sum     A3   norm     key→summary   """
    sp = spec or {}
    sys_ = sp.get("sum_sys") or SUM_SYS
    temp = float(sp.get("sum_temperature") if sp.get("sum_temperature") is not None else 0.2)
    cands = "\n".join(f"- {k}: {t[:180]}" for k, t in zip(cand_keys, cand_texts) if t)
    usr = f"{ctx}\n\n  norms:\n{cands}\n\n    JSON "
    out = _llm_call([{"role": "system", "content": sys_},
                     {"role": "user", "content": usr}], temperature=temp, max_tokens=3072)
    obj = _parse_json_loose(out) or {}
    if isinstance(obj, list):  #   Kimi-VL
        obj = {"summaries": obj}
    items = obj.get("summaries") or obj.get("rewrites") or obj.get("items") or []
    cand_set = set(cand_keys)
    key2sum = {}

    def _as_text(x):
        if isinstance(x, str):
            return x.strip()
        if isinstance(x, list):
            return " ".join(str(i) for i in x if i is not None).strip()
        if x is None:
            return ""
        return str(x).strip()

    for it in items:
        if isinstance(it, dict):
            k, t = it.get("key"), _as_text(it.get("text"))
            if k in cand_set and t:
                key2sum[k] = t
    return key2sum

DEFAULT_SPECS = {
    "A1": {"sys": RERANK_SYS, "top_k": INJECT_K, "temperature": 0.2},
    "A2": {"sys": REWRITE_SYS, "temperature": 0.2},
    "A3": {"sys": A3_EVOLVED_SYS, "top_k": 5, "temperature": 0.1},
    "A4_out": {
        "sys": None,
        "user_template": A4_OUT_DEFAULT_USER_TEMPLATE,
        "top_k": INJECT_K,
        "temperature": 0.0,
        "parse_mode": "benchmark_v1",
    },
    "A3_out": {
        "sys": A3_EVOLVED_SYS,
        "top_k": 5,
        "temperature": 0.1,
        "user_template": A4_OUT_DEFAULT_USER_TEMPLATE,
        "parse_mode": "benchmark_v1",
        "judge_sys": None,
    },
    "A3_sum": {
        "sys": A3_EVOLVED_SYS,
        "top_k": 5,
        "temperature": 0.1,
        "sum_sys": SUM_SYS,
        "sum_temperature": 0.2,
    },
}
PARAM_RANGES = {"top_k": (3, 15), "temperature": (0.0, 0.8), "sum_temperature": (0.0, 0.8)}
